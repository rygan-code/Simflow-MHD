# Edge-based constrained transport for general polyhedral unstructured meshes.

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "state", "mhd_units.jl"))
end
if !@isdefined(_unstruct_wall_scatter_accumulate)
    include(joinpath(@__DIR__, "unstructured_ct_wall_projection.jl"))
end

using LinearAlgebra
using SparseArrays

if !@isdefined(ct_mode)
    const ct_mode = false
end
if !@isdefined(η_mhd)
    const η_mhd = zero(FT)
end
if !@isdefined(resistive)
    const resistive = false
end

function _csr_from_lists(lists::Vector{Vector{Int}})
    offsets = Vector{Int}(undef,length(lists)+1)
    offsets[1] = 1
    for index in eachindex(lists)
        offsets[index+1] = offsets[index] + length(lists[index])
    end
    values = Vector{Int}(undef,offsets[end]-1)
    for index in eachindex(lists)
        copyto!(values,offsets[index],lists[index],1,length(lists[index]))
    end
    return offsets,values
end

function _periodic_edge_groups(
    block, face_edges, edge_node_start, edge_node_end,
    edge_tx, edge_ty, edge_tz, edge_length,
    node_x, node_y, node_z, face_cx, face_cy, face_cz,
)
    adjacency = [Tuple{Int,Int8}[] for _ in eachindex(edge_node_start)]
    primary_faces = Array(block.periodic_face_primary)
    partner_faces = Array(block.periodic_face_partner)
    edge_midpoint(edge) = SVector{3,FT}(
        FT(0.5)*(node_x[edge_node_start[edge]]+node_x[edge_node_end[edge]]),
        FT(0.5)*(node_y[edge_node_start[edge]]+node_y[edge_node_end[edge]]),
        FT(0.5)*(node_z[edge_node_start[edge]]+node_z[edge_node_end[edge]]),
    )
    edge_tangent(edge) = SVector{3,FT}(
        edge_tx[edge],edge_ty[edge],edge_tz[edge],
    )

    for (primary, partner) in zip(primary_faces, partner_faces)
        translation = SVector{3,FT}(
            face_cx[partner]-face_cx[primary],
            face_cy[partner]-face_cy[primary],
            face_cz[partner]-face_cz[primary],
        )
        available = Set(face_edges[partner])
        scale = max(norm(translation),one(FT))
        tolerance = FT(32)*sqrt(eps(FT))*scale
        for primary_edge in face_edges[primary]
            target = edge_midpoint(primary_edge)+translation
            partner_edge = 0
            best_distance = typemax(FT)
            for candidate in available
                distance = norm(edge_midpoint(candidate)-target)
                if distance < best_distance
                    best_distance = distance
                    partner_edge = candidate
                end
            end
            best_distance <= tolerance || error(
                "unable to pair periodic CT edge on faces $primary/$partner",
            )
            delete!(available,partner_edge)
            tangent_dot = dot(
                edge_tangent(primary_edge),edge_tangent(partner_edge),
            )
            abs(tangent_dot) >= FT(0.5) || error(
                "periodic CT edge tangents are inconsistent",
            )
            orientation = tangent_dot > zero(FT) ? Int8(1) : Int8(-1)
            push!(adjacency[primary_edge],(partner_edge,orientation))
            push!(adjacency[partner_edge],(primary_edge,orientation))
        end
        isempty(available) || error(
            "periodic CT faces have different edge counts",
        )
    end

    visited = falses(length(adjacency))
    groups = Vector{Vector{Int}}()
    group_signs = Vector{Vector{Int8}}()
    for root in eachindex(adjacency)
        visited[root] && continue
        isempty(adjacency[root]) && continue
        edges = Int[root]
        signs = Int8[1]
        visited[root] = true
        cursor = 1
        while cursor <= length(edges)
            edge = edges[cursor]
            edge_sign = signs[cursor]
            for (neighbor,relative_sign) in adjacency[edge]
                expected_sign = edge_sign*relative_sign
                position = findfirst(==(neighbor),edges)
                if position === nothing
                    push!(edges,neighbor)
                    push!(signs,expected_sign)
                    visited[neighbor] = true
                elseif signs[position] != expected_sign
                    error("inconsistent periodic CT edge orientation cycle")
                end
            end
            cursor += 1
        end
        push!(groups,edges)
        push!(group_signs,signs)
    end
    offsets, edge_list = _csr_from_lists(groups)
    signs = reduce(vcat,group_signs;init=Int8[])
    return offsets,edge_list,signs
end

@inline _ct_quantize_offset(v::Float64, s::Float64) =
    abs(v) <= 1.0e-10 * s ? 0.0 : round(v / s; digits=9)

function build_unstruct_ct_topology!(block::UnstructBlock)
    block.ct === nothing || return block.ct
    face_node_offset = Array(block.face_node_offset)
    face_node_list = Array(block.face_node_list)
    node_x = Array(block.node_x)
    node_y = Array(block.node_y)
    node_z = Array(block.node_z)
    face_nx = Array(block.face_nx)
    face_ny = Array(block.face_ny)
    face_nz = Array(block.face_nz)
    face_area = Array(block.face_area)
    face_L = Array(block.face_L)
    face_R = Array(block.face_R)
    face_bc_id = Array(block.face_bc_id)
    face_cx = Array(block.face_cx)
    face_cy = Array(block.face_cy)
    face_cz = Array(block.face_cz)

    edge_map = Dict{Tuple{Int,Int},Int}()
    edge_node_start = Int[]
    edge_node_end = Int[]
    face_edges = Vector{Vector{Int}}(undef,block.nface)
    face_signs = Vector{Vector{Int8}}(undef,block.nface)
    edge_faces = Vector{Vector{Int}}()

    for face in 1:block.nface
        first_node = face_node_offset[face]
        last_node = face_node_offset[face+1]-1
        nodes = face_node_list[first_node:last_node]
        length(nodes) >= 3 || error("CT face $face has fewer than three nodes")

        ref_x = node_x[first(nodes)]
        ref_y = node_y[first(nodes)]
        ref_z = node_z[first(nodes)]
        area_x = zero(FT)
        area_y = zero(FT)
        area_z = zero(FT)
        for local_index in eachindex(nodes)
            node_a = nodes[local_index]
            node_b = nodes[local_index == length(nodes) ? 1 : local_index+1]
            ya = node_y[node_a] - ref_y
            yb = node_y[node_b] - ref_y
            za = node_z[node_a] - ref_z
            zb = node_z[node_b] - ref_z
            xa = node_x[node_a] - ref_x
            xb = node_x[node_b] - ref_x
            area_x += (ya - yb) * (za + zb)
            area_y += (za - zb) * (xa + xb)
            area_z += (xa - xb) * (ya + yb)
        end
        orientation = area_x*face_nx[face] + area_y*face_ny[face] + area_z*face_nz[face]
        area_norm = sqrt(area_x^2 + area_y^2 + area_z^2)
        normal_norm = sqrt(face_nx[face]^2 + face_ny[face]^2 + face_nz[face]^2)
        orientation_scale = area_norm * normal_norm
        isfinite(orientation_scale) && orientation_scale > zero(FT) &&
            abs(orientation) > FT(100)*eps(FT)*orientation_scale || error(
            "CT face $face has degenerate or inconsistent node geometry")
        orientation_sign = orientation > zero(FT) ? Int8(1) : Int8(-1)

        local_edges = Int[]
        local_signs = Int8[]
        for local_index in eachindex(nodes)
            node_a = nodes[local_index]
            node_b = nodes[local_index == length(nodes) ? 1 : local_index+1]
            key = node_a < node_b ? (node_a,node_b) : (node_b,node_a)
            edge = get(edge_map,key,0)
            if edge == 0
                push!(edge_node_start,key[1])
                push!(edge_node_end,key[2])
                push!(edge_faces,Int[])
                edge = length(edge_node_start)
                edge_map[key] = edge
            end
            traversal_sign = node_a == key[1] ? Int8(1) : Int8(-1)
            push!(local_edges,edge)
            push!(local_signs,orientation_sign*traversal_sign)
            push!(edge_faces[edge],face)
        end
        face_scale = max(sqrt(max(Float64(face_area[face]), 0.0)), eps(Float64))
        perm = sortperm(eachindex(local_edges); by = idx -> begin
            e = local_edges[idx]
            na = edge_node_start[e]
            nb = edge_node_end[e]
            mx = 0.5 * (Float64(node_x[na]) + Float64(node_x[nb])) - Float64(face_cx[face])
            my = 0.5 * (Float64(node_y[na]) + Float64(node_y[nb])) - Float64(face_cy[face])
            mz = 0.5 * (Float64(node_z[na]) + Float64(node_z[nb])) - Float64(face_cz[face])
            (_ct_quantize_offset(mx, face_scale),
             _ct_quantize_offset(my, face_scale),
             _ct_quantize_offset(mz, face_scale), e)
        end)
        face_edges[face] = local_edges[perm]
        face_signs[face] = local_signs[perm]
    end

    nedge = length(edge_node_start)
    edge_cells_set = [Set{Int}() for _ in 1:nedge]
    for edge in 1:nedge
        for face in edge_faces[edge]
            push!(edge_cells_set[edge],face_L[face])
            right = face_R[face]
            if right <= block.ncell || face_bc_id[face] == 0
                push!(edge_cells_set[edge],right)
            end
        end
    end
    edge_cells = [sort!(collect(cells)) for cells in edge_cells_set]

    face_edge_offset,face_edge_list = _csr_from_lists(face_edges)
    face_edge_sign = reduce(vcat,face_signs;init=Int8[])
    edge_face_offset,edge_face_list = _csr_from_lists(edge_faces)
    edge_cell_offset,edge_cell_list = _csr_from_lists(edge_cells)

    edge_tx = Vector{FT}(undef,nedge)
    edge_ty = Vector{FT}(undef,nedge)
    edge_tz = Vector{FT}(undef,nedge)
    edge_length = Vector{FT}(undef,nedge)
    for edge in 1:nedge
        node_a = edge_node_start[edge]
        node_b = edge_node_end[edge]
        dx = node_x[node_b]-node_x[node_a]
        dy = node_y[node_b]-node_y[node_a]
        dz = node_z[node_b]-node_z[node_a]
        length_value = sqrt(dx*dx+dy*dy+dz*dz)
        length_value > eps(FT) || error("CT edge $edge has zero length")
        edge_length[edge] = length_value
        edge_tx[edge] = dx/length_value
        edge_ty[edge] = dy/length_value
        edge_tz[edge] = dz/length_value
    end

    periodic_edge_group_offset,periodic_edge_group_list,
    periodic_edge_group_sign = _periodic_edge_groups(
        block,face_edges,edge_node_start,edge_node_end,
        edge_tx,edge_ty,edge_tz,edge_length,
        node_x,node_y,node_z,face_cx,face_cy,face_cz,
    )

    block.ct = UnstructCTData(
        nedge,
        GPUArray(edge_node_start),GPUArray(edge_node_end),
        GPUArray(edge_tx),GPUArray(edge_ty),GPUArray(edge_tz),GPUArray(edge_length),
        GPUArray(face_edge_offset),GPUArray(face_edge_list),GPUArray(face_edge_sign),
        GPUArray(edge_face_offset),GPUArray(edge_face_list),
        GPUArray(edge_cell_offset),GPUArray(edge_cell_list),
        gpu_zeros(FT,block.nface),gpu_zeros(FT,block.nface),gpu_zeros(FT,nedge),
        GPUArray(periodic_edge_group_offset),
        GPUArray(periodic_edge_group_list),GPUArray(periodic_edge_group_sign),
    )
    return block.ct
end

function initialize_unstruct_ct_flux_kernel!(
    phi_faces, Q, face_L, face_R, face_nx, face_ny, face_nz, face_area, nface::Int,
)
    face = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    face > nface && return
    @inbounds left = face_L[face]
    @inbounds right = face_R[face]
    @inbounds magnetic_x = FT(0.5)*(Q[left,7]+Q[right,7])
    @inbounds magnetic_y = FT(0.5)*(Q[left,8]+Q[right,8])
    @inbounds magnetic_z = FT(0.5)*(Q[left,9]+Q[right,9])
    @inbounds phi_faces[face] = (
        magnetic_x*face_nx[face]+magnetic_y*face_ny[face]+magnetic_z*face_nz[face]
    )*face_area[face]
    return
end

@inline function _solve_ct_cell_field(m11,m12,m13,m22,m23,m33,b1,b2,b3)
    matrix_scale = max(abs(m11),abs(m22),abs(m33))
    if !(isfinite(matrix_scale) && matrix_scale > zero(FT))
        return FT(NaN),FT(NaN),FT(NaN)
    end
    m11/=matrix_scale;m12/=matrix_scale;m13/=matrix_scale
    m22/=matrix_scale;m23/=matrix_scale;m33/=matrix_scale
    b1/=matrix_scale;b2/=matrix_scale;b3/=matrix_scale
    determinant = m11*(m22*m33-m23*m23)-m12*(m12*m33-m13*m23)+
        m13*(m12*m23-m13*m22)
    if !(isfinite(determinant) && abs(determinant) > FT(100)*eps(FT))
        return FT(NaN),FT(NaN),FT(NaN)
    end
    inverse_determinant = inv(determinant)
    i11 = (m22*m33-m23*m23)*inverse_determinant
    i12 = (m13*m23-m12*m33)*inverse_determinant
    i13 = (m12*m23-m13*m22)*inverse_determinant
    i22 = (m11*m33-m13*m13)*inverse_determinant
    i23 = (m12*m13-m11*m23)*inverse_determinant
    i33 = (m11*m22-m12*m12)*inverse_determinant
    return i11*b1+i12*b2+i13*b3,
        i12*b1+i22*b2+i23*b3,
        i13*b1+i23*b2+i33*b3
end

function reconstruct_unstruct_ct_B_kernel!(
    U, phi_faces, cell_face_offset, cell_face_list,
    face_area, face_nx, face_ny, face_nz,
    ncell::Int, adjust_energy::Bool,
)
    cell = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    cell > ncell && return
    m11=zero(FT);m12=zero(FT);m13=zero(FT)
    m22=zero(FT);m23=zero(FT);m33=zero(FT)
    b1=zero(FT);b2=zero(FT);b3=zero(FT)
    @inbounds first_face = cell_face_offset[cell]
    @inbounds last_face = cell_face_offset[cell+1]-Int32(1)
    area_scale = zero(FT)
    @inbounds for entry in first_face:last_face
        area_scale = max(area_scale, abs(face_area[cell_face_list[entry]]))
    end
    inv_area_scale = isfinite(area_scale) && area_scale > zero(FT) ? inv(area_scale) : zero(FT)
    @inbounds for entry in first_face:last_face
        face = cell_face_list[entry]
        area = face_area[face]
        nx=face_nx[face];ny=face_ny[face];nz=face_nz[face]
        s_area = area * inv_area_scale
        weight = s_area * s_area
        normal_field=phi_faces[face]/area
        m11+=weight*nx*nx;m12+=weight*nx*ny;m13+=weight*nx*nz
        m22+=weight*ny*ny;m23+=weight*ny*nz;m33+=weight*nz*nz
        b1+=weight*normal_field*nx
        b2+=weight*normal_field*ny
        b3+=weight*normal_field*nz
    end
    magnetic_x,magnetic_y,magnetic_z = _solve_ct_cell_field(
        m11,m12,m13,m22,m23,m33,b1,b2,b3)
    @inbounds if adjust_energy
        old_energy=FT(0.5)*INV_MU0_SI*(
            U[cell,6]^2+U[cell,7]^2+U[cell,8]^2)
        new_energy=FT(0.5)*INV_MU0_SI*(
            magnetic_x^2+magnetic_y^2+magnetic_z^2)
        U[cell,5]+=new_energy-old_energy
    end
    @inbounds U[cell,6]=magnetic_x
    @inbounds U[cell,7]=magnetic_y
    @inbounds U[cell,8]=magnetic_z
    @inbounds U[cell,9]=zero(FT)
    return
end

function compute_unstruct_edge_emf_kernel!(
    edge_emf, F_faces,
    edge_face_offset, edge_face_list,
    edge_tx, edge_ty, edge_tz, edge_length,
    face_area, face_nx, face_ny, face_nz,
    nedge::Int, additive::Bool,
)
    edge = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    edge > nedge && return
    @inbounds tx=edge_tx[edge];ty=edge_ty[edge];tz=edge_tz[edge]
    ideal_emf=zero(FT)
    @inbounds first_face=edge_face_offset[edge]
    @inbounds last_face=edge_face_offset[edge+1]-Int32(1)
    face_count=last_face-first_face+Int32(1)
    @inbounds for entry in first_face:last_face
        face=edge_face_list[entry]
        inverse_area=inv(face_area[face])
        flux_bx=F_faces[face,6]*inverse_area
        flux_by=F_faces[face,7]*inverse_area
        flux_bz=F_faces[face,8]*inverse_area
        nx=face_nx[face];ny=face_ny[face];nz=face_nz[face]
        electric_x=nz*flux_by-ny*flux_bz
        electric_y=nx*flux_bz-nz*flux_bx
        electric_z=ny*flux_bx-nx*flux_by
        ideal_emf+=electric_x*tx+electric_y*ty+electric_z*tz
    end
    ideal_emf/=max(face_count,Int32(1))

    @inbounds edge_emf[edge] = ideal_emf*edge_length[edge] +
        (additive ? edge_emf[edge] : zero(FT))
    return
end

@inline function _unstruct_ct_metric_solve(metric, rhs)
    return SVector{3,FT}(_solve_ct_cell_field(
        metric[1,1],metric[1,2],metric[1,3],
        metric[2,2],metric[2,3],metric[3,3],rhs[1],rhs[2],rhs[3],
    ))
end

function compute_unstruct_resistive_edge_emf_kernel!(
    edge_emf, Q, grad, edge_face_offset, edge_face_list,
    edge_tx, edge_ty, edge_tz, edge_length,
    face_L, face_R, face_nx, face_ny, face_nz, face_bc_id,
    cell_cx, cell_cy, cell_cz, nedge::Int, resistivity::FT,
)
    edge = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    edge > nedge && return
    @inbounds tangent = SVector{3,FT}(edge_tx[edge],edge_ty[edge],edge_tz[edge])
    @inbounds first_face = edge_face_offset[edge]
    @inbounds last_face = edge_face_offset[edge+1]-Int32(1)
    metric = FT(last_face-first_face+Int32(1))*(tangent*transpose(tangent))
    rhs_x = zero(tangent)
    rhs_y = zero(tangent)
    rhs_z = zero(tangent)
    @inbounds for entry in first_face:last_face
        face = edge_face_list[entry]
        left = face_L[face]
        right = face_R[face]
        boundary_id = face_bc_id[face]
        physical_boundary = boundary_id != 0 && boundary_id != Int(BC_PERIODIC) &&
                            boundary_id != Int(BC_INTERBLOCK)
        if physical_boundary
            direction = SVector{3,FT}(face_nx[face],face_ny[face],face_nz[face])
            derivative_x = zero(FT)
            derivative_y = zero(FT)
            derivative_z = zero(FT)
        else
            displacement = SVector{3,FT}(
                cell_cx[right]-cell_cx[left],cell_cy[right]-cell_cy[left],
                cell_cz[right]-cell_cz[left],
            )
            distance_scale = maximum(abs,displacement)
            if !(isfinite(distance_scale) && distance_scale > zero(FT))
                @inbounds edge_emf[edge] = FT(NaN)
                return
            end
            scaled_displacement = displacement/distance_scale
            scaled_length = norm(scaled_displacement)
            if !(isfinite(scaled_length) && scaled_length > zero(FT))
                @inbounds edge_emf[edge] = FT(NaN)
                return
            end
            direction = scaled_displacement/scaled_length
            tangent_projection = dot(direction,tangent)
            gradient_x = FT(0.5)*SVector{3,FT}(
                grad[left,7,1]+grad[right,7,1],grad[left,7,2]+grad[right,7,2],
                grad[left,7,3]+grad[right,7,3],
            )
            gradient_y = FT(0.5)*SVector{3,FT}(
                grad[left,8,1]+grad[right,8,1],grad[left,8,2]+grad[right,8,2],
                grad[left,8,3]+grad[right,8,3],
            )
            gradient_z = FT(0.5)*SVector{3,FT}(
                grad[left,9,1]+grad[right,9,1],grad[left,9,2]+grad[right,9,2],
                grad[left,9,3]+grad[right,9,3],
            )
            derivative_x = ((Q[right,7]-Q[left,7])/distance_scale)/scaled_length -
                tangent_projection*dot(gradient_x,tangent)
            derivative_y = ((Q[right,8]-Q[left,8])/distance_scale)/scaled_length -
                tangent_projection*dot(gradient_y,tangent)
            derivative_z = ((Q[right,9]-Q[left,9])/distance_scale)/scaled_length -
                tangent_projection*dot(gradient_z,tangent)
        end
        transverse_direction = direction-dot(direction,tangent)*tangent
        metric += transverse_direction*transpose(transverse_direction)
        rhs_x += derivative_x*transverse_direction
        rhs_y += derivative_y*transverse_direction
        rhs_z += derivative_z*transverse_direction
    end
    gradient_x = SVector{3,FT}(_unstruct_ct_spsd_pseudoinverse_solve(
        metric[1,1], metric[1,2], metric[1,3],
        metric[2,2], metric[2,3], metric[3,3],
        rhs_x[1], rhs_x[2], rhs_x[3],
    ))
    gradient_y = SVector{3,FT}(_unstruct_ct_spsd_pseudoinverse_solve(
        metric[1,1], metric[1,2], metric[1,3],
        metric[2,2], metric[2,3], metric[3,3],
        rhs_y[1], rhs_y[2], rhs_y[3],
    ))
    gradient_z = SVector{3,FT}(_unstruct_ct_spsd_pseudoinverse_solve(
        metric[1,1], metric[1,2], metric[1,3],
        metric[2,2], metric[2,3], metric[3,3],
        rhs_z[1], rhs_z[2], rhs_z[3],
    ))
    z = zero(FT)
    w11 = w12 = w13 = w22 = w23 = w33 = z
    wcount = 0
    @inbounds for entry in first_face:last_face
        face = edge_face_list[entry]
        boundary_id = face_bc_id[face]
        if boundary_id != 0 && boundary_id != Int(BC_PERIODIC) &&
           boundary_id != Int(BC_INTERBLOCK)
            w11, w12, w13, w22, w23, w33, wcount =
                _unstruct_wall_scatter_accumulate(
                    face_nx[face], face_ny[face], face_nz[face],
                    w11, w12, w13, w22, w23, w33, wcount,
                )
        end
    end
    if wcount > 0
        gx1, gx2, gx3, gy1, gy2, gy3, gz1, gz2, gz3 =
            _unstruct_wall_scatter_project(
                gradient_x[1], gradient_x[2], gradient_x[3],
                gradient_y[1], gradient_y[2], gradient_y[3],
                gradient_z[1], gradient_z[2], gradient_z[3],
                w11, w12, w13, w22, w23, w33, wcount,
            )
        gradient_x = SVector{3,FT}(gx1, gx2, gx3)
        gradient_y = SVector{3,FT}(gy1, gy2, gy3)
        gradient_z = SVector{3,FT}(gz1, gz2, gz3)
    end
    current = SVector{3,FT}(
        gradient_z[2]-gradient_y[3],gradient_x[3]-gradient_z[1],
        gradient_y[1]-gradient_x[2],
    )
    @inbounds edge_emf[edge] = resistivity*dot(current,tangent)*edge_length[edge]
    return
end

function unstruct_ct_resistive_face_flux_kernel!(
    Fv_faces, Q, edge_emf, face_edge_offset, face_edge_list,
    edge_tx, edge_ty, edge_tz, edge_length,
    face_L, face_R, face_area, face_nx, face_ny, face_nz, nface::Int,
)
    face = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    face > nface && return
    @inbounds normal = SVector{3,FT}(face_nx[face],face_ny[face],face_nz[face])
    @inbounds first_edge = face_edge_offset[face]
    @inbounds last_edge = face_edge_offset[face+1]-Int32(1)
    metric = FT(last_edge-first_edge+Int32(1))*(normal*transpose(normal))
    rhs = zero(normal)
    @inbounds for entry in first_edge:last_edge
        edge = face_edge_list[entry]
        tangent = SVector{3,FT}(edge_tx[edge],edge_ty[edge],edge_tz[edge])
        metric += tangent*transpose(tangent)
        rhs += (edge_emf[edge]/edge_length[edge])*tangent
    end
    electric = _unstruct_ct_metric_solve(metric,rhs)
    @inbounds begin
        left = face_L[face]
        right = face_R[face]
        magnetic = FT(0.5)*SVector{3,FT}(
            Q[left,7]+Q[right,7],Q[left,8]+Q[right,8],Q[left,9]+Q[right,9],
        )
        old_flux = SVector{3,FT}(Fv_faces[face,6],Fv_faces[face,7],Fv_faces[face,8])
        new_flux = face_area[face]*cross(electric,normal)
        Fv_faces[face,5] += INV_MU0_SI*dot(new_flux-old_flux,magnetic)
        Fv_faces[face,6] = new_flux[1]
        Fv_faces[face,7] = new_flux[2]
        Fv_faces[face,8] = new_flux[3]
    end
    return
end

function synchronize_periodic_edge_emf_kernel!(
    edge_emf,group_offset,group_list,group_sign,ngroup::Int,
)
    group = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    group > ngroup && return
    @inbounds first_entry = group_offset[group]
    @inbounds last_entry = group_offset[group+1]-Int32(1)
    canonical_emf = zero(FT)
    @inbounds for entry in first_entry:last_entry
        canonical_emf += group_sign[entry]*edge_emf[group_list[entry]]
    end
    canonical_emf /= last_entry-first_entry+Int32(1)
    @inbounds for entry in first_entry:last_entry
        edge_emf[group_list[entry]] = group_sign[entry]*canonical_emf
    end
    return
end

function update_unstruct_ct_flux_kernel!(
    phi_faces,phi_backup,edge_emf,face_edge_offset,face_edge_list,face_edge_sign,
    time_step::FT,rk_coefficient::FT,nface::Int,
)
    face=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    face>nface && return
    circulation=zero(FT)
    @inbounds first_edge=face_edge_offset[face]
    @inbounds last_edge=face_edge_offset[face+1]-Int32(1)
    @inbounds for entry in first_edge:last_edge
        circulation+=face_edge_sign[entry]*edge_emf[face_edge_list[entry]]
    end
    @inbounds candidate=phi_faces[face]-time_step*circulation
    @inbounds phi_faces[face]=phi_backup[face]+rk_coefficient*(candidate-phi_backup[face])
    return
end

function canonicalize_unstruct_periodic_phi_kernel!(
    phi_faces, primary_faces, partner_faces, nper::Int,
)
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    idx > nper && return
    @inbounds begin
        primary = primary_faces[idx]
        partner = partner_faces[idx]
        canonical = FT(0.5) * (phi_faces[primary] - phi_faces[partner])
        phi_faces[primary] = canonical
        phi_faces[partner] = -canonical
    end
    return
end

function _unstruct_ct_multi_rank(comm_cart)
    return comm_cart !== nothing &&
           isdefined(@__MODULE__, :MPI) &&
           isdefined(MPI, :Comm) &&
           isdefined(MPI, :Comm_size) &&
           (comm_cart isa MPI.Comm) &&
           MPI.Comm_size(comm_cart) > 1
end

function _canonicalize_unstruct_periodic_phi!(phi, primary_faces, partner_faces, nface::Int)
    periodic_partner=zeros(Int,nface)
    periodic_primary=falses(nface)
    for (primary,partner) in zip(primary_faces, partner_faces)
        canonical_flux=FT(0.5)*(phi[primary]-phi[partner])
        phi[primary]=canonical_flux
        phi[partner]=-canonical_flux
        periodic_partner[primary]=partner
        periodic_partner[partner]=primary
        periodic_primary[primary]=true
    end
    return periodic_partner, periodic_primary
end

function _unstruct_ct_cell_divergence!(residual, phi, offsets, faces, signs, ncell::Int)
    fill!(residual, zero(eltype(residual)))
    @inbounds for cell in 1:ncell
        acc = zero(eltype(residual))
        for entry in offsets[cell]:(offsets[cell+1]-1)
            acc += eltype(residual)(signs[entry]) * eltype(residual)(phi[faces[entry]])
        end
        residual[cell] = acc
    end
    return residual
end

function _max_scaled_unstruct_div(residual, volumes, ncell::Int)
    ncell == 0 && return 0.0
    max_div = 0.0
    @inbounds for cell in 1:ncell
        vol = Float64(volumes[cell])
        (isfinite(vol) && vol > 0.0) || return NaN
        val = abs(Float64(residual[cell]) / vol)
        isfinite(val) || return NaN
        if val > max_div
            max_div = val
        end
    end
    return max_div
end

function _mpi_max_scaled_unstruct_div(local_div::Float64, comm_cart)
    nonfinite = MPI.Allreduce(Int32(!isfinite(local_div)), MPI.MAX, comm_cart)
    global_max = MPI.Allreduce(isfinite(local_div) ? local_div : 0.0, MPI.MAX, comm_cart)
    return nonfinite != Int32(0) ? NaN : global_max
end

function initialize_unstruct_ct!(block::UnstructBlock; comm_cart=nothing, gpu_aware::Bool=false)
    @static if equation_type != :MHD
        throw(ArgumentError("unstructured CT requires equation_type=:MHD"))
    end
    ct = if comm_cart !== nothing && isdefined(@__MODULE__, :_halo_failure_domain) &&
            isdefined(@__MODULE__, :_mpi_local_agreement!)
        _mpi_local_agreement!(() -> build_unstruct_ct_topology!(block),
            _halo_failure_domain(comm_cart);
            context=(operation=:unstructured_ct_topology,),
            validate_boundary=false)
    else
        build_unstruct_ct_topology!(block)
    end
    @gpu_launch threads=block.nthreads_face blocks=block.nb_face initialize_unstruct_ct_flux_kernel!(
        ct.phi_faces,block.Q,block.face_L,block.face_R,
        block.face_nx,block.face_ny,block.face_nz,block.face_area,block.nface)
    if comm_cart === nothing
        project_unstruct_ct_divergence!(block)
    else
        project_unstruct_ct_divergence!(block; comm_cart=comm_cart, gpu_aware=gpu_aware)
    end
    copyto!(ct.phi_backup,ct.phi_faces)
    if comm_cart === nothing
        unstruct_reconstruct_ct_B!(block;adjust_energy=true,update_primitive=true)
    else
        unstruct_reconstruct_ct_B!(block;adjust_energy=true,update_primitive=true,comm=comm_cart)
    end
    return ct
end

@inline function _checked_unstruct_cell_center_distance(
    cell_x, cell_y, cell_z, left::Integer, right::Integer, face::Integer,
)
    dx=Float64(cell_x[right])-Float64(cell_x[left])
    dy=Float64(cell_y[right])-Float64(cell_y[left])
    dz=Float64(cell_z[right])-Float64(cell_z[left])
    distance=sqrt(dx*dx+dy*dy+dz*dz)
    isfinite(distance) && distance > 0.0 || error(
        "unstructured CT projection found coincident or invalid cell centers " *
        "for face $face (left=$left, right=$right)",
    )
    return distance
end

function _pcg_nullspace_precondition!(
    z::Vector{Float64}, r::Vector{Float64}, diag::Vector{Float64},
    zero_mean::Bool, n_global::Int, comm_cart,
)
    ncell = length(r)
    if zero_mean
        sum_r = MPI.Allreduce(ncell > 0 ? sum(r) : 0.0, MPI.SUM, comm_cart)
        mean_r = sum_r / Float64(n_global)
        @inbounds for c in 1:ncell
            z[c] = (r[c] - mean_r) / diag[c]
        end
        sum_z = MPI.Allreduce(ncell > 0 ? sum(z) : 0.0, MPI.SUM, comm_cart)
        mean_z = sum_z / Float64(n_global)
        @inbounds for c in 1:ncell
            z[c] -= mean_z
        end
    else
        @inbounds for c in 1:ncell
            z[c] = r[c] / diag[c]
        end
    end
    return z
end

function _project_unstruct_ct_divergence_distributed!(
    block::UnstructBlock, ct, phi, residual_f64::Vector{Float64},
    face_left, face_right, face_area, cell_x, cell_y, cell_z,
    volumes, periodic_partner, periodic_primary,
    before::FT, tolerance::FT, comm_cart, gpu_aware::Bool,
)
    ncell = block.ncell
    ncell_tot = length(cell_x)
    is_mpi_ghost = falses(ncell_tot)
    for ghost in block.mpi_recv_list
        1 <= ghost <= ncell_tot && (is_mpi_ghost[ghost] = true)
    end

    owned_l = Int[]
    owned_r = Int[]
    owned_w = Float64[]
    seam_l = Int[]
    seam_g = Int[]
    seam_w = Float64[]
    dir_l = Int[]
    dir_w = Float64[]
    diag = zeros(Float64, ncell)
    conductance = zeros(Float64, block.nface)
    has_local_dirichlet = false
    local_error = nothing

    try
        for face in 1:block.nface
            left = face_left[face]
            left <= ncell || continue
            if periodic_partner[face] != 0 && !periodic_primary[face]
                continue
            end
            right = face_right[face]
            distance = _checked_unstruct_cell_center_distance(
                cell_x, cell_y, cell_z, left, right, face,
            )
            weight = Float64(face_area[face]) / distance
            conductance[face] = weight
            coupled_cell = periodic_primary[face] ?
                face_left[periodic_partner[face]] : right
            coupled_cell == left && continue
            if coupled_cell <= ncell
                push!(owned_l, left)
                push!(owned_r, coupled_cell)
                push!(owned_w, weight)
                diag[left] += weight
                diag[coupled_cell] += weight
            elseif !periodic_primary[face] && coupled_cell <= ncell_tot && is_mpi_ghost[coupled_cell]
                push!(seam_l, left)
                push!(seam_g, coupled_cell)
                push!(seam_w, weight)
                diag[left] += weight
            else
                has_local_dirichlet = true
                push!(dir_l, left)
                push!(dir_w, weight)
                diag[left] += weight
            end
        end
        all(>(0.0), diag) || error("unstructured CT projection found zero Poisson diagonal")
    catch err
        local_error = err
    end

    any_failed = MPI.Allreduce(local_error === nothing ? 0 : 1, MPI.MAX, comm_cart) != 0
    if any_failed
        if local_error !== nothing
            throw(local_error)
        end
        error("unstructured CT projection aborted because another MPI rank failed matrix assembly")
    end

    has_global_dirichlet = MPI.Allreduce(has_local_dirichlet ? 1 : 0, MPI.MAX, comm_cart) != 0

    n_global = MPI.Allreduce(ncell, MPI.SUM, comm_cart)
    rhs = -residual_f64
    if !has_global_dirichlet
        sum_rhs = MPI.Allreduce(ncell > 0 ? sum(rhs) : 0.0, MPI.SUM, comm_cart)
        rhs .-= sum_rhs / Float64(n_global)
    end

    x = zeros(Float64, ncell_tot)
    r = copy(rhs)
    p = zeros(Float64, ncell_tot)
    Ap = zeros(Float64, ncell)
    z = zeros(Float64, ncell)

    _pcg_nullspace_precondition!(z, r, diag, !has_global_dirichlet, n_global, comm_cart)
    @inbounds for c in 1:ncell
        p[c] = z[c]
    end
    rz = MPI.Allreduce(ncell > 0 ? LinearAlgebra.dot(r, z) : 0.0, MPI.SUM, comm_cart)
    pcg_tol = max(min(Float64(tolerance) * 0.05, 1.0e-13),
                  100.0 * eps(Float64) * max(Float64(before), 1.0))
    max_iters = max(4000, 10 * n_global)

    for _ in 1:max_iters
        isfinite(rz) && rz > 0.0 || break
        _exchange_unstruct_scalar_halo!(p, block, comm_cart)
        fill!(Ap, 0.0)
        @inbounds for idx in eachindex(owned_l)
            l = owned_l[idx]; rr = owned_r[idx]; w = owned_w[idx]
            d = w * (p[l] - p[rr])
            Ap[l] += d
            Ap[rr] -= d
        end
        @inbounds for idx in eachindex(seam_l)
            l = seam_l[idx]; g = seam_g[idx]; w = seam_w[idx]
            Ap[l] += w * (p[l] - p[g])
        end
        @inbounds for idx in eachindex(dir_l)
            l = dir_l[idx]; w = dir_w[idx]
            Ap[l] += w * p[l]
        end
        pAp = MPI.Allreduce(ncell > 0 ? LinearAlgebra.dot(view(p, 1:ncell), Ap) : 0.0, MPI.SUM, comm_cart)
        (isfinite(pAp) && pAp > 0.0) || break
        alpha = rz / pAp
        @inbounds for c in 1:ncell
            x[c] += alpha * p[c]
            r[c] -= alpha * Ap[c]
        end
        max_div = _mpi_max_scaled_unstruct_div(_max_scaled_unstruct_div(r, volumes, ncell), comm_cart)
        isfinite(max_div) || break
        max_div <= pcg_tol && break
        _pcg_nullspace_precondition!(z, r, diag, !has_global_dirichlet, n_global, comm_cart)
        rz_new = MPI.Allreduce(ncell > 0 ? LinearAlgebra.dot(r, z) : 0.0, MPI.SUM, comm_cart)
        (isfinite(rz_new) && rz_new > 0.0) || break
        beta = rz_new / rz
        @inbounds for c in 1:ncell
            p[c] = z[c] + beta * p[c]
        end
        rz = rz_new
    end

    _exchange_unstruct_scalar_halo!(x, block, comm_cart)
    for face in 1:block.nface
        left = face_left[face]
        left <= ncell || continue
        if periodic_partner[face] != 0
            periodic_primary[face] || continue
            partner = periodic_partner[face]
            right = face_left[partner]
            phi_new = FT(Float64(phi[face]) + conductance[face] * (x[left] - x[right]))
            phi[face] = phi_new
            phi[partner] = -phi_new
            continue
        end
        right = face_right[face]
        right_potential = (right <= ncell || (right <= ncell_tot && is_mpi_ghost[right])) ? x[right] : 0.0
        phi[face] = FT(Float64(phi[face]) + conductance[face] * (x[left] - right_potential))
    end
    copyto!(ct.phi_faces, phi)
    sync_unstruct_ct_face_flux!(block, comm_cart; gpu_aware=gpu_aware)
    copyto!(phi, ct.phi_faces)
    return nothing
end

function project_unstruct_ct_divergence!(block::UnstructBlock;
                                         tolerance::FT=FT(1.0e-12),
                                         comm_cart=nothing,
                                         gpu_aware::Bool=false)
    ct=block.ct
    ct===nothing && error("unstructured CT topology has not been initialized")
    multi_rank = _unstruct_ct_multi_rank(comm_cart)
    if multi_rank
        assert_unstruct_ct_plan_communicator!(block, comm_cart)
        sync_unstruct_ct_face_flux!(block, comm_cart; gpu_aware=gpu_aware)
    end
    phi=Array(ct.phi_faces)
    face_left=Array(block.face_L)
    face_right=Array(block.face_R)
    face_area=Array(block.face_area)
    cell_x=Array(block.cell_cx)
    cell_y=Array(block.cell_cy)
    cell_z=Array(block.cell_cz)
    offsets=Array(block.cell_face_offset)
    faces=Array(block.cell_face_list)
    signs=Array(block.cell_face_sign)
    volumes=Array(block.cell_vol)
    periodic_partner, periodic_primary = _canonicalize_unstruct_periodic_phi!(
        phi, Array(block.periodic_face_primary), Array(block.periodic_face_partner), block.nface)
    residual_f64 = zeros(Float64, block.ncell)
    _unstruct_ct_cell_divergence!(residual_f64, phi, offsets, faces, signs, block.ncell)
    local_before = _max_scaled_unstruct_div(residual_f64, volumes, block.ncell)
    before_f64 = multi_rank ? _mpi_max_scaled_unstruct_div(local_before, comm_cart) : local_before
    isfinite(before_f64) || error(
        "unstructured CT projection encountered non-finite initial divergence: $before_f64",
    )
    before = FT(before_f64)
    if before <= tolerance
        copyto!(ct.phi_faces, phi)
        multi_rank && sync_unstruct_ct_face_flux!(block, comm_cart; gpu_aware=gpu_aware)
        return (before=before, after=before, projected=false)
    end

    if multi_rank
        _project_unstruct_ct_divergence_distributed!(
            block, ct, phi, residual_f64,
            face_left, face_right, face_area, cell_x, cell_y, cell_z,
            volumes, periodic_partner, periodic_primary,
            before, tolerance, comm_cart, gpu_aware,
        )
        _unstruct_ct_cell_divergence!(residual_f64, phi, offsets, faces, signs, block.ncell)
        local_after = _max_scaled_unstruct_div(residual_f64, volumes, block.ncell)
        after = FT(_mpi_max_scaled_unstruct_div(local_after, comm_cart))
    else
        residual = FT.(residual_f64)
        rows=Int[];columns=Int[];values=FT[]
        conductance=zeros(FT,block.nface)
        has_dirichlet_boundary=false
        for face in 1:block.nface
            left=face_left[face]
            left<=block.ncell || continue
            if periodic_partner[face]!=0 && !periodic_primary[face]
                continue
            end
            right=face_right[face]
            distance=FT(_checked_unstruct_cell_center_distance(
                cell_x, cell_y, cell_z, left, right, face,
            ))
            weight=face_area[face]/distance
            conductance[face]=weight
            push!(rows,left);push!(columns,left);push!(values,weight)
            coupled_cell = periodic_primary[face] ?
                face_left[periodic_partner[face]] : right
            if coupled_cell<=block.ncell
                push!(rows,coupled_cell);push!(columns,coupled_cell);push!(values,weight)
                push!(rows,left);push!(columns,coupled_cell);push!(values,-weight)
                push!(rows,coupled_cell);push!(columns,left);push!(values,-weight)
            else
                has_dirichlet_boundary=true
            end
        end
        laplacian=sparse(rows,columns,values,block.ncell,block.ncell)
        projection_rhs=-residual
        if !has_dirichlet_boundary
            laplacian[1,:].=zero(FT)
            laplacian[:,1].=zero(FT)
            laplacian[1,1]=one(FT)
            projection_rhs[1]=zero(FT)
        end
        potential=laplacian\projection_rhs
        for face in 1:block.nface
            left=face_left[face]
            left<=block.ncell || continue
            if periodic_partner[face]!=0
                periodic_primary[face] || continue
                partner=periodic_partner[face]
                right=face_left[partner]
                phi[face]+=conductance[face]*(potential[left]-potential[right])
                phi[partner]=-phi[face]
                continue
            end
            right=face_right[face]
            right_potential=right<=block.ncell ? potential[right] : zero(FT)
            phi[face]+=conductance[face]*(potential[left]-right_potential)
        end
        copyto!(ct.phi_faces,phi)
        _unstruct_ct_cell_divergence!(residual, phi, offsets, faces, signs, block.ncell)
        after = FT(_max_scaled_unstruct_div(residual, volumes, block.ncell))
    end
    isfinite(after) && after<=max(tolerance,FT(1000)*eps(FT)*max(before,one(FT))) || error(
        "unstructured CT projection failed: divB $before -> $after")
    return (before=before,after=after,projected=true)
end

# The legacy block entry and typed stage share the original owned-cell launch.
function _unstruct_reconstruct_ct_B_arrays!(block, conservative, phi_faces, ncell::Int;
                                            adjust_energy::Bool=false,
                                            update_primitive::Bool=false,
                                            comm=nothing)
    blocks=cld(ncell,block.nthreads_cell)
    @gpu_launch threads=block.nthreads_cell blocks=blocks reconstruct_unstruct_ct_B_kernel!(
        conservative,phi_faces,block.cell_face_offset,block.cell_face_list,
        block.face_area,block.face_nx,block.face_ny,block.face_nz,
        ncell,adjust_energy)
    if update_primitive
        if comm === nothing
            unstruct_c2prim!(block; owned_only=true)
        else
            unstruct_c2prim!(block; owned_only=true, comm=comm)
        end
    end
    return
end

function unstruct_reconstruct_ct_B!(block::UnstructBlock;
                                    adjust_energy::Bool=false,
                                    update_primitive::Bool=false,
                                    comm=nothing)
    ct=block.ct
    ct===nothing && error("unstructured CT topology has not been initialized")
    return _unstruct_reconstruct_ct_B_arrays!(block,block.U,ct.phi_faces,block.ncell;
        adjust_energy=adjust_energy,update_primitive=update_primitive,comm=comm)
end

function backup_unstruct_ct!(block::UnstructBlock)
    ct=block.ct
    ct===nothing && error("unstructured CT topology has not been initialized")
    copyto!(ct.phi_backup,ct.phi_faces)
    return
end

function _synchronize_unstruct_ct_edge_emf_arrays!(block,edge_emf,comm_cart,gpu_aware)
    comm_cart === nothing || assert_unstruct_ct_plan_communicator!(block,comm_cart)
    if comm_cart === nothing
        ct = block.ct
        periodic_group_count = length(ct.periodic_edge_group_offset)-1
        if periodic_group_count > 0
            group_blocks = cld(periodic_group_count,block.nthreads_face)
            @gpu_launch threads=block.nthreads_face blocks=group_blocks synchronize_periodic_edge_emf_kernel!(
                edge_emf,ct.periodic_edge_group_offset,
                ct.periodic_edge_group_list,ct.periodic_edge_group_sign,
                periodic_group_count)
        end
    else
        sync_unstruct_ct_edge_emf!(block,comm_cart;
            gpu_aware=gpu_aware,edge_emf=edge_emf)
    end
    return
end

function _synchronize_unstruct_ct_edge_emf!(block,comm_cart,gpu_aware)
    return _synchronize_unstruct_ct_edge_emf_arrays!(block,block.ct.edge_emf,comm_cart,gpu_aware)
end

# Resistive EMF synchronization precedes the original resistive face correction.
function _unstruct_ct_resistive_transport_arrays!(block, primitive, gradient,
        dissipative_flux, edge_emf, nface::Int, nedge::Int,
        edge_blocks::Int, resistivity::FT, comm_cart, gpu_aware)
    ct=block.ct
    if resistivity > zero(FT)
        comm_cart === nothing || assert_unstruct_ct_plan_communicator!(block,comm_cart)
        comm_cart === nothing || prepare_unstruct_ct_resistive_contributions!(
            block,primitive,gradient,comm_cart;gpu_aware=gpu_aware)
        @gpu_launch threads=block.nthreads_face blocks=edge_blocks compute_unstruct_resistive_edge_emf_kernel!(
            edge_emf,primitive,gradient,ct.edge_face_offset,ct.edge_face_list,
            ct.edge_tx,ct.edge_ty,ct.edge_tz,ct.edge_length,
            block.face_L,block.face_R,block.face_nx,block.face_ny,block.face_nz,
            block.face_bc_id,block.cell_cx,block.cell_cy,block.cell_cz,nedge,resistivity)
        comm_cart === nothing || complete_unstruct_ct_resistive_emf!(
            block,edge_emf,resistivity,comm_cart;gpu_aware=gpu_aware)
        _synchronize_unstruct_ct_edge_emf_arrays!(block,edge_emf,comm_cart,gpu_aware)
        @gpu_launch threads=block.nthreads_face blocks=block.nb_face unstruct_ct_resistive_face_flux_kernel!(
            dissipative_flux,primitive,edge_emf,ct.face_edge_offset,ct.face_edge_list,
            ct.edge_tx,ct.edge_ty,ct.edge_tz,ct.edge_length,
            block.face_L,block.face_R,block.face_area,
            block.face_nx,block.face_ny,block.face_nz,nface)
    end
    return nothing
end

# Ideal EMF reads the actual same-stage face flux; it adds to active resistance.
function _unstruct_ct_ideal_emf_arrays!(block, inviscid_flux, edge_emf,
        nedge::Int, edge_blocks::Int, resistivity::FT, comm_cart, gpu_aware)
    ct=block.ct
    # Shared-edge owners need every unique same-stage face contribution.
    # Prepare before the local kernel so an active resistive EMF is saved once.
    comm_cart === nothing || prepare_unstruct_ct_ideal_contributions!(
        block,inviscid_flux,edge_emf,resistivity > zero(FT),comm_cart;gpu_aware=gpu_aware)
    @gpu_launch threads=block.nthreads_face blocks=edge_blocks compute_unstruct_edge_emf_kernel!(
        edge_emf,inviscid_flux,ct.edge_face_offset,ct.edge_face_list,
        ct.edge_tx,ct.edge_ty,ct.edge_tz,ct.edge_length,
        block.face_area,block.face_nx,block.face_ny,block.face_nz,
        nedge,resistivity > zero(FT))
    comm_cart === nothing || complete_unstruct_ct_ideal_emf!(
        block,edge_emf,comm_cart;gpu_aware=gpu_aware)
    _synchronize_unstruct_ct_edge_emf_arrays!(block,edge_emf,comm_cart,gpu_aware)
    return nothing
end

# Face RK, periodic/MPI face flux synchronization, and owned-cell B recovery retain their separate in-place write windows.
function _unstruct_ct_phi_rk_recovery_arrays!(block, conservative, phi_faces,
        phi_backup, edge_emf, ncell::Int, nface::Int,
        time_step::FT, rk_coefficient::FT; comm_cart=nothing, gpu_aware::Bool=false)
    ct=block.ct
    @gpu_launch threads=block.nthreads_face blocks=block.nb_face update_unstruct_ct_flux_kernel!(
        phi_faces,phi_backup,edge_emf,
        ct.face_edge_offset,ct.face_edge_list,ct.face_edge_sign,
        time_step,rk_coefficient,nface)
    if hasproperty(block, :periodic_face_primary) && !isempty(block.periodic_face_primary)
        nper = length(block.periodic_face_primary)
        @gpu_launch threads=block.nthreads_face blocks=cld(nper, block.nthreads_face) canonicalize_unstruct_periodic_phi_kernel!(
            phi_faces, block.periodic_face_primary, block.periodic_face_partner, nper)
    end
    if comm_cart !== nothing
        if phi_faces === ct.phi_faces
            sync_unstruct_ct_face_flux!(block, comm_cart; gpu_aware=gpu_aware)
        else
            sync_unstruct_ct_face_flux!(block, comm_cart; gpu_aware=gpu_aware, phi_faces=phi_faces)
        end
    end
    if comm_cart === nothing
        _unstruct_reconstruct_ct_B_arrays!(block,conservative,phi_faces,ncell)
    else
        _unstruct_reconstruct_ct_B_arrays!(block,conservative,phi_faces,ncell; comm=comm_cart)
    end
    return nothing
end

function _unstruct_ct_stage_arrays!(block, primitive, gradient,
        inviscid_flux, dissipative_flux, conservative, phi_faces, phi_backup,
        edge_emf, ncell::Int, nface::Int, nedge::Int,
        time_step::FT, rk_coefficient::FT; comm_cart=nothing, gpu_aware::Bool=false)
    resistivity=resistive ? FT(η_mhd) : zero(FT)
    edge_blocks=cld(nedge,block.nthreads_face)
    _unstruct_ct_resistive_transport_arrays!(block,primitive,gradient,
        dissipative_flux,edge_emf,nface,nedge,edge_blocks,resistivity,comm_cart,gpu_aware)
    _unstruct_ct_ideal_emf_arrays!(block,inviscid_flux,edge_emf,
        nedge,edge_blocks,resistivity,comm_cart,gpu_aware)
    _unstruct_ct_phi_rk_recovery_arrays!(block,conservative,phi_faces,
        phi_backup,edge_emf,ncell,nface,time_step,rk_coefficient;
        comm_cart=comm_cart, gpu_aware=gpu_aware)
    return nothing
end

function unstruct_ct_stage!(block::UnstructBlock,time_step::FT,rk_coefficient::FT;
                            comm_cart=nothing, gpu_aware::Bool=false)
    ct=block.ct
    ct===nothing && error("unstructured CT topology has not been initialized")
    return _unstruct_ct_stage_arrays!(block,block.Q,block.grad,
        block.F_faces,block.Fv_faces,block.U,ct.phi_faces,ct.phi_backup,
        ct.edge_emf,block.ncell,block.nface,ct.nedge,time_step,rk_coefficient;
        comm_cart=comm_cart,gpu_aware=gpu_aware)
end

function unstruct_ct_divergence(block::UnstructBlock)
    ct=block.ct
    ct===nothing && error("unstructured CT topology has not been initialized")
    phi=Array(ct.phi_faces)
    offsets=Array(block.cell_face_offset)
    faces=Array(block.cell_face_list)
    signs=Array(block.cell_face_sign)
    volume=Array(block.cell_vol)
    divergence=zeros(FT,block.ncell)
    for cell in 1:block.ncell
        for entry in offsets[cell]:(offsets[cell+1]-1)
            divergence[cell]+=signs[entry]*phi[faces[entry]]
        end
        divergence[cell]/=volume[cell]
    end
    return divergence
end
