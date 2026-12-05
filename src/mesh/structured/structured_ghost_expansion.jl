# =============================================================================
# Runtime Ghost Coordinate Expansion & FVM Metric Computation
# 
# Ghost cell node coordinates are generated from real-only mesh coordinates:
#   - Periodic faces: copy from opposite boundary with period shift
#   - Interblock faces: copy from neighbor block's interior nodes
#   - Wall/other faces: mirror extrapolation (smooth, consistent metrics)
#   - Edge ghosts: product formula from face ghost values
#   - Corner ghosts: triple product from face ghost values
#
# NOTE: Ghost cell Q/U VALUES are filled by copy_ghost_face! (direct MPI copy)
#       and fillGhost (boundary conditions). The coordinates here only need
#       to produce smooth, reasonable metrics — not exact coincidence.
# =============================================================================

using LinearAlgebra
using HDF5
using SHA

Base.include(@__MODULE__, joinpath(@__DIR__, "structured_edge_integrals.jl"))

if !isdefined(@__MODULE__, :StructuredFaceFrame)
    include(joinpath(@__DIR__, "..", "topology", "structured_interface_transform.jl"))
end

const STRUCTURED_METRIC_TOPOLOGY_GHOST = :cmd6_topology_ghost
const STRUCTURED_METRIC_LOCAL_CHART = :cmd6_local_chart
const STRUCTURED_METRIC_LOCAL_CHART_POINTS = 6

struct MetricCoordinates{A}
    x::A
    y::A
    z::A
end

@inline function structured_metric_mode_setting()
    mode = if isdefined((@__MODULE__), :structured_metric_mode)
        Symbol(getfield((@__MODULE__), :structured_metric_mode))
    elseif haskey(ENV, "STRUCTURED_METRIC_MODE")
        Symbol(lowercase(strip(ENV["STRUCTURED_METRIC_MODE"])))
    else
        STRUCTURED_METRIC_TOPOLOGY_GHOST
    end
    mode in (STRUCTURED_METRIC_TOPOLOGY_GHOST, STRUCTURED_METRIC_LOCAL_CHART) ||
        throw(ArgumentError(
            "unsupported structured metric mode $mode; expected " *
            "$STRUCTURED_METRIC_TOPOLOGY_GHOST or $STRUCTURED_METRIC_LOCAL_CHART",
        ))
    return mode
end

function _structured_metric_extrapolation_weights(
    ::Type{T}, npoints::Int, ng::Int,
) where {T<:AbstractFloat}
    npoints >= 2 || throw(ArgumentError(
        "metric extrapolation requires at least two source nodes",
    ))
    weights = zeros(T, ng, npoints)
    for ghost_layer in 1:ng
        target = -T(ghost_layer)
        for source in 1:npoints
            source_coordinate = T(source - 1)
            value = one(T)
            for other in 1:npoints
                other == source && continue
                other_coordinate = T(other - 1)
                value *= (target - other_coordinate) /
                         (source_coordinate - other_coordinate)
            end
            weights[ghost_layer, source] = value
        end
    end
    all(isfinite, weights) || throw(ArgumentError(
        "non-finite local-chart metric extrapolation weights",
    ))
    maximum(abs, weights) <= T(1.0e6) || throw(ArgumentError(
        "ill-conditioned local-chart metric extrapolation weights",
    ))
    return weights
end

function _structured_metric_extrapolate_axis!(
    array, axis::Int, low::Bool, high::Bool,
    ncell::Int, ng::Int, npoints::Int,
)
    low || high || return array
    1 <= axis <= ndims(array) || throw(ArgumentError(
        "invalid local-chart extrapolation axis $axis for $(ndims(array))D coordinate array",
    ))
    axis_len = size(array, axis)
    (ng >= 0 && ncell >= 0 && npoints >= 1) || throw(ArgumentError(
        "invalid local-chart extrapolation parameters: axis=$axis, ncell=$ncell, ng=$ng, npoints=$npoints",
    ))
    lo = ng + 1
    hi = ng + ncell + 1
    (lo - ng >= 1 && hi + ng <= axis_len &&
     (!low || lo + npoints - 1 <= axis_len) &&
     (!high || hi - npoints + 1 >= 1)) || throw(ArgumentError(
        "coordinate array axis $axis extent $axis_len is insufficient for local-chart extrapolation (ncell=$ncell, ng=$ng, npoints=$npoints)",
    ))
    weights = _structured_metric_extrapolation_weights(
        eltype(array), npoints, ng,
    )

    if axis == 1
        for k in axes(array, 3), j in axes(array, 2), ghost in 1:ng
            if low
                array[lo-ghost,j,k] = sum(
                    weights[ghost,source] * array[lo+source-1,j,k]
                    for source in 1:npoints
                )
            end
            if high
                array[hi+ghost,j,k] = sum(
                    weights[ghost,source] * array[hi-source+1,j,k]
                    for source in 1:npoints
                )
            end
        end
    elseif axis == 2
        for k in axes(array, 3), i in axes(array, 1), ghost in 1:ng
            if low
                array[i,lo-ghost,k] = sum(
                    weights[ghost,source] * array[i,lo+source-1,k]
                    for source in 1:npoints
                )
            end
            if high
                array[i,hi+ghost,k] = sum(
                    weights[ghost,source] * array[i,hi-source+1,k]
                    for source in 1:npoints
                )
            end
        end
    elseif axis == 3
        for j in axes(array, 2), i in axes(array, 1), ghost in 1:ng
            if low
                array[i,j,lo-ghost] = sum(
                    weights[ghost,source] * array[i,j,lo+source-1]
                    for source in 1:npoints
                )
            end
            if high
                array[i,j,hi+ghost] = sum(
                    weights[ghost,source] * array[i,j,hi-source+1]
                    for source in 1:npoints
                )
            end
        end
    else
        throw(ArgumentError("metric coordinate axis must be in 1:3, got $axis"))
    end
    return array
end

function _structured_metric_local_chart_points(
    block_cells::Int, axis::Int,
)
    if block_cells == 1
        return 2
    end
    block_cells + 1 >= STRUCTURED_METRIC_LOCAL_CHART_POINTS ||
        throw(ArgumentError(
            "sixth-order metric halo on axis $axis requires at least " *
            "$(STRUCTURED_METRIC_LOCAL_CHART_POINTS) block nodes; " *
            "got $(block_cells + 1)",
        ))
    return STRUCTURED_METRIC_LOCAL_CHART_POINTS
end

"""
    build_metric_coordinates(x, y, z, Nx, Ny, Nz, NG; ...)

Return coordinates used only by the metric operators. In local-chart mode,
real nodes and same-block MPI-cut halos are retained, while halos outside a
logical block boundary are replaced by a one-sided sixth-order continuation
of that block's coordinate map. Physical/topological coordinates are never
modified.
"""
function build_metric_coordinates(
    x, y, z, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    mode::Symbol=structured_metric_mode_setting(),
    cell_offsets::NTuple{3,Int}=(0, 0, 0),
    block_dims::NTuple{3,Int}=(Nx, Ny, Nz),
)
    mode == STRUCTURED_METRIC_TOPOLOGY_GHOST &&
        return MetricCoordinates(x, y, z)
    mode == STRUCTURED_METRIC_LOCAL_CHART || throw(ArgumentError(
        "unsupported structured metric mode $mode",
    ))
    local_dims = (Nx, Ny, Nz)
    coordinates = MetricCoordinates(copy(x), copy(y), copy(z))
    for axis in 1:3
        (0 <= cell_offsets[axis] &&
         cell_offsets[axis] + local_dims[axis] <= block_dims[axis]) ||
            throw(ArgumentError(
                "invalid local-chart axis $axis partition bounds: cell_offset=$(cell_offsets[axis]), local_cells=$(local_dims[axis]), block_cells=$(block_dims[axis])",
            ))
        low = cell_offsets[axis] == 0
        high = cell_offsets[axis] + local_dims[axis] == block_dims[axis]
        low || high || continue
        npoints = _structured_metric_local_chart_points(block_dims[axis], axis)
        avail_nodes = (low && high) ?
            (local_dims[axis] + 1) :
            (local_dims[axis] + 1 + NG)
        avail_nodes >= npoints || throw(ArgumentError(
            "sixth-order local-chart metric halo on axis $axis requires at least $npoints local nodes (including same-block MPI halo); got $avail_nodes for local_cells=$(local_dims[axis]), NG=$NG",
        ))
        for array in (coordinates.x, coordinates.y, coordinates.z)
            _structured_metric_extrapolate_axis!(
                array, axis, low, high, local_dims[axis], NG, npoints,
            )
        end
    end
    return coordinates
end

# BC type constants loaded from boundary_types.jl (included in structured_solver.jl)

"""
    expand_coords_with_ghost(x_real, y_real, z_real, Nx, Ny, Nz, NG, ...)

Expand real-only node coordinates (Nx+1, Ny+1, Nz+1) to full padded 
coordinates (Nx+2NG+1, Ny+2NG+1, Nz+2NG+1) with ghost nodes.

- Periodic faces: copy from opposite end (with x-shift for ξ direction)
- Interblock faces: copy from neighbor block's interior nodes
- Wall/symmetry faces: mirror extrapolation from the boundary
"""
function expand_coords_with_ghost(x_real, y_real, z_real, 
                                   Nx::Int, Ny::Int, Nz::Int, NG::Int,
                                   face_bc, bid, connectivity;
                                   xi_offset::Int=0,
                                   cell_offsets::NTuple{3,Int}=(xi_offset, 0, 0),
                                   block_dims::NTuple{3,Int}=(Nx, Ny, Nz),
                                   block_coordinates=nothing)
    Nx_tot = Nx + 2*NG + 1
    Ny_tot = Ny + 2*NG + 1
    Nz_tot = Nz + 2*NG + 1
    
    x = zeros(Float64, Nx_tot, Ny_tot, Nz_tot)
    y = zeros(Float64, Nx_tot, Ny_tot, Nz_tot)
    z = zeros(Float64, Nx_tot, Ny_tot, Nz_tot)
    ri = NG+1:Nx+NG+1
    rj = NG+1:Ny+NG+1
    rk = NG+1:Nz+NG+1
    real_shape = (Nx + 1, Ny + 1, Nz + 1)
    padded_shape = (Nx_tot, Ny_tot, Nz_tot)
    input_shape = size(x_real)
    size(y_real) == input_shape && size(z_real) == input_shape ||
        throw(DimensionMismatch("coordinate components must have the same shape"))
    source_coordinates = if input_shape == real_shape
        (x_real, y_real, z_real)
    elseif input_shape == padded_shape
        (view(x_real, ri, rj, rk), view(y_real, ri, rj, rk), view(z_real, ri, rj, rk))
    else
        throw(DimensionMismatch(
            "coordinates must contain either real nodes $(real_shape) or padded nodes $(padded_shape)",
        ))
    end
    # Keep neighbor coordinates in a per-expansion host cache.
    mesh_cache = Dict{Int,Any}()
    if block_coordinates !== nothing
        length(block_coordinates) == 3 &&
            all(coordinates -> size(coordinates) == block_dims .+ 1, block_coordinates) ||
            throw(DimensionMismatch("full block coordinates must match block_dims"))
        mesh_cache[bid] = block_coordinates
    elseif (Nx, Ny, Nz) == block_dims && cell_offsets == (0, 0, 0)
        mesh_cache[bid] = source_coordinates
    end
    
    # Step 1: Copy real nodes to interior
    x[ri, rj, rk] .= source_coordinates[1]
    y[ri, rj, rk] .= source_coordinates[2]
    z[ri, rj, rk] .= source_coordinates[3]
    
    # Step 2: Face ghost nodes — boundary-type-aware
    _fill_face_ghosts!(
        x, y, z, Nx, Ny, Nz, NG, face_bc, bid, connectivity;
        cell_offsets=cell_offsets,
        block_dims=block_dims,
        mesh_cache=mesh_cache,
    )
    
    # Step 3: Edge ghost nodes (12 edges) — product formula
    _fill_edge_ghosts!(x, y, z, Nx, Ny, Nz, NG)
    
    # Step 4: Corner ghost nodes (8 corners) — triple product
    _fill_corner_ghosts!(x, y, z, Nx, Ny, Nz, NG)

    _fill_topological_edge_corner_ghosts!(
        x, y, z, Nx, Ny, Nz, NG, face_bc, bid, connectivity;
        cell_offsets=cell_offsets,
        block_dims=block_dims,
        mesh_cache=mesh_cache,
    )
    
    return FT.(x), FT.(y), FT.(z)
end

@inline function _periodic_node_ghost_side(index, ncell, ng)
    if index <= ng
        return -1
    elseif index >= ncell + ng + 2
        return 1
    end
    return 0
end

@inline function _periodic_node_source_index(index, ncell, ghost_side)
    if ghost_side < 0
        return index + ncell
    elseif ghost_side > 0
        return index - ncell
    end
    return index
end

# =============================================================================
# Coordinate topology helpers
# =============================================================================

@inline function _ghost_mesh_coords(mesh_cache, bid)
    if mesh_cache !== nothing && haskey(mesh_cache, bid)
        return mesh_cache[bid]
    end
    mesh_base = isdefined((@__MODULE__), :mesh_dir) ? getfield((@__MODULE__), :mesh_dir) : "MESH"
    path = joinpath(mesh_base, "mesh_b$(bid).h5")
    isfile(path) || return nothing
    coords = h5open(path, "r") do file
        haskey(file, "coords") || return nothing
        read(file["coords"])
    end
    coords === nothing && return nothing
    value = (
        Float64.(coords[1, :, :, :]),
        Float64.(coords[2, :, :, :]),
        Float64.(coords[3, :, :, :]),
    )
    mesh_cache !== nothing && (mesh_cache[bid] = value)
    return value
end

@inline function _topology_interblock_bc(bc)
    value = Int(bc)
    return value == 0 ||
           (isdefined(@__MODULE__, :BC_INTERBLOCK) &&
            value == Int(BC_INTERBLOCK))
end

@inline function _topology_periodic_bc(bc)
    return isdefined(@__MODULE__, :BC_PERIODIC) &&
           Int(bc) == Int(BC_PERIODIC)
end

@inline function _topology_face_id(axis::Int, side::Int)
    return side < 0 ? 2*axis - 1 : 2*axis
end

@inline function _subdomain_touches_global_face(
    fid::Int, local_dims::NTuple{3,Int}, cell_offsets::NTuple{3,Int},
    block_dims::NTuple{3,Int},
)
    axis = (fid + 1) ÷ 2
    if isodd(fid)
        return cell_offsets[axis] == 0
    end
    return cell_offsets[axis] + local_dims[axis] == block_dims[axis]
end

function _fill_local_subdomain_face!(
    x, y, z, Nx, Ny, Nz, NG, bid, fid;
    cell_offsets::NTuple{3,Int}, block_dims::NTuple{3,Int}, mesh_cache,
    face_bc=nothing, connectivity=nothing,
)
    coords = _ghost_mesh_coords(mesh_cache, bid)
    coords === nothing && return false
    x_full, y_full, z_full = coords
    local_dims = (Nx, Ny, Nz)
    global_axis = (fid + 1) ÷ 2
    u_axis, v_axis = _face_tangent_axes(fid)
    u_nodes = local_dims[u_axis] + 1
    v_nodes = local_dims[v_axis] + 1
    side = isodd(fid) ? -1 : 1
    default_bc = isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
        BC_ISOTHERMAL_WALL : Int32(3)
    for g in 1:NG, v in 1:v_nodes, u in 1:u_nodes
        local_normal = side < 0 ? NG + 1 - g :
            local_dims[global_axis] + NG + 1 + g
        global_normal = side < 0 ? cell_offsets[global_axis] + 1 - g :
            cell_offsets[global_axis] + local_dims[global_axis] + 1 + g
        local_index = _face_node_index(
            fid, local_normal, u + NG, v + NG,
        )
        global_u = cell_offsets[u_axis] + u
        global_v = cell_offsets[v_axis] + v
        global_index = zeros(Int, 3)
        global_index[global_axis] = global_normal
        global_index[u_axis] = global_u
        global_index[v_axis] = global_v
        if 1 <= global_normal <= block_dims[global_axis] + 1 &&
           1 <= global_u <= block_dims[u_axis] + 1 &&
           1 <= global_v <= block_dims[v_axis] + 1
            source = Tuple(global_index)
            x[local_index...] = x_full[source...]
            y[local_index...] = y_full[source...]
            z[local_index...] = z_full[source...]
        else
            outer_g = side < 0 ? 1 - global_normal :
                global_normal - (block_dims[global_axis] + 1)
            outer_bc = (face_bc !== nothing && haskey(face_bc, (bid, fid))) ?
                face_bc[(bid, fid)] : default_bc
            if _topology_periodic_bc(outer_bc)
                x[local_index...], y[local_index...], z[local_index...] =
                    _periodic_coordinate_value(coords, Tuple(global_index), block_dims)
            elseif _topology_interblock_bc(outer_bc) && connectivity !== nothing
                haskey(connectivity, (bid, fid)) || throw(ArgumentError(
                    "missing connectivity for block $bid face $fid",
                ))
                conn = connectivity[(bid, fid)]
                nb_coords = _ghost_mesh_coords(mesh_cache, conn.src_b)
                nb_coords === nothing && throw(ArgumentError(
                    "missing coordinates for neighbor block $(conn.src_b)",
                ))
                x[local_index...], y[local_index...], z[local_index...] =
                    _interblock_face_node_coords(
                        bid, fid, global_u, global_v, outer_g, conn, nb_coords,
                        face_bc, connectivity, mesh_cache,
                    )
            else
                bnd = side < 0 ? 1 : block_dims[global_axis] + 1
                bnd_idx = Base.setindex(Tuple(global_index), bnd, global_axis)
                if block_dims[global_axis] < NG
                    near_idx = Base.setindex(Tuple(global_index), bnd - side, global_axis)
                    x[local_index...] = x_full[bnd_idx...] +
                        outer_g * (x_full[bnd_idx...] - x_full[near_idx...])
                    y[local_index...] = y_full[bnd_idx...] +
                        outer_g * (y_full[bnd_idx...] - y_full[near_idx...])
                    z[local_index...] = z_full[bnd_idx...] +
                        outer_g * (z_full[bnd_idx...] - z_full[near_idx...])
                else
                    ref_idx = Base.setindex(Tuple(global_index), bnd - side * outer_g, global_axis)
                    x[local_index...] = 2 * x_full[bnd_idx...] - x_full[ref_idx...]
                    y[local_index...] = 2 * y_full[bnd_idx...] - y_full[ref_idx...]
                    z[local_index...] = 2 * z_full[bnd_idx...] - z_full[ref_idx...]
                end
            end
        end
    end
    return true
end

# =============================================================================
# Face ghost filling: periodic / interblock / mirror
# =============================================================================
function _fill_mirror_face_ghosts!(x, y, z, axis::Int, side::Int,
                                   ncell::Int, NG::Int,
                                   dims::NTuple{3,Int};
                                   cell_offsets::NTuple{3,Int}=(0, 0, 0),
                                   block_dims::NTuple{3,Int}=dims,
                                   full_coords=nothing)
    boundary = side < 0 ? NG + 1 : ncell + NG + 1
    global_ncell = block_dims[axis]
    use_full = full_coords !== nothing && global_ncell > ncell && ncell < NG
    x_full, y_full, z_full = use_full ? full_coords : (nothing, nothing, nothing)
    global_boundary = side < 0 ? 1 : global_ncell + 1
    ranges = ntuple(d -> d == axis ? (boundary:boundary) :
        (NG + 1):(dims[d] + NG + 1), 3)
    for base_index in CartesianIndices(ranges)
        base = Tuple(base_index)
        boundary_index = Base.setindex(base, boundary, axis)
        if global_ncell < NG || (ncell < NG && !use_full)
            if use_full
                global_base = ntuple(d -> base[d] - NG + cell_offsets[d], 3)
                global_near = Base.setindex(global_base, side < 0 ? 2 : global_ncell, axis)
                dx = x[boundary_index...] - x_full[global_near...]
                dy = y[boundary_index...] - y_full[global_near...]
                dz = z[boundary_index...] - z_full[global_near...]
            else
                near = side < 0 ? boundary + 1 : boundary - 1
                near_index = Base.setindex(base, near, axis)
                dx = x[boundary_index...] - x[near_index...]
                dy = y[boundary_index...] - y[near_index...]
                dz = z[boundary_index...] - z[near_index...]
            end
            for ghost in 1:NG
                target = Base.setindex(base, boundary + side*ghost, axis)
                x[target...] = x[boundary_index...] + ghost*dx
                y[target...] = y[boundary_index...] + ghost*dy
                z[target...] = z[boundary_index...] + ghost*dz
            end
        else
            for ghost in 1:NG
                target = Base.setindex(base, boundary + side*ghost, axis)
                if use_full && ghost > ncell
                    global_base = ntuple(d -> base[d] - NG + cell_offsets[d], 3)
                    global_source = Base.setindex(global_base, global_boundary - side*ghost, axis)
                    x[target...] = 2*x[boundary_index...] - x_full[global_source...]
                    y[target...] = 2*y[boundary_index...] - y_full[global_source...]
                    z[target...] = 2*z[boundary_index...] - z_full[global_source...]
                else
                    source = Base.setindex(base, boundary - side*ghost, axis)
                    x[target...] = 2*x[boundary_index...] - x[source...]
                    y[target...] = 2*y[boundary_index...] - y[source...]
                    z[target...] = 2*z[boundary_index...] - z[source...]
                end
            end
        end
    end
    return
end

function _fill_face_ghosts!(
    x, y, z, Nx, Ny, Nz, NG, face_bc, bid, connectivity;
    cell_offsets::NTuple{3,Int}=(0, 0, 0),
    block_dims::NTuple{3,Int}=(Nx, Ny, Nz),
    mesh_cache=nothing,
)
    ri = NG+1:Nx+NG+1
    rj = NG+1:Ny+NG+1
    rk = NG+1:Nz+NG+1
    local_dims = (Nx, Ny, Nz)
    need_full = any(d -> local_dims[d] < NG && block_dims[d] > local_dims[d], 1:3)
    full_coords = need_full ? _ghost_mesh_coords(mesh_cache, bid) : nothing
    
    # Helper: get BC type for (block, face)
    _bc(fid) = haskey(face_bc, (bid, fid)) ? face_bc[(bid, fid)] : BC_ISOTHERMAL_WALL
    
    # ── ξ- (face 1) ──
    if !_subdomain_touches_global_face(1, (Nx, Ny, Nz), cell_offsets, block_dims) &&
       _fill_local_subdomain_face!(
           x, y, z, Nx, Ny, Nz, NG, bid, 1;
           cell_offsets, block_dims, mesh_cache, face_bc, connectivity,
       )
    elseif _bc(1) == BC_INTERBLOCK
        _fill_interblock_face!(
            x, y, z, Nx, Ny, Nz, NG, bid, 1, connectivity;
            cell_offsets=cell_offsets,
            mesh_cache=mesh_cache,
            face_bc=face_bc,
        )
    elseif _bc(1) == BC_PERIODIC
        _fill_periodic_coordinate_face!(x, y, z, (Nx, Ny, Nz), NG, bid, 1;
            cell_offsets, block_dims, mesh_cache)
    else  # mirror extrapolation
        _fill_mirror_face_ghosts!(x, y, z, 1, -1, Nx, NG, (Nx, Ny, Nz);
            cell_offsets, block_dims, full_coords)
    end
    
    # ── ξ+ (face 2) ──
    if !_subdomain_touches_global_face(2, (Nx, Ny, Nz), cell_offsets, block_dims) &&
       _fill_local_subdomain_face!(
           x, y, z, Nx, Ny, Nz, NG, bid, 2;
           cell_offsets, block_dims, mesh_cache, face_bc, connectivity,
       )
    elseif _bc(2) == BC_INTERBLOCK
        _fill_interblock_face!(
            x, y, z, Nx, Ny, Nz, NG, bid, 2, connectivity;
            cell_offsets=cell_offsets,
            mesh_cache=mesh_cache,
            face_bc=face_bc,
        )
    elseif _bc(2) == BC_PERIODIC
        _fill_periodic_coordinate_face!(x, y, z, (Nx, Ny, Nz), NG, bid, 2;
            cell_offsets, block_dims, mesh_cache)
    else
        _fill_mirror_face_ghosts!(x, y, z, 1, 1, Nx, NG, (Nx, Ny, Nz);
            cell_offsets, block_dims, full_coords)
    end
    
    # ── η- (face 3) ──
    if !_subdomain_touches_global_face(3, (Nx, Ny, Nz), cell_offsets, block_dims) &&
       _fill_local_subdomain_face!(
           x, y, z, Nx, Ny, Nz, NG, bid, 3;
           cell_offsets, block_dims, mesh_cache, face_bc, connectivity,
       )
    elseif _bc(3) == BC_INTERBLOCK
        _fill_interblock_face!(
            x, y, z, Nx, Ny, Nz, NG, bid, 3, connectivity;
            cell_offsets=cell_offsets,
            mesh_cache=mesh_cache,
            face_bc=face_bc,
        )
    elseif _bc(3) == BC_PERIODIC
        _fill_periodic_coordinate_face!(x, y, z, (Nx, Ny, Nz), NG, bid, 3;
            cell_offsets, block_dims, mesh_cache)
    else  # mirror extrapolation
        _fill_mirror_face_ghosts!(x, y, z, 2, -1, Ny, NG, (Nx, Ny, Nz);
            cell_offsets, block_dims, full_coords)
    end

    # ── η+ (face 4) ──
    if !_subdomain_touches_global_face(4, (Nx, Ny, Nz), cell_offsets, block_dims) &&
       _fill_local_subdomain_face!(
           x, y, z, Nx, Ny, Nz, NG, bid, 4;
           cell_offsets, block_dims, mesh_cache, face_bc, connectivity,
       )
    elseif _bc(4) == BC_INTERBLOCK
        _fill_interblock_face!(
            x, y, z, Nx, Ny, Nz, NG, bid, 4, connectivity;
            cell_offsets=cell_offsets,
            mesh_cache=mesh_cache,
            face_bc=face_bc,
        )
    elseif _bc(4) == BC_PERIODIC
        _fill_periodic_coordinate_face!(x, y, z, (Nx, Ny, Nz), NG, bid, 4;
            cell_offsets, block_dims, mesh_cache)
    else  # mirror extrapolation
        _fill_mirror_face_ghosts!(x, y, z, 2, 1, Ny, NG, (Nx, Ny, Nz);
            cell_offsets, block_dims, full_coords)
    end

    # ── ζ- (face 5) ──
    if !_subdomain_touches_global_face(5, (Nx, Ny, Nz), cell_offsets, block_dims) &&
       _fill_local_subdomain_face!(
           x, y, z, Nx, Ny, Nz, NG, bid, 5;
           cell_offsets, block_dims, mesh_cache, face_bc, connectivity,
       )
    elseif _bc(5) == BC_INTERBLOCK
        _fill_interblock_face!(
            x, y, z, Nx, Ny, Nz, NG, bid, 5, connectivity;
            cell_offsets=cell_offsets,
            mesh_cache=mesh_cache,
            face_bc=face_bc,
        )
    elseif _bc(5) == BC_PERIODIC
        _fill_periodic_coordinate_face!(x, y, z, (Nx, Ny, Nz), NG, bid, 5;
            cell_offsets, block_dims, mesh_cache)
    else  # mirror extrapolation
        _fill_mirror_face_ghosts!(x, y, z, 3, -1, Nz, NG, (Nx, Ny, Nz);
            cell_offsets, block_dims, full_coords)
    end

    # ── ζ+ (face 6) ──
    if !_subdomain_touches_global_face(6, (Nx, Ny, Nz), cell_offsets, block_dims) &&
       _fill_local_subdomain_face!(
           x, y, z, Nx, Ny, Nz, NG, bid, 6;
           cell_offsets, block_dims, mesh_cache, face_bc, connectivity,
       )
    elseif _bc(6) == BC_INTERBLOCK
        _fill_interblock_face!(
            x, y, z, Nx, Ny, Nz, NG, bid, 6, connectivity;
            cell_offsets=cell_offsets,
            mesh_cache=mesh_cache,
            face_bc=face_bc,
        )
    elseif _bc(6) == BC_PERIODIC
        _fill_periodic_coordinate_face!(x, y, z, (Nx, Ny, Nz), NG, bid, 6;
            cell_offsets, block_dims, mesh_cache)
    else  # mirror extrapolation
        _fill_mirror_face_ghosts!(x, y, z, 3, 1, Nz, NG, (Nx, Ny, Nz);
            cell_offsets, block_dims, full_coords)
    end
end

# =============================================================================
# Interblock face: copy NG layers of nodes from neighbor block's interior
# =============================================================================
@inline function _face_normal_axis(fid::Int)
    1 <= fid <= 6 || throw(ArgumentError("face id must be in 1:6, got $fid"))
    return (fid + 1) ÷ 2
end

@inline function _face_tangent_axes(fid::Int)
    normal_axis = _face_normal_axis(fid)
    normal_axis == 1 && return (2, 3)
    normal_axis == 2 && return (1, 3)
    return (1, 2)
end

@inline _axis_length(dims::NTuple{3,Int}, axis::Int) = dims[axis]

function _face_node_index(
    fid::Int, normal_index::Int, u_index::Int, v_index::Int,
)
    normal_axis = _face_normal_axis(fid)
    u_axis, v_axis = _face_tangent_axes(fid)
    return ntuple(3) do axis
        axis == normal_axis ? normal_index :
        axis == u_axis ? u_index : v_index
    end
end

@inline function _interblock_source_normal_index(
    nb_fid::Int, nb_dims::NTuple{3,Int}, ghost_layer::Int,
)
    nb_normal_axis = _face_normal_axis(nb_fid)
    nb_normal_cells = _axis_length(nb_dims, nb_normal_axis)
    return isodd(nb_fid) ? ghost_layer + 1 : nb_normal_cells + 1 - ghost_layer
end

function _interblock_face_node_coords(
    bid::Int, fid::Int, dest_u_global::Int, dest_v_global::Int, g::Int,
    conn, nb_coords, face_bc, connectivity, mesh_cache,
)
    nb_bid = conn.src_b
    nb_fid = conn.src_f
    x_nb, y_nb, z_nb = nb_coords
    Nx_nb = size(x_nb, 1) - 1
    Ny_nb = size(x_nb, 2) - 1
    Nz_nb = size(x_nb, 3) - 1
    nb_dims = (Nx_nb, Ny_nb, Nz_nb)
    local_u_axis, local_v_axis = _face_tangent_axes(fid)
    nb_u_axis, nb_v_axis = _face_tangent_axes(nb_fid)
    nb_u_nodes = _axis_length(nb_dims, nb_u_axis) + 1
    nb_v_nodes = _axis_length(nb_dims, nb_v_axis) + 1

    transform = structured_inverse_face_transform(conn.transform)
    destination_index = zeros(Int, 3)
    destination_index[local_u_axis] = dest_u_global
    destination_index[local_v_axis] = dest_v_global
    source_index = zeros(Int, 3)
    destination_frame = structured_face_frame(fid)
    for destination_axis in (Int(destination_frame.u_axis), Int(destination_frame.v_axis))
        source_value = transform.source_for_destination[destination_axis]
        source_axis = abs(source_value)
        value = destination_index[destination_axis]
        source_dim = (Nx_nb, Ny_nb, Nz_nb)[source_axis] + 1
        source_index[source_axis] = source_value < 0 ?
            source_dim + 1 - value : value
    end
    u_nb = source_index[nb_u_axis]
    v_nb = source_index[nb_v_axis]
    1 <= u_nb <= nb_u_nodes || throw(DimensionMismatch(
        "block $bid face $fid u-index $u_nb is outside neighbor block " *
        "$nb_bid face $nb_fid range 1:$nb_u_nodes",
    ))
    1 <= v_nb <= nb_v_nodes || throw(DimensionMismatch(
        "block $bid face $fid v-index $v_nb is outside neighbor block " *
        "$nb_bid face $nb_fid range 1:$nb_v_nodes",
    ))

    nb_normal_axis = _face_normal_axis(nb_fid)
    nb_normal_cells = _axis_length(nb_dims, nb_normal_axis)
    src_normal = _interblock_source_normal_index(nb_fid, nb_dims, g)
    shift = conn.image_translation
    if 1 <= src_normal <= nb_normal_cells + 1
        source = _face_node_index(nb_fid, src_normal, u_nb, v_nb)
        return (
            x_nb[source...] + shift[1],
            y_nb[source...] + shift[2],
            z_nb[source...] + shift[3],
        )
    end
    if face_bc !== nothing
        source = _face_node_index(nb_fid, src_normal, u_nb, v_nb)
        resolved = _resolve_topological_node(
            nb_bid, source, nb_dims, face_bc, connectivity, mesh_cache,
        )
        resolved !== nothing && return (
            resolved[1] + shift[1],
            resolved[2] + shift[2],
            resolved[3] + shift[3],
        )
    end
    over_g = g - nb_normal_cells
    opp_bnd = isodd(nb_fid) ? nb_normal_cells + 1 : 1
    opp_side = isodd(nb_fid) ? 1 : -1
    bnd_src = _face_node_index(nb_fid, opp_bnd, u_nb, v_nb)
    near_src = _face_node_index(nb_fid, opp_bnd - opp_side, u_nb, v_nb)
    return (
        x_nb[bnd_src...] + over_g * (x_nb[bnd_src...] - x_nb[near_src...]) + shift[1],
        y_nb[bnd_src...] + over_g * (y_nb[bnd_src...] - y_nb[near_src...]) + shift[2],
        z_nb[bnd_src...] + over_g * (z_nb[bnd_src...] - z_nb[near_src...]) + shift[3],
    )
end

function _fill_interblock_face!(
    x, y, z, Nx, Ny, Nz, NG, bid, fid, connectivity;
    cell_offsets::NTuple{3,Int}=(0, 0, 0),
    mesh_cache=nothing,
    face_bc=nothing,
)
    haskey(connectivity, (bid, fid)) || throw(ArgumentError(
        "missing connectivity for block $bid face $fid",
    ))
    conn = connectivity[(bid, fid)]
    nb_bid = conn.src_b

    # Load neighbor block's real-only mesh once per expansion.
    nb_coords = _ghost_mesh_coords(mesh_cache, nb_bid)
    nb_coords === nothing && throw(ArgumentError(
        "missing coordinates for neighbor block $nb_bid",
    ))

    local_dims = (Nx, Ny, Nz)
    local_normal_axis = _face_normal_axis(fid)
    local_u_axis, local_v_axis = _face_tangent_axes(fid)
    local_u_nodes = _axis_length(local_dims, local_u_axis) + 1
    local_v_nodes = _axis_length(local_dims, local_v_axis) + 1

    for g in 1:NG, v_local in 1:local_v_nodes, u_local in 1:local_u_nodes
        local_normal = isodd(fid) ? NG + 1 - g :
            _axis_length(local_dims, local_normal_axis) + NG + 1 + g
        target = _face_node_index(
            fid, local_normal, u_local + NG, v_local + NG,
        )
        x[target...], y[target...], z[target...] = _interblock_face_node_coords(
            bid, fid,
            u_local + cell_offsets[local_u_axis],
            v_local + cell_offsets[local_v_axis],
            g, conn, nb_coords, face_bc, connectivity, mesh_cache,
        )
    end
    return
end

# =============================================================================
# Edge ghosts: product formula from face ghost values
# Edge = ghost in 2 directions, real in 1
# x_edge[i,j,k] = x_face1[i,j_bnd,k] + x_face2[i_bnd,j,k] - x[i_bnd,j_bnd,k]
# =============================================================================
function _fill_edge_ghosts!(x, y, z, Nx, Ny, Nz, NG)
    ri = NG+1:Nx+NG+1
    rj = NG+1:Ny+NG+1
    rk = NG+1:Nz+NG+1
    
    # 4 edges along i-direction (j,k ghost pairs)
    for k_g in 1:NG, j_g in 1:NG, i in ri  # j-lo, k-lo
        x[i, j_g, k_g] = x[i, NG+1, k_g] + x[i, j_g, NG+1] - x[i, NG+1, NG+1]
        y[i, j_g, k_g] = y[i, NG+1, k_g] + y[i, j_g, NG+1] - y[i, NG+1, NG+1]
        z[i, j_g, k_g] = z[i, NG+1, k_g] + z[i, j_g, NG+1] - z[i, NG+1, NG+1]
    end
    for k_g in Nz+NG+2:Nz+2*NG+1, j_g in 1:NG, i in ri  # j-lo, k-hi
        x[i, j_g, k_g] = x[i, NG+1, k_g] + x[i, j_g, Nz+NG+1] - x[i, NG+1, Nz+NG+1]
        y[i, j_g, k_g] = y[i, NG+1, k_g] + y[i, j_g, Nz+NG+1] - y[i, NG+1, Nz+NG+1]
        z[i, j_g, k_g] = z[i, NG+1, k_g] + z[i, j_g, Nz+NG+1] - z[i, NG+1, Nz+NG+1]
    end
    for k_g in 1:NG, j_g in Ny+NG+2:Ny+2*NG+1, i in ri  # j-hi, k-lo
        x[i, j_g, k_g] = x[i, Ny+NG+1, k_g] + x[i, j_g, NG+1] - x[i, Ny+NG+1, NG+1]
        y[i, j_g, k_g] = y[i, Ny+NG+1, k_g] + y[i, j_g, NG+1] - y[i, Ny+NG+1, NG+1]
        z[i, j_g, k_g] = z[i, Ny+NG+1, k_g] + z[i, j_g, NG+1] - z[i, Ny+NG+1, NG+1]
    end
    for k_g in Nz+NG+2:Nz+2*NG+1, j_g in Ny+NG+2:Ny+2*NG+1, i in ri  # j-hi, k-hi
        x[i, j_g, k_g] = x[i, Ny+NG+1, k_g] + x[i, j_g, Nz+NG+1] - x[i, Ny+NG+1, Nz+NG+1]
        y[i, j_g, k_g] = y[i, Ny+NG+1, k_g] + y[i, j_g, Nz+NG+1] - y[i, Ny+NG+1, Nz+NG+1]
        z[i, j_g, k_g] = z[i, Ny+NG+1, k_g] + z[i, j_g, Nz+NG+1] - z[i, Ny+NG+1, Nz+NG+1]
    end
    
    # 4 edges along j-direction (i,k ghost pairs)
    for k_g in 1:NG, j in rj, i_g in 1:NG  # i-lo, k-lo
        x[i_g, j, k_g] = x[NG+1, j, k_g] + x[i_g, j, NG+1] - x[NG+1, j, NG+1]
        y[i_g, j, k_g] = y[NG+1, j, k_g] + y[i_g, j, NG+1] - y[NG+1, j, NG+1]
        z[i_g, j, k_g] = z[NG+1, j, k_g] + z[i_g, j, NG+1] - z[NG+1, j, NG+1]
    end
    for k_g in Nz+NG+2:Nz+2*NG+1, j in rj, i_g in 1:NG  # i-lo, k-hi
        x[i_g, j, k_g] = x[NG+1, j, k_g] + x[i_g, j, Nz+NG+1] - x[NG+1, j, Nz+NG+1]
        y[i_g, j, k_g] = y[NG+1, j, k_g] + y[i_g, j, Nz+NG+1] - y[NG+1, j, Nz+NG+1]
        z[i_g, j, k_g] = z[NG+1, j, k_g] + z[i_g, j, Nz+NG+1] - z[NG+1, j, Nz+NG+1]
    end
    for k_g in 1:NG, j in rj, i_g in Nx+NG+2:Nx+2*NG+1  # i-hi, k-lo
        x[i_g, j, k_g] = x[Nx+NG+1, j, k_g] + x[i_g, j, NG+1] - x[Nx+NG+1, j, NG+1]
        y[i_g, j, k_g] = y[Nx+NG+1, j, k_g] + y[i_g, j, NG+1] - y[Nx+NG+1, j, NG+1]
        z[i_g, j, k_g] = z[Nx+NG+1, j, k_g] + z[i_g, j, NG+1] - z[Nx+NG+1, j, NG+1]
    end
    for k_g in Nz+NG+2:Nz+2*NG+1, j in rj, i_g in Nx+NG+2:Nx+2*NG+1  # i-hi, k-hi
        x[i_g, j, k_g] = x[Nx+NG+1, j, k_g] + x[i_g, j, Nz+NG+1] - x[Nx+NG+1, j, Nz+NG+1]
        y[i_g, j, k_g] = y[Nx+NG+1, j, k_g] + y[i_g, j, Nz+NG+1] - y[Nx+NG+1, j, Nz+NG+1]
        z[i_g, j, k_g] = z[Nx+NG+1, j, k_g] + z[i_g, j, Nz+NG+1] - z[Nx+NG+1, j, Nz+NG+1]
    end
    
    # 4 edges along k-direction (i,j ghost pairs)
    for k in rk, j_g in 1:NG, i_g in 1:NG  # i-lo, j-lo
        x[i_g, j_g, k] = x[NG+1, j_g, k] + x[i_g, NG+1, k] - x[NG+1, NG+1, k]
        y[i_g, j_g, k] = y[NG+1, j_g, k] + y[i_g, NG+1, k] - y[NG+1, NG+1, k]
        z[i_g, j_g, k] = z[NG+1, j_g, k] + z[i_g, NG+1, k] - z[NG+1, NG+1, k]
    end
    for k in rk, j_g in Ny+NG+2:Ny+2*NG+1, i_g in 1:NG  # i-lo, j-hi
        x[i_g, j_g, k] = x[NG+1, j_g, k] + x[i_g, Ny+NG+1, k] - x[NG+1, Ny+NG+1, k]
        y[i_g, j_g, k] = y[NG+1, j_g, k] + y[i_g, Ny+NG+1, k] - y[NG+1, Ny+NG+1, k]
        z[i_g, j_g, k] = z[NG+1, j_g, k] + z[i_g, Ny+NG+1, k] - z[NG+1, Ny+NG+1, k]
    end
    for k in rk, j_g in 1:NG, i_g in Nx+NG+2:Nx+2*NG+1  # i-hi, j-lo
        x[i_g, j_g, k] = x[Nx+NG+1, j_g, k] + x[i_g, NG+1, k] - x[Nx+NG+1, NG+1, k]
        y[i_g, j_g, k] = y[Nx+NG+1, j_g, k] + y[i_g, NG+1, k] - y[Nx+NG+1, NG+1, k]
        z[i_g, j_g, k] = z[Nx+NG+1, j_g, k] + z[i_g, NG+1, k] - z[Nx+NG+1, NG+1, k]
    end
    for k in rk, j_g in Ny+NG+2:Ny+2*NG+1, i_g in Nx+NG+2:Nx+2*NG+1  # i-hi, j-hi
        x[i_g, j_g, k] = x[Nx+NG+1, j_g, k] + x[i_g, Ny+NG+1, k] - x[Nx+NG+1, Ny+NG+1, k]
        y[i_g, j_g, k] = y[Nx+NG+1, j_g, k] + y[i_g, Ny+NG+1, k] - y[Nx+NG+1, Ny+NG+1, k]
        z[i_g, j_g, k] = z[Nx+NG+1, j_g, k] + z[i_g, Ny+NG+1, k] - z[Nx+NG+1, Ny+NG+1, k]
    end
end

# =============================================================================
# Corner ghosts: triple product from face ghost values
# =============================================================================
function _fill_corner_ghosts!(x, y, z, Nx, Ny, Nz, NG)
    i_ranges = [(1:NG, NG+1), (Nx+NG+2:Nx+2*NG+1, Nx+NG+1)]
    j_ranges = [(1:NG, NG+1), (Ny+NG+2:Ny+2*NG+1, Ny+NG+1)]
    k_ranges = [(1:NG, NG+1), (Nz+NG+2:Nz+2*NG+1, Nz+NG+1)]
    
    for (ir, ib) in i_ranges, (jr, jb) in j_ranges, (kr, kb) in k_ranges
        for k_g in kr, j_g in jr, i_g in ir
            x[i_g, j_g, k_g] = x[i_g, j_g, kb] + x[i_g, jb, k_g] - x[i_g, jb, kb] +
                                x[ib, j_g, k_g] - x[ib, j_g, kb] - x[ib, jb, k_g] + x[ib, jb, kb]
            y[i_g, j_g, k_g] = y[i_g, j_g, kb] + y[i_g, jb, k_g] - y[i_g, jb, kb] +
                                y[ib, j_g, k_g] - y[ib, j_g, kb] - y[ib, jb, k_g] + y[ib, jb, kb]
            z[i_g, j_g, k_g] = z[i_g, j_g, kb] + z[i_g, jb, k_g] - z[i_g, jb, kb] +
                                z[ib, j_g, k_g] - z[ib, j_g, kb] - z[ib, jb, k_g] + z[ib, jb, kb]
        end
    end
end

# =============================================================================
# Multi-block edge/corner topology
# =============================================================================

const STRUCTURED_BLOCK_EDGE_FACE_PAIRS = (
    (3, 5), (3, 6), (4, 5), (4, 6),
    (1, 5), (1, 6), (2, 5), (2, 6),
    (1, 3), (1, 4), (2, 3), (2, 4),
)

const STRUCTURED_BLOCK_EDGE_AXES = (
    1, 1, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
)

const STRUCTURED_BLOCK_EDGE_PINS = (
    (2, 0, 3, 0), (2, 0, 3, 1),
    (2, 1, 3, 0), (2, 1, 3, 1),
    (1, 0, 3, 0), (1, 0, 3, 1),
    (1, 1, 3, 0), (1, 1, 3, 1),
    (1, 0, 2, 0), (1, 0, 2, 1),
    (1, 1, 2, 0), (1, 1, 2, 1),
)

const STRUCTURED_SCMM_JUNCTION_WIDTH = 2

@inline function _map_tangent_face_through_connection(local_fid::Int, fid_other::Int, conn)
    inv_t = _topological_connection_transform(local_fid, conn)
    signed_nb = inv_t.source_for_destination[_face_normal_axis(fid_other)]
    side_other = isodd(fid_other) ? -1 : 1
    nb_side = signed_nb > 0 ? side_other : -side_other
    return _topology_face_id(abs(Int(signed_nb)), nb_side)
end

function structured_metric_singularity_edges(bid, face_bc, connectivity)
    singular = falses(length(STRUCTURED_BLOCK_EDGE_FACE_PAIRS))
    for (edge, (face_a, face_b)) in pairs(STRUCTURED_BLOCK_EDGE_FACE_PAIRS)
        _topology_interblock_bc(get(face_bc, (bid, face_a), Int32(-1))) ||
            continue
        _topology_interblock_bc(get(face_bc, (bid, face_b), Int32(-1))) ||
            continue
        connection_a = get(connectivity, (bid, face_a), nothing)
        connection_b = get(connectivity, (bid, face_b), nothing)
        connection_a === nothing && continue
        connection_b === nothing && continue
        b1 = connection_a.src_b
        fb1 = _map_tangent_face_through_connection(face_a, face_b, connection_a)
        b2 = connection_b.src_b
        fa2 = _map_tangent_face_through_connection(face_b, face_a, connection_b)
        connection_ab = _topology_interblock_bc(get(face_bc, (b1, fb1), Int32(-1))) ?
            get(connectivity, (b1, fb1), nothing) : nothing
        connection_ba = _topology_interblock_bc(get(face_bc, (b2, fa2), Int32(-1))) ?
            get(connectivity, (b2, fa2), nothing) : nothing
        if connection_ab === nothing || connection_ba === nothing
            singular[edge] = true
            continue
        end
        fa_diag = _map_tangent_face_through_connection(fb1, connection_a.src_f, connection_ab)
        fb_diag = _map_tangent_face_through_connection(fa2, connection_b.src_f, connection_ba)
        free_ax = STRUCTURED_BLOCK_EDGE_AXES[edge]
        inv_a = _topological_connection_transform(face_a, connection_a)
        inv_ab = _topological_connection_transform(fb1, connection_ab)
        s1 = inv_a.source_for_destination[free_ax]
        s1_diag = (s1 < 0 ? -1 : 1) * Int(inv_ab.source_for_destination[abs(Int(s1))])
        inv_b = _topological_connection_transform(face_b, connection_b)
        inv_ba = _topological_connection_transform(fa2, connection_ba)
        s2 = inv_b.source_for_destination[free_ax]
        s2_diag = (s2 < 0 ? -1 : 1) * Int(inv_ba.source_for_destination[abs(Int(s2))])
        singular[edge] = !(
            connection_ab.src_b == connection_ba.src_b &&
            fa_diag == connection_ba.src_f &&
            fb_diag == connection_ab.src_f &&
            s1_diag == s2_diag
        )
    end
    return singular
end

function structured_metric_singularity_edges_from_mask(mask::Integer)
    return BitVector(
        (UInt16(mask) & (UInt16(1) << (edge - 1))) != 0
        for edge in eachindex(STRUCTURED_BLOCK_EDGE_FACE_PAIRS)
    )
end

function structured_local_metric_singularity_edges(
    bid, face_bc, connectivity, cell_offsets, local_dims, block_dims,
)
    singular = structured_metric_singularity_edges(
        bid, face_bc, connectivity,
    )
    for edge in eachindex(singular)
        singular[edge] || continue
        axis_a, high_a, axis_b, high_b = STRUCTURED_BLOCK_EDGE_PINS[edge]
        on_a = high_a == 0 ? cell_offsets[axis_a] == 0 :
            cell_offsets[axis_a] + local_dims[axis_a] == block_dims[axis_a]
        on_b = high_b == 0 ? cell_offsets[axis_b] == 0 :
            cell_offsets[axis_b] + local_dims[axis_b] == block_dims[axis_b]
        singular[edge] = on_a && on_b
    end
    return singular
end

function _topological_connection_transform(local_fid, conn)
    return structured_inverse_face_transform(conn.transform)
end

@inline function _periodic_node_shift(
    coords, idx::NTuple{3,Int}, axis::Int, side::Int, dims::NTuple{3,Int},
)
    reference = ntuple(d -> clamp(idx[d], 1, dims[d] + 1), 3)
    low = ntuple(d -> d == axis ? 1 : reference[d], 3)
    high = ntuple(d -> d == axis ? dims[axis] + 1 : reference[d], 3)
    return (
        side * (coords[1][high...] - coords[1][low...]),
        side * (coords[2][high...] - coords[2][low...]),
        side * (coords[3][high...] - coords[3][low...]),
    )
end

function _periodic_coordinate_value(coords, index, dimensions)
    wraps = ntuple(axis -> 1 <= index[axis] <= dimensions[axis]+1 ? 0 :
        fld(index[axis]-1, dimensions[axis]), 3)
    source = ntuple(axis -> index[axis] - wraps[axis]*dimensions[axis], 3)
    shifts = ntuple(axis -> _periodic_node_shift(coords, source, axis, wraps[axis], dimensions), 3)
    return ntuple(component -> coords[component][source...] +
        sum(shift[component] for shift in shifts), 3)
end

function _fill_periodic_coordinate_face!(
    x, y, z, local_dims, ng, bid, face;
    cell_offsets, block_dims, mesh_cache,
)
    coords = _ghost_mesh_coords(mesh_cache, bid)
    coords === nothing && throw(ArgumentError("periodic coordinate halo requires the full mesh for block $bid"))
    axis = (face+1) ÷ 2
    tangent_first, tangent_second = _face_tangent_axes(face)
    for layer in 1:ng, second in 1:local_dims[tangent_second]+1, first in 1:local_dims[tangent_first]+1
        normal = isodd(face) ? ng+1-layer : local_dims[axis]+ng+1+layer
        destination = _face_node_index(face, normal, first+ng, second+ng)
        global_index = ntuple(component -> destination[component]-ng+cell_offsets[component], 3)
        x[destination...], y[destination...], z[destination...] =
            _periodic_coordinate_value(coords, global_index, block_dims)
    end
    return nothing
end

function _resolve_topological_node(
    bid::Int, index::NTuple{3,Int}, dims::NTuple{3,Int},
    face_bc, connectivity, mesh_cache;
    max_steps::Int=12,
)
    # A junction node has several equivalent representations.  Following
    # only the first out-of-range coordinate makes the result depend on which
    # block/face happened to be used to enter the junction.  Enumerate the
    # bounded connectivity graph instead, then choose one deterministic
    # canonical real node.  This is load-time work (only edge/corner ghosts),
    # so the small amount of host-side state is preferable to inconsistent
    # high-order metric stencils.
    State = Tuple{Int,NTuple{3,Int},NTuple{3,Int},NTuple{3,Float64},Int}
    queue = State[(bid, index, dims, (0.0, 0.0, 0.0), 0)]
    visited = Set{Tuple{Int,NTuple{3,Int},NTuple{3,Float64}}}()
    candidates = Tuple{Int,NTuple{3,Int},NTuple{3,Float64}}[]
    default_bc = isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
        BC_ISOTHERMAL_WALL : Int32(3)

    while !isempty(queue)
        current_bid, current_index, current_dims, shift, depth = popfirst!(queue)
        state_key = (current_bid, current_index, shift)
        state_key in visited && continue
        push!(visited, state_key)
        depth <= max_steps || continue

        inside = all(
            1 <= current_index[axis] <= current_dims[axis] + 1
            for axis in 1:3
        )
        if inside
            push!(candidates, (current_bid, current_index, shift))
        end

        # Explore every topological face that is either crossed by this node
        # or contains it on its boundary.  The latter is what makes a
        # one-direction ghost on an inter-block face corner-independent.
        face_ids = Int[]
        for axis in 1:3
            value = current_index[axis]
            side = value < 1 ? -1 : value > current_dims[axis] + 1 ? 1 : 0
            if side != 0
                push!(face_ids, _topology_face_id(axis, side))
            elseif value == 1
                fid = _topology_face_id(axis, -1)
                bc = get(face_bc, (current_bid, fid), default_bc)
                (_topology_interblock_bc(bc) || _topology_periodic_bc(bc)) &&
                    push!(face_ids, fid)
            elseif value == current_dims[axis] + 1
                fid = _topology_face_id(axis, 1)
                bc = get(face_bc, (current_bid, fid), default_bc)
                (_topology_interblock_bc(bc) || _topology_periodic_bc(bc)) &&
                    push!(face_ids, fid)
            end
        end

        for fid in face_ids
            axis = _face_normal_axis(fid)
            side = isodd(fid) ? -1 : 1
            value = current_index[axis]
            outside = value < 1 || value > current_dims[axis] + 1
            boundary = value == 1 || value == current_dims[axis] + 1
            outside || boundary || continue

            bc = get(face_bc, (current_bid, fid), default_bc)
            if _topology_periodic_bc(bc)
                outside || continue
                coords = _ghost_mesh_coords(mesh_cache, current_bid)
                coords === nothing && return nothing
                shift_step = _periodic_node_shift(
                    coords, current_index, axis, side, current_dims,
                )
                wrapped = collect(current_index)
                wrapped[axis] += side < 0 ?
                    current_dims[axis] : -current_dims[axis]
                next_shift = (
                    shift[1] + shift_step[1],
                    shift[2] + shift_step[2],
                    shift[3] + shift_step[3],
                )
                push!(queue, (
                    current_bid, Tuple(wrapped), current_dims,
                    next_shift, depth + 1,
                ))
                continue
            end

            _topology_interblock_bc(bc) || continue
            haskey(connectivity, (current_bid, fid)) || throw(ArgumentError(
                "missing connectivity at topological ghost face " *
                "($current_bid,$fid)",
            ))
            conn = connectivity[(current_bid, fid)]
            nb_bid = conn.src_b
            nb_fid = conn.src_f
            nb_coords = _ghost_mesh_coords(mesh_cache, nb_bid)
            nb_coords === nothing && throw(ArgumentError(
                "missing coordinates for neighbor block $nb_bid",
            ))
            nb_dims = ntuple(axis -> size(nb_coords[axis], axis) - 1, 3)
            transform = _topological_connection_transform(fid, conn)
            destination_frame = structured_face_frame(fid)
            source_index = zeros(Int, 3)
            ghost_layer = if outside
                side < 0 ? 1 - value : value - current_dims[axis] - 1
            else
                0
            end
            source_normal_axis = structured_face_frame(nb_fid).normal_axis
            assigned_normal = false

            for destination_axis in 1:3
                source_value = transform.source_for_destination[destination_axis]
                source_axis = abs(source_value)
                if destination_axis == destination_frame.normal_axis
                    source_axis == source_normal_axis && (assigned_normal = true)
                    source_index[source_axis] = isodd(nb_fid) ?
                        ghost_layer + 1 : nb_dims[source_axis] + 1 - ghost_layer
                else
                    tangential_value = current_index[destination_axis]
                    source_index[source_axis] = source_value < 0 ?
                        nb_dims[source_axis] + 2 - tangential_value :
                        tangential_value
                end
            end
            assigned_normal || throw(DimensionMismatch(
                "invalid normal mapping at ($current_bid,$fid)",
            ))
            image_shift = conn.image_translation
            next_shift = (
                shift[1] + image_shift[1],
                shift[2] + image_shift[2],
                shift[3] + image_shift[3],
            )
            push!(queue, (
                nb_bid, Tuple(source_index), nb_dims,
                next_shift, depth + 1,
            ))
        end
    end

    isempty(candidates) && return nothing
    sort!(candidates, by = candidate -> (
        candidate[1], candidate[2][1], candidate[2][2], candidate[2][3],
        candidate[3][1], candidate[3][2], candidate[3][3],
    ))
    owner_bid, source, owner_shift = first(candidates)
    coords = _ghost_mesh_coords(mesh_cache, owner_bid)
    coords === nothing && return nothing
    return (
        coords[1][source...] + owner_shift[1],
        coords[2][source...] + owner_shift[2],
        coords[3][source...] + owner_shift[3],
    )
end

function _fill_topological_edge_corner_ghosts!(
    x, y, z, Nx, Ny, Nz, NG, face_bc, bid, connectivity;
    cell_offsets::NTuple{3,Int}=(0, 0, 0),
    block_dims::NTuple{3,Int}=(Nx, Ny, Nz),
    mesh_cache=nothing,
)
    local_dims = (Nx, Ny, Nz)
    singularity_edges = structured_metric_singularity_edges(
        bid, face_bc, connectivity,
    )
    for k in axes(x, 3), j in axes(x, 2), i in axes(x, 1)
        local_index = (i - NG, j - NG, k - NG)
        ghost_count = count(
            axis -> local_index[axis] < 1 ||
                    local_index[axis] > local_dims[axis] + 1,
            1:3,
        )
        # A node on an inter-block face can still be a *one-direction* ghost:
        # its second coordinate may be exactly on another block boundary
        # (for example, the z- ghost line on block 0's y- interface).  The
        # old ghost_count >= 2 guard left these face-edge nodes to the
        # single-face fill, so the two blocks constructed different
        # high-order tangential continuations.  Resolve such nodes through
        # the same connectivity traversal as true edge/corner ghosts.
        ghost_count == 0 && continue

        global_index = ntuple(
            axis -> local_index[axis] + cell_offsets[axis], 3,
        )
        global_sides = ntuple(
            axis -> global_index[axis] < 1 ? -1 :
                    (global_index[axis] > block_dims[axis] + 1 ? 1 : 0),
            3,
        )

        # Rank-internal edge/corner coordinates can be copied exactly from the
        # owning block mesh.  This avoids rebuilding a coupled mapping from a
        # local product formula merely because a rank cut crosses the edge.
        if all(side == 0 for side in global_sides)
            coords = _ghost_mesh_coords(mesh_cache, bid)
            if coords !== nothing && all(
                1 <= global_index[axis] <= block_dims[axis] + 1 for axis in 1:3
            )
                x[i,j,k] = coords[1][global_index...]
                y[i,j,k] = coords[2][global_index...]
                z[i,j,k] = coords[3][global_index...]
            end
            continue
        end

        face_ids = Int[]
        for axis in 1:3
            side = global_sides[axis]
            if side != 0
                push!(face_ids, _topology_face_id(axis, side))
            elseif global_index[axis] == 1
                fid = _topology_face_id(axis, -1)
                (_topology_interblock_bc(get(face_bc, (bid, fid),
                    isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
                    BC_ISOTHERMAL_WALL : Int32(3))) ||
                 _topology_periodic_bc(get(face_bc, (bid, fid),
                    isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
                    BC_ISOTHERMAL_WALL : Int32(3)))) && push!(face_ids, fid)
            elseif global_index[axis] == block_dims[axis] + 1
                fid = _topology_face_id(axis, 1)
                (_topology_interblock_bc(get(face_bc, (bid, fid),
                    isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
                    BC_ISOTHERMAL_WALL : Int32(3))) ||
                 _topology_periodic_bc(get(face_bc, (bid, fid),
                    isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
                    BC_ISOTHERMAL_WALL : Int32(3)))) && push!(face_ids, fid)
            end
        end
        bcs = map(fid -> get(face_bc, (bid, fid),
                              isdefined(@__MODULE__, :BC_ISOTHERMAL_WALL) ?
                              BC_ISOTHERMAL_WALL : Int32(3)), face_ids)
        all(_topology_interblock_bc(bc) || _topology_periodic_bc(bc)
            for bc in bcs) || continue
        if !any(_topology_interblock_bc(bc) for bc in bcs)
            coords = _ghost_mesh_coords(mesh_cache, bid)
            coords === nothing && throw(ArgumentError("periodic coordinate halo requires the full mesh for block $bid"))
            x[i,j,k], y[i,j,k], z[i,j,k] =
                _periodic_coordinate_value(coords, global_index, block_dims)
            continue
        end

        # A three-block edge has no single smooth tensor-product continuation:
        # traversing either incident face reaches a different valid interior
        # point. Keep the rotation-covariant product extension here and repair
        # the shared SCMM edge geometry from physical endpoints below.
        any(eachindex(singularity_edges)) do edge
            singularity_edges[edge] || return false
            face_a, face_b = STRUCTURED_BLOCK_EDGE_FACE_PAIRS[edge]
            return face_a in face_ids && face_b in face_ids
        end && continue

        resolved = _resolve_topological_node(
            bid, global_index, block_dims, face_bc, connectivity, mesh_cache,
        )
        resolved === nothing && continue
        x[i,j,k], y[i,j,k], z[i,j,k] = resolved
    end
    return nothing
end

