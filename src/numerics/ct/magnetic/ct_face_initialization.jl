# Initialize oriented magnetic face fluxes.

# ═══════════════════════════════════════════════════════════════════════
# Initialize a discretely divergence-free magnetic face state.
# ═══════════════════════════════════════════════════════════════════════
# Metric-aware CT state:
#   face arrays: oriented magnetic flux Phi_B = (B dot n) A
#   edge arrays: oriented line EMF = integral(E dot dl)
#   update: discrete Stokes theorem, so div(curl)=0 topologically
# ═══════════════════════════════════════════════════════════════════════

# ─── CT: Initialize oriented face magnetic flux from cell B ───
if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "state", "mhd_units.jl"))
end
if !@isdefined(STRUCTURED_FACE_QUADRATURE_LOADED)
    include(joinpath(@__DIR__, "..", "..", "operators", "structured_face_quadrature.jl"))
end

# Standalone unit-test harnesses may include this file without loading the full
# equation configuration. Preserve the historical conducting closure there.
if !@isdefined(CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF)
    const CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF::Bool = true
end

function ct_init_face_b_kernel!(
    Bx_face, By_face, Bz_face, Q,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    nxp, nyp, nzp, physical_face_mask,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    # Bx_face: i=1..nxp+1 (x faces), j=1..nyp (cell centers), k=1..nzp
    # By_face: i=1..nxp (cell centers), j=1..nyp+1 (y faces), k=1..nzp
    # Bz_face: i=1..nxp, j=1..nyp, k=1..nzp+1 (z faces)
    if i >= Int32(1) && i <= nxp + Int32(1) && j >= Int32(1) && j <= nyp + Int32(1) && k >= Int32(1) && k <= nzp + Int32(1)
        ii = i + NG; jj = j + NG; kk = k + NG
        # Despite their legacy names, face arrays store Phi_B = (B dot n) A.
        if i <= nxp + Int32(1) && j <= nyp && k <= nzp
            @inbounds begin
                left_i = ii - Int32(1)
                right_i = ii
                if i == Int32(1) &&
                   (physical_face_mask & Int32(0x01)) != Int32(0)
                    left_i = right_i
                elseif i == nxp + Int32(1) &&
                       (physical_face_mask & Int32(0x02)) != Int32(0)
                    right_i = left_i
                end
                bx = FT(0.5) * (Q[right_i, jj, kk, QBX] + Q[left_i, jj, kk, QBX])
                by = FT(0.5) * (Q[right_i, jj, kk, QBY] + Q[left_i, jj, kk, QBY])
                bz = FT(0.5) * (Q[right_i, jj, kk, QBZ] + Q[left_i, jj, kk, QBZ])
                Bx_face[ii, jj, kk] = Areai[ii, jj, kk] *
                    (bx*nxi[ii, jj, kk] + by*nyi[ii, jj, kk] + bz*nzi[ii, jj, kk])
            end
        end
        if i <= nxp && j <= nyp + Int32(1) && k <= nzp
            @inbounds begin
                left_j = jj - Int32(1)
                right_j = jj
                if j == Int32(1) &&
                   (physical_face_mask & Int32(0x04)) != Int32(0)
                    left_j = right_j
                elseif j == nyp + Int32(1) &&
                       (physical_face_mask & Int32(0x08)) != Int32(0)
                    right_j = left_j
                end
                bx = FT(0.5) * (Q[ii, right_j, kk, QBX] + Q[ii, left_j, kk, QBX])
                by = FT(0.5) * (Q[ii, right_j, kk, QBY] + Q[ii, left_j, kk, QBY])
                bz = FT(0.5) * (Q[ii, right_j, kk, QBZ] + Q[ii, left_j, kk, QBZ])
                By_face[ii, jj, kk] = Areaj[ii, jj, kk] *
                    (bx*nxj[ii, jj, kk] + by*nyj[ii, jj, kk] + bz*nzj[ii, jj, kk])
            end
        end
        if i <= nxp && j <= nyp && k <= nzp + Int32(1)
            @inbounds begin
                left_k = kk - Int32(1)
                right_k = kk
                if k == Int32(1) &&
                   (physical_face_mask & Int32(0x10)) != Int32(0)
                    left_k = right_k
                elseif k == nzp + Int32(1) &&
                       (physical_face_mask & Int32(0x20)) != Int32(0)
                    right_k = left_k
                end
                bx = FT(0.5) * (Q[ii, jj, right_k, QBX] + Q[ii, jj, left_k, QBX])
                by = FT(0.5) * (Q[ii, jj, right_k, QBY] + Q[ii, jj, left_k, QBY])
                bz = FT(0.5) * (Q[ii, jj, right_k, QBZ] + Q[ii, jj, left_k, QBZ])
                Bz_face[ii, jj, kk] = Areak[ii, jj, kk] *
                    (bx*nxk[ii, jj, kk] + by*nyk[ii, jj, kk] + bz*nzk[ii, jj, kk])
            end
        end
    end
    return
end

function ct_init_face_b!(
    b, nxp, nyp, nzp; physical_face_mask::Integer=0,
)
    # Launch over the union of all face ranges: (nxp+1) x (nyp+1) x (nzp+1)
    nb = (cld(nxp + 1 + 2*NG, nthreads[1]), cld(nyp + 1 + 2*NG, nthreads[2]), cld(nzp + 1 + 2*NG, nthreads[3]))
    @gpu_launch threads=nthreads blocks=nb ct_init_face_b_kernel!(
        b.Bx_face, b.By_face, b.Bz_face, b.Q,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        Int32(nxp), Int32(nyp), Int32(nzp), Int32(physical_face_mask))
end

@inline _ct_initial_host_coordinate(array::Array) = array
@inline _ct_initial_host_coordinate(array) = Array(array)

function ct_initial_coordinate_arrays(b, coordinates=nothing)
    source = coordinates === nothing ? b : coordinates
    all(name -> hasproperty(source, name), (:x, :y, :z)) ||
        throw(ArgumentError(
            "CT initial coordinates must provide x, y and z node arrays",
        ))
    return (
        _ct_initial_host_coordinate(getproperty(source, :x)),
        _ct_initial_host_coordinate(getproperty(source, :y)),
        _ct_initial_host_coordinate(getproperty(source, :z)),
    )
end

function ct_initial_edge_line_integrals_from_vector_potential!(
    b, vector_potential;
    time=zero(FT), junction_edge_mask::Integer=0,
    coordinates=nothing, junction_fallback::Bool=true,
)
    x, y, z = ct_initial_coordinate_arrays(b, coordinates)
    size(x) == size(y) == size(z) || throw(DimensionMismatch(
        "CT node-coordinate arrays must have identical sizes",
    ))
    singularity_edges = junction_fallback ?
        structured_metric_singularity_edges_from_mask(junction_edge_mask) :
        nothing
    edge_x, edge_y, edge_z = structured_scmm_edge_line_integrals(
        vector_potential, x, y, z;
        time=FT(time), singularity_edges=singularity_edges,
        physical_dims=(b.Nx, b.Ny, b.Nz), ng=NG,
    )
    copyto!(
        b.Ex_edge,
        GPUArray(Array(@view(
            edge_x[
                NG+1:NG+b.Nx,
                NG+1:NG+b.Ny+1,
                NG+1:NG+b.Nz+1,
            ]
        ))),
    )
    copyto!(
        b.Ey_edge,
        GPUArray(Array(@view(
            edge_y[
                NG+1:NG+b.Nx+1,
                NG+1:NG+b.Ny,
                NG+1:NG+b.Nz+1,
            ]
        ))),
    )
    copyto!(
        b.Ez_edge,
        GPUArray(Array(@view(
            edge_z[
                NG+1:NG+b.Nx+1,
                NG+1:NG+b.Ny+1,
                NG+1:NG+b.Nz,
            ]
        ))),
    )
    return nothing
end


function ct_face_flux_from_edge_integrals_kernel!(
    Bx_face, By_face, Bz_face, Ex_edge, Ey_edge, Ez_edge,
    nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ii, jj, kk = i + NG, j + NG, k + NG
    if i <= nxp + Int32(1) && j <= nyp && k <= nzp
        @inbounds Bx_face[ii,jj,kk] =
            Ey_edge[i,j,k] + Ez_edge[i,j+Int32(1),k] -
            Ey_edge[i,j,k+Int32(1)] - Ez_edge[i,j,k]
    end
    if i <= nxp && j <= nyp + Int32(1) && k <= nzp
        @inbounds By_face[ii,jj,kk] =
            Ez_edge[i,j,k] + Ex_edge[i,j,k+Int32(1)] -
            Ez_edge[i+Int32(1),j,k] - Ex_edge[i,j,k]
    end
    if i <= nxp && j <= nyp && k <= nzp + Int32(1)
        @inbounds Bz_face[ii,jj,kk] =
            Ex_edge[i,j,k] + Ey_edge[i+Int32(1),j,k] -
            Ex_edge[i,j+Int32(1),k] - Ey_edge[i,j,k]
    end
    return nothing
end

function ct_face_flux_from_edge_integrals!(b, nxp=b.Nx, nyp=b.Ny, nzp=b.Nz)
    nb = (
        cld(nxp + 1, nthreads[1]),
        cld(nyp + 1, nthreads[2]),
        cld(nzp + 1, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb ct_face_flux_from_edge_integrals_kernel!(
        b.Bx_face, b.By_face, b.Bz_face,
        b.Ex_edge, b.Ey_edge, b.Ez_edge,
        Int32(nxp), Int32(nyp), Int32(nzp),
    )
    return nothing
end

function ct_initial_face_flux_from_vector_potential!(
    b, vector_potential;
    time=zero(FT), junction_edge_mask::Integer=0,
    coordinates=nothing, junction_fallback::Bool=true,
)
    ct_initial_edge_line_integrals_from_vector_potential!(
        b, vector_potential;
        time=time, junction_edge_mask=junction_edge_mask,
        coordinates=coordinates, junction_fallback=junction_fallback,
    )
    ct_face_flux_from_edge_integrals!(b)
    return nothing
end

function ct_initial_face_flux_arrays(b)
    i_cells = NG+1:NG+b.Nx
    j_cells = NG+1:NG+b.Ny
    k_cells = NG+1:NG+b.Nz
    return (
        Array(@view(b.Bx_face[NG+1:NG+b.Nx+1, j_cells, k_cells])),
        Array(@view(b.By_face[i_cells, NG+1:NG+b.Ny+1, k_cells])),
        Array(@view(b.Bz_face[i_cells, j_cells, NG+1:NG+b.Nz+1])),
    )
end

function ct_initial_relative_face_divergence(b)
    phi_x, phi_y, phi_z = ct_initial_face_flux_arrays(b)
    return ct_relative_face_divergence(phi_x, phi_y, phi_z)
end

function ct_project_initial_face_b!(b, periodic; tolerance)
    phi_x, phi_y, phi_z = ct_initial_face_flux_arrays(b)
    result = ct_project_face_flux_divergence!(
        phi_x, phi_y, phi_z;
        periodic=periodic, tolerance=tolerance,
    )
    i_cells = NG+1:NG+b.Nx
    j_cells = NG+1:NG+b.Ny
    k_cells = NG+1:NG+b.Nz
    copyto!(
        @view(b.Bx_face[NG+1:NG+b.Nx+1, j_cells, k_cells]),
        GPUArray(phi_x),
    )
    copyto!(
        @view(b.By_face[i_cells, NG+1:NG+b.Ny+1, k_cells]),
        GPUArray(phi_y),
    )
    copyto!(
        @view(b.Bz_face[i_cells, j_cells, NG+1:NG+b.Nz+1]),
        GPUArray(phi_z),
    )
    return result
end
