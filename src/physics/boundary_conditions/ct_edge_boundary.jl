# Physical boundary conditions for edge electromotive forces.

# A stationary perfectly conducting wall has zero tangential electric field.
# Zeroing the two edge families embedded in that wall preserves its normal
# magnetic flux exactly under the discrete Stokes update.
function ct_conducting_wall_edge_emf_kernel!(
    Ex_edge, Ey_edge, Ez_edge, direction, side, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if direction == Int32(1)
        wall_i = side == Int32(0) ? Int32(1) : nxp + Int32(1)
        if i == wall_i && j <= nyp && k <= nzp + Int32(1)
            @inbounds Ey_edge[i,j,k] = zero(FT)
        end
        if i == wall_i && j <= nyp + Int32(1) && k <= nzp
            @inbounds Ez_edge[i,j,k] = zero(FT)
        end
    elseif direction == Int32(2)
        wall_j = side == Int32(0) ? Int32(1) : nyp + Int32(1)
        if i <= nxp && j == wall_j && k <= nzp + Int32(1)
            @inbounds Ex_edge[i,j,k] = zero(FT)
        end
        if i <= nxp + Int32(1) && j == wall_j && k <= nzp
            @inbounds Ez_edge[i,j,k] = zero(FT)
        end
    else
        wall_k = side == Int32(0) ? Int32(1) : nzp + Int32(1)
        if i <= nxp && j <= nyp + Int32(1) && k == wall_k
            @inbounds Ex_edge[i,j,k] = zero(FT)
        end
        if i <= nxp + Int32(1) && j <= nyp && k == wall_k
            @inbounds Ey_edge[i,j,k] = zero(FT)
        end
    end
    return
end

# The Mishra inlet and dielectric wall share one logical x face.  This kernel
# implements the legacy *conducting-wall* variant by zeroing tangential EMF
# only outside the circular inlet aperture.  A paper-style dielectric wall
# with zero-gradient B bypasses this kernel in ct_enforce_physical_edge_emf!.
function ct_axis_inlet_dielectric_edge_emf_kernel!(
    Ey_edge, Ez_edge, y, z, side, inlet_radius, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    wall_i = side == Int32(0) ? Int32(1) : nxp + Int32(1)
    i == wall_i || return

    ng = Int32(NG)
    si, sj, sk = i + ng, j + ng, k + ng
    half = FT(0.5)
    radius2_limit = inlet_radius * inlet_radius

    if j <= nyp && k <= nzp + Int32(1)
        @inbounds begin
            ymid = half * (y[si,sj,sk] + y[si,sj+Int32(1),sk])
            zmid = half * (z[si,sj,sk] + z[si,sj+Int32(1),sk])
            if ymid*ymid + zmid*zmid > radius2_limit
                Ey_edge[i,j,k] = zero(FT)
            end
        end
    end
    if j <= nyp + Int32(1) && k <= nzp
        @inbounds begin
            ymid = half * (y[si,sj,sk] + y[si,sj,sk+Int32(1)])
            zmid = half * (z[si,sj,sk] + z[si,sj,sk+Int32(1)])
            if ymid*ymid + zmid*zmid > radius2_limit
                Ez_edge[i,j,k] = zero(FT)
            end
        end
    end
    return
end

@inline function ct_is_conducting_wall_bc(bc)
    return bc == Int(BC_MHD_WALL) ||
           bc == Int(BC_ISOTHERMAL_WALL) ||
           bc == Int(BC_ADIABATIC_WALL) ||
           bc == Int(BC_SLIP_WALL) ||
           bc == Int(BC_SYMMETRY) ||
           bc == Int(BC_DIFFROT_WALL)
end

function ct_enforce_physical_edge_emf!(
    b, bid, face_bc, bc_params=nothing;
    rank_coords=(b.rx, b.ry, b.rz), rank_dims=nothing,
)
    nb = (
        cld(b.Nx + 1, nthreads[1]),
        cld(b.Ny + 1, nthreads[2]),
        cld(b.Nz + 1, nthreads[3]),
    )
    for fid in 1:6
        bc = get(face_bc, (bid, fid), Int(BC_INTERBLOCK))
        direction = Int32((fid + 1) ÷ 2)
        side = Int32(isodd(fid) ? 0 : 1)
        if rank_dims !== nothing
            owns_rank_face = isodd(fid) ?
                rank_coords[direction] == 0 :
                rank_coords[direction] == rank_dims[direction] - 1
            owns_rank_face || continue
        end
        if ct_is_conducting_wall_bc(bc)
            @gpu_launch threads=nthreads blocks=nb ct_conducting_wall_edge_emf_kernel!(
                b.Ex_edge, b.Ey_edge, b.Ez_edge,
                direction, side, Int32(b.Nx), Int32(b.Ny), Int32(b.Nz))
        elseif bc == Int(BC_MHD_AXIS_INLET_DIELECTRIC) &&
               CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF
            direction == Int32(1) || throw(ArgumentError(
                "BC_MHD_AXIS_INLET_DIELECTRIC must be on an x face",
            ))
            bc_params === nothing && throw(ArgumentError(
                "BC_MHD_AXIS_INLET_DIELECTRIC requires boundary parameters",
            ))
            params = bc_params[(bid, fid)]
            @gpu_launch threads=nthreads blocks=nb ct_axis_inlet_dielectric_edge_emf_kernel!(
                b.Ey_edge, b.Ez_edge, b.y, b.z, side,
                FT(params[BCP_MN_RIN]), Int32(b.Nx), Int32(b.Ny), Int32(b.Nz))
        end
    end
    return nothing
end
