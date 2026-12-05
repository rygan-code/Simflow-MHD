# Initialize and close CT cell-average total and internal energies at startup and during evolution.

function ct_rebuild_isothermal_carrier_kernel!(U, Q, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp; return; end
    ii = i + NG; jj = j + NG; kk = k + NG

    @inbounds begin
        rho = U[ii,jj,kk,1]
        momentum_x = U[ii,jj,kk,2]
        momentum_y = U[ii,jj,kk,3]
        momentum_z = U[ii,jj,kk,4]
        magnetic_x = Q[ii,jj,kk,QBX]
        magnetic_y = Q[ii,jj,kk,QBY]
        magnetic_z = Q[ii,jj,kk,QBZ]
        valid = isfinite(rho) && rho > zero(FT) &&
                isfinite(momentum_x) && isfinite(momentum_y) &&
                isfinite(momentum_z) && isfinite(magnetic_x) &&
                isfinite(magnetic_y) && isfinite(magnetic_z)
        if valid
            U[ii,jj,kk,5] = mhd_isothermal_carrier_density(
                rho, momentum_x, momentum_y, momentum_z,
                magnetic_x, magnetic_y, magnetic_z,
            )
        end
    end
    return
end

function ct_rebuild_isothermal_carrier!(b, nxp, nyp, nzp)
    nb = (
        cld(nxp, nthreads[1]), cld(nyp, nthreads[2]),
        cld(nzp, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb ct_rebuild_isothermal_carrier_kernel!(
        b.U, b.Q, Int32(nxp), Int32(nyp), Int32(nzp))
    return nothing
end

# The initial face-B bootstrap can replace the cell-centered magnetic field
# with a metric-consistent reconstruction.  For adiabatic MHD, close U[5]
# once at initialization so the prescribed initial pressure is retained.  This
# is deliberately separate from RK-stage CT updates, where U[5] is conserved.
function ct_reconcile_initial_energy_kernel!(U, Q, nxp, nyp, nzp, gamma)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii = i + NG
    jj = j + NG
    kk = k + NG

    @inbounds begin
        rho = U[ii, jj, kk, 1]
        momentum_x = U[ii, jj, kk, 2]
        momentum_y = U[ii, jj, kk, 3]
        momentum_z = U[ii, jj, kk, 4]
        pressure = Q[ii, jj, kk, 5]
        magnetic_x = Q[ii, jj, kk, QBX]
        magnetic_y = Q[ii, jj, kk, QBY]
        magnetic_z = Q[ii, jj, kk, QBZ]
        valid = isfinite(rho) && rho > zero(FT) &&
                isfinite(momentum_x) && isfinite(momentum_y) &&
                isfinite(momentum_z) && isfinite(pressure) &&
                pressure > zero(FT) && isfinite(magnetic_x) &&
                isfinite(magnetic_y) && isfinite(magnetic_z)
        if valid
            inverse_rho = one(FT) / rho
            U[ii, jj, kk, 5] = mhd_energy_density_from_primitive(
                rho,
                momentum_x * inverse_rho,
                momentum_y * inverse_rho,
                momentum_z * inverse_rho,
                pressure,
                magnetic_x, magnetic_y, magnetic_z, gamma,
            )
        end
    end
    return
end

function ct_reconcile_initial_energy_point6_kernel!(
    U, Q, n1, n2, n3, gamma,
)
    i_local = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j_local = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k_local = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i_local > n1 || j_local > n2 || k_local > n3
        return
    end

    # POINT6 reconstruction at the first/last real cell consumes two inner
    # ghost averages.  Populate exactly the closed stencil [3,N-2]; the two
    # outermost storage layers are never inputs to the active POINT6 operator.
    i = i_local + Int32(2)
    j = j_local + Int32(2)
    k = k_local + Int32(2)
    @inbounds U[i,j,k,5] = ct_point6_primitive_energy_to_average(
        Q, i, j, k, gamma,
    )
    return
end

function ct_point6_energy_closure_residual_kernel!(
    residual, U, Q, inverse_volume, n1, n2, n3, gamma,
    diagonal=nothing,
)
    i_local = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j_local = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k_local = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i_local > n1 || j_local > n2 || k_local > n3
        return
    end
    i = i_local + Int32(2)
    j = j_local + Int32(2)
    k = k_local + Int32(2)
    hydro, _, _, _, x_coefficients, y_coefficients, z_coefficients, _ =
        _ct_conservative_average_to_point_adaptive_details(
            U,inverse_volume,i,j,k,
        )
    rho = hydro[1]
    kinetic = FT(0.5)*(
        hydro[2]^2 + hydro[3]^2 + hydro[4]^2
    )/rho
    @inbounds magnetic = FT(0.5)*INV_MU0_SI*(
        Q[i,j,k,QBX]^2 + Q[i,j,k,QBY]^2 + Q[i,j,k,QBZ]^2
    )
    @inbounds target_energy = Q[i,j,k,5]/(gamma-one(FT)) +
        kinetic + magnetic
    @inbounds begin
        residual[i,j,k] = target_energy-hydro[5]
        if diagonal !== nothing
            diagonal[i,j,k] = _ct_point6_energy_center_coefficient(
                inverse_volume,i,j,k,
                x_coefficients,y_coefficients,z_coefficients,
            )
        end
    end
    return
end

@inline function _ct_point6_energy_center_coefficient(
    inverse_volume, i, j, k,
    x_coefficients::SVector{5,T}, y_coefficients::SVector{5,T},
    z_coefficients::SVector{5,T},
) where {T}
    jacobian_point = zero(T)
    homogeneous = _ct_point6_homogeneous_axes()
    for x_index in 1:5
        homogeneous[1] && x_index != 3 && continue
        ii = i+x_index-3
        weight_x = homogeneous[1] ? one(T) : x_coefficients[x_index]
        for y_index in 1:5
            homogeneous[2] && y_index != 3 && continue
            jj = j+y_index-3
            weight_y = homogeneous[2] ? one(T) : y_coefficients[y_index]
            for z_index in 1:5
                homogeneous[3] && z_index != 3 && continue
                kk = k+z_index-3
                weight_z = homogeneous[3] ? one(T) : z_coefficients[z_index]
                @inbounds jacobian_point +=
                    weight_x*weight_y*weight_z/inverse_volume[ii,jj,kk]
            end
        end
    end
    center_weight = (homogeneous[1] ? one(T) : x_coefficients[3])*
                    (homogeneous[2] ? one(T) : y_coefficients[3])*
                    (homogeneous[3] ? one(T) : z_coefficients[3])
    @inbounds center_jacobian = one(T)/inverse_volume[i,j,k]
    return center_weight*center_jacobian/jacobian_point
end

@inline function _ct_point6_energy_center_coefficient(
    inverse_volume, i, j, k,
)
    T = eltype(inverse_volume)
    homogeneous = _ct_point6_homogeneous_axes()
    fixed = _ct_point6_fixed_coefficients(T)
    identity = _ct_point6_identity_coefficients(T)
    return _ct_point6_energy_center_coefficient(
        inverse_volume,i,j,k,
        homogeneous[1] ? identity : fixed,
        homogeneous[2] ? identity : fixed,
        homogeneous[3] ? identity : fixed,
    )
end

function ct_point6_energy_closure_update_kernel!(
    U, residual, inverse_volume, n1, n2, n3, diagonal_cache=nothing,
    nxp::Int32=Int32(0), nyp::Int32=Int32(0), nzp::Int32=Int32(0),
    comm_faces::NTuple{6,Bool}=(false,false,false,false,false,false),
)
    i_local = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j_local = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k_local = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i_local > n1 || j_local > n2 || k_local > n3
        return
    end
    i = i_local + Int32(2)
    j = j_local + Int32(2)
    k = k_local + Int32(2)
    ((comm_faces[1] && i <= Int32(NG)) || (comm_faces[2] && i > nxp+Int32(NG)) || (comm_faces[3] && j <= Int32(NG)) || (comm_faces[4] && j > nyp+Int32(NG)) || (comm_faces[5] && k <= Int32(NG)) || (comm_faces[6] && k > nzp+Int32(NG))) && return
    diagonal = diagonal_cache === nothing ?
        _ct_point6_energy_center_coefficient(inverse_volume,i,j,k) :
        @inbounds(diagonal_cache[i,j,k])
    # This bootstrap converts the sampled *total* magnetic energy in U5 into
    # the finite-volume representation whose POINT6 deconvolution matches Q.
    # E_pert is an independently assembled split carrier and must not receive
    # this frozen-background quadrature correction.
    @inbounds U[i,j,k,5] += residual[i,j,k]/diagonal
    return
end

@inline function _ct_point6_physical_ghost(
    i,j,k,nxp,nyp,nzp,physical_faces,
)
    ng = Int32(NG)
    return (physical_faces[1] && i <= ng) ||
           (physical_faces[2] && i > nxp+ng) ||
           (physical_faces[3] && j <= ng) ||
           (physical_faces[4] && j > nyp+ng) ||
           (physical_faces[5] && k <= ng) ||
           (physical_faces[6] && k > nzp+ng)
end

function ct_point6_physical_energy_closure_update_kernel!(
    U,residual,inverse_volume,n1,n2,n3,
    nxp,nyp,nzp,physical_faces,diagonal_cache=nothing, comm_faces=(false,false,false,false,false,false),
)
    i_local = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    _ct_point6_physical_ghost(
        i,j,k,nxp,nyp,nzp,physical_faces,
    ) || return
    ((comm_faces[1] && i <= Int32(NG)) || (comm_faces[2] && i > nxp+Int32(NG)) || (comm_faces[3] && j <= Int32(NG)) || (comm_faces[4] && j > nyp+Int32(NG)) || (comm_faces[5] && k <= Int32(NG)) || (comm_faces[6] && k > nzp+Int32(NG))) && return
    diagonal = diagonal_cache === nothing ?
        _ct_point6_energy_center_coefficient(inverse_volume,i,j,k) :
        @inbounds(diagonal_cache[i,j,k])
    @inbounds U[i,j,k,5] += residual[i,j,k]/diagonal
    return
end

function ct_bootstrap_initial_energy!(b, nxp, nyp, nzp, gamma)
    nb = (
        cld(nxp, nthreads[1]),
        cld(nyp, nthreads[2]),
        cld(nzp, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb ct_reconcile_initial_energy_kernel!(
        b.U, b.Q, Int32(nxp), Int32(nyp), Int32(nzp), FT(gamma),
    )
    return nothing
end

function ct_bootstrap_point6_energy_averages!(
    b, nxp, nyp, nzp, gamma; iterations::Integer=24,
)
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return nothing
    end
    FT(gamma) <= one(FT) && return nothing
    iterations >= 1 || throw(ArgumentError(
        "POINT6 energy closure requires at least one iteration",
    ))
    point6_extent = (
        nxp + 2NG - 4, nyp + 2NG - 4, nzp + 2NG - 4,
    )
    nb = ntuple(
        axis -> cld(point6_extent[axis], nthreads[axis]), Val(3),
    )
    extent32 = Int32.(point6_extent)
    @gpu_launch threads=nthreads blocks=nb ct_reconcile_initial_energy_point6_kernel!(
        b.U, b.Q, extent32..., FT(gamma),
    )
    residual = similar(b.Vol)
    diagonal = similar(b.Vol)
    for _ in 1:iterations
        @gpu_launch threads=nthreads blocks=nb ct_point6_energy_closure_residual_kernel!(
            residual,b.U,b.Q,b.Vol,extent32...,FT(gamma),diagonal,
        )
        @gpu_launch threads=nthreads blocks=nb ct_point6_energy_closure_update_kernel!(
            b.U,residual,b.Vol,extent32...,diagonal,
        )
    end
    return nothing
end

function ct_reconcile_internal_point6_kernel!(
    internal_average, Q, n1, n2, n3, gamma,
)
    i_local = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    @inbounds internal_average[i,j,k] =
        ct_point6_primitive_internal_to_average(Q,i,j,k,gamma)
    return
end

function ct_point6_internal_closure_residual_kernel!(
    residual, internal_average, Q, inverse_volume,
    n1, n2, n3, gamma,
)
    i_local = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    point_internal = ct_scalar_average_to_point6(
        internal_average,inverse_volume,i,j,k,
    )
    @inbounds target_internal = Q[i,j,k,5]/(gamma-one(FT))
    @inbounds residual[i,j,k] = target_internal-point_internal
    return
end

function ct_point6_scalar_closure_update_kernel!(
    scalar_average, residual, inverse_volume, n1, n2, n3,
)
    i_local = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    diagonal = _ct_point6_energy_center_coefficient(
        inverse_volume,i,j,k,
    )
    @inbounds scalar_average[i,j,k] += residual[i,j,k]/diagonal
    return
end

@inline function ct_point6_select_internal_average(
    high_order_average::T, point_pressure::T, gamma::T,
    minimum_pressure::T,
) where {T}
    required_internal = minimum_pressure/(gamma-one(T))
    if isfinite(high_order_average) && high_order_average > zero(T) &&
       high_order_average >= required_internal
        return high_order_average, false
    end
    point_internal = point_pressure/(gamma-one(T))
    if isfinite(point_internal) && point_internal > zero(T) &&
       point_internal >= required_internal
        # Midpoint quadrature is the positive low-order member of the
        # point-to-average family.  Selecting it only when the sixth-order
        # tensor product is inadmissible is an order fallback, not a floor or
        # a modification of the prescribed point primitive.
        return point_internal, true
    end
    return high_order_average, false
end

function ct_point6_select_internal_average_kernel!(
    internal_average, Q, n1, n2, n3, gamma, minimum_pressure,
)
    i_local = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    @inbounds begin
        selected,_ = ct_point6_select_internal_average(
            internal_average[i,j,k],Q[i,j,k,5],gamma,minimum_pressure,
        )
        internal_average[i,j,k] = selected
    end
    return
end

function ct_point6_copy_internal_real_kernel!(
    internal_padded, internal_real, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    @inbounds internal_padded[i+Int32(NG),j+Int32(NG),k+Int32(NG)] =
        internal_real[i,j,k]
    return
end

function ct_point6_total_energy_from_internal_residual_kernel!(
    residual, U, Q, internal_average, inverse_volume,
    n1, n2, n3,
)
    i_local = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    hydro = ct_conservative_average_to_point6(
        U,inverse_volume,i,j,k,
    )
    internal_point = ct_scalar_average_to_point6(
        internal_average,inverse_volume,i,j,k,
    )
    kinetic = FT(0.5)*(
        hydro[2]^2+hydro[3]^2+hydro[4]^2
    )/hydro[1]
    @inbounds magnetic = FT(0.5)*INV_MU0_SI*(
        Q[i,j,k,QBX]^2+Q[i,j,k,QBY]^2+Q[i,j,k,QBZ]^2
    )
    @inbounds residual[i,j,k] =
        internal_point+kinetic+magnetic-hydro[5]
    return
end

function ct_point6_split_energy_from_internal_residual_kernel!(
    residual, E_pert, U, Q, internal_average, inverse_volume,
    background_cell, n1, n2, n3,
)
    i_local = (blockIdx().x - Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y - Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z - Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    hydro = ct_conservative_average_to_point6(
        U,inverse_volume,i,j,k,
    )
    internal_point = ct_scalar_average_to_point6(
        internal_average,inverse_volume,i,j,k,
    )
    split_point = ct_scalar_average_to_point6(
        E_pert,inverse_volume,i,j,k,
    )
    kinetic = FT(0.5)*(
        hydro[2]^2+hydro[3]^2+hydro[4]^2
    )/hydro[1]
    @inbounds begin
        b0x = background_cell[i,j,k,1]
        b0y = background_cell[i,j,k,2]
        b0z = background_cell[i,j,k,3]
        bx = Q[i,j,k,QBX]-b0x
        by = Q[i,j,k,QBY]-b0y
        bz = Q[i,j,k,QBZ]-b0z
        split_magnetic = INV_MU0_SI*(
            b0x*bx+b0y*by+b0z*bz +
            FT(0.5)*(bx*bx+by*by+bz*bz)
        )
        target = internal_point+kinetic+split_magnetic
        residual[i,j,k] = target-split_point
    end
    return
end

@inline function ct_point6_select_total_energy_average(
    proposal::T, density::T, momentum_x::T, momentum_y::T,
    momentum_z::T, magnetic_energy_a::T, magnetic_energy_b::T,
    internal_average::T, gamma::T, minimum_pressure::T,
) where {T}
    if !(isfinite(density) && density > zero(T))
        return proposal, false
    end
    kinetic = T(0.5)*(
        momentum_x^2+momentum_y^2+momentum_z^2
    )/density
    magnetic = max(magnetic_energy_a,magnetic_energy_b)
    proposal_internal = proposal-kinetic-magnetic
    required_internal = minimum_pressure/(gamma-one(T))
    if isfinite(proposal_internal) && proposal_internal > zero(T) &&
       proposal_internal >= required_internal
        return proposal, false
    end
    if isfinite(internal_average) && internal_average > zero(T) &&
       internal_average >= required_internal && isfinite(magnetic)
        # The high-order inverse is not positivity preserving beside a jump.
        # Fall back to the local midpoint member while retaining the RKL2
        # internal-energy ledger exactly.  Taking the larger of the POINT6
        # and compact CT magnetic energies makes the carrier admissible for
        # either representation consumed immediately after synchronization.
        return kinetic+magnetic+internal_average, true
    end
    return proposal, false
end

function ct_point6_total_energy_closure_update_kernel!(
    U, residual, internal_average, Q, inverse_volume,
    Bx_face, By_face, Bz_face, B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    n1, n2, n3, gamma, minimum_pressure,
)
    i_local = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j_local = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k_local = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i_local > n1 || j_local > n2 || k_local > n3) && return
    i = i_local+Int32(2)
    j = j_local+Int32(2)
    k = k_local+Int32(2)
    diagonal = _ct_point6_energy_center_coefficient(
        inverse_volume,i,j,k,
    )
    @inbounds begin
        current = U[i,j,k,5]
        proposal = current+residual[i,j,k]/diagonal
        point_magnetic = FT(0.5)*INV_MU0_SI*(
            Q[i,j,k,QBX]^2+Q[i,j,k,QBY]^2+Q[i,j,k,QBZ]^2
        )
        compact_b = _ct_recover_cell_b_from_face_fluxes(
            Bx_face,By_face,Bz_face,
            Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
            CT_CELL_B_LSQ2,i,j,k,B0x_face,B0y_face,B0z_face,
        )
        compact_magnetic = FT(0.5)*INV_MU0_SI*dot(compact_b,compact_b)
        selected,_ = ct_point6_select_total_energy_average(
            proposal,U[i,j,k,1],U[i,j,k,2],U[i,j,k,3],U[i,j,k,4],
            point_magnetic,compact_magnetic,internal_average[i,j,k],
            gamma,minimum_pressure,
        )
        U[i,j,k,5] = selected
    end
    return
end

function ct_bootstrap_point6_internal_energy_averages!(
    internal_average, Q, inverse_volume, nxp, nyp, nzp, gamma;
    iterations::Integer=24,
)
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return nothing
    end
    FT(gamma) <= one(FT) && return nothing
    point6_extent = (
        nxp+2NG-4,nyp+2NG-4,nzp+2NG-4,
    )
    nb = ntuple(axis -> cld(point6_extent[axis],nthreads[axis]),Val(3))
    extent32 = Int32.(point6_extent)
    @gpu_launch threads=nthreads blocks=nb ct_reconcile_internal_point6_kernel!(
        internal_average,Q,extent32...,FT(gamma),
    )
    residual = similar(inverse_volume)
    for _ in 1:iterations
        @gpu_launch threads=nthreads blocks=nb ct_point6_internal_closure_residual_kernel!(
            residual,internal_average,Q,inverse_volume,
            extent32...,FT(gamma),
        )
        @gpu_launch threads=nthreads blocks=nb ct_point6_scalar_closure_update_kernel!(
            internal_average,residual,inverse_volume,extent32...,
        )
    end
    @gpu_launch threads=nthreads blocks=nb ct_point6_select_internal_average_kernel!(
        internal_average,Q,extent32...,FT(gamma),FT(pressure_floor),
    )
    return nothing
end

function ct_close_point6_total_energy_from_internal!(
    b, internal_average, nxp, nyp, nzp, gamma; iterations::Integer=24,
)
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return nothing
    end
    FT(gamma) <= one(FT) && return nothing
    point6_extent = (
        nxp+2NG-4,nyp+2NG-4,nzp+2NG-4,
    )
    nb = ntuple(axis -> cld(point6_extent[axis],nthreads[axis]),Val(3))
    extent32 = Int32.(point6_extent)
    residual = similar(b.Vol)
    for _ in 1:iterations
        @gpu_launch threads=nthreads blocks=nb ct_point6_total_energy_from_internal_residual_kernel!(
            residual,b.U,b.Q,internal_average,b.Vol,extent32...,
        )
        @gpu_launch threads=nthreads blocks=nb ct_point6_total_energy_closure_update_kernel!(
            b.U,residual,internal_average,b.Q,b.Vol,
            b.Bx_face,b.By_face,b.Bz_face,
            b.B0x_face,b.B0y_face,b.B0z_face,
            b.Areai,b.nxi,b.nyi,b.nzi,
            b.Areaj,b.nxj,b.nyj,b.nzj,
            b.Areak,b.nxk,b.nyk,b.nzk,
            extent32...,FT(gamma),FT(pressure_floor),
        )
    end
    if b.E_pert !== nothing && b.B0_cell !== nothing
        # U5 and E_pert represent different finite-volume integrands.  The
        # total-energy inverse contains the large frozen-background magnetic
        # quadrature, while the split carrier contains only
        # B0.b + |b|^2/2.  Closing both with the same U5 increment injects an
        # O(|B0|^2) false heat source in low-beta runs, even when b and J are
        # identically zero.  Solve the split inverse independently instead.
        for _ in 1:iterations
            @gpu_launch threads=nthreads blocks=nb ct_point6_split_energy_from_internal_residual_kernel!(
                residual,b.E_pert,b.U,b.Q,internal_average,b.Vol,
                b.B0_cell,extent32...,
            )
            @gpu_launch threads=nthreads blocks=nb ct_point6_scalar_closure_update_kernel!(
                b.E_pert,residual,b.Vol,extent32...,
            )
        end
    end
    return nothing
end


function ct_close_point6_physical_ghost_energy!(
    b,nxp,nyp,nzp,gamma,physical_faces; iterations::Integer=24, comm_faces=ntuple(_ -> false, Val(6)),
)
    any(physical_faces) || return nothing
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return nothing
    end
    FT(gamma) <= one(FT) && return nothing
    point6_extent = (
        nxp+2NG-4,nyp+2NG-4,nzp+2NG-4,
    )
    nb = ntuple(axis -> cld(point6_extent[axis],nthreads[axis]),Val(3))
    extent32 = Int32.(point6_extent)
    residual = similar(b.Vol)
    diagonal = similar(b.Vol)
    for _ in 1:iterations
        @gpu_launch threads=nthreads blocks=nb ct_point6_energy_closure_residual_kernel!(
            residual,b.U,b.Q,b.Vol,extent32...,FT(gamma),diagonal,
        )
        @gpu_launch threads=nthreads blocks=nb ct_point6_physical_energy_closure_update_kernel!(
            b.U,residual,b.Vol,extent32...,
            Int32(nxp),Int32(nyp),Int32(nzp),physical_faces,diagonal, comm_faces,
        )
    end
    return nothing
end

# Compatibility name for callers outside the structured solver.  The
# production path uses the explicit bootstrap name so this operation cannot be
# mistaken for a regular RK-stage reconciliation.
function ct_reconcile_initial_energy!(b, nxp, nyp, nzp, gamma)
    return ct_bootstrap_initial_energy!(b, nxp, nyp, nzp, gamma)
end

# ─── CT: Copy face B to backup (for RK) ───
