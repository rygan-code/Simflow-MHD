# Directional nonlinear and linear structured state filters.

# Freeze the well-conditioned energy integrand in the existing U snapshot.
# E_pert omits frozen background magnetic energy. Without E_pert, the optional
# thermal carrier supplies kinetic + thermal energy without subtracting B^2
# from U5. The filter must not act on that frozen magnetic offset.
function ct_post_filter_energy_snapshot_kernel!(snapshot, E_pert, internal)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > size(snapshot,1) || j > size(snapshot,2) || k > size(snapshot,3)) && return
    @inbounds if E_pert !== nothing
        snapshot[i,j,k,5] = E_pert[i,j,k]
    elseif internal !== nothing
        @static if !(@isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY) && CT_DUAL_ENERGY_CARRIER_ENTROPY)
            snapshot[i,j,k,5] = internal[i,j,k] +
                (snapshot[i,j,k,2]^2 + snapshot[i,j,k,3]^2 + snapshot[i,j,k,4]^2) /
                (FT(2)*snapshot[i,j,k,1])
        end
    end
    return nothing
end

@inline function structured_linear_filter_increment(A, i, j, k, n, s0, ::Val{D}) where {D}
    di, dj, dk = D == 1 ? 1 : 0, D == 2 ? 1 : 0, D == 3 ? 1 : 0
    @inbounds return -s0 * (
        FT(0.243527493120)*A[i,j,k,n] -
        FT(0.204788880640)*(A[i-di,j-dj,k-dk,n] + A[i+di,j+dj,k+dk,n]) +
        FT(0.120007591680)*(A[i-2di,j-2dj,k-2dk,n] + A[i+2di,j+2dj,k+2dk,n]) -
        FT(0.045211119360)*(A[i-3di,j-3dj,k-3dk,n] + A[i+3di,j+3dj,k+3dk,n]) +
        FT(0.008228661760)*(A[i-4di,j-4dj,k-4dk,n] + A[i+4di,j+4dj,k+4dk,n]))
end

@inline function structured_linear_filter_increment_3d(A, i, j, k, s0, ::Val{D}) where {D}
    di, dj, dk = D == 1 ? 1 : 0, D == 2 ? 1 : 0, D == 3 ? 1 : 0
    @inbounds return -s0 * (
        FT(0.243527493120)*A[i,j,k] -
        FT(0.204788880640)*(A[i-di,j-dj,k-dk] + A[i+di,j+dj,k+dk]) +
        FT(0.120007591680)*(A[i-2di,j-2dj,k-2dk] + A[i+2di,j+2dj,k+2dk]) -
        FT(0.045211119360)*(A[i-3di,j-3dj,k-3dk] + A[i+3di,j+3dj,k+3dk]) +
        FT(0.008228661760)*(A[i-4di,j-4dj,k-4dk] + A[i+4di,j+4dj,k+4dk]))
end

@inline function _structured_linear_thermal_kinetic_increment(internal, snapshot, i, j, k, s0, ::Val{D}) where {D}
    di, dj, dk = D == 1 ? 1 : 0, D == 2 ? 1 : 0, D == 3 ? 1 : 0
    @inbounds begin
        tk(ox, oy, oz) = internal[i+ox, j+oy, k+oz] +
            (snapshot[i+ox, j+oy, k+oz, 2]^2 + snapshot[i+ox, j+oy, k+oz, 3]^2 + snapshot[i+ox, j+oy, k+oz, 4]^2) /
            (FT(2) * snapshot[i+ox, j+oy, k+oz, 1])
        return -s0 * (
            FT(0.243527493120) * tk(0, 0, 0) -
            FT(0.204788880640) * (tk(-di, -dj, -dk) + tk(di, dj, dk)) +
            FT(0.120007591680) * (tk(-2di, -2dj, -2dk) + tk(2di, 2dj, 2dk)) -
            FT(0.045211119360) * (tk(-3di, -3dj, -3dk) + tk(3di, 3dj, 3dk)) +
            FT(0.008228661760) * (tk(-4di, -4dj, -4dk) + tk(4di, 4dj, 4dk)))
    end
end

# Publish one energy increment to U5 and its active companion. Face B is
# unchanged. Account for the exact finite kinetic-energy change when updating
# the auxiliary thermal equation; reconstructing it from U5 would lose low-beta
# pressure. Every stencil reads the immutable snapshot, never updated U.
@inline function _ct_post_filter_kernel_body!(
    U, snapshot, E_pert, internal, src_internal,
    s0, nxp, nyp, nzp, lo, hi, direction::Val{D},
) where {D}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i < NG+1 || j < NG+1 || k < NG+1 ||
       i > nxp+NG || j > nyp+NG || k > nzp+NG
        return
    end
    index = D == 1 ? i : D == 2 ? j : k
    (index < lo || index > hi) && return
    @inbounds begin
        old_kinetic = internal === nothing ? zero(FT) :
            (snapshot[i,j,k,2]^2 + snapshot[i,j,k,3]^2 + snapshot[i,j,k,4]^2) /
            (FT(2)*snapshot[i,j,k,1])
        for n in 1:4
            U[i,j,k,n] = snapshot[i,j,k,n] +
                structured_linear_filter_increment(snapshot,i,j,k,n,s0,direction)
        end
        delta_energy = structured_linear_filter_increment(snapshot,i,j,k,5,s0,direction)
        U[i,j,k,5] += delta_energy
        E_pert === nothing || (E_pert[i,j,k] = snapshot[i,j,k,5] + delta_energy)
        if internal !== nothing
            @static if @isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY) && CT_DUAL_ENERGY_CARRIER_ENTROPY
                q_cand = src_internal[i, j, k] +
                    structured_linear_filter_increment_3d(src_internal, i, j, k, s0, direction)
                if isfinite(q_cand) && q_cand > zero(FT)
                    internal[i, j, k] = q_cand
                else
                    internal[i, j, k] = src_internal[i, j, k]
                end
            else
                new_kinetic = (U[i,j,k,2]^2 + U[i,j,k,3]^2 + U[i,j,k,4]^2) /
                    (FT(2)*U[i,j,k,1])
                e_cand = if E_pert === nothing
                    src_internal[i, j, k] + delta_energy - (new_kinetic - old_kinetic)
                else
                    d8_ei_k = _structured_linear_thermal_kinetic_increment(
                        src_internal, snapshot, i, j, k, s0, direction,
                    )
                    src_internal[i, j, k] + d8_ei_k - (new_kinetic - old_kinetic)
                end
                if isfinite(e_cand) && e_cand > zero(FT)
                    internal[i, j, k] = e_cand
                else
                    internal[i, j, k] = src_internal[i, j, k]
                end
            end
        end
    end
    return nothing
end

function ct_post_filter_kernel!(
    U, snapshot, E_pert, internal::Nothing,
    s0, nxp, nyp, nzp, lo, hi, direction::Val{D}, internal_snapshot=nothing,
) where {D}
    return _ct_post_filter_kernel_body!(
        U, snapshot, E_pert, nothing, nothing,
        s0, nxp, nyp, nzp, lo, hi, direction,
    )
end

function ct_post_filter_kernel!(
    U, snapshot, E_pert, internal::AbstractArray,
    s0, nxp, nyp, nzp, lo, hi, direction::Val{D}, internal_snapshot::AbstractArray,
) where {D}
    return _ct_post_filter_kernel_body!(
        U, snapshot, E_pert, internal, internal_snapshot,
        s0, nxp, nyp, nzp, lo, hi, direction,
    )
end

function pre_x(Q, sc, rth, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    i_lo = max(Int32(3), Int32(NG))
    i_hi = min(Int32(nxp + 2*NG - 2), Int32(nxp + NG + 1))
    if i > i_hi || j > nyp+NG || k > nzp+NG || i < i_lo || j < NG+1 || k < NG+1
        return
    end

    local p_idx::Int32 = Int32(5)
    @inbounds p1 = Q[i-2, j, k, p_idx]
    @inbounds p2 = Q[i-1, j, k, p_idx]
    @inbounds p3 = Q[i,   j, k, p_idx]
    @inbounds p4 = Q[i+1, j, k, p_idx]
    @inbounds p5 = Q[i+2, j, k, p_idx]

    Δp0 = FT(0.25) * (-p4+2p3-p2)
    Δp1 = FT(0.25) * (-p5+2p4-p3)
    Δp2 = FT(0.25) * (-p3+2p2-p1)
    denom = max(p3 * p3, eps(FT) * eps(FT))
    ri = FT(0.5) * ((Δp0-Δp1)^2+(Δp0-Δp2)^2)/denom+FT(1e-16)
    @inbounds sc[i, j, k] = FT(0.5)*(FT(1.e0)-rth/ri+abs(FT(1.e0)-rth/ri))
    return
end

function pre_y(Q, sc, rth, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    j_lo = max(Int32(3), Int32(NG))
    j_hi = min(Int32(nyp + 2*NG - 2), Int32(nyp + NG + 1))
    if i > nxp+NG || j > j_hi || k > nzp+NG || i < NG+1 || j < j_lo || k < NG+1
        return
    end

    local p_idx::Int32 = Int32(5)
    @inbounds p1 = Q[i, j-2, k, p_idx]
    @inbounds p2 = Q[i, j-1, k, p_idx]
    @inbounds p3 = Q[i, j,   k, p_idx]
    @inbounds p4 = Q[i, j+1, k, p_idx]
    @inbounds p5 = Q[i, j+2, k, p_idx]

    Δp0 = FT(0.25) * (-p4+2p3-p2)
    Δp1 = FT(0.25) * (-p5+2p4-p3)
    Δp2 = FT(0.25) * (-p3+2p2-p1)
    denom = max(p3 * p3, eps(FT) * eps(FT))
    ri = FT(0.5) * ((Δp0-Δp1)^2+(Δp0-Δp2)^2)/denom+FT(1e-16)
    @inbounds sc[i, j, k] = FT(0.5)*(FT(1.e0)-rth/ri+abs(FT(1.e0)-rth/ri))
    return
end

function pre_z(Q, sc, rth, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    k_lo = max(Int32(3), Int32(NG))
    k_hi = min(Int32(nzp + 2*NG - 2), Int32(nzp + NG + 1))
    if i > nxp+NG || j > nyp+NG || k > k_hi || i < NG+1 || j < NG+1 || k < k_lo
        return
    end

    local p_idx::Int32 = Int32(5)
    @inbounds p1 = Q[i, j, k-2, p_idx]
    @inbounds p2 = Q[i, j, k-1, p_idx]
    @inbounds p3 = Q[i, j, k,   p_idx]
    @inbounds p4 = Q[i, j, k+1, p_idx]
    @inbounds p5 = Q[i, j, k+2, p_idx]

    Δp0 = FT(0.25) * (-p4+2p3-p2)
    Δp1 = FT(0.25) * (-p5+2p4-p3)
    Δp2 = FT(0.25) * (-p3+2p2-p1)
    denom = max(p3 * p3, eps(FT) * eps(FT))
    ri = FT(0.5) * ((Δp0-Δp1)^2+(Δp0-Δp2)^2)/denom+FT(1e-16)
    @inbounds sc[i, j, k] = FT(0.5)*(FT(1.e0)-rth/ri+abs(FT(1.e0)-rth/ri))
    return
end

function filter_x(U, Un, sc, s0, nxp, nyp, nzp, ilo=Int32(NG+1), ihi=Int32(nxp+NG))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > ihi || j > nyp+NG || k > nzp+NG || i < ilo || j < NG+1 || k < NG+1
        return
    end

    c1::FT = -FT(0.210383e0)
    c2::FT = FT(0.039617e0)

    @inbounds sc1 = FT(0.5)*(sc[i, j, k]+sc[i+1, j, k])
    @inbounds sc2 = FT(0.5)*(sc[i, j, k]+sc[i-1, j, k])

    for n = 1:Ncell_cons
        @inbounds U[i, j, k, n] = Un[i, j, k, n] - s0 * (sc1 * (c1 * (Un[i+1, j, k, n] - Un[i, j, k, n]) +
                                                      c2 * (Un[i+2, j, k, n] - Un[i-1, j, k, n])) -
                                               sc2 * (c1 * (Un[i, j, k, n] - Un[i-1, j, k, n]) +
                                                      c2 * (Un[i+1, j, k, n] - Un[i-2, j, k, n])))
    end
    return
end

function filter_y(U, Un, sc, s0, nxp, nyp, nzp, jlo=Int32(NG+1), jhi=Int32(nyp+NG))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > jhi || k > nzp+NG || i < NG+1 || j < jlo || k < NG+1
        return
    end

    c1::FT = -FT(0.210383e0)
    c2::FT = FT(0.039617e0)

    @inbounds sc1 = FT(0.5)*(sc[i, j, k]+sc[i, j+1, k])
    @inbounds sc2 = FT(0.5)*(sc[i, j, k]+sc[i, j-1, k])

    for n = 1:Ncell_cons
        @inbounds U[i, j, k, n] = Un[i, j, k, n] - s0 * (sc1 * (c1 * (Un[i, j+1, k, n] - Un[i, j, k, n]) +
                                                      c2 * (Un[i, j+2, k, n] - Un[i, j-1, k, n])) -
                                               sc2 * (c1 * (Un[i, j, k, n] - Un[i, j-1, k, n]) +
                                                      c2 * (Un[i, j+1, k, n] - Un[i, j-2, k, n])))
    end
    return
end

function filter_z(U, Un, sc, s0, nxp, nyp, nzp, klo=Int32(NG+1), khi=Int32(nzp+NG))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > nyp+NG || k > khi || i < NG+1 || j < NG+1 || k < klo
        return
    end

    c1::FT = -FT(0.210383e0)
    c2::FT = FT(0.039617e0)

    @inbounds sc1 = FT(0.5)*(sc[i, j, k]+sc[i, j, k+1])
    @inbounds sc2 = FT(0.5)*(sc[i, j, k]+sc[i, j, k-1])

    for n = 1:Ncell_cons
        @inbounds U[i, j, k, n] = Un[i, j, k, n] - s0 * (sc1 * (c1 * (Un[i, j, k+1, n] - Un[i, j, k, n]) +
                                                      c2 * (Un[i, j, k+2, n] - Un[i, j, k-1, n])) -
                                               sc2 * (c1 * (Un[i, j, k, n] - Un[i, j, k-1, n]) +
                                                      c2 * (Un[i, j, k+1, n] - Un[i, j, k-2, n])))
    end
    return
end

# 8th-order Pirozzoli-style spatial filter kernels
# ilo/ihi (jlo/jhi, klo/khi): filter range bounds — shrunk near physical
# boundaries to avoid reading from non-physical ghost cells.
# At MPI/periodic boundaries the full stencil is safe.

function linearFilter_x(U, Un, s0, nxp, nyp, nzp, ilo, ihi)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > ihi || j > nyp+NG || k > nzp+NG || i < ilo || j < NG+1 || k < NG+1
        return
    end

    d0::FT = FT(0.243527493120e0)
    d1::FT =-FT(0.204788880640e0)
    d2::FT = FT(0.120007591680e0)
    d3::FT =-FT(0.045211119360e0)
    d4::FT = FT(0.008228661760e0)

    for n = 1:Ncell_cons
        @inbounds U[i, j, k, n] = Un[i, j, k, n] - s0 * (d0 * Un[i, j, k, n] +
                                                         d1 * (Un[i-1, j, k, n] + Un[i+1, j, k, n]) +
                                                         d2 * (Un[i-2, j, k, n] + Un[i+2, j, k, n]) +
                                                         d3 * (Un[i-3, j, k, n] + Un[i+3, j, k, n]) +
                                                         d4 * (Un[i-4, j, k, n] + Un[i+4, j, k, n]))
    end
    return
end

function linearFilter_y(U, Un, s0, nxp, nyp, nzp, jlo, jhi)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > jhi || k > nzp+NG || i < NG+1 || j < jlo || k < NG+1
        return
    end

    d0::FT = FT(0.243527493120e0)
    d1::FT =-FT(0.204788880640e0)
    d2::FT = FT(0.120007591680e0)
    d3::FT =-FT(0.045211119360e0)
    d4::FT = FT(0.008228661760e0)

    for n = 1:Ncell_cons
        @inbounds U[i, j, k, n] = Un[i, j, k, n] - s0 * (d0 * Un[i, j, k, n] +
                                                         d1 * (Un[i, j-1, k, n] + Un[i, j+1, k, n]) +
                                                         d2 * (Un[i, j-2, k, n] + Un[i, j+2, k, n]) +
                                                         d3 * (Un[i, j-3, k, n] + Un[i, j+3, k, n]) +
                                                         d4 * (Un[i, j-4, k, n] + Un[i, j+4, k, n]))
    end
    return
end

function linearFilter_z(U, Un, s0, nxp, nyp, nzp, klo, khi)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > nyp+NG || k > khi || i < NG+1 || j < NG+1 || k < klo
        return
    end

    d0::FT = FT(0.243527493120e0)
    d1::FT =-FT(0.204788880640e0)
    d2::FT = FT(0.120007591680e0)
    d3::FT =-FT(0.045211119360e0)
    d4::FT = FT(0.008228661760e0)

    for n = 1:Ncell_cons
        @inbounds U[i, j, k, n] = Un[i, j, k, n] - s0 * (d0 * Un[i, j, k, n] +
                                                         d1 * (Un[i, j, k-1, n] + Un[i, j, k+1, n]) +
                                                         d2 * (Un[i, j, k-2, n] + Un[i, j, k+2, n]) +
                                                         d3 * (Un[i, j, k-3, n] + Un[i, j, k+3, n]) +
                                                         d4 * (Un[i, j, k-4, n] + Un[i, j, k+4, n]))
    end
    return
end
