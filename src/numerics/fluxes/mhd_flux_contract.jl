# Typed, allocation-free contract for auditing and later replacing the
# electromagnetic part of a production MHD face flux.  The default Riemann
# path still returns only `total`; `MHDFluxResult` is requested explicitly.

const MHD_FLUX_SOLVER_PHYSICAL = UInt8(0)
const MHD_FLUX_SOLVER_RUSANOV = UInt8(1)
const MHD_FLUX_SOLVER_HLLE = UInt8(2)
const MHD_FLUX_SOLVER_HLLD = UInt8(3)
const MHD_FLUX_SOLVER_KEP = UInt8(4)
const MHD_FLUX_SOLVER_BLEND = UInt8(5)

const MHD_FLUX_BRANCH_DIRECT = UInt8(0)
const MHD_FLUX_BRANCH_LEFT = UInt8(1)
const MHD_FLUX_BRANCH_MIDDLE = UInt8(2)
const MHD_FLUX_BRANCH_RIGHT = UInt8(3)
const MHD_FLUX_BRANCH_LEFT_STAR = UInt8(4)
const MHD_FLUX_BRANCH_LEFT_DBLSTAR = UInt8(5)
const MHD_FLUX_BRANCH_RIGHT_DBLSTAR = UInt8(6)
const MHD_FLUX_BRANCH_RIGHT_STAR = UInt8(7)

const MHD_FLUX_FALLBACK_NONE = UInt8(0)
const MHD_FLUX_FALLBACK_HLLE = UInt8(1)
const MHD_FLUX_FALLBACK_REASON_NONE = UInt8(0)
const MHD_FLUX_FALLBACK_REASON_INVALID_STAR = UInt8(1)
const MHD_FLUX_FALLBACK_REASON_EXTREME_FLUX = UInt8(2)

struct MHDElectromagneticFlux{T}
    momentum_central::SVector{3,T}
    momentum_diss::SVector{3,T}
    energy_central::T
    energy_diss::T
    induction_central::SVector{3,T}
    induction_diss::SVector{3,T}
end

struct MHDFluxMetadata{T}
    solver::UInt8
    branch::UInt8
    fallback::UInt8
    fallback_reason::UInt8
    blend_weight::T
    wave_left::T
    wave_left_alfven::T
    wave_contact::T
    wave_right_alfven::T
    wave_right::T
end

struct MHDFluxResult{T,N,Meta}
    total::SVector{N,T}
    hydro::SVector{N,T}
    em::MHDElectromagneticFlux{T}
    production_metadata::Meta
end

# The production FOFC path has two distinct mutations: it may replace only
# the inviscid transport with HLLE, then later scale both inviscid and
# diffusive transport.  Keep those semantics explicit instead of overloading
# one ambiguous limiter coefficient.
struct MHDAppliedFaceFlux{T,R,D}
    inviscid::R
    diffusive::D
    replaced_by_low_order::Bool
    transport_scale::T
end

@inline function mhd_applied_face_flux(
    inviscid::MHDFluxResult{T,N},
    diffusive::SVector{N,T}=zero(inviscid.total),
) where {T,N}
    return MHDAppliedFaceFlux{T,typeof(inviscid),typeof(diffusive)}(
        inviscid, diffusive, false, one(T),
    )
end

@inline function mhd_replace_applied_inviscid(
    applied::MHDAppliedFaceFlux{T}, low_order::MHDFluxResult{T,N},
) where {T,N}
    applied.inviscid isa MHDFluxResult{T,N} && length(applied.diffusive) == N ||
        throw(DimensionMismatch("replacement must preserve the face variable layout"))
    applied.transport_scale == one(T) || throw(ArgumentError(
        "low-order replacement must precede final transport scaling",
    ))
    return MHDAppliedFaceFlux{T,typeof(low_order),typeof(applied.diffusive)}(
        low_order, applied.diffusive, true, applied.transport_scale,
    )
end


@inline function mhd_scale_applied_face_flux(
    applied::MHDAppliedFaceFlux{T}, scale::T,
) where {T}
    isfinite(scale) && zero(T) <= scale <= one(T) || throw(ArgumentError(
        "applied face transport scale must lie in [0,1]",
    ))
    return MHDAppliedFaceFlux{T,typeof(applied.inviscid),typeof(applied.diffusive)}(
        mhd_scale_flux_result(applied.inviscid, scale),
        scale*applied.diffusive,
        applied.replaced_by_low_order,
        scale*applied.transport_scale,
    )
end

@inline mhd_applied_inviscid_flux(applied::MHDAppliedFaceFlux) =
    applied.inviscid.total

@inline mhd_applied_net_divergence_flux(applied::MHDAppliedFaceFlux) =
    applied.inviscid.total - applied.diffusive

@inline function mhd_flux_metadata(
    ::Type{T}, solver::UInt8;
    branch::UInt8=MHD_FLUX_BRANCH_DIRECT,
    fallback::UInt8=MHD_FLUX_FALLBACK_NONE,
    fallback_reason::UInt8=MHD_FLUX_FALLBACK_REASON_NONE,
    blend_weight::T=zero(T),
    wave_left::T=T(NaN),
    wave_left_alfven::T=T(NaN),
    wave_contact::T=T(NaN),
    wave_right_alfven::T=T(NaN),
    wave_right::T=T(NaN),
) where {T}
    return MHDFluxMetadata{T}(
        solver, branch, fallback, fallback_reason, blend_weight,
        wave_left, wave_left_alfven, wave_contact,
        wave_right_alfven, wave_right,
    )
end

@inline function mhd_split_selected_em_flux(
    selected::MHDElectromagneticFlux{T},
    left::MHDElectromagneticFlux{T},
    right::MHDElectromagneticFlux{T},
) where {T}
    half = T(0.5)
    momentum_central = half*(left.momentum_central + right.momentum_central)
    energy_central = half*(left.energy_central + right.energy_central)
    induction_central = half*(left.induction_central + right.induction_central)
    return MHDElectromagneticFlux{T}(
        momentum_central,
        selected.momentum_central - momentum_central,
        energy_central,
        selected.energy_central - energy_central,
        induction_central,
        selected.induction_central - induction_central,
    )
end

@inline function mhd_zero_em_flux(::Type{T}) where {T}
    z3 = SVector{3,T}(zero(T), zero(T), zero(T))
    return MHDElectromagneticFlux{T}(z3, z3, zero(T), zero(T), z3, z3)
end

@inline function mhd_em_flux_vector(em::MHDElectromagneticFlux{T}) where {T}
    momentum = em.momentum_central + em.momentum_diss
    induction = em.induction_central + em.induction_diss
    return SVector{9,T}(
        zero(T), momentum[1], momentum[2], momentum[3],
        em.energy_central + em.energy_diss,
        induction[1], induction[2], induction[3], zero(T),
    )
end

@inline mhd_em_flux_vector(em::MHDElectromagneticFlux, ::Val{9}) = mhd_em_flux_vector(em)

@inline function mhd_em_flux_vector(em::MHDElectromagneticFlux{T}, ::Val{8}) where {T}
    momentum = em.momentum_central + em.momentum_diss
    induction = em.induction_central + em.induction_diss
    return SVector{8,T}(zero(T),momentum[1],momentum[2],momentum[3],
        em.energy_central+em.energy_diss,induction[1],induction[2],induction[3])
end

@inline function mhd_flux_result(total::SVector{N,T}, em, metadata) where {T,N}
    em_vector = mhd_em_flux_vector(em,Val(N))
    return MHDFluxResult{T,N,typeof(metadata)}(
        total, total - em_vector, em, metadata,
    )
end

@inline mhd_recompose_flux(result::MHDFluxResult{T,N}) where {T,N} =
    result.hydro + mhd_em_flux_vector(result.em,Val(N))

@inline function mhd_physical_em_flux(
    u::T, v::T, w::T, Bx::T, By::T, Bz::T,
    nx::T, ny::T, nz::T, inv_mu0::T,
) where {T}
    qn = u*nx + v*ny + w*nz
    Bn = Bx*nx + By*ny + Bz*nz
    B2 = Bx*Bx + By*By + Bz*Bz
    vB = u*Bx + v*By + w*Bz
    half_B2 = T(0.5)*B2
    momentum = SVector{3,T}(
        (half_B2*nx - Bx*Bn)*inv_mu0,
        (half_B2*ny - By*Bn)*inv_mu0,
        (half_B2*nz - Bz*Bn)*inv_mu0,
    )
    induction = SVector{3,T}(
        Bx*qn - u*Bn,
        By*qn - v*Bn,
        Bz*qn - w*Bn,
    )
    energy = (B2*qn - Bn*vB)*inv_mu0
    z3 = SVector{3,T}(zero(T), zero(T), zero(T))
    return MHDElectromagneticFlux{T}(
        momentum, z3, energy, zero(T), induction, z3,
    )
end

@inline function mhd_combine_em_flux(
    a::T, left::MHDElectromagneticFlux{T},
    b::T, right::MHDElectromagneticFlux{T};
    momentum_diss=SVector{3,T}(zero(T), zero(T), zero(T)),
    energy_diss::T=zero(T),
    induction_diss=SVector{3,T}(zero(T), zero(T), zero(T)),
) where {T}
    return MHDElectromagneticFlux{T}(
        a*left.momentum_central + b*right.momentum_central,
        momentum_diss,
        a*left.energy_central + b*right.energy_central,
        energy_diss,
        a*left.induction_central + b*right.induction_central,
        induction_diss,
    )
end

@inline function mhd_blend_flux_results(
    kep::MHDFluxResult{T,N}, upwind::MHDFluxResult{T,N},
    upwind_weight::T,
) where {T,N}
    central_weight = one(T) - upwind_weight
    total = SVector{N,T}(ntuple(Val(N)) do component
        central_weight*kep.total[component] + upwind_weight*upwind.total[component]
    end)
    em = MHDElectromagneticFlux{T}(
        central_weight*kep.em.momentum_central +
            upwind_weight*upwind.em.momentum_central,
        central_weight*kep.em.momentum_diss +
            upwind_weight*upwind.em.momentum_diss,
        central_weight*kep.em.energy_central +
            upwind_weight*upwind.em.energy_central,
        central_weight*kep.em.energy_diss +
            upwind_weight*upwind.em.energy_diss,
        central_weight*kep.em.induction_central +
            upwind_weight*upwind.em.induction_central,
        central_weight*kep.em.induction_diss +
            upwind_weight*upwind.em.induction_diss,
    )
    metadata = mhd_flux_metadata(
        T, MHD_FLUX_SOLVER_BLEND;
        blend_weight=upwind_weight,
        fallback=upwind.production_metadata.fallback,
        fallback_reason=upwind.production_metadata.fallback_reason,
        wave_left=upwind.production_metadata.wave_left,
        wave_left_alfven=upwind.production_metadata.wave_left_alfven,
        wave_contact=upwind.production_metadata.wave_contact,
        wave_right_alfven=upwind.production_metadata.wave_right_alfven,
        wave_right=upwind.production_metadata.wave_right,
    )
    return mhd_flux_result(total, em, metadata)
end

@inline function mhd_scale_flux_result(
    result::MHDFluxResult{T,N}, scale::T;
    orientation::T=one(T),
) where {T,N}
    factor = scale*orientation
    total = factor*result.total
    em0 = result.em
    em = MHDElectromagneticFlux{T}(
        factor*em0.momentum_central, factor*em0.momentum_diss,
        factor*em0.energy_central, factor*em0.energy_diss,
        factor*em0.induction_central, factor*em0.induction_diss,
    )
    return mhd_flux_result(total, em, result.production_metadata)
end

@inline function mhd_face_average_results(
    results::AbstractVector{<:MHDFluxResult{T,N}},
    weights::AbstractVector{T},
) where {T,N}
    isempty(results) && throw(ArgumentError("face average needs one result"))
    length(results) == length(weights) || throw(DimensionMismatch(
        "face-average results and weights must have equal length",
    ))
    total = zero(results[1].total)
    momentum_central = zero(results[1].em.momentum_central)
    momentum_diss = zero(results[1].em.momentum_diss)
    energy_central = zero(T); energy_diss = zero(T)
    induction_central = zero(results[1].em.induction_central)
    induction_diss = zero(results[1].em.induction_diss)
    weight_sum = zero(T)
    for (result, weight) in zip(results, weights)
        isfinite(weight) || throw(ArgumentError("face-average weight is non-finite"))
        total += weight*result.total
        momentum_central += weight*result.em.momentum_central
        momentum_diss += weight*result.em.momentum_diss
        energy_central += weight*result.em.energy_central
        energy_diss += weight*result.em.energy_diss
        induction_central += weight*result.em.induction_central
        induction_diss += weight*result.em.induction_diss
        weight_sum += weight
    end
    weight_sum > zero(T) || throw(ArgumentError("face-average weights must sum positive"))
    inv_sum = one(T)/weight_sum
    em = MHDElectromagneticFlux{T}(
        inv_sum*momentum_central, inv_sum*momentum_diss,
        inv_sum*energy_central, inv_sum*energy_diss,
        inv_sum*induction_central, inv_sum*induction_diss,
    )
    metadata = results[1].production_metadata
    return mhd_flux_result(inv_sum*total, em, metadata)
end

@inline function mhd_apply_face_limiter(
    high_order::MHDFluxResult{T,N}, low_order::MHDFluxResult{T,N},
    theta::T,
) where {T,N}
    zero(T) <= theta <= one(T) || throw(ArgumentError(
        "face limiter coefficient must lie in [0,1]",
    ))
    total = theta*high_order.total + (one(T)-theta)*low_order.total
    em = MHDElectromagneticFlux{T}(
        theta*high_order.em.momentum_central + (one(T)-theta)*low_order.em.momentum_central,
        theta*high_order.em.momentum_diss + (one(T)-theta)*low_order.em.momentum_diss,
        theta*high_order.em.energy_central + (one(T)-theta)*low_order.em.energy_central,
        theta*high_order.em.energy_diss + (one(T)-theta)*low_order.em.energy_diss,
        theta*high_order.em.induction_central + (one(T)-theta)*low_order.em.induction_central,
        theta*high_order.em.induction_diss + (one(T)-theta)*low_order.em.induction_diss,
    )
    return mhd_flux_result(total, em, low_order.production_metadata)
end

@inline function mhd_background_split_em_correction(
    background::SVector{3,T}, normal::SVector{3,T}, velocity::SVector{3,T},
) where {T}
    background2 = sum(abs2, background)
    background_normal = dot(background, normal)
    half_background2 = T(0.5)*background2
    momentum = INV_MU0_SI*SVector{3,T}(
        half_background2*normal[1] - background_normal*background[1],
        half_background2*normal[2] - background_normal*background[2],
        half_background2*normal[3] - background_normal*background[3],
    )
    # U5 and E_pert = U5 - M(B0) retain the B0·b/mu0 cross energy whose
    # evolution ∂_t(B0·b/mu0) = -(1/mu0)∇·(E×B0) requires the full Poynting
    # flux; only the static background Maxwell stress is removed from momentum.
    energy = zero(T)
    z3 = zero(momentum)
    return MHDElectromagneticFlux{T}(
        momentum, z3, energy, zero(T), z3, z3,
    )
end

@inline function apply_background_split_flux_correction!(
    result::MHDFluxResult{T,9}, background::SVector{3,T},
    normal_x::T, normal_y::T, normal_z::T, velocity::SVector{3,T},
) where {T}
    normal = SVector{3,T}(normal_x, normal_y, normal_z)
    correction = mhd_background_split_em_correction(
        background, normal, velocity,
    )
    total = result.total - mhd_em_flux_vector(correction)
    em0 = result.em
    em = MHDElectromagneticFlux{T}(
        em0.momentum_central - correction.momentum_central,
        em0.momentum_diss,
        em0.energy_central - correction.energy_central,
        em0.energy_diss,
        em0.induction_central,
        em0.induction_diss,
    )
    return mhd_flux_result(total, em, result.production_metadata)
end
