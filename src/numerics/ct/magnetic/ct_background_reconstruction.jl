if !@isdefined(CT_BACKGROUND_CONFIG_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "config", "ct_background_config.jl"))
end
if !@isdefined(ct_cell_state_component) && @isdefined(equation_type) &&
   @isdefined(ct_mode) && @isdefined(Nhydro)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "state", "state_conversion.jl"))
end

# Background-split magnetic and energy interface reconstruction.

@inline _structured_state_component(U, Q, i, j, k, n) =
    ct_cell_state_component(U, Q, i, j, k, n)

# Conservative reconstruction needs the cell-energy stencil to remove the
# frozen-background curvature before rebuilding U5. Primitive reconstruction
# already built a pressure-consistent conservative state from its own rho/u/p
# face values; replacing only its U5 from a different stencil would mix two
# reconstruction contracts and can make an otherwise admissible state negative.
@inline _ct_split_energy_cell_source(U, ::Val{false}) = U
@inline _ct_split_energy_cell_source(U, ::Val{true}) = nothing

# Face velocity (data, not the correction formula) used by the single
# authoritative background split-field flux correction
# `apply_background_split_flux_correction!`.
@inline function _ct_face_velocity(left_state, right_state)
    inv_rhoL = inv(left_state[1])
    inv_rhoR = inv(right_state[1])
    return SVector{3,FT}(
        (left_state[2]*inv_rhoL + right_state[2]*inv_rhoR) / 2,
        (left_state[3]*inv_rhoL + right_state[3]*inv_rhoR) / 2,
        (left_state[4]*inv_rhoL + right_state[4]*inv_rhoR) / 2,
    )
end

@inline function _ct_background_cell_sample(background_cell, i, j, k)
    @inbounds return SVector{3,FT}(
        background_cell[i,j,k,1],
        background_cell[i,j,k,2],
        background_cell[i,j,k,3],
    )
end

@inline function _ct_background_split_sample(Q, background_cell, i, j, k)
    background = _ct_background_cell_sample(background_cell, i, j, k)
    @inbounds total = SVector{3,FT}(
        Q[i,j,k,QBX],Q[i,j,k,QBY],Q[i,j,k,QBZ],
    )
    # CANONICAL_RECOVERY canonical: with both caches filled by the SAME R_p operator
    # (Q[B]=R_p(Phi_total), B0_cell=R_p(Phi0)), the cache difference IS
    # R_p(phi) by linearity.  Route through the canonical helper so the
    # reconstruction perturbation is never mistaken for an independent
    # magnetic representation; the arithmetic is identical in both modes.
    perturbation = @static if @isdefined(ct_canonical_cached_perturbation_b)
        ct_canonical_cached_perturbation_b(
            total, background_cell, i, j, k,
        )
    else
        total-background
    end
    return perturbation, background
end

# Characteristic WENO must not interpret spatial variation of a frozen
# background field as an evolved MHD wave.  Give every sample in one face
# stencil the same face-local B0 and add only the sample's evolved
# perturbation.  The characteristic basis therefore still sees the physical
# local total-field strength/direction, while a pure B0 state with uniform
# fluid variables remains exactly constant even across a sharply varying coil
# field.  The authoritative CT normal field is imposed again downstream.
@inline function _ct_background_balanced_primitive_sample(
    Q, background_cell, background_face, i, j, k,
)
    primitive = ct_primitive_state(Q,i,j,k)
    perturbation,_ = _ct_background_split_sample(
        Q,background_cell,i,j,k,
    )
    magnetic = background_face + perturbation
    return SVector{9,FT}(
        primitive[1],primitive[2],primitive[3],primitive[4],primitive[5],
        magnetic[1],magnetic[2],magnetic[3],primitive[9],
    )
end

@inline _ct_characteristic_primitive_sample(
    Q, ::Nothing, background_face, i, j, k,
) = ct_primitive_state(Q,i,j,k)

@inline _ct_characteristic_primitive_sample(
    Q, background_cell, background_face, i, j, k,
) = _ct_background_balanced_primitive_sample(
    Q,background_cell,background_face,i,j,k,
)

@inline function _ct_weno7_vector_interface(samples, ss)
    T = eltype(first(samples))
    # Use the same non-negative smoothness-indicator contract as the split
    # hydro-energy reconstruction below.  The exact WENO7 indicators are sums
    # of squares, but nearly constant Float64 magnetic stencils can round them
    # slightly below zero.  Multiplication by the Mishra low-beta scale
    # `ss = O(1e9)` then makes the nonlinear-weight denominator negative and
    # can produce NaN tangential B even though every stencil sample is finite.
    # Clamping the indicators to their mathematical lower bound preserves the
    # WENO7 formula and optimal order; it is not a state floor or field repair.
    interfaces = ntuple(Val(3)) do component
        component_samples = SVector{8,T}(ntuple(
            sample -> samples[sample][component], Val(8),
        ))
        _ct_weno7_scalar_interface(component_samples, ss)
    end
    left = SVector{3,T}(ntuple(
        component -> interfaces[component][1], Val(3),
    ))
    right = SVector{3,T}(ntuple(
        component -> interfaces[component][2], Val(3),
    ))
    return left,right
end

@inline function _ct_weno_ao53_vector_interface(samples)
    T=eltype(first(samples))
    left=SVector{3,T}(ntuple(Val(3)) do component
        values=SVector{5,T}(ntuple(
            sample -> samples[sample+1][component],Val(5),
        ))
        ct_weno_ao53_point_left(values)
    end)
    right=SVector{3,T}(ntuple(Val(3)) do component
        values=SVector{5,T}(ntuple(
            sample -> samples[sample+2][component],Val(5),
        ))
        ct_weno_ao53_point_right(values)
    end)
    return left,right
end

@inline function ct_background_interface_field(
    background_cell, i, j, k, ss,
    normal_x, normal_y, normal_z, background_bn,
    ::Val{DIRECTION},
) where {DIRECTION}
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    samples = ntuple(Val(8)) do sample
        offset = Int32(sample-4)
        _ct_background_cell_sample(
            background_cell,
            i+offset*di,j+offset*dj,k+offset*dk,
        )
    end
    background_left,background_right =
        _ct_weno7_vector_interface(samples,ss)
    background_face = (background_left+background_right)/FT(2)
    return SVector{3,FT}(ct_replace_normal_component(
        background_face[1],background_face[2],background_face[3],
        normal_x,normal_y,normal_z,background_bn,
    ))
end

# Keep the optional-background branch outside the CUDA kernels.  Dispatch on
# `background_cell` makes each compiled kernel see one concrete return type and
# avoids closure-box stores when the split-background branch is absent.
@inline function _ct_face_characteristic_background(
    ::Nothing, background_face,
    area_array, nx_array, ny_array, nz_array,
    i, j, k, di, dj, dk, normal_x, normal_y, normal_z,
    ::Val{DIRECTION}, allow_fallback::Bool=true,
) where {DIRECTION}
    background_bn = zero(FT)
    background = SVector{3,FT}(zero(FT),zero(FT),zero(FT))
    return background_bn,background
end

@inline function _ct_face_characteristic_background(
    background_cell, background_face,
    area_array, nx_array, ny_array, nz_array,
    i, j, k, di, dj, dk, normal_x, normal_y, normal_z,
    ::Val{DIRECTION}, allow_fallback::Bool=true,
) where {DIRECTION}
    face_i,face_j,face_k = i+di,j+dj,k+dk
    _,_,_,_,background_bn = structured_ct_face_geometry_bn(
        background_face,nothing,
        area_array,nx_array,ny_array,nz_array,
        face_i,face_j,face_k,Val(DIRECTION),nothing,
    )
    @inbounds split_ss = FT(2)/(
        area_array[i+di,j+dj,k+dk]+area_array[i,j,k]
    )
    background = ct_background_interface_field_admissible(
        background_cell,i,j,k,split_ss,
        normal_x,normal_y,normal_z,background_bn,Val(DIRECTION);
        allow_fallback=allow_fallback,
    )
    return background_bn,background
end

@inline function ct_background_interface_field_plm(
    background_cell, i, j, k,
    normal_x, normal_y, normal_z, background_bn,
    ::Val{DIRECTION},
) where {DIRECTION}
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    samples = ntuple(Val(4)) do sample
        offset = Int32(sample - 2)
        _ct_background_cell_sample(
            background_cell,
            i + offset*di, j + offset*dj, k + offset*dk,
        )
    end
    background_left = SVector{3,FT}(ntuple(Val(3)) do component
        ct_plm_plus(
            samples[1][component], samples[2][component], samples[3][component],
        )
    end)
    background_right = SVector{3,FT}(ntuple(Val(3)) do component
        ct_plm_minus(
            samples[2][component], samples[3][component], samples[4][component],
        )
    end)
    background_face = (background_left + background_right) / FT(2)
    return SVector{3,FT}(ct_replace_normal_component(
        background_face[1], background_face[2], background_face[3],
        normal_x, normal_y, normal_z, background_bn,
    ))
end

@inline function ct_background_interface_field_first_order(
    background_cell, i, j, k, di, dj, dk,
    normal_x, normal_y, normal_z, background_bn,
)
    background_left = _ct_background_cell_sample(background_cell, i, j, k)
    background_right = _ct_background_cell_sample(
        background_cell, i+di, j+dj, k+dk,
    )
    background_face = (background_left + background_right) / FT(2)
    return SVector{3,FT}(ct_replace_normal_component(
        background_face[1], background_face[2], background_face[3],
        normal_x, normal_y, normal_z, background_bn,
    ))
end

@inline function ct_background_interface_field_admissible(
    background_cell, i, j, k, ss,
    normal_x, normal_y, normal_z, background_bn,
    direction::Val{DIRECTION};
    allow_fallback::Bool=true,
) where {DIRECTION}
    bg = ct_background_interface_field(
        background_cell, i, j, k, ss,
        normal_x, normal_y, normal_z, background_bn, direction,
    )
    if all(isfinite, bg) || !allow_fallback
        return bg
    end
    bg = ct_background_interface_field_plm(
        background_cell, i, j, k,
        normal_x, normal_y, normal_z, background_bn, direction,
    )
    all(isfinite, bg) && return bg
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    return ct_background_interface_field_first_order(
        background_cell, i, j, k, di, dj, dk,
        normal_x, normal_y, normal_z, background_bn,
    )
end

@inline function ct_background_split_interface_magnetic_plm(
    Q, background_cell, i, j, k,
    normal_x, normal_y, normal_z, background_bn,
    ::Val{DIRECTION},
) where {DIRECTION}
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    perturbation_samples = ntuple(Val(4)) do sample
        offset = Int32(sample - 2)
        perturbation, _ = _ct_background_split_sample(
            Q, background_cell,
            i + offset*di, j + offset*dj, k + offset*dk,
        )
        perturbation
    end
    perturbation_left = SVector{3,FT}(ntuple(Val(3)) do component
        ct_plm_plus(
            perturbation_samples[1][component],
            perturbation_samples[2][component],
            perturbation_samples[3][component],
        )
    end)
    perturbation_right = SVector{3,FT}(ntuple(Val(3)) do component
        ct_plm_minus(
            perturbation_samples[2][component],
            perturbation_samples[3][component],
            perturbation_samples[4][component],
        )
    end)
    background_face = ct_background_interface_field_plm(
        background_cell, i, j, k,
        normal_x, normal_y, normal_z, background_bn, Val(DIRECTION),
    )
    return background_face + perturbation_left,
           background_face + perturbation_right, background_face
end

@inline function ct_background_split_interface_magnetic(
    Q, background_cell, i, j, k, ss,
    normal_x, normal_y, normal_z, background_bn,
    direction::Val{DIRECTION},
    troubled_level::Int32=CT_TROUBLED_SMOOTH,
    allow_fallback::Bool=true,
) where {DIRECTION}
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    if troubled_level >= CT_TROUBLED_MAGNETIC_STRONG
        perturbation_left,perturbation_right =
            _ct_background_split_perturbation_first_order(
                Q,background_cell,i,j,k,di,dj,dk,
            )
        # The prescribed curl-free background is part of the well-balanced
        # split operator, not an evolved discontinuity.  Keep its common
        # high-order face value even when the evolved perturbation is reduced
        # to first order; locally reducing B0 itself injects a spurious force
        # and magnetic-energy defect at the coil current sheet.
        background_face = ct_background_interface_field(
            background_cell,i,j,k,ss,
            normal_x,normal_y,normal_z,background_bn,direction,
        )
    elseif troubled_level >= CT_TROUBLED_RECOVERABLE
        perturbation_left,perturbation_right =
            _ct_background_split_perturbation_weno_ao53(
                Q,background_cell,i,j,k,di,dj,dk,
            )
        background_face = ct_background_interface_field(
            background_cell,i,j,k,ss,
            normal_x,normal_y,normal_z,background_bn,direction,
        )
    else
        perturbation_left,perturbation_right =
            _ct_background_split_perturbation_weno7(
                Q,background_cell,i,j,k,di,dj,dk,ss,
            )
        background_face = ct_background_interface_field(
            background_cell,i,j,k,ss,
            normal_x,normal_y,normal_z,background_bn,direction,
        )
    end
    magnetic_left = background_face + perturbation_left
    magnetic_right = background_face + perturbation_right
    if all(isfinite, magnetic_left) && all(isfinite, magnetic_right) &&
       all(isfinite, background_face)
        return magnetic_left,magnetic_right,background_face
    end
    allow_fallback || return magnetic_left, magnetic_right, background_face

    # A high-order boundary face can see a deep POINT6 ghost that is outside
    # the physically owned derivation shell.  Reject that non-finite stencil
    # before it contaminates the face energy: first shorten to monotone PLM,
    # then (only if PLM still reaches an unavailable ghost) use the two
    # committed point states adjacent to the face.  This is a reconstruction-
    # order fallback; it neither floors nor changes any cell/face state.
    perturbation_left,perturbation_right =
        _ct_background_split_perturbation_plm(
            Q,background_cell,i,j,k,di,dj,dk,
        )
    background_face = ct_background_interface_field_plm(
        background_cell,i,j,k,
        normal_x,normal_y,normal_z,background_bn,direction,
    )
    magnetic_left = background_face + perturbation_left
    magnetic_right = background_face + perturbation_right
    if all(isfinite, magnetic_left) && all(isfinite, magnetic_right) &&
       all(isfinite, background_face)
        return magnetic_left,magnetic_right,background_face
    end
    allow_fallback || return magnetic_left, magnetic_right, background_face

    perturbation_left,perturbation_right =
        _ct_background_split_perturbation_first_order(
            Q,background_cell,i,j,k,di,dj,dk,
        )
    background_face = ct_background_interface_field_first_order(
        background_cell,i,j,k,di,dj,dk,
        normal_x,normal_y,normal_z,background_bn,
    )
    return background_face+perturbation_left,
           background_face+perturbation_right,background_face
end

@inline function _ct_background_split_perturbation_weno_ao53(
    Q,background_cell,i,j,k,di,dj,dk,
)
    samples=ntuple(Val(8)) do sample
        offset=Int32(sample-4)
        perturbation,_=_ct_background_split_sample(
            Q,background_cell,
            i+offset*di,j+offset*dj,k+offset*dk,
        )
        perturbation
    end
    return _ct_weno_ao53_vector_interface(samples)
end

@inline function _ct_background_split_perturbation_first_order(
    Q,background_cell,i,j,k,di,dj,dk,
)
    left,_ = _ct_background_split_sample(Q,background_cell,i,j,k)
    right,_ = _ct_background_split_sample(
        Q,background_cell,i+di,j+dj,k+dk,
    )
    return left,right
end

@inline function _ct_background_split_perturbation_plm(
    Q,background_cell,i,j,k,di,dj,dk,
)
    samples = ntuple(Val(4)) do sample
        offset = Int32(sample-2)
        perturbation,_ = _ct_background_split_sample(
            Q,background_cell,
            i+offset*di,j+offset*dj,k+offset*dk,
        )
        perturbation
    end
    left=SVector{3,FT}(ntuple(Val(3)) do component
        ct_plm_plus(
            samples[1][component],samples[2][component],samples[3][component],
        )
    end)
    right=SVector{3,FT}(ntuple(Val(3)) do component
        ct_plm_minus(
            samples[2][component],samples[3][component],samples[4][component],
        )
    end)
    return left,right
end

@inline function _ct_background_split_perturbation_weno7(
    Q,background_cell,i,j,k,di,dj,dk,ss,
)
    samples = ntuple(Val(8)) do sample
        offset = Int32(sample-4)
        perturbation,_ = _ct_background_split_sample(
            Q,background_cell,
            i+offset*di,j+offset*dj,k+offset*dk,
        )
        perturbation
    end
    return _ct_weno7_vector_interface(samples,ss)
end

# Independent audit 2026-08-27 (default-path split blowup): scalar WENO7
# left/right interface reconstruction of the SPLIT hydro-energy samples,
# mirroring the vector helper used for the perturbation field so the hydro
# energy and the perturbation share one smoothness measure `ss`.
@inline function _ct_weno7_scalar_interface(samples, ss)
    # Scoped evaluation of the WENO7 left/right interface reconstruction for
    # the split hydro-energy samples.  The smoothness indicators of
    # `weno7_smoothness` are sums of squares — mathematically non-negative —
    # but for (nearly) constant sample data they can round off to small
    # NEGATIVE values (~1e-7).  With the production smoothness scale
    # `ss ~ 1e9` this makes `d = eps + beta*ss < 0`, the WENO-Z weights can
    # cancel (`1 + tau/(d+eps)` < 0), and the reconstruction produces
    # O(1e4) garbage (observed: e_hydro_L = -8079 at a face with uniform
    # samples 372.506067... at step 3 stage 2, aborting the run).  Clamping
    # the indicators to >= 0 (their exact mathematical value in this regime)
    # restores the optimal linear reconstruction: for constant data the four
    # candidates are equal and the ideal weights are returned exactly.
    # This clamp lives in the split-energy helper only; the legacy
    # reconstruction paths (`weno7_face_left/right`) are untouched.
    T = eltype(samples)
    eps = T(1e-10)
    ideal = SVector{4,T}(one(T), T(12), T(18), T(4))
    stencil_L = SVector{7,T}(ntuple(s -> samples[s], Val(7)))
    stencil_R = SVector{7,T}(ntuple(sample -> samples[9 - sample], Val(7)))
    cand_L = SVector{4,T}(
        -T(3)*stencil_L[1] + T(13)*stencil_L[2] - T(23)*stencil_L[3] + T(25)*stencil_L[4],
        one(T)*stencil_L[2] - T(5)*stencil_L[3] + T(13)*stencil_L[4] + T(3)*stencil_L[5],
        -one(T)*stencil_L[3] + T(7)*stencil_L[4] + T(7)*stencil_L[5] - one(T)*stencil_L[6],
        T(3)*stencil_L[4] + T(13)*stencil_L[5] - T(5)*stencil_L[6] + one(T)*stencil_L[7],
    )
    cand_R = SVector{4,T}(
        -T(3)*stencil_R[1] + T(13)*stencil_R[2] - T(23)*stencil_R[3] + T(25)*stencil_R[4],
        one(T)*stencil_R[2] - T(5)*stencil_R[3] + T(13)*stencil_R[4] + T(3)*stencil_R[5],
        -one(T)*stencil_R[3] + T(7)*stencil_R[4] + T(7)*stencil_R[5] - one(T)*stencil_R[6],
        T(3)*stencil_R[4] + T(13)*stencil_R[5] - T(5)*stencil_R[6] + one(T)*stencil_R[7],
    )
    beta_L = map(x -> max(x, zero(T)), weno7_smoothness(stencil_L))
    beta_R = map(x -> max(x, zero(T)), weno7_smoothness(stencil_R))
    left = _weno7_face_from_numerators(cand_L, beta_L, ideal, eps, ss)
    right = _weno7_face_from_numerators(cand_R, beta_R, ideal, eps, ss)
    return left, right
end

@inline function ct_split_primitive_magnetic_uses_plm(::Val{DIRECTION}) where {DIRECTION}
    return ct_split_primitive_magnetic_reconstruction === :plm ||
           (ct_split_primitive_magnetic_reconstruction === :plm_xy_weno_z &&
            DIRECTION != 3)
end

# Independent audit 2026-08-27 (default-path split blowup, root cause):
# the split interface states MUST reconstruct the perturbation-energy form
#   E_hydro = U5 - K - |B|^2/(2 mu0)   (B = B0_cell + b, the total field)
# from the cell-centered samples and reassemble
#   U5_face = WENO(E_hydro) + K_face + |B0_face + b_face|^2/(2 mu0),
# instead of WENO-reconstructing the raw carrier U5 (which embeds the
# spatially-varying frozen |B0_cell|^2/(2 mu0)) and re-tagging the magnetic
# energy with ct_impose_magnetic_preserve_p.  The legacy construction leaves
# the WENO curvature error of M(B0_cell) — O(10..100) J/m^3 at the coil-wire
# radius where |B0| changes by ~20x across a few cells — inside the
# reconstructed internal energy; the Rusanov/KEP numerical dissipation
# (0.5*lambda_max*Delta U5, lambda_max ~ 9 km/s there) then pumps the cell U5
# down every stage (~78 J/m^3 observed at cell (1,10,1) step 1 stage 1),
# draining eint below zero by step 21.  Here the frozen background enters only
# algebraically (no stencil curvature), a consistent numerical state for the
# split interface. The caller retains the legacy construction when the
# background face is zero or `U === nothing` (legacy / off-flag / audit calls).
@inline function _ct_split_energy_interface_reassemble(
    left_state, right_state, U, Q, background_cell,
    i, j, k, ss, magnetic_left, magnetic_right,
    ::Val{DIRECTION},
) where {DIRECTION}
    di = DIRECTION == 1 ? Int32(1) : Int32(0)
    dj = DIRECTION == 2 ? Int32(1) : Int32(0)
    dk = DIRECTION == 3 ? Int32(1) : Int32(0)
    samples = ntuple(Val(8)) do sample
        offset = Int32(sample - Int32(4))
        ii = i + offset*di
        jj = j + offset*dj
        kk = k + offset*dk
        @inbounds begin
            rho = U[ii,jj,kk,1]
            mx = U[ii,jj,kk,2]
            my = U[ii,jj,kk,3]
            mz = U[ii,jj,kk,4]
            u5 = U[ii,jj,kk,5]
            bx = Q[ii,jj,kk,QBX]
            by = Q[ii,jj,kk,QBY]
            bz = Q[ii,jj,kk,QBZ]
        end
        kin = (isfinite(rho) && rho > zero(FT)) ?
            FT(0.5)*(mx*mx + my*my + mz*mz)/rho : FT(NaN)
        mB = FT(0.5)*INV_MU0_SI*(bx*bx + by*by + bz*bz)
        u5 - kin - mB
    end
    e_hydro_L, e_hydro_R = _ct_weno7_scalar_interface(samples, ss)
    mL = FT(0.5)*INV_MU0_SI*(
        magnetic_left[1]*magnetic_left[1] +
        magnetic_left[2]*magnetic_left[2] +
        magnetic_left[3]*magnetic_left[3]
    )
    mR = FT(0.5)*INV_MU0_SI*(
        magnetic_right[1]*magnetic_right[1] +
        magnetic_right[2]*magnetic_right[2] +
        magnetic_right[3]*magnetic_right[3]
    )
    N_tot = length(left_state)
    kinetic_left = (isfinite(left_state[1]) && left_state[1] > zero(FT)) ?
        FT(0.5) * (left_state[2]^2 + left_state[3]^2 + left_state[4]^2) / left_state[1] : FT(NaN)
    kinetic_right = (isfinite(right_state[1]) && right_state[1] > zero(FT)) ?
        FT(0.5) * (right_state[2]^2 + right_state[3]^2 + right_state[4]^2) / right_state[1] : FT(NaN)
    mL_old = FT(0.5)*INV_MU0_SI*(
        left_state[6]*left_state[6] +
        left_state[7]*left_state[7] +
        left_state[8]*left_state[8]
    )
    mR_old = FT(0.5)*INV_MU0_SI*(
        right_state[6]*right_state[6] +
        right_state[7]*right_state[7] +
        right_state[8]*right_state[8]
    )
    samples_finite = all(isfinite, samples)
    e_hydro_L_eff = if !samples_finite || !isfinite(e_hydro_L)
        FT(NaN)
    elseif e_hydro_L > zero(FT)
        e_hydro_L
    else
        fallback_L = left_state[5] - kinetic_left - mL_old
        if isfinite(fallback_L) && fallback_L <= zero(FT) &&
           isfinite(samples[4]) && samples[4] > zero(FT)
            samples[4]
        else
            fallback_L
        end
    end
    e_hydro_R_eff = if !samples_finite || !isfinite(e_hydro_R)
        FT(NaN)
    elseif e_hydro_R > zero(FT)
        e_hydro_R
    else
        fallback_R = right_state[5] - kinetic_right - mR_old
        if isfinite(fallback_R) && fallback_R <= zero(FT) &&
           isfinite(samples[5]) && samples[5] > zero(FT)
            samples[5]
        else
            fallback_R
        end
    end
    new_left = SVector{N_tot,FT}(ntuple(Val(N_tot)) do n
        n == 5 ? e_hydro_L_eff + kinetic_left + mL :
        n == 6 ? magnetic_left[1] :
        n == 7 ? magnetic_left[2] :
        n == 8 ? magnetic_left[3] : left_state[n]
    end)
    new_right = SVector{N_tot,FT}(ntuple(Val(N_tot)) do n
        n == 5 ? e_hydro_R_eff + kinetic_right + mR :
        n == 6 ? magnetic_right[1] :
        n == 7 ? magnetic_right[2] :
        n == 8 ? magnetic_right[3] : right_state[n]
    end)
    return new_left, new_right
end

@inline function ct_background_split_interface_states(
    left_state, right_state, Q, background_cell,
    i, j, k, ss, normal_x, normal_y, normal_z, background_bn,
    ::Val{DIRECTION},
    troubled_level::Int32=CT_TROUBLED_SMOOTH,
    U=nothing,
    primitive_plm::Bool=false,
) where {DIRECTION}
    if primitive_plm && ct_split_primitive_magnetic_uses_plm(Val(DIRECTION))
        magnetic_left, magnetic_right, background_face =
            ct_background_split_interface_magnetic_plm(
                Q, background_cell, i, j, k,
                normal_x, normal_y, normal_z, background_bn, Val(DIRECTION),
            )
        # The split correction removes one shared frozen-background face flux.
        # Reconstruct b=Q[B]-B0 with the same PLM order and add that shared B0
        # to both sides, so a pure nonlinear background remains well balanced.
        left_state = ct_impose_magnetic_preserve_p(
            left_state, magnetic_left,
        )
        right_state = ct_impose_magnetic_preserve_p(
            right_state, magnetic_right,
        )
        return left_state, right_state, background_face
    end
    magnetic_left,magnetic_right,background_face =
        ct_background_split_interface_magnetic(
            Q,background_cell,i,j,k,ss,
            normal_x,normal_y,normal_z,background_bn,Val(DIRECTION),
            troubled_level,
        )
    @static if ct_mode && !isothermal_mhd
        if U !== nothing && !iszero(background_face)
            reassembled = _ct_split_energy_interface_reassemble(
                left_state, right_state, U, Q, background_cell,
                i, j, k, ss, magnetic_left, magnetic_right,
                Val(DIRECTION),
            )
            if reassembled !== nothing
                return reassembled[1], reassembled[2], background_face
            end
        end
    end
    left_state = ct_impose_magnetic_preserve_p(
        left_state,magnetic_left,
    )
    right_state = ct_impose_magnetic_preserve_p(
        right_state,magnetic_right,
    )
    return left_state,right_state,background_face
end
