if !@isdefined(POSITIVITY_POLICY_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "positivity_policy.jl"))
end

# ─── STOKES_ADJOINT conditioning flags (default OFF standalone guard) ───
# The kernels below (and ct_internal_energy.jl) use `@static if` on these flags.
# Production defines them in src/core/config/equation_config.jl; standalone unit
# tests that include this file directly need defaults defined BEFORE
# ct_internal_energy.jl is included so @static branches expand without
# UndefVarError.
if !@isdefined(CT_LOWBETA_CONDITIONING)
    const CT_LOWBETA_CONDITIONING::Bool = false
end
if !@isdefined(CT_DUAL_INTERNAL_ENERGY)
    const CT_DUAL_INTERNAL_ENERGY::Bool = false
end
if !@isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY)
    const CT_DUAL_ENERGY_CARRIER_ENTROPY::Bool = false
end

@static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
    include(joinpath(@__DIR__, "..", "ct", "energy", "ct_internal_energy.jl"))
end

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end

# ─── Conservative perturbation-energy initialization ───
# Strategy-2 CORRECT form: analytic assembly E_pert = rho*e + K +
# [M(B0+b) - M(B0)] from the PRIMITIVES and the recovered perturbation cell-B —
# NOT the legacy bijection E_pert = U5 - M(B0), which performs the very
# cancellation it is meant to avoid at initialization time and therefore gains
# no accuracy.  One-time initialization after B0_cell/Q are available.
# @static-eliminated off-flag (never launched).
function init_ct_e_pert_kernel!(E_pert, U, Q, B0_cell,
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    gamma::FT, nxp, nyp, nzp)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i+NG, j+NG, k+NG
    @inbounds begin
        b0x = B0_cell === nothing ? zero(FT) : B0_cell[ii, jj, kk, 1]
        b0y = B0_cell === nothing ? zero(FT) : B0_cell[ii, jj, kk, 2]
        b0z = B0_cell === nothing ? zero(FT) : B0_cell[ii, jj, kk, 3]
        rho = U[ii,jj,kk,1]
        kinetic = FT(0.5)*(U[ii,jj,kk,2]^2 + U[ii,jj,kk,3]^2 +
                           U[ii,jj,kk,4]^2)/rho
        rho_e = @static if @isdefined(isothermal_mhd) && isothermal_mhd
            zero(FT)
        else
            gamma > one(FT) ? Q[ii,jj,kk,5]/(gamma - one(FT)) : zero(FT)
        end
        bcell = @static if @isdefined(ct_energy_perturbation_b)
            ct_energy_perturbation_b(
                (Bx_face, By_face, Bz_face),
                (Areai, nxi, nyi, nzi,
                 Areaj, nxj, nyj, nzj,
                 Areak, nxk, nyk, nzk),
                ii, jj, kk,
            )
        else
            ct_recover_cell_b_lsq2_at(
                Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi,
                Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                ii, jj, kk,
            )
        end
        bx, by, bz = bcell[1], bcell[2], bcell[3]
        delta_m = (b0x * bx + b0y * by + b0z * bz +
                   FT(0.5) * (bx * bx + by * by + bz * bz)) * INV_MU0_SI
        E_pert[ii,jj,kk] = rho_e + kinetic + delta_m
    end
    return
end

# Every divergence consumer uses the same padded face-array convention.
if !@isdefined(_structured_face_flux_difference)
    include(joinpath(@__DIR__, "structured_face_difference.jl"))
end

@inline function _structured_net_flux_difference(
    Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, i, j, k, n,
)
    inviscid = _structured_face_flux_difference(Fx,Fy,Fz,i,j,k,n)
    @static if viscous || (equation_type == :MHD && resistive)
        return n == 1 ? inviscid :
            inviscid - _structured_face_flux_difference(Fv_x,Fv_y,Fv_z,i,j,k,n)
    else
        return inviscid
    end
end

function div_update_kernel!(U, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, dt, J, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end

    @inbounds Jact::FT = J[i+NG, j+NG, k+NG] * dt

    for n = 1:Nhydro
        @inbounds U[i+NG,j+NG,k+NG,n] += Jact *
            _structured_net_flux_difference(Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,i,j,k,n)
    end
    return
end

function div_LTS(U, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, dt, J, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end

    @inbounds Jact::FT = J[i+NG, j+NG, k+NG] * dt[i+NG, j+NG, k+NG]

    for n = 1:Nhydro
        @inbounds U[i+NG,j+NG,k+NG,n] += Jact *
            _structured_net_flux_difference(Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,i,j,k,n)
    end
    return
end

# ─── Fused div + RK combination + clipping + c2Prim ───
# Combines 2 separate kernels into 1 pass:
#   1. div:           U += dt/Vol * (∇·F_inv - ∇·F_vis)
#   2. non-CT: recover Q and apply the positivity policy in this kernel
#      CT: defer recovery until the face-B update has reached the same RK stage
# Saves: 1 kernel launch + 1 full read-write of U array through HBM on non-CT paths
function _structured_flux_rk_update!(
    U, Un, Q, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, dt, J, rk_a,
    i, j, k, ii, jj, kk,
    E_pert=nothing, B0_cell=nothing, E_pert_n=nothing,
    repair_count=nothing,
)
    @inbounds volume_scaled_dt = J[ii,jj,kk]*dt
    @inbounds for variable in 1:Nhydro
        inviscid = _structured_face_flux_difference(Fx,Fy,Fz,i,j,k,variable)
        @static if viscous || (equation_type == :MHD && resistive)
            viscous_flux = variable == 1 ? zero(FT) : _structured_face_flux_difference(Fv_x,Fv_y,Fv_z,i,j,k,variable)
        else
            viscous_flux = zero(FT)
        end
        updated = U[ii,jj,kk,variable] +
            (inviscid - viscous_flux)*volume_scaled_dt
        U[ii,jj,kk,variable] = Un[ii,jj,kk,variable] +
            rk_a*(updated - Un[ii,jj,kk,variable])
        # E_pert = U5 - M(B0) undergoes the SAME
        # flux-divergence evolution as U5 (B0 is frozen), so at this unique
        # stage commit (variable 5) advance it with the identical flux5.  This
        # keeps E_pert exactly conservative w.r.t. the U5 flux while the
        # flag-on pressure recovery subtracts only M(B0+b)-M(B0), eliminating
        # the O(|B0|^2) cancellation.  @static-eliminated off-flag.
        @static if CT_LOWBETA_CONDITIONING
            if variable == 5 && E_pert !== nothing && E_pert_n !== nothing
                flux5 = (inviscid - viscous_flux)
                e_candidate = E_pert[ii,jj,kk] + flux5*volume_scaled_dt
                e_base = E_pert_n[ii,jj,kk]
                E_pert[ii,jj,kk] = e_base +
                    rk_a*(e_candidate - e_base)
            end
        end
    end
    @static if equation_type == :MHD && ct_mode && isothermal_mhd
        # CT updates face-B after this hydro update. Validate the hydro state
        # now so the next reconstruction never sees a Q-only density floor.
        ct_validate_isothermal_hydro_state!(
            U, Q, ii, jj, kk, repair_count,
        )
    end
    return
end

function _structured_raw_thermodynamics(U, Q, ii, jj, kk;
    background_cell=nothing,
    # authoritative perturbation faces (induced b) + face metrics, supplied by
    # the finalize so b is recovered from perturbation face-B (NOT Q[B]-B0_cell)
    ind_faces=nothing,   # (Bx_face, By_face, Bz_face)
    metrics=nothing,     # (Areai,nxi,nyi,nzi, Areaj,nxj,nyj,nzj, Areak,nxk,nyk,nzk)
    E_pert=nothing,      # conservative perturbation-energy buffer (flag on)
    rho_e_aux=nothing,   # auxiliary thermal-energy density (dual energy)
)
    @inbounds density = U[ii,jj,kk,1]
    valid_density = isfinite(density) && density > zero(FT)
    inverse_density = valid_density ? inv(density) : FT(NaN)
    @inbounds velocity = SVector{3,FT}(
        U[ii,jj,kk,2]*inverse_density,
        U[ii,jj,kk,3]*inverse_density,
        U[ii,jj,kk,4]*inverse_density,
    )
    kinetic = valid_density ? FT(0.5)*density*sum(abs2,velocity) : FT(NaN)
    @static if equation_type == :MHD
        magnetic = ct_cell_magnetic(U, Q, ii, jj, kk)
        magnetic_energy = FT(0.5)*INV_MU0_SI*sum(abs2,magnetic)
    else
        magnetic = SVector{3,FT}(zero(FT),zero(FT),zero(FT))
        magnetic_energy = zero(FT)
    end
    @static if isothermal_mhd
        @inbounds pressure = density * Rg * isothermal_temperature
        temperature = isothermal_temperature
    else
        if background_cell !== nothing
            # Split-field adiabatic recovery. |B0|^2/2mu0, (B0.b)/mu0 and
            # |b|^2/2mu0 are ALL retained. `b` is the induced field recovered
            # from the perturbation face-B (authoritative source; avoids the
            # nonlinear face/cell-B0 coupling artifact of Q[B]-B0_cell).
            b0x = background_cell[ii,jj,kk,1]
            b0y = background_cell[ii,jj,kk,2]
            b0z = background_cell[ii,jj,kk,3]
            bx, by, bz = if ind_faces !== nothing && metrics !== nothing
                # CANONICAL_RECOVERY canonical: recover the perturbation with the SAME
                # operator/mode the Q[B] cache uses (ct_cell_b_recovery).
                # Off-flag legacy path keeps the hardwired LSQ2 recovery.
                ib = ct_energy_perturbation_b(ind_faces,metrics,ii,jj,kk)
                (ib[1], ib[2], ib[3])
            else
                # Cache-only non-production fallback (no face context). In
                # CT-MHD production both face arrays and metrics are supplied
                # above; with canonical ON the two caches share R_p, so this
                # remains R_p(phi) by linearity rather than a second magnetic
                # representation.
                cached = @static if @isdefined(ct_canonical_cached_perturbation_b)
                    ct_canonical_cached_perturbation_b(
                        magnetic, background_cell, ii, jj, kk,
                    )
                else
                    SVector{3,FT}(magnetic[1]-b0x,
                                  magnetic[2]-b0y,
                                  magnetic[3]-b0z)
                end
                (cached[1], cached[2], cached[3])
            end
            b2 = bx*bx + by*by + bz*bz
            b02 = b0x*b0x + b0y*b0y + b0z*b0z
            b0_dot_b = b0x*bx + b0y*by + b0z*bz
            @static if CT_LOWBETA_CONDITIONING
                # STOKES_ADJOINT strategy-2 CONSERVATIVE_PERTURBATION: internal energy is
                # recovered from E_pert = U5 - M(B0) instead of U5 - M(B0+b).
                # The O(|B0|^2) background term is removed analytically, so no
                # catastrophic cancellation of two ~2000 terms occurs near a
                # strong frozen B0.  E_pert is supplied by the caller (flag on).
                if E_pert !== nothing
                    @inbounds internal = E_pert[ii,jj,kk] - kinetic -
                        (b0_dot_b + FT(0.5)*b2) * INV_MU0_SI
                else
                    @inbounds internal = U[ii,jj,kk,5] - kinetic -
                        (FT(0.5)*b02 + b0_dot_b + FT(0.5)*b2) * INV_MU0_SI
                end
            else
                @inbounds internal = U[ii,jj,kk,5] - kinetic -
                    (FT(0.5)*b02 + b0_dot_b + FT(0.5)*b2) * INV_MU0_SI
            end
            # Dual internal energy: when the primary
            # recovery is below the documented low-beta criterion, use the
            # directly-evolved auxiliary internal energy for the pressure.
            @static if CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing
                    em_total = (FT(0.5)*b02 + b0_dot_b + FT(0.5)*b2) *
                               INV_MU0_SI + kinetic
                    if isfinite(internal) && internal < CT_DUAL_E_CONDITION_ENTER * max(em_total, eps(FT))
                        @inbounds internal = ct_carrier_pressure_candidate(
                            rho_e_aux[ii,jj,kk], density, γ, internal)
                    end
                end
            end
            pressure = mhd_thermodynamic_pressure(density, internal, γ)
            temperature = pressure * inverse_density * (one(FT) / Rg)
        else
            @inbounds internal = U[ii,jj,kk,5] - kinetic - magnetic_energy
            @static if CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing && isfinite(internal) && internal <
                   CT_DUAL_E_CONDITION_ENTER * max(kinetic + magnetic_energy, eps(FT))
                    @inbounds internal = ct_carrier_pressure_candidate(
                        rho_e_aux[ii,jj,kk], density, γ, internal)
                end
            end
            pressure = mhd_thermodynamic_pressure(density, internal, γ)
            temperature = pressure * inverse_density * (one(FT) / Rg)
        end
    end
    return density, velocity, pressure, temperature, magnetic, magnetic_energy
end

function _store_structured_primitive!(Q, U, ii, jj, kk, state)
    density, velocity, pressure, temperature, magnetic = state
    @inbounds begin
        Q[ii,jj,kk,1] = density
        Q[ii,jj,kk,2] = velocity[1]
        Q[ii,jj,kk,3] = velocity[2]
        Q[ii,jj,kk,4] = velocity[3]
        Q[ii,jj,kk,5] = pressure
        Q[ii,jj,kk,6] = temperature
    end
    @static if equation_type == :MHD
        @inbounds begin
            Q[ii,jj,kk,7] = magnetic[1]
            Q[ii,jj,kk,8] = magnetic[2]
            Q[ii,jj,kk,9] = magnetic[3]
            @static if ct_mode
                Q[ii,jj,kk,QPSI] = zero(FT)
            else
                Q[ii,jj,kk,QPSI] = U[ii,jj,kk,UPSI]
            end
        end
    end
    return
end

@inline function _finalize_structured_thermodynamics!(
    U, Q, repair_count, ii, jj, kk,
    background_cell=nothing, ind_faces=nothing, metrics=nothing,
    E_pert=nothing, rho_e_aux=nothing,
)
    density,velocity,pressure,temperature,magnetic,magnetic_energy =
        _structured_raw_thermodynamics(U,Q,ii,jj,kk;
            background_cell=background_cell, ind_faces=ind_faces,
            metrics=metrics, E_pert=E_pert, rho_e_aux=rho_e_aux)
    energy_invalid = !isfinite(@inbounds(U[ii,jj,kk,5]))
    epert_invalid = @static if equation_type == :MHD && ct_mode && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && !isfinite(@inbounds(E_pert[ii,jj,kk]))
    else
        false
    end
    invalid = positivity_is_invalid(density,pressure) || !all(isfinite,velocity) ||
        !isfinite(magnetic_energy) || energy_invalid || epert_invalid
    if invalid
        gpu_atomic_add!(repair_count,1,Int32(1))
        _store_structured_primitive!(Q,U,ii,jj,kk,
            (FT(NaN), SVector{3,FT}(FT(NaN), FT(NaN), FT(NaN)), FT(NaN), FT(NaN), magnetic))
        return
    end
    _store_structured_primitive!(Q,U,ii,jj,kk,
        (density,velocity,pressure,temperature,magnetic))
    return
end

function finalize_structured_primitive(
    U, Q, repair_count, nxp, nyp, nzp,
    background_cell=nothing, ind_faces=nothing, metrics=nothing,
    E_pert=nothing, rho_e_aux=nothing,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i+NG, j+NG, k+NG
    _finalize_structured_thermodynamics!(
        U,Q,repair_count,ii,jj,kk,
        background_cell, ind_faces, metrics, E_pert, rho_e_aux)
    return
end

@inline function div_rk_clip_prim(
    U, Un, Q, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, repair_count,
    dt, J, rk_a::FT, nxp, nyp, nzp,
    background_cell=nothing, ind_faces=nothing, metrics=nothing,
    E_pert=nothing, rho_e_aux=nothing, E_pert_n=nothing,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i+NG, j+NG, k+NG
    @static if equation_type != :MHD && !CT_LOWBETA_CONDITIONING &&
               !CT_DUAL_INTERNAL_ENERGY && Nhydro == 5 && !isothermal_mhd
        @inbounds begin
            volume_scaled_dt = J[ii, jj, kk] * dt
            d1 = _structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 1) * volume_scaled_dt
            @static if viscous
                d2 = (_structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 2) -
                      _structured_face_flux_difference(Fv_x, Fv_y, Fv_z, i, j, k, 2)) * volume_scaled_dt
                d3 = (_structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 3) -
                      _structured_face_flux_difference(Fv_x, Fv_y, Fv_z, i, j, k, 3)) * volume_scaled_dt
                d4 = (_structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 4) -
                      _structured_face_flux_difference(Fv_x, Fv_y, Fv_z, i, j, k, 4)) * volume_scaled_dt
                d5 = (_structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 5) -
                      _structured_face_flux_difference(Fv_x, Fv_y, Fv_z, i, j, k, 5)) * volume_scaled_dt
            else
                d2 = _structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 2) * volume_scaled_dt
                d3 = _structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 3) * volume_scaled_dt
                d4 = _structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 4) * volume_scaled_dt
                d5 = _structured_face_flux_difference(Fx, Fy, Fz, i, j, k, 5) * volume_scaled_dt
            end
            un1 = Un[ii, jj, kk, 1]; u1 = un1 + rk_a * (U[ii, jj, kk, 1] + d1 - un1)
            un2 = Un[ii, jj, kk, 2]; u2 = un2 + rk_a * (U[ii, jj, kk, 2] + d2 - un2)
            un3 = Un[ii, jj, kk, 3]; u3 = un3 + rk_a * (U[ii, jj, kk, 3] + d3 - un3)
            un4 = Un[ii, jj, kk, 4]; u4 = un4 + rk_a * (U[ii, jj, kk, 4] + d4 - un4)
            un5 = Un[ii, jj, kk, 5]; u5 = un5 + rk_a * (U[ii, jj, kk, 5] + d5 - un5)

            U[ii, jj, kk, 1] = u1
            U[ii, jj, kk, 2] = u2
            U[ii, jj, kk, 3] = u3
            U[ii, jj, kk, 4] = u4
            U[ii, jj, kk, 5] = u5

            valid_density = isfinite(u1) && u1 > zero(FT)
            inv_rho = valid_density ? inv(u1) : FT(NaN)
            vel_x = u2 * inv_rho
            vel_y = u3 * inv_rho
            vel_z = u4 * inv_rho
            kinetic = valid_density ? FT(0.5) * u1 * (vel_x * vel_x + vel_y * vel_y + vel_z * vel_z) : FT(NaN)
            internal = u5 - kinetic
            pressure = mhd_thermodynamic_pressure(u1, internal, γ)
            temperature = pressure * inv_rho * (one(FT) / Rg)

            invalid = positivity_is_invalid(u1, pressure) ||
                      !isfinite(vel_x) || !isfinite(vel_y) || !isfinite(vel_z) ||
                      !isfinite(u5)
            if invalid
                repair_count === nothing || gpu_atomic_add!(repair_count, 1, Int32(1))
                Q[ii, jj, kk, 1] = FT(NaN); Q[ii, jj, kk, 2] = FT(NaN); Q[ii, jj, kk, 3] = FT(NaN)
                Q[ii, jj, kk, 4] = FT(NaN); Q[ii, jj, kk, 5] = FT(NaN); Q[ii, jj, kk, 6] = FT(NaN)
            else
                Q[ii, jj, kk, 1] = u1;    Q[ii, jj, kk, 2] = vel_x;    Q[ii, jj, kk, 3] = vel_y
                Q[ii, jj, kk, 4] = vel_z; Q[ii, jj, kk, 5] = pressure; Q[ii, jj, kk, 6] = temperature
            end
        end
        return
    end
    _structured_flux_rk_update!(
        U,Un,Q,Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,dt,J,rk_a,i,j,k,ii,jj,kk,
        E_pert, background_cell, E_pert_n,
        repair_count)
    @static if !(equation_type == :MHD && ct_mode)
        _finalize_structured_thermodynamics!(
            U,Q,repair_count,ii,jj,kk,
            background_cell, ind_faces, metrics, E_pert, rho_e_aux)
    end
    return
end

# ─── Implicit RHS kernel ───
# Extensive spatial RHS: signed face-flux differences plus source times volume.
# Output goes to dU_rhs buffer (NOT in-place update to U)
# Used by LU-SGS implicit time stepping
function div_to_rhs(dU_rhs, U, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
                    dU_forced, dt, J, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end

    # Face fluxes already include area. Add the intensive source times volume;
    # dt belongs to the implicit diagonal, not this extensive spatial RHS.
    @inbounds vol_inv::FT = J[i+NG, j+NG, k+NG]  # J = 1/Vol
    for n = 1:Nhydro
        flux_div = _structured_net_flux_difference(Fx,Fy,Fz,Fv_x,Fv_y,Fv_z,i,j,k,n)
        @inbounds src = dU_forced[i,j,k,n]
        @inbounds dU_rhs[i,j,k,n] = flux_div + src / (vol_inv + FT(1.0e-30))
    end
    return
end
# ─── Dual internal-energy auxiliary equation ───────────
# rho_e_aux is evolved DIRECTLY (not derived from U5 - K - M(B0+b)), so the
# low-beta pressure recovery has no O(|B0|^2) cancellation.  p = (gamma-1)*
# rho_e_aux when the primary recovery is below the conditioning criterion.

"""
    init_ct_rho_e_aux_kernel!(rho_e_aux, Q, nxp, nyp, nzp)

Initialize the auxiliary internal energy from the PRIMITIVES (pressure from Q),
avoiding the U5 - M(B0+b) cancellation at start-up:  rho_e_aux = p/(gamma-1).
"""
function init_ct_rho_e_aux_kernel!(rho_e_aux, Q, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i + NG, j + NG, k + NG
    @inbounds rho_e_aux[ii, jj, kk] = ct_carrier_from_internal(
        Q[ii, jj, kk, 5] / (γ - one(FT)), Q[ii, jj, kk, 1], γ)
    return nothing
end
