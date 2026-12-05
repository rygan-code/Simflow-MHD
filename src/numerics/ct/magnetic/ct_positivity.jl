# Observation-only positivity diagnostics for the strict CT+HLLD path.

const CT_POS_META_LEN = 23
const CT_POS_VALUE_LEN = 21
const CT_POS_SITE_RECONSTRUCTED = Int32(1)
const CT_POS_SITE_FACE_B_INVARIANT = Int32(2)
const CT_POS_SITE_HLLD_INPUT = Int32(3)
const CT_POS_SITE_POST_HYDRO = Int32(4)
const CT_POS_SITE_POST_CT_SYNC = Int32(5)
const CT_POS_SITE_GHOST_REFRESH = Int32(6)
const CT_POS_SITE_PRE_CT_SYNC = Int32(7)
const CT_POS_SITE_FINALIZE_FLOOR = Int32(8)
const CT_POS_SITE_POST_CT_RECONCILE = Int32(9)
const CT_POS_SITE_FOFC_CLOSURE = Int32(10)
const CT_POS_SITE_FOFC_ANCHOR = Int32(11)
const CT_POS_WENO_TO_PLM_COUNT = 8
const CT_POS_PLM_TO_FIRST_COUNT = 9
const CT_POS_HLLD_TO_HLLE_COUNT = 10
const CT_POS_POINT6_TO_AO_COUNT = 11
const CT_POS_POINT6_LIMIT_COUNT = 12
if !@isdefined(CT_POS_FACE_P2A_TO_AO_COUNT)
    const CT_POS_FACE_P2A_TO_AO_COUNT = 13
    const CT_POS_FACE_P2A_TO_MIDPOINT_COUNT = 14
end
const CT_POS_FOFC_CELL_COUNT = 15
const CT_POS_FOFC_FACE_COUNT = 16
const CT_POS_FOFC_NEW_CELL_COUNT = 17
const CT_POS_FOFC_BAD_CELL_COUNT = 18
const CT_POS_POINT6_UNRECOVERABLE_COUNT = 19
const CT_POS_FOFC_LIMIT_COUNT = 20
const CT_POS_FOFC_REDUCED_CELL_COUNT = 21
const CT_POS_FOFC_UNRECOVERABLE_COUNT = 22
const CT_POS_CHARACTERISTIC_LIMIT_COUNT = 23
const CT_POS_FAILURE_META_LEN = 7

# -- Same-source dual-energy provenance, recorded at the failure site --------
#
# Slots 1..17 already carry the SELECTED internal/pressure.  In the dual-energy
# path that selection has usually ALREADY substituted the carrier, so the
# abort message alone cannot be compared against a U5-minus-K-minus-M number
# computed anywhere else: the two quantities are different representations by
# construction.  These four slots make the deciding representation explicit at
# the moment the verdict is produced, which is the only point where it is
# guaranteed same-source.  They are observation-only: nothing here feeds
# `ct_thermodynamic_state_is_above_floors`, the claim, or the throw.
const CT_POS_VAL_RAW_EI_PRIMARY = 18
const CT_POS_VAL_CARRIER_Q       = 19
const CT_POS_VAL_CARRIER_USABLE  = 20
const CT_POS_VAL_BRANCH          = 21

# Branch codes recorded in CT_POS_VAL_BRANCH.  UNRECORDED is deliberately 0 so
# that it matches the zeroed state left by ct_reset_positivity_violation!; a
# site that claims without writing the provenance slots then reports
# "unrecorded" instead of being misread as a real verdict representation.
const CT_POS_BRANCH_UNRECORDED = 0     # site did not record a branch
const CT_POS_BRANCH_PRIMARY = 1        # U5 - K - M used as-is
const CT_POS_BRANCH_CARRIER = 2        # carrier substituted for internal
const CT_POS_BRANCH_LOWBETA_EPERT = 3  # STOKES_ADJOINT E_pert conditioning
const CT_POS_BRANCH_NO_CARRIER = 4     # dual energy off / buffer absent

"""Human-readable name for a CT_POS_VAL_BRANCH code."""
function ct_pos_branch_name(code::Real)
    return code == CT_POS_BRANCH_PRIMARY ? "primary" :
           code == CT_POS_BRANCH_CARRIER ? "carrier" :
           code == CT_POS_BRANCH_LOWBETA_EPERT ? "lowbeta_epert" :
           code == CT_POS_BRANCH_NO_CARRIER ? "no_carrier" :
           code == CT_POS_BRANCH_UNRECORDED ? "unrecorded" : "unknown"
end
const CT_FOFC_DIFFUSIVE_ACTIVE =
    (@isdefined(viscous) ? Bool(viscous) : false) ||
    ((@isdefined(equation_type) ? equation_type : :compressible) == :MHD &&
     (@isdefined(resistive) ? Bool(resistive) : false))

@inline function _ct_try_claim!(meta)
    @static if @isdefined(gpu_atomic_cas!)
        return gpu_atomic_cas!(
            meta, 1, Int32(0), Int32(1),
        ) == Int32(0)
    elseif @isdefined(USE_CUDA) && USE_CUDA
        return CUDA.atomic_cas!(pointer(meta), Int32(0), Int32(1)) == Int32(0)
    else
        return Core.Intrinsics.atomic_pointerreplace(
            pointer(meta), Int32(0), Int32(1),
            :acquire_release, :acquire,
        ).success
    end
end

@inline function ct_record_fallback!(meta, counter_index::Integer)
    @static if @isdefined(gpu_atomic_add!)
        gpu_atomic_add!(meta, counter_index, Int32(1))
    else
        pointer_value = pointer(meta, counter_index)
        old = @inbounds meta[counter_index]
        while true
            result = Core.Intrinsics.atomic_pointerreplace(
                pointer_value, old, old + Int32(1),
                :acquire_release, :acquire,
            )
            result.success && break
            old = result.old
        end
    end
    return nothing
end

@inline function _ct_store_failure!(
    meta, values,
    site::Int32, direction::Int32, side::Int32,
    i::Int32, j::Int32, k::Int32,
    U, bface, rho, kinetic, magnetic, internal, pressure,
    before=nothing, reconstruction_context=nothing,
    ; raw_ei_primary=nothing, carrier_q=nothing, carrier_usable=nothing,
      branch=CT_POS_BRANCH_UNRECORDED,
)
    if _ct_try_claim!(meta)
        @inbounds begin
            meta[2] = site
            meta[3] = direction
            meta[4] = side
            meta[5] = i
            meta[6] = j
            meta[7] = k

            values[1] = rho
            values[2] = kinetic
            values[3] = magnetic
            values[4] = internal
            values[5] = pressure
            values[6] = U[6]
            values[7] = U[7]
            values[8] = U[8]
            values[9] = bface
            values[10] = U[5]
            if site == CT_POS_SITE_FACE_B_INVARIANT && before !== nothing
                # Preserve the pre-replacement state for diagnosing whether
                # the normal-B transaction itself changed pressure.
                values[11] = mhd_raw_thermo(before, γ)[5]
                values[12] = before[6]
                values[13] = before[7]
                values[14] = before[8]
                values[15] = before[5]
            elseif site == CT_POS_SITE_RECONSTRUCTED &&
                   reconstruction_context !== nothing
                for field = 1:7
                    values[10+field] = reconstruction_context[field]
                end
            end
            # Dual-energy provenance for the site that DECIDED the verdict. It
            # must be written inside this claim, because the claim is a one-shot
            # CAS: a second claim from the same thread would always fail and the
            # report would fall back to the zeroed placeholder.
            if raw_ei_primary !== nothing
                values[CT_POS_VAL_RAW_EI_PRIMARY] = raw_ei_primary
                values[CT_POS_VAL_CARRIER_Q] =
                    carrier_q === nothing ? oftype(raw_ei_primary, NaN) : carrier_q
                values[CT_POS_VAL_CARRIER_USABLE] =
                    carrier_usable === nothing ? oftype(raw_ei_primary, NaN) :
                    carrier_usable
                values[CT_POS_VAL_BRANCH] = oftype(raw_ei_primary, branch)
            end
        end
    end
    return nothing
end

@inline function ct_record_state_if_invalid!(
    meta, values,
    site::Int32, direction::Int32, side::Int32,
    i::Int32, j::Int32, k::Int32,
    U, bface, gamma, reconstruction_context=nothing,
)
    rho, kinetic, magnetic, internal, pressure = mhd_raw_thermo(U, gamma)
    valid = ct_thermodynamic_state_is_positive(
        rho, kinetic, magnetic, internal, pressure, U[5],
    )
    if valid
        return false
    end

    _ct_store_failure!(
        meta, values, site, direction, side, i, j, k, U, bface,
        rho, kinetic, magnetic, internal, pressure,
        nothing, reconstruction_context,
    )
    return true
end

# A primitive reconstruction carries pressure independently of the conservative
# total-energy carrier.  At extreme Mach/low-beta states that pressure can be
# smaller than one ulp of K+M, so E-K-M is not a faithful admissibility probe
# even in Float64.  Validate and report the two-representation state without
# changing either representation.
@inline function ct_record_state_with_pressure_if_invalid!(
    meta, values,
    site::Int32, direction::Int32, side::Int32,
    i::Int32, j::Int32, k::Int32,
    U, bface, prescribed_pressure, reconstruction_context=nothing,
)
    rho = U[1]
    kinetic = isfinite(rho) && rho > zero(rho) ?
        (U[2]^2 + U[3]^2 + U[4]^2)/(oftype(rho,2)*rho) :
        oftype(rho,NaN)
    magnetic = oftype(rho,0.5)*INV_MU0_SI*(
        U[6]^2 + U[7]^2 + U[8]^2
    )
    @static if isothermal_mhd
        internal = prescribed_pressure
    else
        internal = prescribed_pressure/(γ-one(FT))
    end
    valid = all(isfinite,U) && isfinite(prescribed_pressure) &&
            isfinite(kinetic) && isfinite(magnetic) && isfinite(internal) &&
            rho > zero(rho) && prescribed_pressure > zero(prescribed_pressure)
    valid && return false

    _ct_store_failure!(
        meta,values,site,direction,side,i,j,k,U,bface,
        rho,kinetic,magnetic,internal,prescribed_pressure,
        nothing,reconstruction_context,
    )
    return true
end

@inline function ct_thermodynamic_state_is_positive(
    rho, kinetic, magnetic, internal, pressure, energy,
)
    finite_carrier = isfinite(rho) && isfinite(kinetic) &&
                     isfinite(magnetic) && isfinite(pressure) &&
                     isfinite(energy)
    @static if isothermal_mhd
        return finite_carrier && rho > zero(rho) && pressure > zero(pressure)
    else
        return finite_carrier && rho > zero(rho) &&
               isfinite(internal) && internal > zero(internal) &&
               pressure > zero(pressure)
    end
end

@inline function ct_thermodynamic_state_is_above_floors(
    rho, kinetic, magnetic, internal, pressure, energy,
    minimum_density, minimum_pressure,
)
    finite_carrier = isfinite(rho) && isfinite(kinetic) &&
                     isfinite(magnetic) && isfinite(pressure) &&
                     isfinite(energy)
    @static if isothermal_mhd
        return finite_carrier && rho > zero(rho) &&
               pressure > zero(pressure) && rho >= minimum_density &&
               pressure >= minimum_pressure
    else
        return finite_carrier && rho > zero(rho) &&
               isfinite(internal) && internal > zero(internal) &&
               pressure > zero(pressure) && rho >= minimum_density &&
               pressure >= minimum_pressure
    end
end

@inline function ct_record_cell_values_if_invalid!(
    meta, values, site::Int32, i::Int32, j::Int32, k::Int32,
    rho, momentum_x, momentum_y, momentum_z, energy,
    magnetic_x, magnetic_y, magnetic_z, psi, gamma,
    e_pert_val=nothing, bgx=nothing, bgy=nothing, bgz=nothing,
    rho_e_aux_val=nothing,
)
    use_lowbeta = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        true
    else
        false
    end
    rho_raw, kinetic, magnetic, internal, pressure =
        if e_pert_val !== nothing && use_lowbeta
            if bgx !== nothing
                ct_split_raw_thermo_from_epert(
                    rho, momentum_x, momentum_y, momentum_z, e_pert_val,
                    magnetic_x - bgx, magnetic_y - bgy, magnetic_z - bgz,
                    bgx, bgy, bgz, gamma,
                )
            else
                mhd_raw_thermo_components(
                    rho, momentum_x, momentum_y, momentum_z, e_pert_val,
                    magnetic_x, magnetic_y, magnetic_z, gamma,
                )
            end
        elseif bgx !== nothing
            mhd_raw_thermo_components_split(
                rho, momentum_x, momentum_y, momentum_z, energy,
                magnetic_x, magnetic_y, magnetic_z,
                bgx, bgy, bgz, gamma,
            )
        else
            mhd_raw_thermo_components(
                rho, momentum_x, momentum_y, momentum_z, energy,
                magnetic_x, magnetic_y, magnetic_z, gamma,
            )
        end
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        @static if @isdefined(ct_carrier_pressure_candidate)
            if rho_e_aux_val !== nothing &&
               isfinite(rho_raw) && rho_raw > zero(rho_raw) &&
               isfinite(energy) && isfinite(internal)
                total_mag = (
                    magnetic_x^2 + magnetic_y^2 + magnetic_z^2
                ) * INV_MU0_SI / 2
                enter_ratio = @static if @isdefined(CT_DUAL_E_CONDITION_ENTER)
                    CT_DUAL_E_CONDITION_ENTER
                else
                    FT(0.05)
                end
                if internal < enter_ratio * max(kinetic + total_mag, eps(FT))
                    internal = ct_carrier_pressure_candidate(
                        rho_e_aux_val, rho_raw, gamma, internal,
                    )
                    pressure = mhd_thermodynamic_pressure(
                        rho_raw, internal, gamma,
                    )
                end
            end
        end
    end
    valid = ct_thermodynamic_state_is_positive(
        rho_raw, kinetic, magnetic, internal, pressure, energy,
    )
    if valid
        return false
    end

    if _ct_try_claim!(meta)
        @inbounds begin
            meta[2] = site
            meta[3] = Int32(0)
            meta[4] = Int32(0)
            meta[5] = i
            meta[6] = j
            meta[7] = k

            values[1] = rho_raw
            values[2] = kinetic
            values[3] = magnetic
            values[4] = internal
            values[5] = pressure
            values[6] = magnetic_x
            values[7] = magnetic_y
            values[8] = magnetic_z
            values[9] = oftype(rho_raw, NaN)
            values[10] = energy
        end
    end
    return true
end

@inline function ct_record_point_primitive_if_invalid!(
    meta, values, site::Int32, i::Int32, j::Int32, k::Int32,
    rho, velocity_x, velocity_y, velocity_z, pressure,
    magnetic_x, magnetic_y, magnetic_z, psi, gamma,
)
    kinetic = rho * (
        velocity_x^2 + velocity_y^2 + velocity_z^2
    ) / 2
    magnetic = (
        magnetic_x^2 + magnetic_y^2 + magnetic_z^2
    ) * INV_MU0_SI / 2
    @static if isothermal_mhd
        internal = pressure
    else
        internal = pressure / (gamma-one(gamma))
    end
    energy = kinetic + magnetic + internal
    finite = isfinite(rho) && isfinite(velocity_x) &&
             isfinite(velocity_y) && isfinite(velocity_z) &&
             isfinite(pressure) && isfinite(magnetic_x) &&
             isfinite(magnetic_y) && isfinite(magnetic_z) &&
             isfinite(psi) && isfinite(energy)
    valid = finite && rho > zero(rho) && pressure > zero(pressure)
    @static if !isothermal_mhd
        valid &= isfinite(internal) && internal > zero(internal)
    end
    valid && return false

    point_state = SVector{9,typeof(rho)}(
        rho,rho*velocity_x,rho*velocity_y,rho*velocity_z,energy,
        magnetic_x,magnetic_y,magnetic_z,psi,
    )
    _ct_store_failure!(
        meta,values,site,Int32(0),Int32(0),i,j,k,
        point_state,oftype(rho,NaN),rho,kinetic,magnetic,internal,pressure,
    )
    return true
end

@inline function ct_record_cell_values_if_below_floors!(
    meta, values, site::Int32, i::Int32, j::Int32, k::Int32,
    rho, momentum_x, momentum_y, momentum_z, energy,
    magnetic_x, magnetic_y, magnetic_z, psi, gamma,
    minimum_density, minimum_pressure, gas_constant,
    center_x, center_y, center_z, boundary_distance,
)
    rho_raw, kinetic, magnetic, internal, pressure =
        mhd_raw_thermo_components(
            rho, momentum_x, momentum_y, momentum_z, energy,
            magnetic_x, magnetic_y, magnetic_z, gamma,
        )
    valid = ct_thermodynamic_state_is_above_floors(
        rho_raw, kinetic, magnetic, internal, pressure, energy,
        minimum_density, minimum_pressure,
    )
    if valid
        return false
    end

    if _ct_try_claim!(meta)
        temperature = pressure / (rho_raw * gas_constant)
        @inbounds begin
            meta[2] = site
            meta[3] = Int32(0)
            meta[4] = Int32(0)
            meta[5] = i
            meta[6] = j
            meta[7] = k

            values[1] = rho_raw
            values[2] = kinetic
            values[3] = magnetic
            values[4] = internal
            values[5] = pressure
            values[6] = magnetic_x
            values[7] = magnetic_y
            values[8] = magnetic_z
            values[9] = oftype(rho_raw, NaN)
            values[10] = energy
            values[11] = minimum_density
            values[12] = minimum_pressure
            values[13] = temperature
            values[14] = center_x
            values[15] = center_y
            values[16] = center_z
            values[17] = boundary_distance
            # This site has no carrier context, so the provenance slots are
            # written explicitly rather than left at whatever a previous
            # failure left behind.
            values[CT_POS_VAL_RAW_EI_PRIMARY] = oftype(rho_raw, NaN)
            values[CT_POS_VAL_CARRIER_Q] = oftype(rho_raw, NaN)
            values[CT_POS_VAL_CARRIER_USABLE] = oftype(rho_raw, NaN)
            values[CT_POS_VAL_BRANCH] = oftype(rho_raw, CT_POS_BRANCH_UNRECORDED)
        end
    end
    return true
end

@inline function ct_record_cell_values_if_below_floors_precomputed!(
    meta, values, site::Int32, i::Int32, j::Int32, k::Int32,
    rho_raw, kinetic, magnetic, internal, pressure, energy,
    magnetic_x, magnetic_y, magnetic_z,
    minimum_density, minimum_pressure, gas_constant,
    center_x, center_y, center_z, boundary_distance,
    ; raw_ei_primary=oftype(rho_raw, NaN), carrier_q=oftype(rho_raw, NaN),
      carrier_usable=oftype(rho_raw, NaN), branch=CT_POS_BRANCH_UNRECORDED,
)
    valid = ct_thermodynamic_state_is_above_floors(
        rho_raw, kinetic, magnetic, internal, pressure, energy,
        minimum_density, minimum_pressure,
    )
    if valid
        return false
    end

    if _ct_try_claim!(meta)
        temperature = pressure / (rho_raw * gas_constant)
        @inbounds begin
            meta[2] = site
            meta[3] = Int32(0)
            meta[4] = Int32(0)
            meta[5] = i
            meta[6] = j
            meta[7] = k

            values[1] = rho_raw
            values[2] = kinetic
            values[3] = magnetic
            values[4] = internal
            values[5] = pressure
            values[6] = magnetic_x
            values[7] = magnetic_y
            values[8] = magnetic_z
            values[9] = oftype(rho_raw, NaN)
            values[10] = energy
            values[11] = minimum_density
            values[12] = minimum_pressure
            values[13] = temperature
            values[14] = center_x
            values[15] = center_y
            values[16] = center_z
            values[17] = boundary_distance
            # Observation-only dual-energy provenance, written inside the claim
            # so a thread that did not win cannot overwrite the reported row.
            values[CT_POS_VAL_RAW_EI_PRIMARY] = raw_ei_primary
            values[CT_POS_VAL_CARRIER_Q] = carrier_q
            values[CT_POS_VAL_CARRIER_USABLE] = carrier_usable
            values[CT_POS_VAL_BRANCH] = oftype(rho_raw, branch)
        end
    end
    return true
end

function ct_check_cell_floor_positivity_kernel!(
    meta, values, U, Q, x, y, z,
    gamma::FT, minimum_density::FT, minimum_pressure::FT, gas_constant::FT,
    site::Int32, nxp::Int32, nyp::Int32, nzp::Int32,
    E_pert=nothing, B0_cell=nothing, rho_e_aux=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end

    ng = Int32(NG)
    ii, jj, kk = i + ng, j + ng, k + ng
    @inbounds begin
        rho = U[ii, jj, kk, 1]
        momentum_x = U[ii, jj, kk, 2]
        momentum_y = U[ii, jj, kk, 3]
        momentum_z = U[ii, jj, kk, 4]
        energy = U[ii, jj, kk, 5]
        magnetic_x = Q[ii, jj, kk, QBX]
        magnetic_y = Q[ii, jj, kk, QBY]
        magnetic_z = Q[ii, jj, kk, QBZ]
        center_x = (
            x[ii,jj,kk] + x[ii+Int32(1),jj,kk] +
            x[ii,jj+Int32(1),kk] + x[ii+Int32(1),jj+Int32(1),kk] +
            x[ii,jj,kk+Int32(1)] + x[ii+Int32(1),jj,kk+Int32(1)] +
            x[ii,jj+Int32(1),kk+Int32(1)] +
            x[ii+Int32(1),jj+Int32(1),kk+Int32(1)]
        ) / FT(8)
        center_y = (
            y[ii,jj,kk] + y[ii+Int32(1),jj,kk] +
            y[ii,jj+Int32(1),kk] + y[ii+Int32(1),jj+Int32(1),kk] +
            y[ii,jj,kk+Int32(1)] + y[ii+Int32(1),jj,kk+Int32(1)] +
            y[ii,jj+Int32(1),kk+Int32(1)] +
            y[ii+Int32(1),jj+Int32(1),kk+Int32(1)]
        ) / FT(8)
        center_z = (
            z[ii,jj,kk] + z[ii+Int32(1),jj,kk] +
            z[ii,jj+Int32(1),kk] + z[ii+Int32(1),jj+Int32(1),kk] +
            z[ii,jj,kk+Int32(1)] + z[ii+Int32(1),jj,kk+Int32(1)] +
            z[ii,jj+Int32(1),kk+Int32(1)] +
            z[ii+Int32(1),jj+Int32(1),kk+Int32(1)]
        ) / FT(8)
    end
    boundary_distance = min(
        i - Int32(1), nxp - i,
        j - Int32(1), nyp - j,
        k - Int32(1), nzp - k,
    )
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if E_pert !== nothing && B0_cell !== nothing
            b0x = B0_cell[ii,jj,kk,1]
            b0y = B0_cell[ii,jj,kk,2]
            b0z = B0_cell[ii,jj,kk,3]
            bx = magnetic_x - b0x
            by = magnetic_y - b0y
            bz = magnetic_z - b0z
            e_pert = E_pert[ii,jj,kk]
            energy_ok = isfinite(energy)
            rho_p, kinetic_p, magnetic_p, internal_p, pressure_p =
                ct_split_raw_thermo_from_epert(
                    rho, momentum_x, momentum_y, momentum_z, e_pert,
                    bx, by, bz, b0x, b0y, b0z, gamma,
                )
            if !energy_ok
                internal_p = FT(NaN)
                pressure_p = FT(NaN)
            end
            em_total_p = FT(0.5)*INV_MU0_SI*(magnetic_x^2 + magnetic_y^2 + magnetic_z^2) + kinetic_p
            raw_ei_primary = internal_p
            carrier_q = FT(NaN)
            carrier_usable = FT(NaN)
            branch = CT_POS_BRANCH_LOWBETA_EPERT
            @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing && energy_ok && isfinite(e_pert) && isfinite(internal_p) &&
                   internal_p < CT_DUAL_E_CONDITION_ENTER * max(em_total_p, eps(FT))
                    carrier_q = rho_e_aux[ii, jj, kk]
                    carrier_ok = isfinite(rho) && rho > zero(FT) &&
                        ct_carrier_trusted(carrier_q, rho, gamma, raw_ei_primary)
                    carrier_usable = carrier_ok ? FT(1) : FT(0)
                    internal_p = ct_carrier_pressure_candidate(carrier_q, rho, gamma, internal_p)
                    pressure_p = mhd_thermodynamic_pressure(rho, internal_p, gamma)
                    branch = carrier_ok ? CT_POS_BRANCH_CARRIER : CT_POS_BRANCH_LOWBETA_EPERT
                end
            end
            ct_record_cell_values_if_below_floors_precomputed!(
                meta, values, site, ii, jj, kk,
                rho_p, kinetic_p, magnetic_p, internal_p, pressure_p,
                energy_ok ? e_pert : energy,
                magnetic_x, magnetic_y, magnetic_z,
                minimum_density, minimum_pressure, gas_constant,
                center_x, center_y, center_z, FT(boundary_distance),
                raw_ei_primary=raw_ei_primary,
                carrier_q=carrier_q,
                carrier_usable=carrier_usable,
                branch=branch,
            )
        elseif B0_cell !== nothing
            b0x = B0_cell[ii,jj,kk,1]
            b0y = B0_cell[ii,jj,kk,2]
            b0z = B0_cell[ii,jj,kk,3]
            rho_s, kinetic_s, magnetic_s, internal_s, pressure_s =
                mhd_raw_thermo_components_split(
                    rho, momentum_x, momentum_y, momentum_z, energy,
                    magnetic_x, magnetic_y, magnetic_z, b0x, b0y, b0z, gamma,
                )
            em_total_s = FT(0.5)*INV_MU0_SI*(magnetic_x^2 + magnetic_y^2 + magnetic_z^2) + kinetic_s
            raw_ei_primary = internal_s
            carrier_q = FT(NaN)
            carrier_usable = FT(NaN)
            branch = CT_POS_BRANCH_PRIMARY
            @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing && isfinite(energy) && isfinite(internal_s) &&
                   internal_s < CT_DUAL_E_CONDITION_ENTER * max(em_total_s, eps(FT))
                    carrier_q = rho_e_aux[ii, jj, kk]
                    carrier_ok = isfinite(rho) && rho > zero(FT) &&
                        ct_carrier_trusted(carrier_q, rho, gamma, raw_ei_primary)
                    carrier_usable = carrier_ok ? FT(1) : FT(0)
                    internal_s = ct_carrier_pressure_candidate(carrier_q, rho, gamma, internal_s)
                    pressure_s = mhd_thermodynamic_pressure(rho, internal_s, gamma)
                    branch = carrier_ok ? CT_POS_BRANCH_CARRIER : CT_POS_BRANCH_PRIMARY
                end
            end
            ct_record_cell_values_if_below_floors_precomputed!(
                meta, values, site, ii, jj, kk,
                rho_s, kinetic_s, magnetic_s, internal_s, pressure_s, energy,
                magnetic_x, magnetic_y, magnetic_z,
                minimum_density, minimum_pressure, gas_constant,
                center_x, center_y, center_z, FT(boundary_distance),
                raw_ei_primary=raw_ei_primary,
                carrier_q=carrier_q,
                carrier_usable=carrier_usable,
                branch=branch,
            )
        else
            @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing
                    kinetic = rho > zero(FT) ?
                        FT(0.5) * (momentum_x^2 + momentum_y^2 + momentum_z^2) / rho :
                        FT(NaN)
                    magnetic_energy = FT(0.5) * INV_MU0_SI *
                        (magnetic_x^2 + magnetic_y^2 + magnetic_z^2)
                    internal_primary = energy - kinetic - magnetic_energy
                    em_total = magnetic_energy + kinetic
                    branch = CT_POS_BRANCH_PRIMARY
                    carrier_usable = FT(0)
                    if isfinite(energy) && isfinite(internal_primary) && internal_primary <
                       CT_DUAL_E_CONDITION_ENTER * max(em_total, eps(FT))
                        carrier_q = rho_e_aux[ii, jj, kk]
                        carrier_ok = isfinite(rho) && rho > zero(FT) &&
                            ct_carrier_trusted(carrier_q, rho, gamma, internal_primary)
                        internal = ct_carrier_pressure_candidate(
                            carrier_q, rho, gamma, internal_primary)
                        pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
                        branch = carrier_ok ? CT_POS_BRANCH_CARRIER : CT_POS_BRANCH_PRIMARY
                        carrier_usable = carrier_ok ? FT(1) : FT(0)
                    else
                        internal = internal_primary
                        pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
                    end
                    ct_record_cell_values_if_below_floors_precomputed!(
                        meta, values, site, ii, jj, kk,
                        rho, kinetic, magnetic_energy, internal, pressure,
                        energy, magnetic_x, magnetic_y, magnetic_z,
                        minimum_density, minimum_pressure, gas_constant,
                        center_x, center_y, center_z, FT(boundary_distance),
                        raw_ei_primary=internal_primary,
                        carrier_q=rho_e_aux[ii, jj, kk],
                        carrier_usable=carrier_usable, branch=branch,
                    )
                else
                    ct_record_cell_values_if_below_floors!(
                        meta, values, site, ii, jj, kk,
                        rho, momentum_x, momentum_y, momentum_z, energy,
                        magnetic_x, magnetic_y, magnetic_z, zero(FT), gamma,
                        minimum_density, minimum_pressure, gas_constant,
                        center_x, center_y, center_z, FT(boundary_distance),
                    )
                end
            else
                ct_record_cell_values_if_below_floors!(
                    meta, values, site, ii, jj, kk,
                    rho, momentum_x, momentum_y, momentum_z, energy,
                    magnetic_x, magnetic_y, magnetic_z, zero(FT), gamma,
                    minimum_density, minimum_pressure, gas_constant,
                    center_x, center_y, center_z, FT(boundary_distance),
                )
            end
        end
    else
        if B0_cell !== nothing
            b0x = B0_cell[ii,jj,kk,1]
            b0y = B0_cell[ii,jj,kk,2]
            b0z = B0_cell[ii,jj,kk,3]
            rho_s, kinetic_s, magnetic_s, internal_s, pressure_s =
                mhd_raw_thermo_components_split(
                    rho, momentum_x, momentum_y, momentum_z, energy,
                    magnetic_x, magnetic_y, magnetic_z, b0x, b0y, b0z, gamma,
                )
            em_total_s = FT(0.5)*INV_MU0_SI*(magnetic_x^2 + magnetic_y^2 + magnetic_z^2) + kinetic_s
            raw_ei_primary = internal_s
            carrier_q = FT(NaN)
            carrier_usable = FT(NaN)
            branch = CT_POS_BRANCH_PRIMARY
            @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing && isfinite(energy) && isfinite(internal_s) &&
                   internal_s < CT_DUAL_E_CONDITION_ENTER * max(em_total_s, eps(FT))
                    carrier_q = rho_e_aux[ii, jj, kk]
                    carrier_ok = isfinite(rho) && rho > zero(FT) &&
                        ct_carrier_trusted(carrier_q, rho, gamma, raw_ei_primary)
                    carrier_usable = carrier_ok ? FT(1) : FT(0)
                    internal_s = ct_carrier_pressure_candidate(carrier_q, rho, gamma, internal_s)
                    pressure_s = mhd_thermodynamic_pressure(rho, internal_s, gamma)
                    branch = carrier_ok ? CT_POS_BRANCH_CARRIER : CT_POS_BRANCH_PRIMARY
                end
            end
            ct_record_cell_values_if_below_floors_precomputed!(
                meta, values, site, ii, jj, kk,
                rho_s, kinetic_s, magnetic_s, internal_s, pressure_s, energy,
                magnetic_x, magnetic_y, magnetic_z,
                minimum_density, minimum_pressure, gas_constant,
                center_x, center_y, center_z, FT(boundary_distance),
                raw_ei_primary=raw_ei_primary,
                carrier_q=carrier_q,
                carrier_usable=carrier_usable,
                branch=branch,
            )
        else
            @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                if rho_e_aux !== nothing
                    kinetic = rho > zero(FT) ?
                        FT(0.5) * (momentum_x^2 + momentum_y^2 + momentum_z^2) / rho :
                        FT(NaN)
                    magnetic_energy = FT(0.5) * INV_MU0_SI *
                        (magnetic_x^2 + magnetic_y^2 + magnetic_z^2)
                    internal_primary = energy - kinetic - magnetic_energy
                    em_total = magnetic_energy + kinetic
                    branch = CT_POS_BRANCH_PRIMARY
                    carrier_usable = FT(0)
                    if isfinite(energy) && isfinite(internal_primary) &&
                       internal_primary < CT_DUAL_E_CONDITION_ENTER * max(em_total, eps(FT))
                        carrier_q = rho_e_aux[ii, jj, kk]
                        carrier_ok = isfinite(rho) && rho > zero(FT) &&
                            ct_carrier_trusted(carrier_q, rho, gamma, internal_primary)
                        internal = ct_carrier_pressure_candidate(
                            carrier_q, rho, gamma, internal_primary)
                        pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
                        branch = carrier_ok ? CT_POS_BRANCH_CARRIER : CT_POS_BRANCH_PRIMARY
                        carrier_usable = carrier_ok ? FT(1) : FT(0)
                    else
                        internal = internal_primary
                        pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
                    end
                    ct_record_cell_values_if_below_floors_precomputed!(
                        meta, values, site, ii, jj, kk,
                        rho, kinetic, magnetic_energy, internal, pressure,
                        energy, magnetic_x, magnetic_y, magnetic_z,
                        minimum_density, minimum_pressure, gas_constant,
                        center_x, center_y, center_z, FT(boundary_distance),
                        raw_ei_primary=internal_primary,
                        carrier_q=rho_e_aux[ii, jj, kk],
                        carrier_usable=carrier_usable, branch=branch,
                    )
                else
                    ct_record_cell_values_if_below_floors!(
                        meta, values, site, ii, jj, kk,
                        rho, momentum_x, momentum_y, momentum_z, energy,
                        magnetic_x, magnetic_y, magnetic_z, zero(FT), gamma,
                        minimum_density, minimum_pressure, gas_constant,
                        center_x, center_y, center_z, FT(boundary_distance),
                    )
                end
            else
                ct_record_cell_values_if_below_floors!(
                    meta, values, site, ii, jj, kk,
                    rho, momentum_x, momentum_y, momentum_z, energy,
                    magnetic_x, magnetic_y, magnetic_z, zero(FT), gamma,
                    minimum_density, minimum_pressure, gas_constant,
                    center_x, center_y, center_z, FT(boundary_distance),
                )
            end
        end
    end
    return
end

function ct_check_cell_positivity_kernel!(
    meta, values, U, Q, gamma::FT, site::Int32, include_ghost::Int32,
    nxp::Int32, nyp::Int32, nzp::Int32,
    E_pert=nothing, background_cell=nothing, rho_e_aux=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)

    if include_ghost == Int32(0)
        if i > nxp || j > nyp || k > nzp
            return
        end
        ii = i + ng
        jj = j + ng
        kk = k + ng
    else
        if i > nxp + Int32(2)*ng ||
           j > nyp + Int32(2)*ng ||
           k > nzp + Int32(2)*ng
            return
        end
        ii, jj, kk = i, j, k
    end

    @inbounds begin
        rho = U[ii, jj, kk, 1]
        momentum_x = U[ii, jj, kk, 2]
        momentum_y = U[ii, jj, kk, 3]
        momentum_z = U[ii, jj, kk, 4]
        energy = U[ii, jj, kk, 5]
        magnetic_x = Q[ii, jj, kk, QBX]
        magnetic_y = Q[ii, jj, kk, QBY]
        magnetic_z = Q[ii, jj, kk, QBZ]
        psi = zero(FT)
        e_pert_val = E_pert === nothing ? nothing : E_pert[ii, jj, kk]
        bgx = background_cell === nothing ? nothing : background_cell[ii, jj, kk, 1]
        bgy = background_cell === nothing ? nothing : background_cell[ii, jj, kk, 2]
        bgz = background_cell === nothing ? nothing : background_cell[ii, jj, kk, 3]
        rho_e_aux_val = rho_e_aux === nothing ? nothing : rho_e_aux[ii, jj, kk]
    end
    ct_record_cell_values_if_invalid!(
        meta, values, site, Int32(ii), Int32(jj), Int32(kk),
        rho, momentum_x, momentum_y, momentum_z, energy,
        magnetic_x, magnetic_y, magnetic_z, psi, gamma,
        e_pert_val, bgx, bgy, bgz, rho_e_aux_val,
    )
    return
end

function ct_check_point_primitive_positivity_kernel!(
    meta, values, Q, gamma::FT, site::Int32, include_ghost::Int32,
    nxp::Int32, nyp::Int32, nzp::Int32,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)

    if include_ghost == Int32(0)
        if i > nxp || j > nyp || k > nzp
            return
        end
        ii = i + ng
        jj = j + ng
        kk = k + ng
    else
        if i > nxp + Int32(2)*ng ||
           j > nyp + Int32(2)*ng ||
           k > nzp + Int32(2)*ng
            return
        end
        ii, jj, kk = i, j, k
    end

    @inbounds ct_record_point_primitive_if_invalid!(
        meta,values,site,Int32(ii),Int32(jj),Int32(kk),
        Q[ii,jj,kk,1],Q[ii,jj,kk,2],Q[ii,jj,kk,3],Q[ii,jj,kk,4],
        Q[ii,jj,kk,5],Q[ii,jj,kk,QBX],Q[ii,jj,kk,QBY],Q[ii,jj,kk,QBZ],
        Q[ii,jj,kk,QPSI],gamma,
    )
    return
end

# STOKES_ADJOINT CONSERVATIVE_PERTURBATION (plan §5.8 strategy 2): recover the split-field
# internal energy from the stored perturbation total energy E_pert = U5 - M(B0)
# instead of from U5 - M(B0+b).  Removes the O(|B0|^2) cancellation near a
# strong frozen background.  `b` is the induced field (recovered from the
# perturbation face-B), `bg` the frozen cell background B0.  Returns the same
# (rho, kinetic, magnetic, internal, pressure) tuple as the legacy split
# recovery, with `magnetic` the induced-field magnetic energy (diag).
@inline function ct_split_raw_thermo_from_epert(
    rho, momentum_x, momentum_y, momentum_z, e_pert,
    b_x, b_y, b_z, bg_x, bg_y, bg_z, gamma,
)
    half = one(rho) / 2
    inv = INV_MU0_SI
    if !(isfinite(rho) && rho > zero(rho))
        bad = oftype(rho, NaN)
        return (rho, bad, bad, bad, bad)
    end
    momentum2 = momentum_x^2 + momentum_y^2 + momentum_z^2
    kinetic = half * momentum2 / rho
    b2 = b_x*b_x + b_y*b_y + b_z*b_z
    bg_dot_b = bg_x*b_x + bg_y*b_y + bg_z*b_z
    magnetic = half * b2 * inv                 # induced magnetic energy (diag)
    internal = e_pert - kinetic - (bg_dot_b + half*b2) * inv
    pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
    return (rho, kinetic, magnetic, internal, pressure)
end

function ct_check_sync_transition_kernel!(
    meta, values, U, Q, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk, inverse_volume,
    gamma::FT, recovery_mode::Int32,
    nxp::Int32, nyp::Int32, nzp::Int32,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
    background_cell=nothing,
    E_pert=nothing,   # STOKES_ADJOINT CONSERVATIVE_PERTURBATION buffer (flag on)
    rho_e_aux=nothing, # STOKES_ADJOINT strategy-3 dual internal energy (flag on)
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end

    ii = i + Int32(NG)
    jj = j + Int32(NG)
    kk = k + Int32(NG)
    @inbounds begin
        if recovery_mode == CT_CELL_B_POINT6
            hydro = ct_conservative_average_to_point6(
                U,inverse_volume,ii,jj,kk,
            )
            rho = hydro[1]
            momentum_x = hydro[2]
            momentum_y = hydro[3]
            momentum_z = hydro[4]
            energy = hydro[5]
        else
            rho = U[ii,jj,kk,1]
            momentum_x = U[ii,jj,kk,2]
            momentum_y = U[ii,jj,kk,3]
            momentum_z = U[ii,jj,kk,4]
            energy = U[ii,jj,kk,5]
        end
        old_bx = Q[ii, jj, kk, QBX]
        old_by = Q[ii, jj, kk, QBY]
        old_bz = Q[ii, jj, kk, QBZ]
        @static if @isdefined(ct_canonical_recover_cell_b)
            # CANONICAL_RECOVERY canonical: total field R_p(Phi_total) with the SAME mode the
            # Q[B] cache uses (kernel recovery_mode arg = ct_cell_b_recovery).
            recovered_b = ct_canonical_recover_cell_b(
                Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi,
                Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                recovery_mode, ii, jj, kk;
                B0x_face=B0x_face, B0y_face=B0y_face, B0z_face=B0z_face,
            )
        else
            area_i_lo = SVector(
                Areai[ii,jj,kk]*nxi[ii,jj,kk],
                Areai[ii,jj,kk]*nyi[ii,jj,kk],
                Areai[ii,jj,kk]*nzi[ii,jj,kk],
            )
            area_i_hi = SVector(
                Areai[ii+Int32(1),jj,kk]*nxi[ii+Int32(1),jj,kk],
                Areai[ii+Int32(1),jj,kk]*nyi[ii+Int32(1),jj,kk],
                Areai[ii+Int32(1),jj,kk]*nzi[ii+Int32(1),jj,kk],
            )
            area_j_lo = SVector(
                Areaj[ii,jj,kk]*nxj[ii,jj,kk],
                Areaj[ii,jj,kk]*nyj[ii,jj,kk],
                Areaj[ii,jj,kk]*nzj[ii,jj,kk],
            )
            area_j_hi = SVector(
                Areaj[ii,jj+Int32(1),kk]*nxj[ii,jj+Int32(1),kk],
                Areaj[ii,jj+Int32(1),kk]*nyj[ii,jj+Int32(1),kk],
                Areaj[ii,jj+Int32(1),kk]*nzj[ii,jj+Int32(1),kk],
            )
            area_k_lo = SVector(
                Areak[ii,jj,kk]*nxk[ii,jj,kk],
                Areak[ii,jj,kk]*nyk[ii,jj,kk],
                Areak[ii,jj,kk]*nzk[ii,jj,kk],
            )
            area_k_hi = SVector(
                Areak[ii,jj,kk+Int32(1)]*nxk[ii,jj,kk+Int32(1)],
                Areak[ii,jj,kk+Int32(1)]*nyk[ii,jj,kk+Int32(1)],
                Areak[ii,jj,kk+Int32(1)]*nzk[ii,jj,kk+Int32(1)],
            )
            recovered_b = ct_recover_cell_b(
                area_i_lo, area_i_hi, area_j_lo, area_j_hi,
                area_k_lo, area_k_hi,
                _ct_total_face_flux(Bx_face, B0x_face, ii, jj, kk),
                _ct_total_face_flux(Bx_face, B0x_face, ii+Int32(1), jj, kk),
                _ct_total_face_flux(By_face, B0y_face, ii, jj, kk),
                _ct_total_face_flux(By_face, B0y_face, ii, jj+Int32(1), kk),
                _ct_total_face_flux(Bz_face, B0z_face, ii, jj, kk),
                _ct_total_face_flux(Bz_face, B0z_face, ii, jj, kk+Int32(1)),
            )
        end
        new_bx = recovered_b[1]
        new_by = recovered_b[2]
        new_bz = recovered_b[3]
    end

    if background_cell !== nothing
        # Authoritative induced field recovered from the perturbation face-B
        # (Bx/By/Bz_face hold the induced field; B0 lives in B0*_face). Avoids
        # the nonlinear face/cell-B0 coupling artifact of Q[B]-B0_cell.
        @static if @isdefined(ct_canonical_recover_perturbation_b)
            # CANONICAL_RECOVERY canonical: perturbation R_p(phi) with the SAME mode the
            # Q[B] cache uses.
            bcell = ct_canonical_recover_perturbation_b(
                Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi,
                Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                recovery_mode, ii, jj, kk,
            )
        else
            bcell = ct_recover_cell_b_lsq2_at(
                Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi,
                Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                ii, jj, kk,
            )
        end
        @inbounds begin
            bgx = background_cell[ii,jj,kk,1]
            bgy = background_cell[ii,jj,kk,2]
            bgz = background_cell[ii,jj,kk,3]
        end
        @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
            # STOKES_ADJOINT strategy-3: the positivity check must use the SAME internal-
            # energy truth as the pressure recovery — when the primary
            # U5-K-M(B0+b) recovery drops below the documented conditioning
            # threshold, switch to the auxiliary rho_e_aux (which carries no
            # O(|B0|^2) cancellation).  Mirrors ct_check_cell_floor_...
            # so site 9 no longer judges on a different eint than recovery.
            if rho_e_aux !== nothing
                rho_pos = isfinite(rho) && rho > zero(FT)
                if !rho_pos
                    kinetic = FT(NaN)
                    new_magnetic = FT(NaN)
                    new_internal = FT(NaN)
                    new_pressure = FT(NaN)
                else
                    if (@static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING; E_pert !== nothing; else; false; end)
                        e_pert_val = recovery_mode == CT_CELL_B_POINT6 ?
                            ct_scalar_average_to_point6(E_pert, inverse_volume, ii, jj, kk) :
                            @inbounds E_pert[ii,jj,kk]
                        _, kinetic, magnetic_d, internal_primary, _ =
                            ct_split_raw_thermo_from_epert(
                                rho, momentum_x, momentum_y, momentum_z,
                                e_pert_val,
                                bcell[1], bcell[2], bcell[3],
                                bgx, bgy, bgz, gamma,
                            )
                    else
                        _, kinetic, magnetic_d, internal_primary, _ =
                            mhd_raw_thermo_components_split(
                                rho, momentum_x, momentum_y, momentum_z, energy,
                                bcell[1]+bgx, bcell[2]+bgy, bcell[3]+bgz,
                                bgx, bgy, bgz, gamma,
                            )
                    end
                    btot_x = bcell[1] + bgx
                    btot_y = bcell[2] + bgy
                    btot_z = bcell[3] + bgz
                    em_total = FT(0.5) * INV_MU0_SI * (btot_x * btot_x + btot_y * btot_y + btot_z * btot_z) + kinetic
                    if isfinite(internal_primary) &&
                       internal_primary < CT_DUAL_E_CONDITION_ENTER * max(em_total, eps(FT))
                        @inbounds new_internal = ct_carrier_pressure_candidate(
                            rho_e_aux[ii, jj, kk], rho, gamma, internal_primary)
                        new_pressure = mhd_thermodynamic_pressure(
                            rho, new_internal, gamma)
                    else
                        new_internal = internal_primary
                        new_pressure = mhd_thermodynamic_pressure(
                            rho, new_internal, gamma)
                    end
                    new_magnetic = magnetic_d
                end
            elseif (@static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING; E_pert !== nothing; else; false; end)
                e_pert_val = recovery_mode == CT_CELL_B_POINT6 ?
                    ct_scalar_average_to_point6(E_pert, inverse_volume, ii, jj, kk) :
                    @inbounds E_pert[ii,jj,kk]
                _, kinetic, new_magnetic, new_internal, new_pressure =
                    ct_split_raw_thermo_from_epert(
                        rho, momentum_x, momentum_y, momentum_z,
                        e_pert_val,
                        bcell[1], bcell[2], bcell[3],
                        bgx, bgy, bgz, gamma,
                    )
            else
                _, kinetic, new_magnetic, new_internal, new_pressure =
                    mhd_raw_thermo_components_split(
                        rho, momentum_x, momentum_y, momentum_z, energy,
                        bcell[1]+bgx, bcell[2]+bgy, bcell[3]+bgz,
                        bgx, bgy, bgz, gamma,
                    )
            end
        elseif (@static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING; true; else; false; end)
            # CONSERVATIVE_PERTURBATION: recover internal energy from the
            # stored E_pert = U5 - M(B0) instead of U5 - M(B0+b).  Eliminates
            # the O(|B0|^2) cancellation for the positivity check too.
            if E_pert !== nothing
                e_pert_val = recovery_mode == CT_CELL_B_POINT6 ?
                    ct_scalar_average_to_point6(E_pert, inverse_volume, ii, jj, kk) :
                    @inbounds E_pert[ii,jj,kk]
                _, kinetic, new_magnetic, new_internal, new_pressure =
                    ct_split_raw_thermo_from_epert(
                        rho, momentum_x, momentum_y, momentum_z,
                        e_pert_val,
                        bcell[1], bcell[2], bcell[3],
                        bgx, bgy, bgz, gamma,
                    )
            else
                _, kinetic, new_magnetic, new_internal, new_pressure =
                    mhd_raw_thermo_components_split(
                        rho, momentum_x, momentum_y, momentum_z, energy,
                        bcell[1]+bgx, bcell[2]+bgy, bcell[3]+bgz,
                        bgx, bgy, bgz, gamma,
                    )
            end
        else
            _, kinetic, new_magnetic, new_internal, new_pressure =
                mhd_raw_thermo_components_split(
                    rho, momentum_x, momentum_y, momentum_z, energy,
                    bcell[1]+bgx, bcell[2]+bgy, bcell[3]+bgz,
                    bgx, bgy, bgz, gamma,
                )
        end
    else
        _, kinetic, new_magnetic, new_internal, new_pressure =
            mhd_raw_thermo_components(
                rho, momentum_x, momentum_y, momentum_z, energy,
                new_bx, new_by, new_bz, gamma,
            )
        @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
            if rho_e_aux !== nothing && new_internal <
               CT_DUAL_E_CONDITION_ENTER * max(kinetic + new_magnetic, eps(FT))
                new_internal = ct_carrier_pressure_candidate(
                    rho_e_aux[ii,jj,kk], rho, gamma, new_internal)
                new_pressure = mhd_thermodynamic_pressure(rho, new_internal, gamma)
            end
        end
    end
    if ct_thermodynamic_state_is_positive(
        rho, kinetic, new_magnetic, new_internal, new_pressure, energy,
    )
        return
    end

    old_pressure = if recovery_mode == CT_CELL_B_POINT6
        @inbounds Q[ii,jj,kk,5]
    elseif background_cell !== nothing
        @inbounds begin
            bgx = background_cell[ii,jj,kk,1]
            bgy = background_cell[ii,jj,kk,2]
            bgz = background_cell[ii,jj,kk,3]
        end
        @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
            if E_pert !== nothing
                @inbounds ct_split_raw_thermo_from_epert(
                    rho,momentum_x,momentum_y,momentum_z,
                    E_pert[ii,jj,kk],
                    old_bx - bgx, old_by - bgy, old_bz - bgz,
                    bgx, bgy, bgz, gamma,
                )[5]
            else
                mhd_raw_thermo_components_split(
                    rho,momentum_x,momentum_y,momentum_z,energy,
                    old_bx, old_by, old_bz,
                    bgx, bgy, bgz, gamma,
                )[5]
            end
        else
            mhd_raw_thermo_components_split(
                rho,momentum_x,momentum_y,momentum_z,energy,
                old_bx, old_by, old_bz,
                bgx, bgy, bgz, gamma,
            )[5]
        end
    else
        mhd_raw_thermo_components(
            rho,momentum_x,momentum_y,momentum_z,energy,
            old_bx,old_by,old_bz,gamma,
        )[5]
    end

    if _ct_try_claim!(meta)
        @inbounds begin
            meta[2] = CT_POS_SITE_POST_CT_RECONCILE
            meta[3] = Int32(0)
            meta[4] = Int32(0)
            meta[5] = ii
            meta[6] = jj
            meta[7] = kk
            values[1] = rho
            values[2] = kinetic
            values[3] = new_magnetic
            values[4] = new_internal
            values[5] = new_pressure
            values[6] = new_bx
            values[7] = new_by
            values[8] = new_bz
            values[9] = old_pressure
            values[10] = energy
            values[11] = old_bx
            values[12] = old_by
            values[13] = old_bz
            values[14] = FT(NaN)
            values[15] = FT(NaN)
            values[16] = FT(NaN)
            values[17] = FT(NaN)
        end
    end
    return
end

include(joinpath(@__DIR__, "ct_positivity_fofc.jl"))

@inline function _ct_record_pressure_change!(
    meta, values,
    direction::Int32, side::Int32,
    i::Int32, j::Int32, k::Int32,
    before, after, bface,
)
    _, _, _, _, p_before = mhd_raw_thermo(before, γ)
    rho, kinetic, magnetic, internal, p_after = mhd_raw_thermo(after, γ)
    # Pressure is reconstructed as (gamma-1)*(U5-K-M).  In the low-beta
    # regime U5, K, and M are O(1e4) while p is O(1e2), so a tolerance based
    # only on |p| can reject the roundoff of a mathematically exact
    # `ct_impose_face_bn_preserve_p` transaction.  Scale the audit by the
    # operands of that subtraction while retaining a tight 64-ulp bound.
    _, kinetic_before, magnetic_before, internal_before, _ =
        mhd_raw_thermo(before, γ)
    cancellation_scale = max(
        one(FT), abs(before[5]), abs(after[5]),
        abs(kinetic_before), abs(magnetic_before),
        abs(kinetic), abs(magnetic), abs(internal_before), abs(internal),
    )
    tol = FT(64) * eps(FT) * cancellation_scale * max(
        one(FT), abs(γ - one(FT)),
    )
    changed = !(isfinite(p_before) && isfinite(p_after)) ||
              abs(p_after - p_before) > tol
    if !changed
        return false
    end

    _ct_store_failure!(
        meta, values, CT_POS_SITE_FACE_B_INVARIANT,
        direction, side, i, j, k, after, bface,
        rho, kinetic, magnetic, internal, p_after, before,
    )
    return true
end

function ct_reset_positivity!(meta, values)
    fill!(meta, Int32(0))
    fill!(values, zero(eltype(values)))
    return nothing
end

function ct_reset_positivity_violation!(meta, values)
    fill!(view(meta, 1:CT_POS_FAILURE_META_LEN), Int32(0))
    fill!(values, zero(eltype(values)))
    return nothing
end

function ct_reset_fofc_iteration!(meta, values)
    ct_reset_positivity_violation!(meta,values)
    fill!(view(meta,CT_POS_FOFC_NEW_CELL_COUNT:CT_POS_FOFC_BAD_CELL_COUNT),
          Int32(0))
    fill!(view(meta,CT_POS_FOFC_REDUCED_CELL_COUNT:
                    CT_POS_FOFC_UNRECOVERABLE_COUNT),Int32(0))
    return nothing
end

function ct_fofc_iteration_counts(meta)
    meta_h = Array(meta)
    return (
        new_cells=Int(meta_h[CT_POS_FOFC_NEW_CELL_COUNT]),
        bad_cells=Int(meta_h[CT_POS_FOFC_BAD_CELL_COUNT]),
        reduced_cells=Int(meta_h[CT_POS_FOFC_REDUCED_CELL_COUNT]),
        unrecoverable_cells=Int(meta_h[CT_POS_FOFC_UNRECOVERABLE_COUNT]),
    )
end

function ct_point6_unrecoverable_count(meta)
    meta_h = Array(meta)
    return Int(meta_h[CT_POS_POINT6_UNRECOVERABLE_COUNT])
end

function ct_positivity_snapshot(meta, values)
    return Array(meta), Array(values)
end

function ct_fallback_counts(meta)
    meta_h = Array(meta)
    return (
        weno_to_plm=Int(meta_h[CT_POS_WENO_TO_PLM_COUNT]),
        plm_to_first=Int(meta_h[CT_POS_PLM_TO_FIRST_COUNT]),
        hlld_to_hlle=Int(meta_h[CT_POS_HLLD_TO_HLLE_COUNT]),
        characteristic_limited=Int(
            meta_h[CT_POS_CHARACTERISTIC_LIMIT_COUNT],
        ),
        point6_to_ao=Int(meta_h[CT_POS_POINT6_TO_AO_COUNT]),
        point6_limited=Int(meta_h[CT_POS_POINT6_LIMIT_COUNT]),
        face_p2a_to_ao=Int(meta_h[CT_POS_FACE_P2A_TO_AO_COUNT]),
        face_p2a_to_midpoint=Int(meta_h[CT_POS_FACE_P2A_TO_MIDPOINT_COUNT]),
        fofc_cells=Int(meta_h[CT_POS_FOFC_CELL_COUNT]),
        fofc_faces=Int(meta_h[CT_POS_FOFC_FACE_COUNT]),
        fofc_limited=Int(meta_h[CT_POS_FOFC_LIMIT_COUNT]),
    )
end

function ct_check_positivity_or_abort!(
    meta, values;
    rank::Integer, block::Integer, step::Integer, rk_stage::Integer,
    periodic_context=nothing,
    defer_throw::Bool=false,
)
    meta_h = Array(meta)
    if meta_h[1] == Int32(0)
        return defer_throw ? nothing : false
    end
    values_h = Array(values)

    site_names = (
        "reconstruction before face-B",
        "face-B pressure invariant",
        "HLLD input",
        "post-hydro/pre-CT cell",
        "post-CT-sync cell",
        "ghost primitive refresh",
        "pre-CT-sync B/energy transition",
        "primitive finalize floor",
        "post-CT-state reconciliation",
        "FOFC corrected candidate",
        "FOFC no-transport anchor",
    )
    site = Int(meta_h[2])
    site_name = 1 <= site <= length(site_names) ? site_names[site] : "unknown"
    message =
        "STRICT CT POSITIVITY VIOLATION: rank=$(rank) block=$(block) " *
        "step=$(step) rk_stage=$(rk_stage) site=$(site)($(site_name)) " *
        "direction=$(meta_h[3]) side=$(meta_h[4]) " *
        "index=($(meta_h[5]),$(meta_h[6]),$(meta_h[7]))\n" *
        "  rho=$(values_h[1]) KE=$(values_h[2]) ME=$(values_h[3]) " *
        "raw_ei=$(values_h[4]) raw_p=$(values_h[5])\n" *
        "  B=($(values_h[6]),$(values_h[7]),$(values_h[8])) " *
        "face_B=$(values_h[9]) U5=$(values_h[10])"
    # The reported index is the ghost-padded cell (i+NG, j+NG, k+NG); the
    # strict kernel records meta[5:7] from the padded (ii,jj,kk) it was called
    # with.  Spelling both out here stops a padded index from being read as a
    # block-global or block-local one, which is how two different cells end up
    # being compared against each other.
    message *= "\n  index_semantics=ghost_padded" *
        " index_local_1based=($(meta_h[5]-NG),$(meta_h[6]-NG),$(meta_h[7]-NG))"
    # Same-source dual-energy provenance.  Printed here, inside the abort
    # message, because this is the ONLY point at which the deciding
    # representation is known; a diagnostic that runs after this function
    # returns never executes on a failing step.
    if length(values_h) >= CT_POS_VALUE_LEN
        message *= "\n  branch=$(ct_pos_branch_name(values_h[CT_POS_VAL_BRANCH]))" *
            " raw_ei_primary=$(values_h[CT_POS_VAL_RAW_EI_PRIMARY])" *
            " carrier_q=$(values_h[CT_POS_VAL_CARRIER_Q])" *
            " carrier_usable=$(values_h[CT_POS_VAL_CARRIER_USABLE])" *
            "\n  note: ME/raw_ei use Q[B]; when branch=carrier the verdict used" *
            " the carrier, not U5-KE-ME"
    end
    if site == Int(CT_POS_SITE_POST_CT_RECONCILE)
        message *=
            "\n  old_B=($(values_h[11]),$(values_h[12]),$(values_h[13])) " *
            "old_p=$(values_h[9])"
    elseif site == Int(CT_POS_SITE_FINALIZE_FLOOR)
        message *=
            "\n  rho_floor=$(values_h[11]) p_floor=$(values_h[12]) " *
            "T=$(values_h[13])\n" *
            "  center=($(values_h[14]),$(values_h[15]),$(values_h[16])) " *
            "logical_boundary_distance=$(values_h[17])"
    elseif site == Int(CT_POS_SITE_FACE_B_INVARIANT)
        message *=
            "\n  before_p=$(values_h[11]) " *
            "before_B=($(values_h[12]),$(values_h[13]),$(values_h[14])) " *
            "before_U5=$(values_h[15])"
    elseif site == Int(CT_POS_SITE_RECONSTRUCTED) && values_h[11] != zero(FT)
        message *=
            "\n  recon_writer=$(Int(round(values_h[11]))) " *
            "primitive_rho=$(values_h[12]) primitive_p=$(values_h[13]) " *
            "primitive_B=($(values_h[14]),$(values_h[15]),$(values_h[16])) " *
            "primitive_psi=$(values_h[17])"
    end
    if periodic_context !== nothing
        # Failure-only host diagnostic.  A positivity tripwire in a periodic
        # ghost must distinguish a genuinely invalid physical owner from a
        # stale/corrupted ghost carrier before any fallback is considered.
        try
            dims = periodic_context.dims
            periodic = periodic_context.periodic
            failed = (Int(meta_h[5]), Int(meta_h[6]), Int(meta_h[7]))
            owner = ntuple(Val(3)) do axis
                periodic[axis] ?
                    NG + mod(failed[axis] - NG - 1, dims[axis]) + 1 :
                    failed[axis]
            end
            if owner != failed
                oi, oj, ok = owner
                owner_q = vec(Array(periodic_context.Q[
                    oi:oi, oj:oj, ok:ok, :,
                ]))
                owner_u = vec(Array(periodic_context.U[
                    oi:oi, oj:oj, ok:ok, :,
                ]))
                owner_epert = periodic_context.E_pert === nothing ? NaN :
                    Array(periodic_context.E_pert[
                        oi:oi, oj:oj, ok:ok,
                    ])[]
                message *=
                    "\n  periodic_owner_index=$(owner) " *
                    "owner_rho=$(owner_q[1]) owner_p=$(owner_q[5]) " *
                    "owner_B=($(owner_q[QBX]),$(owner_q[QBY])," *
                    "$(owner_q[QBZ])) owner_U5=$(owner_u[5]) " *
                    "owner_Epert=$(owner_epert)"
            end
        catch diagnostic_error
            message *=
                "\n  periodic_owner_diagnostic_unavailable=" *
                "$(sprint(showerror, diagnostic_error))"
        end
    end
    if defer_throw
        return message
    end
    printstyled(message * "\n", color=:red)
    flush(stdout)
    MPI.Abort(MPI.COMM_WORLD, 86)
    return true
end

function ct_abort_collective_positivity!(
    local_message::Union{Nothing,AbstractString};
    context::AbstractString,
    comm=nothing,
)
    multi_rank = comm !== nothing &&
        isdefined(@__MODULE__, :MPI) &&
        isdefined(MPI, :Initialized) &&
        isdefined(MPI, :Comm_size) &&
        MPI.Initialized() &&
        MPI.Comm_size(comm) > 1
    if multi_rank
        local_flag = local_message === nothing ? Int32(0) : Int32(1)
        global_failures = Int(MPI.Allreduce(local_flag, +, comm))
        if global_failures > 0
            message = local_message !== nothing ? local_message :
                "STRICT CT POSITIVITY VIOLATION on another MPI rank in $context (failing_ranks=$global_failures)"
            printstyled(message * "\n", color=:red)
            flush(stdout)
            MPI.Abort(MPI.COMM_WORLD, 86)
        end
        return false
    elseif local_message !== nothing
        printstyled(local_message * "\n", color=:red)
        flush(stdout)
        MPI.Abort(MPI.COMM_WORLD, 86)
        return true
    end
    return false
end
