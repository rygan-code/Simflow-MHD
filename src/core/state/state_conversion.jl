# Conversions between conservative and primitive cell states.

# Range: 1+NG -> N+NG
if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "mhd_units.jl"))
end

if !@isdefined(POSITIVITY_POLICY_LOADED)
    include(joinpath(@__DIR__, "..", "config", "positivity_policy.jl"))
end

# CT cell state accessor. Persistent CT U stores only hydro variables;
# reconstruction and diagnostics still expose the full 9-component MHD state.
@inline function ct_cell_state_component(U, Q, i, j, k, n)
    @static if equation_type == :MHD && ct_mode
        if n <= Nhydro
            @inbounds return U[i, j, k, n]
        elseif n == UBX
            @inbounds return Q[i, j, k, QBX]
        elseif n == UBY
            @inbounds return Q[i, j, k, QBY]
        elseif n == UBZ
            @inbounds return Q[i, j, k, QBZ]
        else
            return zero(FT)
        end
    else
        @inbounds return U[i, j, k, n]
    end
end

@inline function ct_cell_magnetic(U, Q, i, j, k)
    return SVector{3,FT}(
        ct_cell_state_component(U, Q, i, j, k, UBX),
        ct_cell_state_component(U, Q, i, j, k, UBY),
        ct_cell_state_component(U, Q, i, j, k, UBZ),
    )
end

# CT + isothermal MHD has no thermodynamic energy equation. U[5] is only a
# finite compatibility carrier, while rho and momentum are still evolved by
# the hydro flux. During a CT stage the authoritative face-B update is
# intentionally delayed, so repair the hydro part here using the current
# cell-centered Q[B]. This branch is compile-time excluded from compressible
# and GLM paths.
@inline function ct_validate_isothermal_hydro_state!(U, Q, i, j, k,
    repair_count=nothing)
    @static if equation_type == :MHD && ct_mode && isothermal_mhd
        @inbounds begin
            rho_raw = U[i, j, k, 1]
            mx_raw = U[i, j, k, 2]
            my_raw = U[i, j, k, 3]
            mz_raw = U[i, j, k, 4]
            energy_raw = U[i, j, k, 5]
            bx = Q[i, j, k, QBX]
            by = Q[i, j, k, QBY]
            bz = Q[i, j, k, QBZ]
        end

        thermal_coefficient = Rg * isothermal_temperature
        rho_valid = isfinite(rho_raw) && rho_raw > zero(FT)
        momentum_valid = isfinite(mx_raw) && isfinite(my_raw) &&
                         isfinite(mz_raw)
        velocity_valid = false
        if rho_valid && momentum_valid
            u = mx_raw / rho_raw
            v = my_raw / rho_raw
            w = mz_raw / rho_raw
            velocity_valid = isfinite(u) && isfinite(v) && isfinite(w)
        end
        magnetic_valid = isfinite(bx) && isfinite(by) && isfinite(bz)

        needs_repair = positivity_is_invalid(rho_raw, rho_raw*thermal_coefficient) ||
                       !momentum_valid || !velocity_valid ||
                       !isfinite(energy_raw) || !magnetic_valid
        needs_repair || return true
        if repair_count !== nothing
            gpu_atomic_add!(repair_count, 1, Int32(1))
        end
        @inbounds for qn in 1:6
            Q[i, j, k, qn] = FT(NaN)
        end
        @inbounds Q[i, j, k, QPSI] = zero(FT)
        return false
    end
    return true
end

@inline function _recover_thermodynamic_cell!(U,Q,ii,jj,kk,
                                            repair_count=nothing)
    @inbounds old_state = SVector{5,FT}(ntuple(variable -> U[ii,jj,kk,variable],Val(5)))
    density = old_state[1]
    valid_density = isfinite(density) && density > zero(FT)
    inverse_density = valid_density ? inv(density) : FT(NaN)
    velocity = SVector{3,FT}(old_state[2],old_state[3],old_state[4])*inverse_density
    kinetic = valid_density ? FT(0.5)*density*sum(abs2,velocity) : FT(NaN)
    @static if equation_type == :MHD
        @inbounds magnetic = SVector{3,FT}(U[ii,jj,kk,UBX],U[ii,jj,kk,UBY],U[ii,jj,kk,UBZ])
        magnetic_energy = FT(0.5)*INV_MU0_SI*sum(abs2,magnetic)
    else
        magnetic_energy = zero(FT)
    end
    pressure = isothermal_mhd ?
        (valid_density ? density*Rg*isothermal_temperature : FT(NaN)) :
        (γ-one(FT))*(old_state[5]-kinetic-magnetic_energy)
    if positivity_is_invalid(density,pressure) || !all(isfinite,velocity) || !isfinite(magnetic_energy)
        if repair_count !== nothing
            gpu_atomic_add!(repair_count,1,Int32(1))
        end
        @inbounds begin
            Q[ii,jj,kk,1] = FT(NaN)
            Q[ii,jj,kk,2] = FT(NaN)
            Q[ii,jj,kk,3] = FT(NaN)
            Q[ii,jj,kk,4] = FT(NaN)
            Q[ii,jj,kk,5] = FT(NaN)
            Q[ii,jj,kk,6] = FT(NaN)
        end
        @static if equation_type == :MHD
            @inbounds begin
                Q[ii,jj,kk,QBX] = magnetic[1]
                Q[ii,jj,kk,QBY] = magnetic[2]
                Q[ii,jj,kk,QBZ] = magnetic[3]
                Q[ii,jj,kk,QPSI] = U[ii,jj,kk,UPSI]
            end
        end
        return
    end
    @inbounds begin
        Q[ii,jj,kk,1] = density
        Q[ii,jj,kk,2] = velocity[1]
        Q[ii,jj,kk,3] = velocity[2]
        Q[ii,jj,kk,4] = velocity[3]
        Q[ii,jj,kk,5] = pressure
        Q[ii,jj,kk,6] = pressure/(density*Rg)
    end
    @static if equation_type == :MHD
        @inbounds begin
            Q[ii,jj,kk,QBX] = magnetic[1]
            Q[ii,jj,kk,QBY] = magnetic[2]
            Q[ii,jj,kk,QBZ] = magnetic[3]
            Q[ii,jj,kk,QPSI] = U[ii,jj,kk,UPSI]
        end
    end
    return
end

@inline function _recover_ct_compressible_cell!(
    U, Q, i, j, k,
    repair_count=nothing,
    E_pert=nothing, rho_e_aux=nothing, B0_cell=nothing,
)
    @inbounds old_state = SVector{5,FT}(ntuple(variable -> U[i, j, k, variable], Val(5)))
    rho_raw = old_state[1]
    mx_raw, my_raw, mz_raw, energy_raw = old_state[2], old_state[3], old_state[4], old_state[5]
    rho_pos = isfinite(rho_raw) && rho_raw > zero(FT)
    inv_rho_raw = rho_pos ? one(FT) / rho_raw : FT(NaN)
    u = mx_raw * inv_rho_raw
    v = my_raw * inv_rho_raw
    w = mz_raw * inv_rho_raw
    @inbounds Bx = Q[i, j, k, QBX]
    @inbounds By = Q[i, j, k, QBY]
    @inbounds Bz = Q[i, j, k, QBZ]
    B2 = Bx * Bx + By * By + Bz * Bz
    mag = FT(0.5) * B2 * INV_MU0_SI
    kinetic = rho_pos ? FT(0.5) * rho_raw * (u * u + v * v + w * w) : FT(NaN)
    use_lowbeta = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        true
    else
        false
    end
    raw_ei = if use_lowbeta && E_pert !== nothing
        if B0_cell !== nothing
            @inbounds begin
                b0x = B0_cell[i, j, k, 1]
                b0y = B0_cell[i, j, k, 2]
                b0z = B0_cell[i, j, k, 3]
            end
            bx = Bx - b0x
            by = By - b0y
            bz = Bz - b0z
            delta_m = (b0x * bx + b0y * by + b0z * bz +
                       FT(0.5) * (bx * bx + by * by + bz * bz)) * INV_MU0_SI
            @inbounds E_pert[i, j, k] - kinetic - delta_m
        else
            @inbounds E_pert[i, j, k] - kinetic - mag
        end
    elseif B0_cell !== nothing
        @inbounds begin
            b0x = B0_cell[i, j, k, 1]
            b0y = B0_cell[i, j, k, 2]
            b0z = B0_cell[i, j, k, 3]
        end
        bx = Bx - b0x
        by = By - b0y
        bz = Bz - b0z
        bg2 = b0x * b0x + b0y * b0y + b0z * b0z
        b2 = bx * bx + by * by + bz * bz
        bg_dot_b = b0x * bx + b0y * by + b0z * bz
        energy_raw - kinetic - (FT(0.5) * bg2 + bg_dot_b + FT(0.5) * b2) * INV_MU0_SI
    else
        energy_raw - kinetic - mag
    end
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing
            enter_ratio = @static if @isdefined(CT_DUAL_E_CONDITION_ENTER)
                CT_DUAL_E_CONDITION_ENTER
            else
                FT(0.05)
            end
            if rho_pos && isfinite(energy_raw) && isfinite(mag) && isfinite(raw_ei) &&
               raw_ei < enter_ratio * max(kinetic + mag, eps(FT))
                @inbounds raw_ei = ct_carrier_pressure_candidate(
                    rho_e_aux[i, j, k], rho_raw, γ, raw_ei,
                )
            end
        end
    end
    raw_p = (γ - one(FT)) * raw_ei

    epert_invalid = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && !isfinite(@inbounds(E_pert[i, j, k]))
    else
        false
    end
    invalid = positivity_is_invalid(rho_raw, raw_p) || !all(isfinite, (u, v, w)) ||
        !isfinite(B2) || !isfinite(energy_raw) || epert_invalid
    if invalid
        if repair_count !== nothing
            gpu_atomic_add!(repair_count, 1, Int32(1))
        end
        @inbounds for qn in 1:6
            Q[i, j, k, qn] = FT(NaN)
        end
        @inbounds begin
            Q[i, j, k, 7] = Bx; Q[i, j, k, 8] = By; Q[i, j, k, 9] = Bz
            Q[i, j, k, QPSI] = zero(FT)
        end
        return
    end
    rho = rho_raw
    p = raw_p

    T = p / (rho * Rg)
    @inbounds begin
        Q[i, j, k, 1] = rho; Q[i, j, k, 2] = u; Q[i, j, k, 3] = v; Q[i, j, k, 4] = w
        Q[i, j, k, 5] = p;   Q[i, j, k, 6] = T
        Q[i, j, k, 7] = Bx;  Q[i, j, k, 8] = By; Q[i, j, k, 9] = Bz
        Q[i, j, k, QPSI] = zero(FT)
    end
    return
end

function c2Prim(U, Q, nxp, nyp, nzp,
               repair_count=nothing,
               E_pert=nothing,rho_e_aux=nothing,B0_cell=nothing)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > nyp+NG || k > nzp+NG || i < NG+1 || j < NG+1 || k < NG+1
        return
    end

    

    # MHD mode: U = (ρ, ρu, ρv, ρw, ρE, Bx, By, Bz, ψ) → Q = (ρ, u, v, w, p, T, Bx, By, Bz, ψ)
    if equation_type == :MHD
        @static if !ct_mode
            _recover_thermodynamic_cell!(U,Q,i,j,k,repair_count)
            return
        end
        @static if ct_mode && !isothermal_mhd
            _recover_ct_compressible_cell!(
                U, Q, i, j, k,
                repair_count,
                E_pert, rho_e_aux, B0_cell,
            )
            return
        end
        @static if ct_mode && isothermal_mhd
            ct_validate_isothermal_hydro_state!(U, Q, i, j, k,
                repair_count) || return
        end
        @inbounds ρ = U[i, j, k, 1]
        ρinv = one(FT) / ρ
        @inbounds u = U[i, j, k, 2] * ρinv
        @inbounds v = U[i, j, k, 3] * ρinv
        @inbounds w = U[i, j, k, 4] * ρinv
        @inbounds Bx = Q[i, j, k, QBX]
        @inbounds By = Q[i, j, k, QBY]
        @inbounds Bz = Q[i, j, k, QBZ]
        p = ρ * Rg * isothermal_temperature
        T = isothermal_temperature
        @inbounds Q[i,j,k,1] = ρ;  Q[i,j,k,2] = u;  Q[i,j,k,3] = v;  Q[i,j,k,4] = w
        @inbounds Q[i,j,k,5] = p;  Q[i,j,k,6] = T
        @inbounds Q[i,j,k,7] = Bx; Q[i,j,k,8] = By; Q[i,j,k,9] = Bz
        @inbounds Q[i,j,k,QPSI] = zero(FT)
        return
    end

    _recover_thermodynamic_cell!(U,Q,i,j,k,repair_count)
    return
end

# Covers full padded domain
function c2Prim_global(U, Q, nxp, nyp, nzp,
                      repair_count=nothing,
                      E_pert=nothing,rho_e_aux=nothing,B0_cell=nothing)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG || i < 1 || j < 1 || k < 1
        return
    end

    

    # MHD mode
    if equation_type == :MHD
        @static if !ct_mode
            _recover_thermodynamic_cell!(U,Q,i,j,k,repair_count)
            return
        end
        @static if ct_mode && !isothermal_mhd
            _recover_ct_compressible_cell!(
                U, Q, i, j, k,
                repair_count,
                E_pert, rho_e_aux, B0_cell,
            )
            return
        end
        @static if ct_mode && isothermal_mhd
            ct_validate_isothermal_hydro_state!(U, Q, i, j, k,
                repair_count) || return
        end
        @inbounds ρ = U[i, j, k, 1]
        ρinv = one(FT) / ρ
        @inbounds u = U[i, j, k, 2] * ρinv
        @inbounds v = U[i, j, k, 3] * ρinv
        @inbounds w = U[i, j, k, 4] * ρinv
        @inbounds Bx = Q[i, j, k, QBX]
        @inbounds By = Q[i, j, k, QBY]
        @inbounds Bz = Q[i, j, k, QBZ]
        p = ρ * Rg * isothermal_temperature
        T = isothermal_temperature
        @inbounds Q[i,j,k,1] = ρ;  Q[i,j,k,2] = u;  Q[i,j,k,3] = v;  Q[i,j,k,4] = w
        @inbounds Q[i,j,k,5] = p;  Q[i,j,k,6] = T
        @inbounds Q[i,j,k,7] = Bx; Q[i,j,k,8] = By; Q[i,j,k,9] = Bz
        @inbounds Q[i,j,k,QPSI] = zero(FT)
        return
    end

    _recover_thermodynamic_cell!(U,Q,i,j,k,repair_count)
    return
end

# Range: 1+NG -> N+NG
function prim2c(U, Q, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > nyp+NG || k > nzp+NG || i < NG+1 || j < NG+1 || k < NG+1
        return
    end

    

    # MHD mode: Q = (ρ, u, v, w, p, T, Bx, By, Bz, ψ) → U = (ρ, ρu, ρv, ρw, ρE, Bx, By, Bz, ψ)
    if equation_type == :MHD
        @inbounds ρ = Q[i, j, k, 1]
        @inbounds u = Q[i, j, k, 2]; @inbounds v = Q[i, j, k, 3]; @inbounds w = Q[i, j, k, 4]
        @inbounds p = Q[i, j, k, 5]
        @inbounds Bx = Q[i, j, k, 7]; @inbounds By = Q[i, j, k, 8]; @inbounds Bz = Q[i, j, k, 9]
        B2 = Bx*Bx + By*By + Bz*Bz
        @inbounds U[i,j,k,1] = ρ
        @inbounds U[i,j,k,2] = ρ * u
        @inbounds U[i,j,k,3] = ρ * v
        @inbounds U[i,j,k,4] = ρ * w
        @inbounds U[i,j,k,5] = mhd_energy_density_from_primitive(
            ρ, u, v, w, p, Bx, By, Bz,
        )
        @static if !ct_mode
            @inbounds U[i,j,k,UBX] = Bx
        end
        @static if !ct_mode
            @inbounds U[i,j,k,UBY] = By
        end
        @static if !ct_mode
            @inbounds U[i,j,k,UBZ] = Bz
        end
        @static if !ct_mode
            @inbounds U[i,j,k,UPSI] = Q[i, j, k, QPSI]
        end
        return
    end

    @inbounds ρ = Q[i, j, k, 1]
    @inbounds u = Q[i, j, k, 2]
    @inbounds v = Q[i, j, k, 3]
    @inbounds w = Q[i, j, k, 4]
    @inbounds U[i, j, k, 1] = ρ
    @inbounds U[i, j, k, 2] = u * ρ
    @inbounds U[i, j, k, 3] = v * ρ
    @inbounds U[i, j, k, 4] = w * ρ
    @inbounds U[i, j, k, 5] = isothermal_mhd ?
        mhd_energy_density_from_primitive(
            ρ, u, v, w, Q[i, j, k, 5], zero(FT), zero(FT), zero(FT),
        ) :
        Q[i, j, k, 5]/(γ-1) + FT(0.5) * ρ * (u^2 + v^2 + w^2)
    return
end

# Range: 1+NG -> N+NG

function c2Prim_ghost(
    U, Q, nxp, nyp, nzp,
    physical_faces=(false, false, false, false, false, false),
    real_only::Bool=false,
    rho_e_aux=nothing,
    repair_count=nothing,
    E_pert=nothing,
    B0_cell=nothing,
    comm_faces=(false, false, false, false, false, false),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG || i < 1 || j < 1 || k < 1
        return
    end

    # The overlap producer needs the same physical-shell Q as the final halo
    # conversion, before any remote ghosts have arrived.
    if real_only && !(NG < i <= nxp+NG && NG < j <= nyp+NG && NG < k <= nzp+NG)
        return
    end

    @static if ct_mode
        physical =
            (physical_faces[1] && i <= NG) ||
            (physical_faces[2] && i > nxp + NG) ||
            (physical_faces[3] && j <= NG) ||
            (physical_faces[4] && j > nyp + NG) ||
            (physical_faces[5] && k <= NG) ||
            (physical_faces[6] && k > nzp + NG)
        comm =
            (comm_faces[1] && i <= NG) ||
            (comm_faces[2] && i > nxp + NG) ||
            (comm_faces[3] && j <= NG) ||
            (comm_faces[4] && j > nyp + NG) ||
            (comm_faces[5] && k <= NG) ||
            (comm_faces[6] && k > nzp + NG)
        (physical && !comm) && return
    end

    # Skip deep interior cells (leave an 4-cell outer shell to catch INTERFACE SMOOTHING updates to U)
    if i > NG+4 && i <= nxp+NG-4 && j > NG+4 && j <= nyp+NG-4 && k > NG+4 && k <= nzp+NG-4
        return
    end

    

    # The ghost/shell cache must use the same thermal carrier as real CT cells.
    @static if ct_mode && @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing && !isothermal_mhd
            @inbounds begin
                rho = U[i, j, k, 1]
                rho_pos = isfinite(rho) && rho > zero(FT)
                inv_rho = rho_pos ? one(FT) / rho : FT(NaN)
                u = U[i, j, k, 2] * inv_rho
                v = U[i, j, k, 3] * inv_rho
                w = U[i, j, k, 4] * inv_rho
                kinetic = rho_pos ? FT(0.5) * rho * (u * u + v * v + w * w) : FT(NaN)
                Bx = Q[i, j, k, QBX]
                By = Q[i, j, k, QBY]
                Bz = Q[i, j, k, QBZ]
                magnetic = FT(0.5) * INV_MU0_SI * (Bx * Bx + By * By + Bz * Bz)
                mag_finite = isfinite(magnetic)
                use_lowbeta = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
                    true
                else
                    false
                end
                internal = if use_lowbeta && E_pert !== nothing && B0_cell !== nothing
                    @inbounds begin
                        b0x = B0_cell[i, j, k, 1]
                        b0y = B0_cell[i, j, k, 2]
                        b0z = B0_cell[i, j, k, 3]
                    end
                    bx = Bx - b0x
                    by = By - b0y
                    bz = Bz - b0z
                    delta_m = (b0x * bx + b0y * by + b0z * bz +
                               FT(0.5) * (bx * bx + by * by + bz * bz)) * INV_MU0_SI
                    E_pert[i, j, k] - kinetic - delta_m
                elseif use_lowbeta && E_pert !== nothing
                    E_pert[i, j, k] - kinetic - magnetic
                elseif B0_cell !== nothing
                    @inbounds begin
                        b0x = B0_cell[i, j, k, 1]
                        b0y = B0_cell[i, j, k, 2]
                        b0z = B0_cell[i, j, k, 3]
                    end
                    bx = Bx - b0x
                    by = By - b0y
                    bz = Bz - b0z
                    bg2 = b0x * b0x + b0y * b0y + b0z * b0z
                    b2 = bx * bx + by * by + bz * bz
                    bg_dot_b = b0x * bx + b0y * by + b0z * bz
                    U[i, j, k, 5] - kinetic - (FT(0.5) * bg2 + bg_dot_b + FT(0.5) * b2) * INV_MU0_SI
                else
                    U[i, j, k, 5] - kinetic - magnetic
                end
                if rho_pos && isfinite(@inbounds(U[i, j, k, 5])) && mag_finite &&
                   isfinite(internal) && internal < CT_DUAL_E_CONDITION_ENTER * max(kinetic + magnetic, eps(FT))
                    internal = ct_carrier_pressure_candidate(
                        rho_e_aux[i, j, k], rho, γ, internal,
                    )
                end
                p = rho_pos ? mhd_thermodynamic_pressure(rho, internal, γ) : FT(NaN)
                epert_invalid = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
                    E_pert !== nothing && !isfinite(@inbounds(E_pert[i, j, k]))
                else
                    false
                end
                if positivity_is_invalid(rho, p) || !all(isfinite, (u, v, w)) ||
                   !mag_finite || !isfinite(@inbounds(U[i, j, k, 5])) || epert_invalid
                    if repair_count !== nothing
                        gpu_atomic_add!(repair_count, 1, Int32(1))
                    end
                    for qn in 1:6
                        Q[i, j, k, qn] = FT(NaN)
                    end
                    Q[i, j, k, 7] = Bx
                    Q[i, j, k, 8] = By
                    Q[i, j, k, 9] = Bz
                    Q[i, j, k, QPSI] = zero(FT)
                    return
                end
                rho_eff = rho
                p_eff = p
                Q[i, j, k, 1] = rho_eff
                Q[i, j, k, 2] = u
                Q[i, j, k, 3] = v
                Q[i, j, k, 4] = w
                Q[i, j, k, 5] = p_eff
                Q[i, j, k, 6] = p_eff / (rho_eff * Rg)
                Q[i, j, k, QPSI] = zero(FT)
            end
            return
        end
    end
    # MHD mode
    if equation_type == :MHD
        @static if !ct_mode
            _recover_thermodynamic_cell!(U,Q,i,j,k,repair_count)
            return
        end
        @static if ct_mode && !isothermal_mhd
            _recover_ct_compressible_cell!(
                U, Q, i, j, k,
                repair_count,
                E_pert, rho_e_aux, B0_cell,
            )
            return
        end
        @static if ct_mode && isothermal_mhd
            @inbounds begin
                rho_raw = U[i, j, k, 1]
                mx_raw = U[i, j, k, 2]
                my_raw = U[i, j, k, 3]
                mz_raw = U[i, j, k, 4]
                Bx = Q[i, j, k, QBX]
                By = Q[i, j, k, QBY]
                Bz = Q[i, j, k, QBZ]
            end
            thermal_coefficient = Rg * isothermal_temperature
            rho_pos = isfinite(rho_raw) && rho_raw > zero(FT)
            mom_finite = all(isfinite, (mx_raw, my_raw, mz_raw))
            vel_finite = false
            u = zero(FT)
            v = zero(FT)
            w = zero(FT)
            if rho_pos && mom_finite
                inv_raw = one(FT) / rho_raw
                u = mx_raw * inv_raw
                v = my_raw * inv_raw
                w = mz_raw * inv_raw
                vel_finite = all(isfinite, (u, v, w))
            end
            if positivity_is_invalid(rho_raw, rho_raw * thermal_coefficient) ||
               !vel_finite || !all(isfinite, (Bx, By, Bz))
                if repair_count !== nothing
                    gpu_atomic_add!(repair_count, 1, Int32(1))
                end
                @inbounds for qn in 1:6
                    Q[i, j, k, qn] = FT(NaN)
                end
                @inbounds Q[i, j, k, 7] = Bx
                @inbounds Q[i, j, k, 8] = By
                @inbounds Q[i, j, k, 9] = Bz
                @inbounds Q[i, j, k, QPSI] = zero(FT)
                return
            end
            ρ = rho_raw
            p = ρ * Rg * isothermal_temperature
            T = isothermal_temperature
            @inbounds Q[i, j, k, 1] = ρ;  Q[i, j, k, 2] = u;  Q[i, j, k, 3] = v;  Q[i, j, k, 4] = w
            @inbounds Q[i, j, k, 5] = p;  Q[i, j, k, 6] = T
            @inbounds Q[i, j, k, 7] = Bx; Q[i, j, k, 8] = By; Q[i, j, k, 9] = Bz
            @inbounds Q[i, j, k, QPSI] = zero(FT)
            return
        end
    end

    _recover_thermodynamic_cell!(U,Q,i,j,k,repair_count)
    # NOTE: Do NOT write back to U — ghost U must remain exactly as received
    # from MPI exchange to avoid systematic floating-point energy drift.
    return
end
