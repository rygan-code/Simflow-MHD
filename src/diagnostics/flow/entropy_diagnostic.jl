# ─── Entropy diagnostic kernel ───
# Adiabatic runs use the scaled mathematical entropy
# -rho*(log(p)-gamma*log(rho))/Vol. Isothermal MHD instead uses its convex
# free-energy entropy: (carrier-p+c_s^2*rho*log(rho/rho_ref))/Vol.
# The caller performs the global sum and MPI reduction.
# Runs every 100 steps for all flow configurations.
function entropy_total_kernel!(
    entropy_out, U, Q, Vol, gamma_local::FT, density_reference::FT,
    NG_::Int32, Nx_::Int32, Ny_::Int32, Nz_::Int32,
    B0_cell=nothing, E_pert=nothing, rho_e_aux=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i <= NG_ || i > Nx_ + NG_; return; end
    if j <= NG_ || j > Ny_ + NG_; return; end
    if k <= NG_ || k > Nz_ + NG_; return; end
    @inbounds begin
        rho = U[i, j, k, 1]
        momentum_x = U[i, j, k, 2]
        momentum_y = U[i, j, k, 3]
        momentum_z = U[i, j, k, 4]
        carrier = U[i, j, k, 5]
        @static if equation_type == :MHD && isothermal_mhd
            sound_speed_squared = Rg * isothermal_temperature
            pressure = sound_speed_squared * rho
            if rho > zero(FT) && isfinite(rho) && isfinite(carrier) &&
               sound_speed_squared > zero(FT) &&
               isfinite(sound_speed_squared) && isfinite(pressure) &&
               density_reference > zero(FT) && isfinite(density_reference)
                entropy_density = mhd_isothermal_entropy_density(
                    rho, carrier, sound_speed_squared, density_reference,
                )
                entropy_out[i, j, k] = isfinite(entropy_density) ?
                    entropy_density / Vol[i, j, k] : FT(NaN)
            else
                entropy_out[i, j, k] = FT(NaN)
            end
        else
            velocity_x = momentum_x / rho
            velocity_y = momentum_y / rho
            velocity_z = momentum_z / rho
            kinetic_specific = FT(0.5) * (
                velocity_x*velocity_x + velocity_y*velocity_y +
                velocity_z*velocity_z
            )
            @static if equation_type == :MHD
                # Physical MHD pressure semantics identical to the Q/state
                # recovery: with the split-field low-beta conditioning
                # (E_pert + B0_cell present) use the E_pert-based pressure
                # (ct_split_raw_thermo_from_epert, the same recovery the
                # strict floor check consumes); otherwise subtract the full
                # magnetic energy |Q[B]|^2/(2 mu0) from the carrier.  The
                # legacy adiabatic formula (gamma-1)*(U5-KE) ignored the
                # magnetic energy and reported spurious NaN at strong-B0
                # cells while the recovered thermodynamic pressure is valid.
                @static if @isdefined(ct_primitive_recovery) &&
                           @isdefined(CT_PRIMITIVE_POINT6) &&
                           ct_primitive_recovery == CT_PRIMITIVE_POINT6
                    # POINT6 stores a cell-average carrier in U but a recovered
                    # point state in Q.  Combining U_avg with B_point recreates
                    # the low-beta cancellation that the production recovery
                    # has already resolved and can report NaN for an admissible
                    # state.  Entropy is observational, so consume the same
                    # accepted point pressure that reconstruction/positivity use.
                    pressure = Q[i, j, k, 5]
                else
                    bx = Q[i, j, k, QBX]
                    by = Q[i, j, k, QBY]
                    bz = Q[i, j, k, QBZ]
                    if B0_cell !== nothing
                        bgx = B0_cell[i, j, k, 1]
                        bgy = B0_cell[i, j, k, 2]
                        bgz = B0_cell[i, j, k, 3]
                        perturbation_x = bx - bgx
                        perturbation_y = by - bgy
                        perturbation_z = bz - bgz
                        background_squared = bgx*bgx + bgy*bgy + bgz*bgz
                        perturbation_squared = perturbation_x*perturbation_x +
                            perturbation_y*perturbation_y + perturbation_z*perturbation_z
                        background_dot_perturbation = bgx*perturbation_x +
                            bgy*perturbation_y + bgz*perturbation_z
                        magnetic = (FT(0.5)*background_squared +
                            background_dot_perturbation + FT(0.5)*perturbation_squared) *
                            INV_MU0_SI
                        kinetic = rho * kinetic_specific
                        if E_pert !== nothing
                            _,kinetic,_,internal,pressure = ct_split_raw_thermo_from_epert(
                                rho, momentum_x, momentum_y, momentum_z,
                                E_pert[i, j, k], perturbation_x, perturbation_y,
                                perturbation_z, bgx, bgy, bgz, gamma_local,
                            )
                        else
                            internal = carrier - kinetic - magnetic
                            pressure = mhd_thermodynamic_pressure(rho, internal, gamma_local)
                        end
                        @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                            if rho_e_aux !== nothing &&
                               internal < CT_DUAL_E_CONDITION_ENTER * max(magnetic + kinetic, eps(FT))
                                pressure = mhd_thermodynamic_pressure(
                                    rho, ct_carrier_pressure_candidate(
                                        rho_e_aux[i, j, k], rho, gamma_local, internal),
                                    gamma_local,
                                )
                            end
                        end
                    else
                        magnetic = FT(0.5) * INV_MU0_SI *
                            (bx*bx + by*by + bz*bz)
                        pressure = (gamma_local - one(FT)) * (
                            carrier - rho*kinetic_specific - magnetic
                        )
                        @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                            if rho_e_aux !== nothing &&
                               carrier - rho*kinetic_specific - magnetic <
                               CT_DUAL_E_CONDITION_ENTER * max(magnetic + rho*kinetic_specific, eps(FT))
                                pressure = mhd_thermodynamic_pressure(
                                    rho, ct_carrier_pressure_candidate(
                                        rho_e_aux[i,j,k], rho, gamma_local,
                                        carrier - rho*kinetic_specific - magnetic),
                                    gamma_local)
                            end
                        end
                    end
                end
            else
                pressure = (gamma_local - one(FT)) * (
                    carrier - rho*kinetic_specific
                )
            end
            if pressure > zero(FT) && rho > zero(FT)
                specific_entropy =
                    log(pressure) - gamma_local * log(rho)
                entropy_out[i, j, k] =
                    -rho * specific_entropy / Vol[i, j, k]
            else
                entropy_out[i, j, k] = FT(NaN)
            end
        end
    end
    return
end
