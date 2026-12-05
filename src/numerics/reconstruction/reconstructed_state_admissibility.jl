# Shared admissibility check for reconstructed interface states.

@inline function _structured_reconstruction_floors()
    rho_min = @static if @isdefined(density_floor)
        max(FT(density_floor), zero(FT))
    else
        zero(FT)
    end
    ei_min = @static if @isdefined(isothermal_mhd) && isothermal_mhd
        zero(FT)
    else
        @static if @isdefined(pressure_floor)
            max(FT(pressure_floor) / (FT(γ) - one(FT)), zero(FT))
        else
            zero(FT)
        end
    end
    return rho_min, ei_min
end

@inline function _structured_reconstructed_state_admissible(
    rho::FT, rhou2::FT, energy::FT, b2::FT, rho_min::FT, ei_min::FT,
)
    rho_ok = isfinite(rho) && (rho_min > zero(FT) ? rho >= rho_min : rho > zero(FT))
    rho_ok || return false
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return isfinite(rhou2) && isfinite(energy) && isfinite(b2)
    else
        e_eff = energy
        @static if equation_type == :MHD
            e_eff -= FT(0.5) * b2 * INV_MU0_SI
        end
        rho_e = rho * e_eff
        half_rhou2 = FT(0.5) * rhou2
        if isfinite(rho_e) && isfinite(half_rhou2) && (iszero(e_eff) || !iszero(rho_e))
            num = rho_e - half_rhou2
            if ei_min > zero(FT)
                rhs = rho * ei_min
                return isfinite(rhs) ? (num >= rhs) : ((e_eff - half_rhou2 / rho) >= ei_min)
            end
            return num > zero(FT)
        end
        ei = e_eff - half_rhou2 / rho
        return isfinite(ei) && (ei_min > zero(FT) ? ei >= ei_min : ei > zero(FT))
    end
end
