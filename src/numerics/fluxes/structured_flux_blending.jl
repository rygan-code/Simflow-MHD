# Riemann flux blending for structured face reconstruction.

@inline function _blend_compressible_flux(UL_vec, UR_vec, nx, ny, nz, ϕ, hp1, lin_ϕ, split_id)
    if split_id == Int32(5)
        return KEP_Flux(UL_vec, UR_vec, nx, ny, nz)
    end
    if split_id == Int32(1) || (split_id != Int32(2) && split_id != Int32(3) && split_id != Int32(4))
        eff_ϕ = (ϕ >= hp1 || lin_ϕ >= one(FT)) ? one(FT) : lin_ϕ
        return _hydro_blend_hllc_kep(UL_vec, UR_vec, nx, ny, nz, eff_ϕ)
    end
    if split_id == Int32(4)
        eff_ϕ = (ϕ >= hp1 || lin_ϕ >= one(FT)) ? one(FT) : lin_ϕ
        return _hydro_blend_roe_kep(UL_vec, UR_vec, nx, ny, nz, eff_ϕ)
    end
    f_upw = if split_id == Int32(2)
        SW_Flux(UL_vec, UR_vec, nx, ny, nz)
    else
        VL_Flux(UL_vec, UR_vec, nx, ny, nz)
    end
    if ϕ >= hp1 || lin_ϕ >= one(FT)
        return f_upw
    end
    f_kep = KEP_Flux(UL_vec, UR_vec, nx, ny, nz)
    a = one(FT) - lin_ϕ
    b = lin_ϕ
    return SVector{5, FT}((
        a * f_kep[1] + b * f_upw[1],
        a * f_kep[2] + b * f_upw[2],
        a * f_kep[3] + b * f_upw[3],
        a * f_kep[4] + b * f_upw[4],
        a * f_kep[5] + b * f_upw[5],
    ))
end

@inline function Blend_Flux(
    UL_vec, UR_vec, nx, ny, nz, ϕ, hp1, lin_ϕ, ::Val{SM},
    ch_glm::FT, backgroundB0=nothing,
    audit_result::Val{AUDIT}=Val(false),
    prescribed_pressures=nothing,
) where {SM, AUDIT}
    @static if equation_type == :MHD
        @static if isothermal_mhd
            if SM == Int32(6)
                return MHD_HLLE_Flux(
                    UL_vec, UR_vec, nx, ny, nz, ch_glm,
                    backgroundB0, audit_result, prescribed_pressures,
                )
            end
            return MHD_Rusanov_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm,
                backgroundB0, audit_result, prescribed_pressures,
            )
        end
        if SM == Int32(5)
            return MHD_KEP_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm, audit_result,
                backgroundB0, prescribed_pressures,
            )
        elseif SM == Int32(6)
            return MHD_HLLE_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm,
                backgroundB0, audit_result, prescribed_pressures,
            )
        elseif SM == Int32(4)
            f_upw = HLLD_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm, nothing,
                backgroundB0, audit_result, prescribed_pressures,
            )
        else
            f_upw = MHD_Rusanov_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm,
                backgroundB0, audit_result, prescribed_pressures,
            )
        end
        if ϕ >= hp1 || lin_ϕ >= one(FT)
            return f_upw
        end
        f_kep = MHD_KEP_Flux(
            UL_vec, UR_vec, nx, ny, nz, ch_glm, audit_result,
            backgroundB0, prescribed_pressures,
        )
        a = one(FT) - lin_ϕ
        b = lin_ϕ
        if AUDIT
            return mhd_blend_flux_results(f_kep, f_upw, b)
        end
        return SVector{9, FT}((
            a*f_kep[1]+b*f_upw[1], a*f_kep[2]+b*f_upw[2], a*f_kep[3]+b*f_upw[3],
            a*f_kep[4]+b*f_upw[4], a*f_kep[5]+b*f_upw[5], a*f_kep[6]+b*f_upw[6],
            a*f_kep[7]+b*f_upw[7], a*f_kep[8]+b*f_upw[8], a*f_kep[9]+b*f_upw[9]))
    else
        return _blend_compressible_flux(UL_vec, UR_vec, nx, ny, nz, ϕ, hp1, lin_ϕ, SM)
    end
end

@inline function Blend_Flux(
    UL_vec, UR_vec, nx, ny, nz, ϕ, hp1, lin_ϕ, splitMethodID,
    ch_glm::FT, backgroundB0=nothing,
    audit_result::Val{AUDIT}=Val(false),
    prescribed_pressures=nothing,
) where {AUDIT}
    @static if equation_type == :MHD
        @static if isothermal_mhd
            if splitMethodID == Int32(6)
                return MHD_HLLE_Flux(
                    UL_vec, UR_vec, nx, ny, nz, ch_glm,
                    backgroundB0, audit_result, prescribed_pressures,
                )
            end
            return MHD_Rusanov_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm,
                backgroundB0, audit_result, prescribed_pressures,
            )
        end
        # ── MHD mode: use MHD-specific Riemann solvers ──
        if splitMethodID == Int32(5)
            return MHD_KEP_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm, audit_result,
                backgroundB0, prescribed_pressures,
            )
        end
        if splitMethodID == Int32(6)
            return MHD_HLLE_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm,
                backgroundB0, audit_result, prescribed_pressures,
            )
        end
        if splitMethodID == Int32(4)
            f_upw = HLLD_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm, nothing,
                backgroundB0, audit_result, prescribed_pressures,
            )
        else
            f_upw = MHD_Rusanov_Flux(
                UL_vec, UR_vec, nx, ny, nz, ch_glm,
                backgroundB0, audit_result, prescribed_pressures,
            )
        end
        if ϕ >= hp1 || lin_ϕ >= one(FT)
            return f_upw
        end
        f_kep = MHD_KEP_Flux(
            UL_vec, UR_vec, nx, ny, nz, ch_glm, audit_result,
            backgroundB0, prescribed_pressures,
        )
        a = one(FT) - lin_ϕ
        b = lin_ϕ
        if AUDIT
            return mhd_blend_flux_results(f_kep, f_upw, b)
        end
        return SVector{9, FT}((
            a*f_kep[1]+b*f_upw[1], a*f_kep[2]+b*f_upw[2], a*f_kep[3]+b*f_upw[3],
            a*f_kep[4]+b*f_upw[4], a*f_kep[5]+b*f_upw[5], a*f_kep[6]+b*f_upw[6],
            a*f_kep[7]+b*f_upw[7], a*f_kep[8]+b*f_upw[8], a*f_kep[9]+b*f_upw[9]))
    else
        # ── Compressible mode ──
        return _blend_compressible_flux(UL_vec, UR_vec, nx, ny, nz, ϕ, hp1, lin_ϕ, splitMethodID)
    end
end
