# Local convective, viscous and resistive CFL time-step estimates.

function compute_dt(dt, Q, J, S1, S2, S3,
                    nxi, nyi, nzi,   # ξ-face normals
                    nxj, nyj, nzj,   # η-face normals
                    nxk, nyk, nzk,   # ζ-face normals
                    nxp, nyp, nzp, ch_glm=zero(FT))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > nyp+NG || k > nzp+NG || i < NG+1 || j < NG+1 || k < NG+1
        return
    end

    @inbounds u = Q[i, j, k, 2]
    @inbounds v = Q[i, j, k, 3]
    @inbounds w = Q[i, j, k, 4]

    @inbounds Vol = one(FT) / J[i, j, k]

    # Wave speed: compressible uses sound speed, MHD uses fast magnetosonic
    if equation_type == :MHD
        @inbounds ρ_val = Q[i, j, k, 1]
        @inbounds p_val = Q[i, j, k, 5]
        @inbounds T_val = Q[i, j, k, 6]
        @inbounds Bx_v = Q[i, j, k, 7]; @inbounds By_v = Q[i, j, k, 8]; @inbounds Bz_v = Q[i, j, k, 9]
        if !(isfinite(ρ_val) && ρ_val > zero(FT) && ρ_val >= density_floor &&
             isfinite(p_val) && p_val > zero(FT) && p_val >= pressure_floor &&
             isfinite(u) && isfinite(v) && isfinite(w) &&
             isfinite(Bx_v) && isfinite(By_v) && isfinite(Bz_v))
            @inbounds dt[i, j, k] = FT(NaN)
            return
        end
    else
        @inbounds T = Q[i, j, k, 6]
        c = (isfinite(T) && T > zero(FT)) ? sqrt(γ * Rg * T) : FT(NaN)
    end

    # ξ-direction: average face normals from i and i+1 faces
    @inbounds nx_i = FT(0.5) * (nxi[i, j, k] + nxi[i+1, j, k])
    @inbounds ny_i = FT(0.5) * (nyi[i, j, k] + nyi[i+1, j, k])
    @inbounds nz_i = FT(0.5) * (nzi[i, j, k] + nzi[i+1, j, k])
    Ucon_i = abs(u*nx_i + v*ny_i + w*nz_i)
    @inbounds Ai = FT(0.5) * (S1[i, j, k] + S1[i+1, j, k])  # average face area (fallback: use S1[i,j,k])
    if equation_type == :MHD
        c_i = sqrt(mhd_fast_magnetosonic_speed_squared(
            ρ_val, p_val, Bx_v, By_v, Bz_v, nx_i, ny_i, nz_i, γ,
        ))
    end

    # η-direction
    @inbounds nx_j = FT(0.5) * (nxj[i, j, k] + nxj[i, j+1, k])
    @inbounds ny_j = FT(0.5) * (nyj[i, j, k] + nyj[i, j+1, k])
    @inbounds nz_j = FT(0.5) * (nzj[i, j, k] + nzj[i, j+1, k])
    Ucon_j = abs(u*nx_j + v*ny_j + w*nz_j)
    @inbounds Aj = FT(0.5) * (S2[i, j, k] + S2[i, j+1, k])
    if equation_type == :MHD
        c_j = sqrt(mhd_fast_magnetosonic_speed_squared(
            ρ_val, p_val, Bx_v, By_v, Bz_v, nx_j, ny_j, nz_j, γ,
        ))
    end

    # ζ-direction
    @inbounds nx_k = FT(0.5) * (nxk[i, j, k] + nxk[i, j, k+1])
    @inbounds ny_k = FT(0.5) * (nyk[i, j, k] + nyk[i, j, k+1])
    @inbounds nz_k = FT(0.5) * (nzk[i, j, k] + nzk[i, j, k+1])
    Ucon_k = abs(u*nx_k + v*ny_k + w*nz_k)
    @inbounds Ak = FT(0.5) * (S3[i, j, k] + S3[i, j, k+1])
    if equation_type == :MHD
        c_k = sqrt(mhd_fast_magnetosonic_speed_squared(
            ρ_val, p_val, Bx_v, By_v, Bz_v, nx_k, ny_k, nz_k, γ,
        ))
    end

    # Spectral radii: λ = (|U_contra| + c) * Area
    if equation_type == :MHD
        λ_ξ = max(Ucon_i + c_i, ch_glm) * Ai
        λ_η = max(Ucon_j + c_j, ch_glm) * Aj
        λ_ζ = max(Ucon_k + c_k, ch_glm) * Ak
    else
        λ_ξ = (Ucon_i + c) * Ai
        λ_η = (Ucon_j + c) * Aj
        λ_ζ = (Ucon_k + c) * Ak
    end

    # dt = CFL * Vol / (λ_ξ + λ_η + λ_ζ)   — sum formulation (more conservative, standard)
    dt_conv = Vol / (λ_ξ + λ_η + λ_ζ + FT(1.0e-30))

    # Viscous/Resistive stability limit
    if viscous || (equation_type == :MHD && resistive)
        dx = Vol / (Ai + FT(1.0e-30))
        dy = Vol / (Aj + FT(1.0e-30))
        dz = Vol / (Ak + FT(1.0e-30))
        inv_dx2 = one(FT)/(dx*dx)
        inv_dy2 = one(FT)/(dy*dy)
        inv_dz2 = one(FT)/(dz*dz)
        inv_resource_sum = inv_dx2 + inv_dy2 + inv_dz2

        dt_diff = FT(1.0e10)

        if viscous
            @static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE
            @inbounds rho = Q[i, j, k, 1]
            T_local = (equation_type == :MHD) ? T_val : T
            mu = get_viscosity(T_local)
            if isfinite(rho) && rho > zero(FT) && isfinite(mu)
                nu_eff = (mu / rho) * max(FT(4)/FT(3), γ/Pr)
                dt_diff_hydro = FT(0.5) / (nu_eff * inv_resource_sum + FT(1.0e-30))
                dt_diff = (isfinite(dt_diff) && isfinite(dt_diff_hydro)) ? min(dt_diff, dt_diff_hydro) : FT(NaN)
            else
                dt_diff = FT(NaN)
            end
            end
        end

        @static if equation_type == :MHD
            if resistive && ct_resistive_main_explicit
                dt_diff_res = FT(0.5) / (η_mhd * inv_resource_sum + FT(1.0e-30))
                dt_diff = (isfinite(dt_diff) && isfinite(dt_diff_res)) ? min(dt_diff, dt_diff_res) : FT(NaN)
            end
        end

        @inbounds dt[i, j, k] = (isfinite(dt_conv) && isfinite(dt_diff)) ? min(dt_conv, dt_diff) * CFL : FT(NaN)
    else
        @inbounds dt[i, j, k] = isfinite(dt_conv) ? dt_conv * CFL : FT(NaN)
    end
    return
end
