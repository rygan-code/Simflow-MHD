# =============================================================================
# LU-SGS Implicit Time Advancement for Simflow
# Reference: Yoon & Jameson (1988), "Lower-Upper Symmetric-Gauss-Seidel
#            method for the Euler and Navier-Stokes equations"
#
# Strategy: Hyperplane-parallel LU-SGS with spectral radius approximation
#   - No explicit Jacobian assembly (memory-efficient for GPU)
#   - Diagonal planes m = i+j+k allow full GPU parallelism within each plane
#   - Spectral radius approximation for off-diagonal implicit operator
# =============================================================================

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end
include(joinpath(@__DIR__, "bdf2_history.jl"))
if !@isdefined(implicit_physical_history)
    include(joinpath(@__DIR__, "structured_implicit_state.jl"))
end
include(joinpath(@__DIR__, "implicit_source_terms.jl"))
if !@isdefined(GMRESWorkspace)
    include(joinpath(@__DIR__, "restarted_gmres.jl"))
end
include(joinpath(@__DIR__, "structured_implicit_operators.jl"))

# ─── Spectral radius at cell faces ───
# σ_face = (|V_n| + c) * Area  at each face center
@inline function _implicit_mhd_cell_radius(primitive, cell_i, cell_j, cell_k,
                                         normal_x, normal_y, normal_z)
    @inbounds begin
        density = primitive[cell_i,cell_j,cell_k,1]
        pressure = primitive[cell_i,cell_j,cell_k,5]
        u = primitive[cell_i,cell_j,cell_k,2]
        v = primitive[cell_i,cell_j,cell_k,3]
        w = primitive[cell_i,cell_j,cell_k,4]
        bx = primitive[cell_i,cell_j,cell_k,7]
        by = primitive[cell_i,cell_j,cell_k,8]
        bz = primitive[cell_i,cell_j,cell_k,9]
        if !(isfinite(density) && density > zero(FT) && density >= density_floor &&
             isfinite(pressure) && pressure > zero(FT) && pressure >= pressure_floor &&
             isfinite(u) && isfinite(v) && isfinite(w) &&
             isfinite(bx) && isfinite(by) && isfinite(bz))
            return FT(NaN)
        end
        normal_velocity = u*normal_x + v*normal_y + w*normal_z
        speed_squared = mhd_fast_magnetosonic_speed_squared(density, pressure,
            bx, by, bz, normal_x, normal_y, normal_z, γ)
    end
    return abs(normal_velocity) + sqrt(speed_squared)
end

function compute_spectral_radius_i!(σ_i, Q, Areai, nxi, nyi, nzi, nxp, nyp, nzp,
                                    cleaning_speed=zero(FT))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    # Face indices: i ∈ [1, nxp+1], j ∈ [1, nyp], k ∈ [1, nzp]
    if i > nxp + Int32(1) || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    # Map to global indices (with ghost)
    ig = i + NG - Int32(1)  # face i sits between cell ig and ig+1
    jg = j + NG
    kg = k + NG

    @inbounds begin
        # Average primitive from left and right cells
        uL = Q[ig, jg, kg, 2]; uR = Q[ig+1, jg, kg, 2]
        vL = Q[ig, jg, kg, 3]; vR = Q[ig+1, jg, kg, 3]
        wL = Q[ig, jg, kg, 4]; wR = Q[ig+1, jg, kg, 4]

        u_f = FT(0.5) * (uL + uR)
        v_f = FT(0.5) * (vL + vR)
        w_f = FT(0.5) * (wL + wR)

        # Face normal and area
        fnx = nxi[ig+1, jg, kg]
        fny = nyi[ig+1, jg, kg]
        fnz = nzi[ig+1, jg, kg]
        area = Areai[ig+1, jg, kg]

        # Contravariant velocity
        V_n = u_f * fnx + v_f * fny + w_f * fnz

        # Characteristic wave speed
        @static if equation_type == :MHD
            radius = max(cleaning_speed,
                _implicit_mhd_cell_radius(Q,ig,jg,kg,fnx,fny,fnz),
                _implicit_mhd_cell_radius(Q,ig+1,jg,kg,fnx,fny,fnz))
        else
            TL = Q[ig, jg, kg, 6]; TR = Q[ig+1, jg, kg, 6]
            T_f = FT(0.5) * (TL + TR)
            if !(isfinite(T_f) && T_f > zero(FT))
                σ_i[i, j, k] = FT(NaN)
                return
            end
            c = sqrt(γ * Rg * T_f)
            radius = abs(V_n) + c
        end
        σ_i[i, j, k] = radius * area
    end
    return
end

function compute_spectral_radius_j!(σ_j, Q, Areaj, nxj, nyj, nzj, nxp, nyp, nzp,
                                    cleaning_speed=zero(FT))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp || j > nyp + Int32(1) || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    ig = i + NG
    jg = j + NG - Int32(1)
    kg = k + NG

    @inbounds begin
        u_f = FT(0.5) * (Q[ig, jg, kg, 2] + Q[ig, jg+1, kg, 2])
        v_f = FT(0.5) * (Q[ig, jg, kg, 3] + Q[ig, jg+1, kg, 3])
        w_f = FT(0.5) * (Q[ig, jg, kg, 4] + Q[ig, jg+1, kg, 4])

        fnx = nxj[ig, jg+1, kg]
        fny = nyj[ig, jg+1, kg]
        fnz = nzj[ig, jg+1, kg]
        area = Areaj[ig, jg+1, kg]

        V_n = u_f * fnx + v_f * fny + w_f * fnz
        @static if equation_type == :MHD
            radius = max(cleaning_speed,
                _implicit_mhd_cell_radius(Q,ig,jg,kg,fnx,fny,fnz),
                _implicit_mhd_cell_radius(Q,ig,jg+1,kg,fnx,fny,fnz))
        else
            T_f = FT(0.5) * (Q[ig, jg, kg, 6] + Q[ig, jg+1, kg, 6])
            if !(isfinite(T_f) && T_f > zero(FT))
                σ_j[i, j, k] = FT(NaN)
                return
            end
            c = sqrt(γ * Rg * T_f)
            radius = abs(V_n) + c
        end
        σ_j[i, j, k] = radius * area
    end
    return
end

function compute_spectral_radius_k!(σ_k, Q, Areak, nxk, nyk, nzk, nxp, nyp, nzp,
                                    cleaning_speed=zero(FT))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp || j > nyp || k > nzp + Int32(1) || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    ig = i + NG
    jg = j + NG
    kg = k + NG - Int32(1)

    @inbounds begin
        u_f = FT(0.5) * (Q[ig, jg, kg, 2] + Q[ig, jg, kg+1, 2])
        v_f = FT(0.5) * (Q[ig, jg, kg, 3] + Q[ig, jg, kg+1, 3])
        w_f = FT(0.5) * (Q[ig, jg, kg, 4] + Q[ig, jg, kg+1, 4])

        fnx = nxk[ig, jg, kg+1]
        fny = nyk[ig, jg, kg+1]
        fnz = nzk[ig, jg, kg+1]
        area = Areak[ig, jg, kg+1]

        V_n = u_f * fnx + v_f * fny + w_f * fnz
        @static if equation_type == :MHD
            radius = max(cleaning_speed,
                _implicit_mhd_cell_radius(Q,ig,jg,kg,fnx,fny,fnz),
                _implicit_mhd_cell_radius(Q,ig,jg,kg+1,fnx,fny,fnz))
        else
            T_f = FT(0.5) * (Q[ig, jg, kg, 6] + Q[ig, jg, kg+1, 6])
            if !(isfinite(T_f) && T_f > zero(FT))
                σ_k[i, j, k] = FT(NaN)
                return
            end
            c = sqrt(γ * Rg * T_f)
            radius = abs(V_n) + c
        end
        σ_k[i, j, k] = radius * area
    end
    return
end


# ─── Diagonal block D and its inverse ───
# D[i,j,k] = Vol/dt + 0.5 * Σ(σ at all 6 faces)
# Scalar approximation: D is a scalar multiplying I (identity), not a full 5×5 block
function compute_lusgs_diagonal!(D_inv, Q, Vol, σ_i, σ_j, σ_k,
                                  Areai, Areaj, Areak, dt, w_LU, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    ig = i + NG
    jg = j + NG
    kg = k + NG

    @inbounds begin
        vol_inv = Vol[ig, jg, kg]  # Vol stores 1/Volume (Jacobian)
        cell_vol = one(FT) / (vol_inv + FT(1.0e-30))  # Actual cell volume [m³]

        # Convective spectral radii sum [m³/s]
        σ_sum = σ_i[i, j, k] + σ_i[i+1, j, k] +
                σ_j[i, j, k] + σ_j[i, j+1, k] +
                σ_k[i, j, k] + σ_k[i, j, k+1]

        # Viscous spectral radius (Blazek Eq. 6.22):
        #   σ_visc = (μ/ρ) × A²/V for each face direction
        # This stabilizes the LU-SGS for viscous-dominated wall cells
        if viscous
            # Average face areas for each direction
            Ai = FT(0.5) * (Areai[ig, jg, kg] + Areai[ig+1, jg, kg])
            Aj = FT(0.5) * (Areaj[ig, jg, kg] + Areaj[ig, jg+1, kg])
            Ak = FT(0.5) * (Areak[ig, jg, kg] + Areak[ig, jg, kg+1])

            ρ_c = Q[ig, jg, kg, 1]
            T_c = Q[ig, jg, kg, 6]
            if !(isfinite(ρ_c) && ρ_c > zero(FT) && isfinite(T_c) && T_c > zero(FT))
                D_inv[ig, jg, kg] = FT(NaN)
                return
            end
            μ_c = (@static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE; get_viscosity(T_c); else zero(FT); end)
            if !isfinite(μ_c)
                D_inv[ig, jg, kg] = FT(NaN)
                return
            end
            nu_eff = max(FT(4.0)/FT(3.0) * μ_c, γ * μ_c / Pr) / ρ_c

            σ_visc = nu_eff * (Ai*Ai + Aj*Aj + Ak*Ak) / (cell_vol + FT(1.0e-30))
            σ_sum += FT(2.0) * σ_visc  # factor 2 for both sides of the cell
        end

        @static if equation_type == :MHD
            if resistive
                Ai_res = FT(0.5) * (Areai[ig, jg, kg] + Areai[ig+1, jg, kg])
                Aj_res = FT(0.5) * (Areaj[ig, jg, kg] + Areaj[ig, jg+1, kg])
                Ak_res = FT(0.5) * (Areak[ig, jg, kg] + Areak[ig, jg, kg+1])
                σ_res = η_mhd * (Ai_res*Ai_res + Aj_res*Aj_res + Ak_res*Ak_res) / (cell_vol + FT(1.0e-30))
                σ_sum += FT(2.0) * σ_res
            end
        end

        # w_LU: LU-SGS relaxation factor (EC uses 1~2, default 1.5)
        # Larger w_LU → stronger diagonal dominance → more stable but slower convergence
        # Standard 0.5 is insufficient for WENO's imaginary eigenvalues
        D = cell_vol / dt + w_LU * σ_sum  # [m³/s] — dimensionally consistent
        D_inv[ig, jg, kg] = one(FT) / (D + FT(1.0e-30))
    end
    return
end


# ─── LU-SGS Forward Sweep (single hyperplane) ───
# For plane m = i+j+k, update ΔU using already-swept lower neighbors
# Lower neighbors: (i-1,j,k), (i,j-1,k), (i,j,k-1) have smaller i+j+k.
# When include_upper=true (SGS sweep > 1), include prior-sweep upper neighbors.
function lusgs_forward_sweep_plane!(ΔU, dU_rhs, D_inv, σ_i, σ_j, σ_k,
                                    nxp, nyp, nzp, plane_m,
                                    include_upper::Bool=false,
                                    vol=nothing, glm_rate::FT=zero(FT))
    # Thread index maps to position within the diagonal plane
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x

    # Enumerate all (i,j,k) with i+j+k == plane_m, 1 <= i <= nxp, etc.
    # Use a 2D parameterization: fix k, then j = plane_m - i - k
    # For efficiency, we linearize the plane cells and assign by thread ID

    # Count valid cells on this plane and map tid -> (i,j,k)
    count = Int32(0)
    local ci::Int32, cj::Int32, ck::Int32
    ci = Int32(0); cj = Int32(0); ck = Int32(0)

    # k ranges: max(1, plane_m - nxp - nyp) to min(nzp, plane_m - 2)
    k_lo = max(Int32(1), plane_m - nxp - nyp)
    k_hi = min(nzp, plane_m - Int32(2))

    for kk = k_lo:k_hi
        # j ranges: max(1, plane_m - nxp - kk) to min(nyp, plane_m - 1 - kk)
        j_lo = max(Int32(1), plane_m - nxp - kk)
        j_hi = min(nyp, plane_m - Int32(1) - kk)
        for jj = j_lo:j_hi
            ii = plane_m - jj - kk
            if ii >= Int32(1) && ii <= nxp
                count += Int32(1)
                if count == tid
                    ci = ii; cj = jj; ck = kk
                end
            end
        end
    end

    # Early exit if this thread has no work
    if ci == Int32(0)
        return
    end

    i = ci; j = cj; k = ck
    ig = i + NG; jg = j + NG; kg = k + NG

    @inbounds begin
        # Start with explicit RHS
        for n = Int32(1):Int32(Ncons)
            ΔU[ig, jg, kg, n] = dU_rhs[i, j, k, n]
        end

        # Add contributions from lower neighbors (already swept)
        # Neighbor (i-1, j, k): uses σ_i[i, j, k] (the face between cell i-1 and i)
        if i > Int32(1)
            σ_f = σ_i[i, j, k]
            for n = Int32(1):Int32(Ncons)
                ΔU[ig, jg, kg, n] += FT(0.5) * σ_f * ΔU[ig-1, jg, kg, n]
            end
        end

        # Neighbor (i, j-1, k): uses σ_j[i, j, k]
        if j > Int32(1)
            σ_f = σ_j[i, j, k]
            for n = Int32(1):Int32(Ncons)
                ΔU[ig, jg, kg, n] += FT(0.5) * σ_f * ΔU[ig, jg-1, kg, n]
            end
        end

        # Neighbor (i, j, k-1): uses σ_k[i, j, k]
        if k > Int32(1)
            σ_f = σ_k[i, j, k]
            for n = Int32(1):Int32(Ncons)
                ΔU[ig, jg, kg, n] += FT(0.5) * σ_f * ΔU[ig, jg, kg-1, n]
            end
        end

        if include_upper
            if i < nxp
                σ_f = σ_i[i+1, j, k]
                for n = Int32(1):Int32(Ncons)
                    ΔU[ig, jg, kg, n] += FT(0.5) * σ_f * ΔU[ig+1, jg, kg, n]
                end
            end
            if j < nyp
                σ_f = σ_j[i, j+1, k]
                for n = Int32(1):Int32(Ncons)
                    ΔU[ig, jg, kg, n] += FT(0.5) * σ_f * ΔU[ig, jg+1, kg, n]
                end
            end
            if k < nzp
                σ_f = σ_k[i, j, k+1]
                for n = Int32(1):Int32(Ncons)
                    ΔU[ig, jg, kg, n] += FT(0.5) * σ_f * ΔU[ig, jg, kg+1, n]
                end
            end
        end

        # Multiply by D_inv
        d_inv = D_inv[ig, jg, kg]
        for n = Int32(1):Int32(Ncons)
            d_inv_n = vol === nothing ? d_inv : _implicit_component_d_inv(d_inv, vol[ig, jg, kg], glm_rate, n)
            ΔU[ig, jg, kg, n] *= d_inv_n
        end
    end
    return
end


# ─── LU-SGS Backward Sweep (single hyperplane) ───
# For plane m = i+j+k, correct ΔU using upper neighbors (already swept in backward direction)
# Upper neighbors: (i+1,j,k), (i,j+1,k), (i,j,k+1) have larger i+j+k
function lusgs_backward_sweep_plane!(ΔU, D_inv, σ_i, σ_j, σ_k,
                                     nxp, nyp, nzp, plane_m,
                                     vol=nothing, glm_rate::FT=zero(FT))
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x

    count = Int32(0)
    local ci::Int32, cj::Int32, ck::Int32
    ci = Int32(0); cj = Int32(0); ck = Int32(0)

    k_lo = max(Int32(1), plane_m - nxp - nyp)
    k_hi = min(nzp, plane_m - Int32(2))

    for kk = k_lo:k_hi
        j_lo = max(Int32(1), plane_m - nxp - kk)
        j_hi = min(nyp, plane_m - Int32(1) - kk)
        for jj = j_lo:j_hi
            ii = plane_m - jj - kk
            if ii >= Int32(1) && ii <= nxp
                count += Int32(1)
                if count == tid
                    ci = ii; cj = jj; ck = kk
                end
            end
        end
    end

    if ci == Int32(0)
        return
    end

    i = ci; j = cj; k = ck
    ig = i + NG; jg = j + NG; kg = k + NG

    @inbounds begin
        # Correction from upper neighbors
        d_inv = D_inv[ig, jg, kg]

        for n = Int32(1):Int32(Ncons)
            corr = zero(FT)

            # Neighbor (i+1, j, k): uses σ_i[i+1, j, k]
            if i < nxp
                corr += σ_i[i+1, j, k] * ΔU[ig+1, jg, kg, n]
            end

            # Neighbor (i, j+1, k): uses σ_j[i, j+1, k]
            if j < nyp
                corr += σ_j[i, j+1, k] * ΔU[ig, jg+1, kg, n]
            end

            # Neighbor (i, j, k+1): uses σ_k[i, j, k+1]
            if k < nzp
                corr += σ_k[i, j, k+1] * ΔU[ig, jg, kg+1, n]
            end

            d_inv_n = vol === nothing ? d_inv : _implicit_component_d_inv(d_inv, vol[ig, jg, kg], glm_rate, n)
            ΔU[ig, jg, kg, n] += FT(0.5) * d_inv_n * corr
        end
    end
    return
end

# Multi-sweep symmetric Gauss-Seidel backward sweep: solves
#   (D - U) ΔU^{k+1} = dU_rhs + L ΔU^{k+1/2}
# preserving lower-neighbor half-sweep values and upper-neighbor new values.
function lusgs_symmetric_backward_sweep_plane!(ΔU, dU_rhs, D_inv, σ_i, σ_j, σ_k,
                                               nxp, nyp, nzp, plane_m,
                                               vol=nothing, glm_rate::FT=zero(FT))
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x

    count = Int32(0)
    local ci::Int32, cj::Int32, ck::Int32
    ci = Int32(0); cj = Int32(0); ck = Int32(0)

    k_lo = max(Int32(1), plane_m - nxp - nyp)
    k_hi = min(nzp, plane_m - Int32(2))

    for kk = k_lo:k_hi
        j_lo = max(Int32(1), plane_m - nxp - kk)
        j_hi = min(nyp, plane_m - Int32(1) - kk)
        for jj = j_lo:j_hi
            ii = plane_m - jj - kk
            if ii >= Int32(1) && ii <= nxp
                count += Int32(1)
                if count == tid
                    ci = ii; cj = jj; ck = kk
                end
            end
        end
    end

    if ci == Int32(0)
        return
    end

    i = ci; j = cj; k = ck
    ig = i + NG; jg = j + NG; kg = k + NG

    @inbounds begin
        d_inv = D_inv[ig, jg, kg]

        for n = Int32(1):Int32(Ncons)
            rhs_val = dU_rhs[i, j, k, n]
            if i > Int32(1)
                rhs_val += FT(0.5) * σ_i[i, j, k] * ΔU[ig-1, jg, kg, n]
            end
            if j > Int32(1)
                rhs_val += FT(0.5) * σ_j[i, j, k] * ΔU[ig, jg-1, kg, n]
            end
            if k > Int32(1)
                rhs_val += FT(0.5) * σ_k[i, j, k] * ΔU[ig, jg, kg-1, n]
            end
            if i < nxp
                rhs_val += FT(0.5) * σ_i[i+1, j, k] * ΔU[ig+1, jg, kg, n]
            end
            if j < nyp
                rhs_val += FT(0.5) * σ_j[i, j+1, k] * ΔU[ig, jg+1, kg, n]
            end
            if k < nzp
                rhs_val += FT(0.5) * σ_k[i, j, k+1] * ΔU[ig, jg, kg+1, n]
            end
            d_inv_n = vol === nothing ? d_inv : _implicit_component_d_inv(d_inv, vol[ig, jg, kg], glm_rate, n)
            ΔU[ig, jg, kg, n] = d_inv_n * rhs_val
        end
    end
    return
end


# Jacobi diagonal update and explicit residual smoothing kernels removed (unused).

# ─── Implicit update: U^{n+1} = U^n + ΔU, then clip + c2Prim ───
function implicit_update!(U, Q, ΔU, nxp, nyp, nzp,
                          repair_count=nothing)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + NG || j > nyp + NG || k > nzp + NG || i < NG + Int32(1) || j < NG + Int32(1) || k < NG + Int32(1)
        return
    end

    @inbounds begin
        # Update conserved variables
        for n = Int32(1):Int32(Ncons)
            U[i, j, k, n] += ΔU[i, j, k, n]
        end

    end
    c2Prim(U, Q, nxp, nyp, nzp, repair_count)
    return
end


# ─── Count cells on a hyperplane ───
# Returns the number of real cells (i,j,k) satisfying i+j+k == m
@inline function _plane_cell_count(nxp, nyp, nzp, m)
    count = 0
    k_lo = max(1, m - nxp - nyp)
    k_hi = min(nzp, m - 2)
    for kk = k_lo:k_hi
        j_lo = max(1, m - nxp - kk)
        j_hi = min(nyp, m - 1 - kk)
        n_j = max(0, j_hi - j_lo + 1)
        count += n_j
    end
    return count
end


# ═══════════════════════════════════════════════════════════════════════
#  Implicit step main function
#  Called from the time loop when `implicit == true`
# ═══════════════════════════════════════════════════════════════════════
function lusgs_sweeps!(block; sweeps=1,
                        synchronize_planes=isdefined(@__MODULE__, :debug_sync) && debug_sync,
                        ch_glm::FT=zero(FT))
    nxp,nyp,nzp = Int32(block.Nx),Int32(block.Ny),Int32(block.Nz)
    # Kernels use the same task stream. Device stream ordering supplies every
    # plane dependency; host waits are only needed by diagnostics or a consumer.
    glm_rate = _implicit_glm_rate(ch_glm)
    block_vol = hasproperty(block, :Vol) ? block.Vol : nothing
    for sweep in 1:sweeps
        include_upper = sweep > 1
        for m in Int32(3):nxp+nyp+nzp
            count = _plane_cell_count(nxp,nyp,nzp,m)
            count == 0 && continue
            @gpu_launch threads=256 blocks=cld(count,256) lusgs_forward_sweep_plane!(
                block.ΔU,block.dU_rhs,block.D_inv,block.σ_i,block.σ_j,block.σ_k,
                nxp,nyp,nzp,m,include_upper,block_vol,glm_rate)
            synchronize_planes && gpu_sync()
        end
        for m in nxp+nyp+nzp:-Int32(1):Int32(3)
            count = _plane_cell_count(nxp,nyp,nzp,m)
            count == 0 && continue
            if include_upper
                @gpu_launch threads=256 blocks=cld(count,256) lusgs_symmetric_backward_sweep_plane!(
                    block.ΔU,block.dU_rhs,block.D_inv,block.σ_i,block.σ_j,block.σ_k,
                    nxp,nyp,nzp,m,block_vol,glm_rate)
            else
                @gpu_launch threads=256 blocks=cld(count,256) lusgs_backward_sweep_plane!(
                    block.ΔU,block.D_inv,block.σ_i,block.σ_j,block.σ_k,
                    nxp,nyp,nzp,m,block_vol,glm_rate)
            end
            synchronize_planes && gpu_sync()
        end
    end
    gpu_sync()
    return nothing
end

function _apply_implicit_forcing!(block, dU_forced, dt_val, threads_light, nb_light,
                                  forcex, flowx, cmf_f1_val,
                                  hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
                                  deschamps_parameters=(zero(FT), zero(FT)),
                                  hit_magnetic_means=(zero(FT), zero(FT), zero(FT)),
                                  ch_glm::FT=zero(FT),
                                  cebl_main_blocks::Integer=(isdefined(@__MODULE__, :_cebl_main_block_count) ? _cebl_main_block_count() : 5))
    nxp, nyp, nzp = block.Nx, block.Ny, block.Nz
    fill!(dU_forced, zero(FT))
    @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
        trip_active = isdefined(@__MODULE__, :trip_forcing) && Bool(trip_forcing)
        rotation_active = isdefined(@__MODULE__, :_rotating_frame_active) && _rotating_frame_active
        omega_x_val = rotation_active && isdefined(@__MODULE__, :Omega_x) ? FT(Omega_x) : zero(FT)
        if omega_x_val != zero(FT)
            @gpu_launch threads=threads_light blocks=nb_light Volume_force_kernel!(
                dU_forced, block.Q, block.y, block.z, nxp, nyp, nzp, omega_x_val)
        end
        if flow_forcing
            precursor_only = isdefined(@__MODULE__, :cebl_forcing) && cebl_forcing
            if forcing_mode == 1
                Apply_bulk_force!(dU_forced, block.Q, forcex, flowx, dt_val, nxp, nyp, nzp)
            elseif forcing_mode == 2
                Apply_const_massflux_force!(dU_forced, block.Q, cmf_f1_val, nxp, nyp, nzp)
            elseif forcing_mode == 3 || precursor_only
                f1_use, flowx_use = deschamps_block_parameters(
                    block.id, precursor_only, deschamps_parameters..., cebl_main_blocks)
                Apply_deschamps_pipe_force!(
                    dU_forced, block.Q, f1_use, flowx_use, dt_val, nxp, nyp, nzp)
            end
        end
        if trip_active
            Apply_trip_force!(dU_forced, block.Q, block.x, block.y, block.z,
                              nxp, nyp, nzp, activeTime)
        end
        if test_case == "HIT" || test_case == "MHDHIT"
            Apply_HIT_forcing!(dU_forced, block.Q, hit_forcing_A,
                               hit_u_mean, hit_v_mean, hit_w_mean,
                               hit_magnetic_means..., nxp, nyp, nzp)
        end
    end
    apply_implicit_relaxation_sources!(block, dU_forced, threads_light, nb_light; ch_glm=ch_glm)
    return nothing
end

function implicit_step!(block::Block, dt_val::FT,
                        shared_Fx, shared_Fy, shared_Fz,
                        shared_rho_sum_x, shared_rho_sum_y, shared_rho_sum_z,
                        shared_Fvx, shared_Fvy, shared_Fvz,
                        shared_dU_forced, shared_ct_pos_meta, shared_ct_pos_values,
                        world_rank, tt,
                        threads_recon_i, threads_recon_j, threads_recon_k,
                        threads_visc_i, threads_visc_j, threads_visc_k, threads_light,
                        forcex, flowx, cmf_f1_val,
                        hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
                        deschamps_parameters=(zero(FT), zero(FT)),
                        hit_magnetic_means=(zero(FT), zero(FT), zero(FT)),
                        wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
                        repair_count=nothing,
                        local_periodic::NTuple{3,Bool}=(false,false,false),
                        ch_glm::FT=zero(FT),
                        cache_i=nothing, cache_j=nothing, cache_k=nothing,
                        weno7_fail_meta=nothing, weno7_fail_value=nothing,
                        cebl_main_blocks::Integer=(isdefined(@__MODULE__, :_cebl_main_block_count) ? _cebl_main_block_count() : 5))
    nxp = block.Nx; nyp = block.Ny; nzp = block.Nz
    Nx_tot = nxp + 2 * NG; Ny_tot = nyp + 2 * NG; Nz_tot = nzp + 2 * NG

    nb_light = (Int32(cld(Nx_tot, threads_light[1])),
                Int32(cld(Ny_tot, threads_light[2])),
                Int32(cld(Nz_tot, threads_light[3])))

    # ── Step 1: Compute spectral radii on all faces ──
    nb_si = (cld(nxp + 1, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp, nthreads[3]))
    nb_sj = (cld(nxp, nthreads[1]), cld(nyp + 1, nthreads[2]), cld(nzp, nthreads[3]))
    nb_sk = (cld(nxp, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp + 1, nthreads[3]))

    glm_speed = _implicit_glm_speed(ch_glm)
    @gpu_launch threads=nthreads blocks=nb_si compute_spectral_radius_i!(
        block.σ_i, block.Q, block.Areai, block.nxi, block.nyi, block.nzi, nxp, nyp, nzp, glm_speed)
    @gpu_launch threads=nthreads blocks=nb_sj compute_spectral_radius_j!(
        block.σ_j, block.Q, block.Areaj, block.nxj, block.nyj, block.nzj, nxp, nyp, nzp, glm_speed)
    @gpu_launch threads=nthreads blocks=nb_sk compute_spectral_radius_k!(
        block.σ_k, block.Q, block.Areak, block.nxk, block.nyk, block.nzk, nxp, nyp, nzp, glm_speed)

    # ── Step 2: Compute diagonal D and its inverse ──
    nb_real = (cld(nxp, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp, nthreads[3]))
    w_LU = isdefined((@__MODULE__), :implicit_w_LU) ? (@__MODULE__).implicit_w_LU : FT(1.5e0)
    @gpu_launch threads=nthreads blocks=nb_real compute_lusgs_diagonal!(
        block.D_inv, block.Q, block.Vol, block.σ_i, block.σ_j, block.σ_k,
        block.Areai, block.Areaj, block.Areak, dt_val, w_LU, nxp, nyp, nzp)
    apply_implicit_source_diagonal!(block, nb_real)

    # ── Step 3: Compute explicit RHS ──
    # 3a. Reconstruction + Riemann solver + viscous flux
    compute_structured_face_fluxes!(block, dt_val, block.ϕ, shared_Fx, shared_Fy, shared_Fz,
                 shared_rho_sum_x, shared_rho_sum_y, shared_rho_sum_z,
                 shared_Fvx, shared_Fvy, shared_Fvz, world_rank, tt,
                 threads_recon_i, threads_recon_j, threads_recon_k,
                 threads_visc_i, threads_visc_j, threads_visc_k,
                 Int32(1), shared_ct_pos_meta, shared_ct_pos_values;
                 wall_Tw=wall_Tw, local_periodic=local_periodic, ch_glm=ch_glm,
                 cache_i=cache_i, cache_j=cache_j, cache_k=cache_k,
                 weno7_fail_meta=weno7_fail_meta, weno7_fail_value=weno7_fail_value)

    # 3b. Volume forces (reuse existing logic)
    _apply_implicit_forcing!(block, shared_dU_forced, dt_val, threads_light, nb_light,
        forcex, flowx, cmf_f1_val, hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
        deschamps_parameters, hit_magnetic_means, ch_glm=ch_glm,
        cebl_main_blocks=cebl_main_blocks)

    # 3c. Compute RHS = -divF + source, store in dU_rhs (not in-place)
    @gpu_launch threads=nthreads blocks=nb_real div_to_rhs(
        block.dU_rhs, block.U, shared_Fx, shared_Fy, shared_Fz,
        shared_Fvx, shared_Fvy, shared_Fvz,
        shared_dU_forced, dt_val, block.Vol, nxp, nyp, nzp)



    # ── Step 3d–6: Solve the correction, then update U/Q ──
    workspace = implicit_linear_workspace(block; ch_glm=ch_glm)
    # Ordinary implicit retains Jacobi/LU even when the BDF solver is GMRES.
    solve_implicit_linear_correction!(block, workspace, nb_real)
    own_positivity = repair_count === nothing
    pos_count = own_positivity ? gpu_zeros(Int32, 1) : repair_count
    own_positivity && reset_positivity_diagnostics!(pos_count)
    apply_inner_update!(implicit_iteration_candidate(block), workspace,
        (nxp, nyp, nzp), threads_light, nb_light;
        repair_count=pos_count)
    if own_positivity
        gpu_sync()
        positivity_report_or_throw!(pos_count;
            context="implicit_step! implicit_update!")
    end
end


# ═══════════════════════════════════════════════════════════════════════
#  BDF2 Dual-Time Stepping Support
#  For 2nd-order temporal accuracy: BDF2 + LU-SGS pseudo-time iteration
#
#  Physical time discretization (BDF2):
#    (3/(2Δt)) · Vol · U^{n+1} - (2/Δt) · Vol · U^n + (1/(2Δt)) · Vol · U^{n-1} = -R(U^{n+1})
#
#  Rearranged for pseudo-time iteration (m = inner iteration index):
#    [(3/(2Δt))·Vol·I + ∂R/∂U] · δU = -R(U^{n+1,m}) - (3/(2Δt))·Vol·U^{n+1,m}
#                                       + (2/Δt)·Vol·U^n - (1/(2Δt))·Vol·U^{n-1}
#
#  where δU = U^{n+1,m+1} - U^{n+1,m}
# ═══════════════════════════════════════════════════════════════════════

# ─── BDF2 source: adds temporal derivative terms to dU_rhs ───
# Adds: (2/dt)·Vol·U^n - (1/(2dt))·Vol·U^{n-1} - (3/(2dt))·Vol·U^{n+1,m}
# to the existing spatial RHS (which already contains flux_div + source)
function add_bdf2_source!(dU_rhs, U_curr, U_n, U_nm1, Vol, dt, nxp, nyp, nzp,
                          coefficients=(FT(1.5), FT(-2), FT(0.5)))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    ig = i + NG; jg = j + NG; kg = k + NG

    @inbounds begin
        vol_inv = Vol[ig, jg, kg]  # Vol stores 1/Volume (Jacobian)
        cell_vol = one(FT) / (vol_inv + FT(1.0e-30))  # Actual cell volume [m³]
        dt_inv = one(FT) / dt

        for n = Int32(1):Int32(Ncons)
            # BDF2 temporal terms (using actual cell volume):
            # + (2/dt)·V·U^n - (1/(2dt))·V·U^{n-1} - (3/(2dt))·V·U^{n+1,m}
            bdf2_src = -cell_vol * dt_inv * (
                coefficients[1] * U_curr[ig, jg, kg, n] +
                coefficients[2] * U_n[ig, jg, kg, n] +
                coefficients[3] * U_nm1[ig, jg, kg, n]
            )
            dU_rhs[i, j, k, n] += bdf2_src
        end
    end
    return
end


# ─── Diagonal for BDF2: D = (3/(2dt))·Vol + 0.5·Σσ ───
# The diagonal is modified to include the BDF2 time derivative coefficient
function compute_lusgs_diagonal_bdf2!(D_inv, Q, Vol, σ_i, σ_j, σ_k,
                                       Areai, Areaj, Areak, dt, w_LU, nxp, nyp, nzp,
                                       alpha_bdf=FT(1.5))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end

    ig = i + NG
    jg = j + NG
    kg = k + NG

    @inbounds begin
        vol_inv = Vol[ig, jg, kg]  # Vol stores 1/Volume (Jacobian)
        cell_vol = one(FT) / (vol_inv + FT(1.0e-30))  # Actual cell volume [m³]
        σ_sum = σ_i[i, j, k] + σ_i[i+1, j, k] +
                σ_j[i, j, k] + σ_j[i, j+1, k] +
                σ_k[i, j, k] + σ_k[i, j, k+1]

        # Viscous spectral radius (same as 1st-order diagonal)
        if viscous
            Ai = FT(0.5) * (Areai[ig, jg, kg] + Areai[ig+1, jg, kg])
            Aj = FT(0.5) * (Areaj[ig, jg, kg] + Areaj[ig, jg+1, kg])
            Ak = FT(0.5) * (Areak[ig, jg, kg] + Areak[ig, jg, kg+1])

            ρ_c = Q[ig, jg, kg, 1]
            T_c = Q[ig, jg, kg, 6]
            if !(isfinite(ρ_c) && ρ_c > zero(FT) && isfinite(T_c) && T_c > zero(FT))
                D_inv[ig, jg, kg] = FT(NaN)
                return
            end
            μ_c = (@static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE; get_viscosity(T_c); else zero(FT); end)
            if !isfinite(μ_c)
                D_inv[ig, jg, kg] = FT(NaN)
                return
            end
            nu_eff = max(FT(4.0)/FT(3.0) * μ_c, γ * μ_c / Pr) / ρ_c
            σ_visc = nu_eff * (Ai*Ai + Aj*Aj + Ak*Ak) / (cell_vol + FT(1.0e-30))
            σ_sum += FT(2.0) * σ_visc
        end

        @static if equation_type == :MHD
            if resistive
                Ai_res = FT(0.5) * (Areai[ig, jg, kg] + Areai[ig+1, jg, kg])
                Aj_res = FT(0.5) * (Areaj[ig, jg, kg] + Areaj[ig, jg+1, kg])
                Ak_res = FT(0.5) * (Areak[ig, jg, kg] + Areak[ig, jg, kg+1])
                σ_res = η_mhd * (Ai_res*Ai_res + Aj_res*Aj_res + Ak_res*Ak_res) / (cell_vol + FT(1.0e-30))
                σ_sum += FT(2.0) * σ_res
            end
        end



        # The same a0 as the temporal residual, including BE startup.
        D = alpha_bdf * cell_vol / dt + w_LU * σ_sum  # [m³/s]
        D_inv[ig, jg, kg] = one(FT) / (D + FT(1.0e-30))
    end
    return
end


# Relative nonlinear defect in rate form, independent of cell volume. The
# reference is captured once per physical step/block, outside all Krylov work.
function bdf2_residual_measure(block, dt_val, reference=nothing; step_base=nothing, throw_on_nonfinite::Bool=true)
    nxp,nyp,nzp = block.Nx,block.Ny,block.Nz
    inverse_volume = @view block.Vol[NG+1:NG+nxp,NG+1:NG+nyp,NG+1:NG+nzp]
    component_rates = ntuple(Ncons) do n
        rhs = @view block.dU_rhs[:,:,:,n]
        Float64(mapreduce((r,v) -> ifelse(isfinite(r) && isfinite(v), abs(r)*v, FT(NaN)),
            (a,b) -> ifelse(isnan(a) || isnan(b), FT(NaN), max(a,b)), rhs, inverse_volume; init=zero(FT)))
    end
    if reference === nothing
        step_base === nothing && (step_base = block.Un)
        previous = @view step_base[NG+1:NG+nxp,NG+1:NG+nyp,NG+1:NG+nzp,:]
        component_scales = ntuple(Ncons) do n
            max(1.0, Float64(mapreduce(abs, max, @view previous[:,:,:,n])))
        end
        component_roundoff = ntuple(Ncons) do n
            64Float64(eps(FT))*component_scales[n]/Float64(dt_val)
        end
        component_rate_scales = ntuple(Ncons) do n
            component_scales[n]/Float64(dt_val)
        end
        reference = (
            initial=maximum(component_rates),
            roundoff=maximum(component_roundoff),
            initial_by_component=component_rates,
            roundoff_by_component=component_roundoff,
            rate_scale_by_component=component_rate_scales,
        )
    end
    if !all(isfinite, component_rates)
        throw_on_nonfinite && error("Non-finite BDF2 nonlinear residual")
        return (
            residual=FT(Inf),
            absolute_residual=FT(Inf),
            reference=reference,
        )
    end
    reference_initial = hasproperty(reference, :initial_by_component) ?
        reference.initial_by_component : ntuple(_ -> reference.initial, Ncons)
    reference_roundoff = hasproperty(reference, :roundoff_by_component) ?
        reference.roundoff_by_component : ntuple(_ -> reference.roundoff, Ncons)
    reference_rate_scales = hasproperty(reference, :rate_scale_by_component) ?
        reference.rate_scale_by_component :
        ntuple(n -> max(1.0, reference_initial[n]), Ncons)
    component_residuals = ntuple(Ncons) do n
        rate = component_rates[n]
        floor = reference_roundoff[n]
        baseline = reference_initial[n] >
            reference_rate_scales[n] * sqrt(Float64(eps(FT))) ?
            reference_initial[n] : reference_rate_scales[n]
        rate <= floor ? 0.0 : rate / max(baseline, floor)
    end
    return (
        residual=maximum(component_residuals),
        absolute_residual=maximum(component_rates),
        reference=reference,
    )
end


# ═══════════════════════════════════════════════════════════════════════
#  BDF2 Dual-Time Stepping Functions
# ═══════════════════════════════════════════════════════════════════════

function bdf2_prepare_step!(block::Block, dt_val::FT;
                             coefficients=bdf2_coefficients(dt_val, dt_val),
                             ch_glm::FT=zero(FT))
    nxp = block.Nx; nyp = block.Ny; nzp = block.Nz
    nb_real = (cld(nxp, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp, nthreads[3]))

    # Compute spectral radii 
    nb_si = (cld(nxp + 1, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp, nthreads[3]))
    nb_sj = (cld(nxp, nthreads[1]), cld(nyp + 1, nthreads[2]), cld(nzp, nthreads[3]))
    nb_sk = (cld(nxp, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp + 1, nthreads[3]))

    glm_speed = _implicit_glm_speed(ch_glm)
    @gpu_launch threads=nthreads blocks=nb_si compute_spectral_radius_i!(
        block.σ_i, block.Q, block.Areai, block.nxi, block.nyi, block.nzi, nxp, nyp, nzp, glm_speed)
    @gpu_launch threads=nthreads blocks=nb_sj compute_spectral_radius_j!(
        block.σ_j, block.Q, block.Areaj, block.nxj, block.nyj, block.nzj, nxp, nyp, nzp, glm_speed)
    @gpu_launch threads=nthreads blocks=nb_sk compute_spectral_radius_k!(
        block.σ_k, block.Q, block.Areak, block.nxk, block.nyk, block.nzk, nxp, nyp, nzp, glm_speed)

    # Compute BDF2 diagonal
    w_LU = isdefined((@__MODULE__), :implicit_w_LU) ? (@__MODULE__).implicit_w_LU : FT(1.5e0)
    @gpu_launch threads=nthreads blocks=nb_real compute_lusgs_diagonal_bdf2!(
        block.D_inv, block.Q, block.Vol, block.σ_i, block.σ_j, block.σ_k,
        block.Areai, block.Areaj, block.Areak, dt_val, w_LU, nxp, nyp, nzp,
        coefficients[1])
    apply_implicit_source_diagonal!(block, nb_real)
end

function implicit_spatial_residual!(block::Block, dt_val::FT,
                         shared_Fx, shared_Fy, shared_Fz,
                         shared_rho_sum_x, shared_rho_sum_y, shared_rho_sum_z,
                         shared_Fvx, shared_Fvy, shared_Fvz,
                         shared_dU_forced, shared_ct_pos_meta, shared_ct_pos_values,
                         world_rank, tt,
                         threads_recon_i, threads_recon_j, threads_recon_k,
                         threads_visc_i, threads_visc_j, threads_visc_k, threads_light,
                         forcex, flowx, cmf_f1_val,
                         hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
                         local_state_fn=nothing,
                         deschamps_parameters=(zero(FT), zero(FT)),
                         hit_magnetic_means=(zero(FT), zero(FT), zero(FT)),
                         wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
                         repair_count=nothing,
                         local_periodic::NTuple{3,Bool}=(false,false,false),
                         ch_glm::FT=zero(FT),
                         cache_i=nothing, cache_j=nothing, cache_k=nothing,
                         weno7_fail_meta=nothing, weno7_fail_value=nothing,
                         cebl_main_blocks::Integer=(isdefined(@__MODULE__, :_cebl_main_block_count) ? _cebl_main_block_count() : 5))
    nxp = block.Nx; nyp = block.Ny; nzp = block.Nz
    Nx_tot = nxp + 2 * NG; Ny_tot = nyp + 2 * NG; Nz_tot = nzp + 2 * NG

    nb_light = (Int32(cld(Nx_tot, threads_light[1])),
                Int32(cld(Ny_tot, threads_light[2])),
                Int32(cld(Nz_tot, threads_light[3])))
    nb_real = (cld(nxp, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp, nthreads[3]))

    own_positivity = repair_count === nothing
    pos_count = own_positivity ? gpu_zeros(Int32, 1) : repair_count
    own_positivity && reset_positivity_diagnostics!(pos_count)
    @gpu_launch threads=threads_light blocks=nb_light c2Prim(
        block.U, block.Q, nxp, nyp, nzp, pos_count)
    if own_positivity
        gpu_sync()
        positivity_report_or_throw!(pos_count;
            context="implicit_spatial_residual! c2Prim")
    end
    local_state_fn === nothing || local_state_fn(block)
    # Shock sensors, stencil and spectral coefficients are frozen for each
    # local linear solve. Viscosity and state-dependent forces are rebuilt.
    compute_structured_face_fluxes!(block, dt_val, block.ϕ, shared_Fx, shared_Fy, shared_Fz,
                 shared_rho_sum_x, shared_rho_sum_y, shared_rho_sum_z,
                 shared_Fvx, shared_Fvy, shared_Fvz, world_rank, tt,
                 threads_recon_i, threads_recon_j, threads_recon_k,
                 threads_visc_i, threads_visc_j, threads_visc_k,
                 Int32(1), shared_ct_pos_meta, shared_ct_pos_values;
                 wall_Tw=wall_Tw, local_periodic=local_periodic, ch_glm=ch_glm,
                 cache_i=cache_i, cache_j=cache_j, cache_k=cache_k,
                 weno7_fail_meta=weno7_fail_meta, weno7_fail_value=weno7_fail_value)

    # Volume forces
    _apply_implicit_forcing!(block, shared_dU_forced, dt_val, threads_light, nb_light,
        forcex, flowx, cmf_f1_val, hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
        deschamps_parameters, hit_magnetic_means, ch_glm=ch_glm,
        cebl_main_blocks=cebl_main_blocks)

    # Compute spatial RHS → dU_rhs
    @gpu_launch threads=nthreads blocks=nb_real div_to_rhs(
        block.dU_rhs, block.U, shared_Fx, shared_Fy, shared_Fz,
        shared_Fvx, shared_Fvy, shared_Fvz,
        shared_dU_forced, dt_val, block.Vol, nxp, nyp, nzp)
    return nothing
end

function bdf2_inner_iteration!(block::Block, dt_val::FT,
                         shared_Fx, shared_Fy, shared_Fz,
                         shared_rho_sum_x, shared_rho_sum_y, shared_rho_sum_z,
                         shared_Fvx, shared_Fvy, shared_Fvz,
                         shared_dU_forced, shared_ct_pos_meta, shared_ct_pos_values,
                         world_rank, tt,
                         threads_recon_i, threads_recon_j, threads_recon_k,
                         threads_visc_i, threads_visc_j, threads_visc_k, threads_light,
                         forcex, flowx, cmf_f1_val,
                         hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
                         local_state_fn=nothing,
                         coefficients=bdf2_coefficients(dt_val, dt_val),
                         throw_on_nonfinite::Bool=true,
                         residual_reference=nothing,
                         deschamps_parameters=(zero(FT), zero(FT)),
                         hit_magnetic_means=(zero(FT), zero(FT), zero(FT)),
                         wall_Tw::NTuple{6, FT}=ntuple(_ -> zero(FT), Val(6)),
                         repair_count=nothing,
                         local_periodic::NTuple{3,Bool}=(false,false,false),
                         ch_glm::FT=zero(FT),
                         cache_i=nothing, cache_j=nothing, cache_k=nothing,
                         weno7_fail_meta=nothing, weno7_fail_value=nothing,
                         cebl_main_blocks::Integer=(isdefined(@__MODULE__, :_cebl_main_block_count) ? _cebl_main_block_count() : 5))
    history = implicit_physical_history(block)
    candidate = implicit_iteration_candidate(block)
    nxp = block.Nx; nyp = block.Ny; nzp = block.Nz
    Nx_tot = nxp + 2 * NG; Ny_tot = nyp + 2 * NG; Nz_tot = nzp + 2 * NG

    nb_light = (Int32(cld(Nx_tot, threads_light[1])),
                Int32(cld(Ny_tot, threads_light[2])),
                Int32(cld(Nz_tot, threads_light[3])))
    nb_real = (cld(nxp, nthreads[1]), cld(nyp, nthreads[2]), cld(nzp, nthreads[3]))

    own_positivity = repair_count === nothing
    pos_count = own_positivity ? gpu_zeros(Int32, 1) : repair_count
    own_positivity && reset_positivity_diagnostics!(pos_count)

    eval_residual = (r_count) -> implicit_spatial_residual!(
        block, dt_val,
        shared_Fx, shared_Fy, shared_Fz,
        shared_rho_sum_x, shared_rho_sum_y, shared_rho_sum_z,
        shared_Fvx, shared_Fvy, shared_Fvz,
        shared_dU_forced, shared_ct_pos_meta, shared_ct_pos_values,
        world_rank, tt, threads_recon_i, threads_recon_j, threads_recon_k,
        threads_visc_i, threads_visc_j, threads_visc_k, threads_light,
        forcex, flowx, cmf_f1_val, hit_u_mean, hit_v_mean, hit_w_mean, activeTime;
        local_state_fn=local_state_fn, deschamps_parameters, hit_magnetic_means, wall_Tw=wall_Tw,
        repair_count=r_count, local_periodic=local_periodic, ch_glm=ch_glm,
        cache_i=cache_i, cache_j=cache_j, cache_k=cache_k,
        weno7_fail_meta=weno7_fail_meta, weno7_fail_value=weno7_fail_value,
        cebl_main_blocks=cebl_main_blocks)
    residual_fn = () -> eval_residual(pos_count)
    nonlinear = compute_bdf2_nonlinear_residual!(block, candidate, history,
        dt_val, coefficients, residual_reference, nb_real, residual_fn;
        throw_on_nonfinite=throw_on_nonfinite)

    # Test the committed base state, after the outer halo exchange. A final
    # unused update must not be mistaken for a converged nonlinear solution.
    measure = nonlinear.measure
    nonlinear_residual = measure.residual
    if own_positivity
        gpu_sync()
        positivity_report_or_throw!(pos_count;
            context="bdf2_inner_iteration! residual")
    end
    !isfinite(nonlinear_residual) &&
        return (;measure...,linear=nothing)
    nonlinear_residual <= dual_time_tol &&
        return (;measure...,linear=nothing)

    # Only an unconverged candidate borrows/clears the correction and updates.
    linear_residual_fn = residual_fn
    if nonlinear.use_gmres
        probe_pos_count = gpu_zeros(Int32, 1)
        linear_residual_fn = () -> begin
            reset_positivity_diagnostics!(probe_pos_count)
            eval_residual(probe_pos_count)
        end
    end
    workspace = implicit_linear_workspace(block; ch_glm=ch_glm)
    linear_result = solve_implicit_linear_correction!(block, workspace, nb_real;
        use_gmres=nonlinear.use_gmres, physical_dt=dt_val,
        temporal_coefficient=coefficients[1], residual_fn=linear_residual_fn,
        throw_on_nonfinite=throw_on_nonfinite)
    if linear_result !== nothing && !isfinite(linear_result.residual_norm)
        if own_positivity
            gpu_sync()
            positivity_report_or_throw!(pos_count;
                context="bdf2_inner_iteration! linear_correction")
        end
        return (;measure...,residual=FT(Inf),absolute_residual=FT(Inf),linear=linear_result)
    end
    apply_inner_update!(candidate, workspace, (nxp, nyp, nzp), threads_light, nb_light;
        repair_count=pos_count)
    if own_positivity
        gpu_sync()
        positivity_report_or_throw!(pos_count;
            context="bdf2_inner_iteration! implicit_update!")
    end

    return (;measure...,linear=linear_result)
end


# =============================================================================
# Matrix-Free GMRES(m) with Block-Jacobi Preconditioning
#
# =============================================================================
# ═══════════════════════════════════════════════════════════════════════
#  Matrix-Free GMRES(m) with Block-Jacobi Preconditioning
#  for Implicit Time Stepping in Simflow
#
#  Replaces LU-SGS hyperplane sweeps with a fully-parallel Krylov solver.
#
#  Solves: A·x = b  where
#    A = (αV/(dt))·I + ∂R/∂U   (α = 1 for BE, 1.5 for BDF2)
#    b = dU_rhs                  (spatial RHS + temporal source)
#    x = ΔU                      (solution increment)
#
#  Matrix-vector product via finite difference:
#    A·v ≈ [R(U+εv) - R(U)] / ε + (αV/dt)·v
#
#  Left-preconditioned: solve P⁻¹Ax = P⁻¹b with P = diag(A) = D
# ═══════════════════════════════════════════════════════════════════════

# ─── GPU kernels for vector operations ───

    # Scale vector helpers removed (unused)
# ─── Backend reduction; only the scalar result is transferred to the host ───
# w is (Nx_tot, Ny_tot, Nz_tot, Ncons) — GLOBAL indexing with ghost cells
function gmres_precond_rhs!(w, rhs, D_inv, nxp, nyp, nzp,
                            vol=nothing, glm_rate::FT=zero(FT),
                            inv_scales::NTuple{Ncons,FT}=ntuple(_ -> one(FT), Val(Ncons)))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end
    ig = i + NG; jg = j + NG; kg = k + NG
    @inbounds d_inv = D_inv[ig, jg, kg]
    for n = Int32(1):Int32(Ncons)
        @inbounds begin
            d_inv_n = vol === nothing ? d_inv : _implicit_component_d_inv(d_inv, vol[ig, jg, kg], glm_rate, n)
            w[ig, jg, kg, n] = inv_scales[n] * (d_inv_n * rhs[i, j, k, n])  # local read, global write
        end
    end
    return
end

# w = U_base + ε·S·v  (perturb state in scaled Krylov variables)
function gmres_perturb!(w, U_base, v, eps_fd, nxp, nyp, nzp,
                        scales::NTuple{Ncons,FT}=ntuple(_ -> one(FT), Val(Ncons)))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end
    ig = i + NG; jg = j + NG; kg = k + NG
    for n = Int32(1):Int32(Ncons)
        @inbounds w[ig, jg, kg, n] = U_base[ig, jg, kg, n] + (eps_fd * scales[n]) * v[ig, jg, kg, n]
    end
    return
end

# Scaled left-preconditioned operator: S⁻¹·P⁻¹·A·S·v
# where A·(S·v) = (αV/dt)·(S·v) − (R(U+εSv) - R(U)) / ε
function gmres_compute_Av!(Av, R_perturbed, R_base, v, D_inv, Vol, dt, alpha_bdf, eps_inv, nxp, nyp, nzp,
                           glm_rate::FT=zero(FT),
                           scales::NTuple{Ncons,FT}=ntuple(_ -> one(FT), Val(Ncons)),
                           inv_scales::NTuple{Ncons,FT}=ntuple(_ -> one(FT), Val(Ncons)))
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end
    ig = i + NG; jg = j + NG; kg = k + NG
    @inbounds begin
        vol_inv = Vol[ig, jg, kg]
        cell_vol = one(FT) / (vol_inv + FT(1.0e-30))
        d_inv = D_inv[ig, jg, kg]
        temporal = alpha_bdf * cell_vol / dt
        for n = Int32(1):Int32(Ncons)
            # Jacobian-vector product: ∂R_sp/∂U · (S·v) ≈ (R(U+εSv) - R(U)) / ε
            jac_v = (R_perturbed[i, j, k, n] - R_base[i, j, k, n]) * eps_inv
            # Full operator: A·(S·v) = (αV/dt)·(S·v) − ∂R_sp/∂U·(S·v)
            av_n = temporal * (scales[n] * v[ig, jg, kg, n]) - jac_v
            # Left preconditioning and inverse scaling: S⁻¹·P⁻¹·A·(S·v)
            d_inv_n = _implicit_component_d_inv(d_inv, vol_inv, glm_rate, n)
            Av[ig, jg, kg, n] = inv_scales[n] * (d_inv_n * av_n)
        end
    end
    return
end

# ΔU = S·x_tilde  (recover physical solution increment after scaled GMRES)
function gmres_unscale_solution!(x, scales::NTuple{Ncons,FT}, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp || i < Int32(1) || j < Int32(1) || k < Int32(1)
        return
    end
    ig = i + NG; jg = j + NG; kg = k + NG
    for n = Int32(1):Int32(Ncons)
        @inbounds x[ig, jg, kg, n] = scales[n] * x[ig, jg, kg, n]
    end
    return
end

# GMRES AXPY/sub/scale kernels removed (unused)

# ─── Backend reduction; only the scalar result is transferred to the host ───
# Computes ⟨a, b⟩ over real cells [NG+1:Nx+NG, NG+1:Ny+NG, NG+1:Nz+NG, 1:Ncons]
function _gmres_dot(a::AbstractArray{FT, 4}, b::AbstractArray{FT, 4}, nxp, nyp, nzp)
    # Extract real-cell views and compute dot product
    a_real = @view a[NG+1:NG+nxp, NG+1:NG+nyp, NG+1:NG+nzp, :]
    b_real = @view b[NG+1:NG+nxp, NG+1:NG+nyp, NG+1:NG+nzp, :]
    # Fuse the product into the reduction: sum(a_real .* b_real) allocates a
    # full real-cell field at every Arnoldi projection and norm evaluation.
    return Float64(mapreduce(*,+,a_real,b_real))
end

# ─── CPU-side norm ───
function _gmres_norm(v::AbstractArray{FT, 4}, nxp, nyp, nzp)
    return sqrt(_gmres_dot(v, v, nxp, nyp, nzp))
end

function _gmres_component_norm(a::AbstractArray{FT, 4}, comp::Int, nxp, nyp, nzp)
    slice = @view a[NG+1:NG+nxp, NG+1:NG+nyp, NG+1:NG+nzp, comp]
    return sqrt(Float64(mapreduce(abs2, +, slice)))
end

function _gmres_component_scales(u_comp_norms::NTuple{N,Float64}, ncells::Int;
                                 throw_on_nonfinite::Bool=true) where {N}
    if !all(v -> isfinite(v) && v >= 0.0, u_comp_norms)
        throw_on_nonfinite && throw(DomainError(u_comp_norms,
            "non-finite or negative component norm in GMRES scaling"))
        return ntuple(_ -> FT(NaN), Val(N))
    end
    inv_sqrt_n = inv(sqrt(Float64(max(ncells, 1))))
    u_rms = ntuple(c -> u_comp_norms[c] * inv_sqrt_n, Val(N))
    rho_scale = u_rms[1] > 0.0 ? u_rms[1] : 1.0
    energy_scale = (N >= 5 && u_rms[5] > 0.0) ? u_rms[5] : rho_scale
    c_ref = sqrt(max(energy_scale / rho_scale, 1.0e-12))
    mom_rms = N >= 4 ? max(u_rms[2], u_rms[3], u_rms[4]) : (N >= 2 ? u_rms[2] : 0.0)
    mom_scale = max(mom_rms, rho_scale * c_ref)
    b_scale = 1.0
    psi_scale = 1.0
    if N >= 8
        inv_mu0 = @isdefined(INV_MU0_SI) ? Float64(INV_MU0_SI) : 1.0
        b_ref = sqrt(2.0 * energy_scale / max(inv_mu0, eps(Float64)))
        b_rms = max(u_rms[6], u_rms[7], u_rms[8])
        b_scale = b_rms > 1.0e-6 * b_ref ? b_rms : b_ref
        if N >= 9
            psi_scale = max(u_rms[9], b_scale * c_ref)
        end
    end
    s_floor = 16.0 * Float64(floatmin(FT))
    raw_scales = ntuple(Val(N)) do c
        if c == 1
            rho_scale
        elseif c <= 4
            mom_scale
        elseif c == 5
            energy_scale
        elseif c <= 8
            b_scale
        elseif c == 9
            psi_scale
        else
            u_rms[c] > 0.0 ? u_rms[c] : 1.0
        end
    end
    if !all(isfinite, raw_scales)
        throw_on_nonfinite && throw(DomainError(raw_scales,
            "non-finite derived component scale in GMRES scaling"))
        return ntuple(_ -> FT(NaN), Val(N))
    end
    return ntuple(c -> FT(clamp(raw_scales[c], s_floor, Float64(floatmax(FT)) * 0.25)), Val(N))
end

function _gmres_fd_epsilon(u_comp_norms::NTuple{N,Float64},
                           scales::NTuple{N,FT},
                           v::AbstractArray{FT, 4},
                           v_norm::Float64, nxp, nyp, nzp) where {N}
    (isfinite(v_norm) && v_norm > 0.0) || return FT(NaN)
    sqrt_eps = sqrt(Float64(eps(FT)))
    u_scaled_sq = 0.0
    for c in 1:N
        r = u_comp_norms[c] / Float64(scales[c])
        u_scaled_sq += r * r
    end
    eps_raw = sqrt_eps * max(1.0, sqrt(u_scaled_sq)) / v_norm
    v_real = @view v[NG+1:NG+nxp, NG+1:NG+nyp, NG+1:NG+nzp, :]
    v_max = Float64(mapreduce(abs, max, v_real; init=zero(FT)))
    (isfinite(eps_raw) && isfinite(v_max)) || return FT(NaN)
    eps_val = v_max > 0.0 ? clamp(eps_raw, sqrt_eps / v_max, 0.05 / v_max) : eps_raw
    return FT(max(eps_val, 16.0 * Float64(floatmin(FT))))
end

function _gmres_fd_epsilon(u_comp_norms::NTuple{N,Float64}, v::AbstractArray{FT, 4},
                           v_norm::Float64, nxp, nyp, nzp) where {N}
    scales = _gmres_component_scales(u_comp_norms, Int(nxp) * Int(nyp) * Int(nzp))
    return _gmres_fd_epsilon(u_comp_norms, scales, v, v_norm, nxp, nyp, nzp)
end


# ═══════════════════════════════════════════════════════════════════════
#  Primary GMRES solve function
#
#  Solves P⁻¹·A·x = P⁻¹·b using GMRES(m) with restarts
#
#  Arguments:
#    block      - Block struct (contains U, Q, dU_rhs, ΔU, D_inv, etc.)
#    dt_val     - Time step
#    alpha_bdf  - BDF coefficient (1.0 for BE, 1.5 for BDF2)
#    m          - Krylov subspace dimension
#    max_restarts - Number of restarts
#    tol        - Relative residual tolerance
#    V_krylov   - Pre-allocated Krylov basis vectors [Nx_tot, Ny_tot, Nz_tot, Ncons, m+1]
#    shared_*   - Shared flux buffers
#    ...        - Other arguments passed to the face-flux computation
#
#  Returns: converged residual norm
# ═══════════════════════════════════════════════════════════════════════
function gmres_solve!(block::Block, dt_val::FT, alpha_bdf::FT,
                      m::Int, max_restarts::Int, tol::Float64,
                      V_krylov::AbstractArray{FT,5}, R_base::AbstractArray{FT,4},
                      residual_fn; throw_on_nonfinite::Bool=true,
                      repair_count=nothing, ch_glm::FT=zero(FT))
    nxp,nyp,nzp = block.Nx,block.Ny,block.Nz
    nb_real = (cld(nxp,nthreads[1]),cld(nyp,nthreads[2]),cld(nzp,nthreads[3]))
    work = block.gmres_workspace
    glm_rate = _implicit_glm_rate(ch_glm)
    copyto!(work.U_base,block.U)
    copyto!(work.Q_base,block.Q)
    copyto!(work.rhs_base,block.dU_rhs)
    u_comp_norms = ntuple(c -> _gmres_component_norm(work.U_base, c, nxp, nyp, nzp), Ncons)
    scales = _gmres_component_scales(u_comp_norms, Int(nxp) * Int(nyp) * Int(nzp);
        throw_on_nonfinite=throw_on_nonfinite)
    inv_scales = ntuple(c -> inv(scales[c]), Val(Ncons))
    fill!(work.preconditioned_rhs,zero(FT))
    @gpu_launch threads=nthreads blocks=nb_real gmres_precond_rhs!(
        work.preconditioned_rhs,work.rhs_base,block.D_inv,nxp,nyp,nzp,
        block.Vol,glm_rate,inv_scales)
    saved_count = repair_count === nothing ? nothing : Array(repair_count)

    function matvec!(out,v)
        v_norm = _gmres_norm(v,nxp,nyp,nzp)
        v_norm == 0 && (fill!(out,zero(FT)); return nothing)
        eps_fd = _gmres_fd_epsilon(u_comp_norms,scales,v,v_norm,nxp,nyp,nzp)
        try
            @gpu_launch threads=nthreads blocks=nb_real gmres_perturb!(
                block.U,work.U_base,v,eps_fd,nxp,nyp,nzp,scales)
            # This is the same residual used for the base state. Its callback
            # refreshes local periodic/physical boundaries only; remote halos
            # remain frozen. Per-block Krylov iterations must never call MPI.
            residual_fn()
            @gpu_launch threads=nthreads blocks=nb_real gmres_compute_Av!(
                out,block.dU_rhs,R_base,v,block.D_inv,block.Vol,
                dt_val,alpha_bdf,inv(eps_fd),nxp,nyp,nzp,glm_rate,
                scales,inv_scales)
        finally
            copyto!(block.U,work.U_base)
            copyto!(block.Q,work.Q_base)
            copyto!(block.dU_rhs,work.rhs_base)
        end
        return nothing
    end
    result = try
        restarted_gmres!(block.ΔU,work.preconditioned_rhs,V_krylov,
            matvec!,work;m=m,max_restarts=max_restarts,rtol=tol,
            inner_product=(a,b)->_gmres_dot(a,b,nxp,nyp,nzp),
            throw_on_nonfinite=throw_on_nonfinite)
    finally
        saved_count === nothing || copyto!(repair_count, saved_count)
    end
    @gpu_launch threads=nthreads blocks=nb_real gmres_unscale_solution!(
        block.ΔU,scales,nxp,nyp,nzp)
    return result
end
