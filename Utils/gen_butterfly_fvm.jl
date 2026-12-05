# =============================================================================
# Butterfly (O-H) Mesh Generator for Pipe Flow (FVM version)
# 5-block topology: 1 center square + 4 surrounding annular sectors
# Features:
#   - Analytic C1 initial field with exact Vinokur wall-to-inner stretching
#   - Coupled 5-block 2D Winslow elliptic smoothing on a single cross-section
#     with frozen orthogonal outer wall annulus (strictly preserving y+/dr_wall)
#   - Float64 coordinate output (solver retains legacy Float32 compatibility)
#   - Built-in mesh-quality audit gate
# Outputs REAL nodes only (no ghost cells). Ghost cells are generated at runtime.
# =============================================================================
using HDF5
using WriteVTK
using LinearAlgebra

if !isdefined(@__MODULE__, :StructuredFaceFrame)
    include(joinpath(@__DIR__, "..", "src", "mesh", "topology", "structured_interface_transform.jl"))
end
if !isdefined(@__MODULE__, :structured_connectivity_axis_map)
    include(joinpath(@__DIR__, "structured_connectivity_metadata.jl"))
end

# ─── Global parameters ───
const NG::Int = 4
const Lx::Float64 = 7.5        # pipe length = 15R₀ (DNS standard)
const R0::Float64 = 0.5
const r_ratio::Float64 = 0.4
const r_inner::Float64 = r_ratio * R0
const vis::Bool = true
const compress_level::Int = 3
const FT = Float64  # Mesh/weight default precision (solver converts to target FT)

# =============================================================================
# Inner boundary & monotone 1D Vinokur stretching helpers
# =============================================================================
function square_to_inner(s::Float64, t::Float64, r::Float64)
    alpha = 0.18
    ys = s * (1.0 + alpha * (1.0 - t^2))
    zt = t * (1.0 + alpha * (1.0 - s^2))
    return r * ys, r * zt
end

"""
    compute_tanh_param(ds_end, L_radial, N)

Solve for tanh stretching parameter `b` such that the end cell
has physical size `ds_end` across `N` cells spanning `L_radial`.
Uses Newton iteration on: 1 - tanh(b*(1-1/N))/tanh(b) = ds_end/L_radial
"""
function compute_tanh_param(ds_end::Float64, L_radial::Float64, N::Int)
    target = ds_end / L_radial
    ratio  = 1.0 - target
    s1     = 1.0 - 1.0 / N
    if abs(target - 1.0 / N) < 1e-10
        return 0.01
    end
    b = 2.0
    for _ in 1:300
        tb  = tanh(b)
        tbs = tanh(b * s1)
        val = tbs / tb
        dval = (s1 / cosh(b * s1)^2 * tb - tbs / cosh(b)^2) / tb^2
        res  = val - ratio
        abs(res) < 1e-14 && break
        b -= res / dval
        b = clamp(b, 0.01, 100.0)
    end
    return b
end

"""
    two_sided_tanh(s, b_left, b_right)

Legacy two-sided tanh blend kept for A/B comparison (`smooth_mode=:legacy`).
"""
function two_sided_tanh(s::Float64, b_left::Float64, b_right::Float64)
    f_left  = 1.0 - tanh(b_left  * (1.0 - s)) / tanh(b_left)
    f_right = tanh(b_right * s) / tanh(b_right)
    return (1.0 - s) * f_left + s * f_right
end

function compute_corrected_b_right(b_left::Float64, ds_target::Float64, L_radial::Float64, N::Int)
    target_frac = ds_target / L_radial
    b_r = compute_tanh_param(ds_target, L_radial, N)
    for _ in 1:50
        s_prev = Float64(N - 1) / N
        f_prev = two_sided_tanh(s_prev, b_left, b_r)
        actual_frac = 1.0 - f_prev
        err = actual_frac - target_frac
        abs(err) < 1e-12 && break
        db = 1e-6
        f_prev_p = two_sided_tanh(s_prev, b_left, b_r + db)
        d_frac = ((1.0 - f_prev_p) - actual_frac) / db
        b_r -= err / d_frac
        b_r = clamp(b_r, 0.01, 100.0)
    end
    return b_r
end

"""
    _vinokur_normalized_map(N::Int, ds0_norm::Float64, ds1_norm::Float64) -> Vector{Float64}

Compute strictly monotone `N + 1` coordinates `s[1:(N+1)]` spanning `[0, 1]`
whose first cell `s[2] - s[1]` matches `ds0_norm` and last cell `s[N+1] - s[N]`
matches `ds1_norm` smoothly using Vinokur's two-sided hyperbolic/trigonometric
Möbius transformation without clamping when one end is coarser than `1/N`.
"""
function _vinokur_normalized_map(N::Int, ds0_norm::Float64, ds1_norm::Float64)
    N >= 2 || return collect(range(0.0, 1.0; length=N + 1))
    d0 = clamp(ds0_norm, 1e-8 / N, 0.8)
    d1 = clamp(ds1_norm, 1e-8 / N, 0.8)
    if d0 + d1 >= 0.999
        scale = 0.99 / (d0 + d1)
        d0 *= scale; d1 *= scale
    end

    @inline function eval_vinokur(u::Float64, delta::Float64, A::Float64, use_sinh::Bool)
        y = if delta < 1e-7
            u
        elseif use_sinh
            0.5 * (1.0 + tanh(delta * (u - 0.5)) / tanh(0.5 * delta))
        else
            0.5 * (1.0 + tan(delta * (u - 0.5)) / tan(0.5 * delta))
        end
        return y / (A + (1.0 - A) * y)
    end

    # Initial continuous-slope Vinokur parameters
    s0p = N * d0
    s1p = N * d1
    B = 1.0 / sqrt(s0p * s1p)
    A = sqrt(s1p / s0p)
    use_sinh = B >= 1.0
    delta = if abs(B - 1.0) < 1e-8
        1e-4
    elseif use_sinh
        d = log(2.0 * B) + 1.0
        d = max(d, 0.1)
        for _ in 1:60
            f = sinh(d) / d - B
            df = (cosh(d) * d - sinh(d)) / (d * d)
            step = f / df
            d = clamp(d - step, 1e-5, 40.0)
            abs(step) < 1e-13 && break
        end
        d
    else
        d = 1.0
        for _ in 1:60
            f = sin(d) / d - B
            df = (cos(d) * d - sin(d)) / (d * d)
            step = f / df
            d = clamp(d - step, 1e-5, pi - 1e-4)
            abs(step) < 1e-13 && break
        end
        d
    end

    # Newton polish (delta, logA) on exact discrete end cells
    logA = log(A)
    u1 = 1.0 / N
    uN1 = Float64(N - 1) / N
    for _ in 1:25
        Ac = exp(logA)
        f1 = eval_vinokur(u1, delta, Ac, use_sinh) - d0
        f2 = (1.0 - eval_vinokur(uN1, delta, Ac, use_sinh)) - d1
        hypot(f1, f2) < 1e-14 && break
        eps_d = max(1e-6 * delta, 1e-7)
        eps_a = 1e-6
        J11 = ((eval_vinokur(u1, delta + eps_d, Ac, use_sinh) - d0) - f1) / eps_d
        J21 = ((1.0 - eval_vinokur(uN1, delta + eps_d, Ac, use_sinh)) - d1 - f2) / eps_d
        A_p = exp(logA + eps_a)
        J12 = ((eval_vinokur(u1, delta, A_p, use_sinh) - d0) - f1) / eps_a
        J22 = ((1.0 - eval_vinokur(uN1, delta, A_p, use_sinh)) - d1 - f2) / eps_a
        det = J11 * J22 - J12 * J21
        abs(det) < 1e-24 && break
        dd = -(J22 * f1 - J12 * f2) / det
        da = -(-J21 * f1 + J11 * f2) / det
        # Line search keeping monotonicity
        alpha_ls = 1.0
        while alpha_ls > 1e-3
            dn = clamp(delta + alpha_ls * dd, 1e-6, use_sinh ? 40.0 : (pi - 1e-4))
            ln = clamp(logA + alpha_ls * da, -12.0, 12.0)
            An = exp(ln)
            g1 = eval_vinokur(u1, dn, An, use_sinh) - d0
            g2 = (1.0 - eval_vinokur(uN1, dn, An, use_sinh)) - d1
            if hypot(g1, g2) < hypot(f1, f2)
                delta = dn; logA = ln
                break
            end
            alpha_ls *= 0.5
        end
        alpha_ls <= 1e-3 && break
    end

    A_fin = exp(logA)
    s = Vector{Float64}(undef, N + 1)
    s[1] = 0.0
    for i in 2:N
        s[i] = eval_vinokur(Float64(i - 1) / N, delta, A_fin, use_sinh)
    end
    s[N + 1] = 1.0
    return s
end

# =============================================================================
# Coupled 5-block 2D cross-section builder & cache
# =============================================================================
const _BUTTERFLY_XSEC_CACHE = Dict{Tuple{Int,Int,Int,Float64,Float64,Float64,Float64,Symbol},Any}()

@inline function _winslow_9pt_target(
    p_xm::Tuple{Float64,Float64}, p_xp::Tuple{Float64,Float64},
    p_ym::Tuple{Float64,Float64}, p_yp::Tuple{Float64,Float64},
    p_mm::Tuple{Float64,Float64}, p_pm::Tuple{Float64,Float64},
    p_mp::Tuple{Float64,Float64}, p_pp::Tuple{Float64,Float64},
    Px::Float64=0.0, Py::Float64=0.0,
)
    dxi_y  = 0.5 * (p_xp[1] - p_xm[1])
    dxi_z  = 0.5 * (p_xp[2] - p_xm[2])
    deta_y = 0.5 * (p_yp[1] - p_ym[1])
    deta_z = 0.5 * (p_yp[2] - p_ym[2])
    alpha = deta_y * deta_y + deta_z * deta_z + 1e-24
    gamma = dxi_y * dxi_y + dxi_z * dxi_z + 1e-24
    beta  = dxi_y * deta_y + dxi_z * deta_z
    Px_c = clamp(Px, -1.6, 1.6)
    Py_c = clamp(Py, -1.6, 1.6)
    denom = 2.0 * (alpha + gamma)
    ty = (alpha * ((1.0 + 0.5 * Px_c) * p_xp[1] + (1.0 - 0.5 * Px_c) * p_xm[1]) +
          gamma * ((1.0 + 0.5 * Py_c) * p_yp[1] + (1.0 - 0.5 * Py_c) * p_ym[1]) -
          0.5 * beta * (p_pp[1] - p_pm[1] - p_mp[1] + p_mm[1])) / denom
    tz = (alpha * ((1.0 + 0.5 * Px_c) * p_xp[2] + (1.0 - 0.5 * Px_c) * p_xm[2]) +
          gamma * ((1.0 + 0.5 * Py_c) * p_yp[2] + (1.0 - 0.5 * Py_c) * p_ym[2]) -
          0.5 * beta * (p_pp[2] - p_pm[2] - p_mp[2] + p_mm[2])) / denom
    return ty, tz
end

function _build_legacy_xsec(Ny_b0::Int, Nz_b0::Int, N_rad::Int, dr_outer::Float64, r_in::Float64, R_pipe::Float64)
    Y0 = zeros(Float64, Ny_b0 + 1, Nz_b0 + 1)
    Z0 = zeros(Float64, Ny_b0 + 1, Nz_b0 + 1)
    for k in 1:Nz_b0+1, j in 1:Ny_b0+1
        s_norm = 2.0 * Float64(j - 1) / Ny_b0 - 1.0
        t_norm = 2.0 * Float64(k - 1) / Nz_b0 - 1.0
        Y0[j, k], Z0[j, k] = square_to_inner(s_norm, t_norm, r_in)
    end

    L_rad = R_pipe - r_in
    # Radial index ir=1 is inner seam, ir=N_rad+1 is outer wall (for uniform internal representation)
    Y_ann = [zeros(Float64, N_rad + 1, Nz_b0 + 1),
             zeros(Float64, N_rad + 1, Nz_b0 + 1),
             zeros(Float64, N_rad + 1, Ny_b0 + 1),
             zeros(Float64, N_rad + 1, Ny_b0 + 1)]
    Z_ann = [zeros(Float64, N_rad + 1, Nz_b0 + 1),
             zeros(Float64, N_rad + 1, Nz_b0 + 1),
             zeros(Float64, N_rad + 1, Ny_b0 + 1),
             zeros(Float64, N_rad + 1, Ny_b0 + 1)]

    ds_y = 2.0 * r_in * 1.18 / Ny_b0
    ds_z = 2.0 * r_in * 1.18 / Nz_b0
    b_w = compute_tanh_param(dr_outer, L_rad, N_rad)
    b_in_y = compute_corrected_b_right(b_w, ds_y, L_rad, N_rad)
    b_in_z = compute_corrected_b_right(b_w, ds_z, L_rad, N_rad)

    for ir in 1:N_rad+1
        # w_in = 1 at ir=1 (inner seam), 0 at ir=N_rad+1 (outer wall)
        s_w1 = Float64(N_rad + 1 - ir) / N_rad
        w1 = two_sided_tanh(s_w1, b_w, b_in_y)
        for t in 1:Nz_b0+1
            t_norm = 2.0 * Float64(t - 1) / Nz_b0 - 1.0
            param = Float64(t - 1) / Nz_b0
            y_in, z_in = square_to_inner(-1.0, t_norm, r_in)
            th = 5 * pi / 4 + param * (pi / 2)
            y_out, z_out = R_pipe * sin(th), R_pipe * cos(th)
            Y_ann[1][ir, t] = w1 * y_in + (1.0 - w1) * y_out
            Z_ann[1][ir, t] = w1 * z_in + (1.0 - w1) * z_out
        end

        s_2 = Float64(ir - 1) / N_rad
        w2 = 1.0 - two_sided_tanh(s_2, b_in_y, b_w)
        for t in 1:Nz_b0+1
            t_norm = 2.0 * Float64(t - 1) / Nz_b0 - 1.0
            param = Float64(t - 1) / Nz_b0
            y_in, z_in = square_to_inner(1.0, t_norm, r_in)
            th = 3 * pi / 4 - param * (pi / 2)
            y_out, z_out = R_pipe * sin(th), R_pipe * cos(th)
            Y_ann[2][ir, t] = w2 * y_in + (1.0 - w2) * y_out
            Z_ann[2][ir, t] = w2 * z_in + (1.0 - w2) * z_out
        end

        w3 = two_sided_tanh(s_w1, b_w, b_in_z)
        for t in 1:Ny_b0+1
            s_norm = 2.0 * Float64(t - 1) / Ny_b0 - 1.0
            param = Float64(t - 1) / Ny_b0
            y_in, z_in = square_to_inner(s_norm, -1.0, r_in)
            th = 5 * pi / 4 - param * (pi / 2)
            y_out, z_out = R_pipe * sin(th), R_pipe * cos(th)
            Y_ann[3][ir, t] = w3 * y_in + (1.0 - w3) * y_out
            Z_ann[3][ir, t] = w3 * z_in + (1.0 - w3) * z_out
        end

        w4 = 1.0 - two_sided_tanh(s_2, b_in_z, b_w)
        for t in 1:Ny_b0+1
            s_norm = 2.0 * Float64(t - 1) / Ny_b0 - 1.0
            param = Float64(t - 1) / Ny_b0
            y_in, z_in = square_to_inner(s_norm, 1.0, r_in)
            th = 7 * pi / 4 + param * (pi / 2)
            y_out, z_out = R_pipe * sin(th), R_pipe * cos(th)
            Y_ann[4][ir, t] = w4 * y_in + (1.0 - w4) * y_out
            Z_ann[4][ir, t] = w4 * z_in + (1.0 - w4) * z_out
        end
    end
    return (Y0, Z0, Y_ann, Z_ann, 0)
end

function _build_winslow_zonal_xsec(
    Ny_b0::Int, Nz_b0::Int, N_rad::Int, dr_outer::Float64,
    r_in::Float64, R_pipe::Float64, r_lock_ratio::Float64;
    max_iters::Int=3000, tol::Float64=1e-11, omega::Float64=1.35,
)
    Ny0, Nz0 = Ny_b0, Nz_b0
    Y0 = zeros(Float64, Ny0 + 1, Nz0 + 1)
    Z0 = zeros(Float64, Ny0 + 1, Nz0 + 1)
    for k in 1:Nz0+1, j in 1:Ny0+1
        s_norm = 2.0 * Float64(j - 1) / Ny0 - 1.0
        t_norm = 2.0 * Float64(k - 1) / Nz0 - 1.0
        Y0[j, k], Z0[j, k] = square_to_inner(s_norm, t_norm, r_in)
    end

    # Inner Winslow zone boundary ir_lock is fixed purely from cross-section dimensions
    # so Block 0 coordinates remain identical regardless of outer wall dr_outer.
    ir_lock = clamp(round(Int, 0.50 * N_rad) + 1,
                    min(N_rad, max(5, round(Int, 0.45 * N_rad))),
                    max(5, N_rad + 1 - max(4, round(Int, 0.20 * N_rad))))
    r_lock_val = clamp(max(r_lock_ratio, 0.76) * R_pipe, 1.35 * r_in, 0.85 * R_pipe)

    @inline function outer_theta(b::Int, param::Float64)::Float64
        if b == 1
            return 5 * pi / 4 + param * (pi / 2)
        elseif b == 2
            return 3 * pi / 4 - param * (pi / 2)
        elseif b == 3
            return 5 * pi / 4 - param * (pi / 2)
        else
            return 7 * pi / 4 + param * (pi / 2)
        end
    end
    @inline function inner_seam_pt(b::Int, param::Float64)
        u = 2.0 * param - 1.0
        if b == 1
            return square_to_inner(-1.0, u, r_in)
        elseif b == 2
            return square_to_inner(1.0, u, r_in)
        elseif b == 3
            return square_to_inner(u, -1.0, r_in)
        else
            return square_to_inner(u, 1.0, r_in)
        end
    end

    N_tan = (Nz0 + 1, Nz0 + 1, Ny0 + 1, Ny0 + 1)
    Y_ann = [zeros(Float64, N_rad + 1, N_tan[b]) for b in 1:4]
    Z_ann = [zeros(Float64, N_rad + 1, N_tan[b]) for b in 1:4]

    for b in 1:4
        Nt = N_tan[b]
        for t in 1:Nt
            param = Float64(t - 1) / (Nt - 1)
            y_in, z_in = inner_seam_pt(b, param)
            th = outer_theta(b, param)
            sn, cs = sin(th), cos(th)
            y_lk, z_lk = r_lock_val * sn, r_lock_val * cs
            for ir in 1:ir_lock
                w = Float64(ir - 1) / Float64(ir_lock - 1)
                Y_ann[b][ir, t] = (1.0 - w) * y_in + w * y_lk
                Z_ann[b][ir, t] = (1.0 - w) * z_in + w * z_lk
            end
        end
    end

    # Coupled 5-block SOR unweighted Winslow elliptic smoothing on B0 + inner zone (1..ir_lock-1)
    for _ in 1:max_iters
        max_delta = 0.0

        @inline function apply_sor!(arrY, arrZ, i::Int, j::Int, ty::Float64, tz::Float64)
            dy = omega * (ty - arrY[i, j])
            dz = omega * (tz - arrZ[i, j])
            arrY[i, j] += dy
            arrZ[i, j] += dz
            d = hypot(dy, dz)
            d > max_delta && (max_delta = d)
        end

        # 1. B0 interior
        for k in 2:Nz0, j in 2:Ny0
            ty, tz = _winslow_9pt_target(
                (Y0[j - 1, k], Z0[j - 1, k]), (Y0[j + 1, k], Z0[j + 1, k]),
                (Y0[j, k - 1], Z0[j, k - 1]), (Y0[j, k + 1], Z0[j, k + 1]),
                (Y0[j - 1, k - 1], Z0[j - 1, k - 1]), (Y0[j + 1, k - 1], Z0[j + 1, k - 1]),
                (Y0[j - 1, k + 1], Z0[j - 1, k + 1]), (Y0[j + 1, k + 1], Z0[j + 1, k + 1]),
            )
            apply_sor!(Y0, Z0, j, k, ty, tz)
        end

        # 2. Annular B1..B4 active interiors (2..ir_lock-1)
        for b in 1:4
            Yb, Zb = Y_ann[b], Z_ann[b]
            Nt = N_tan[b]
            for ir in 2:(ir_lock - 1), t in 2:(Nt - 1)
                ty, tz = _winslow_9pt_target(
                    (Yb[ir - 1, t], Zb[ir - 1, t]), (Yb[ir + 1, t], Zb[ir + 1, t]),
                    (Yb[ir, t - 1], Zb[ir, t - 1]), (Yb[ir, t + 1], Zb[ir, t + 1]),
                    (Yb[ir - 1, t - 1], Zb[ir - 1, t - 1]), (Yb[ir + 1, t - 1], Zb[ir + 1, t - 1]),
                    (Yb[ir - 1, t + 1], Zb[ir - 1, t + 1]), (Yb[ir + 1, t + 1], Zb[ir + 1, t + 1]),
                )
                apply_sor!(Yb, Zb, ir, t, ty, tz)
            end
        end

        # 3. Four radial inter-sector seams (ir in 2:ir_lock-1)
        for ir in 2:(ir_lock - 1)
            # R1 (5pi/4): B1[ir, 1] == B3[ir, 1]
            ty, tz = _winslow_9pt_target(
                (Y_ann[1][ir - 1, 1], Z_ann[1][ir - 1, 1]), (Y_ann[1][ir + 1, 1], Z_ann[1][ir + 1, 1]),
                (Y_ann[3][ir, 2], Z_ann[3][ir, 2]), (Y_ann[1][ir, 2], Z_ann[1][ir, 2]),
                (Y_ann[3][ir - 1, 2], Z_ann[3][ir - 1, 2]), (Y_ann[3][ir + 1, 2], Z_ann[3][ir + 1, 2]),
                (Y_ann[1][ir - 1, 2], Z_ann[1][ir - 1, 2]), (Y_ann[1][ir + 1, 2], Z_ann[1][ir + 1, 2]),
            )
            apply_sor!(Y_ann[1], Z_ann[1], ir, 1, ty, tz)
            Y_ann[3][ir, 1] = Y_ann[1][ir, 1]; Z_ann[3][ir, 1] = Z_ann[1][ir, 1]

            # R2 (7pi/4): B1[ir, Nz0+1] == B4[ir, 1]
            ty, tz = _winslow_9pt_target(
                (Y_ann[1][ir - 1, Nz0 + 1], Z_ann[1][ir - 1, Nz0 + 1]), (Y_ann[1][ir + 1, Nz0 + 1], Z_ann[1][ir + 1, Nz0 + 1]),
                (Y_ann[1][ir, Nz0], Z_ann[1][ir, Nz0]), (Y_ann[4][ir, 2], Z_ann[4][ir, 2]),
                (Y_ann[1][ir - 1, Nz0], Z_ann[1][ir - 1, Nz0]), (Y_ann[1][ir + 1, Nz0], Z_ann[1][ir + 1, Nz0]),
                (Y_ann[4][ir - 1, 2], Z_ann[4][ir - 1, 2]), (Y_ann[4][ir + 1, 2], Z_ann[4][ir + 1, 2]),
            )
            apply_sor!(Y_ann[1], Z_ann[1], ir, Nz0 + 1, ty, tz)
            Y_ann[4][ir, 1] = Y_ann[1][ir, Nz0 + 1]; Z_ann[4][ir, 1] = Z_ann[1][ir, Nz0 + 1]

            # R3 (3pi/4): B2[ir, 1] == B3[ir, Ny0+1]
            ty, tz = _winslow_9pt_target(
                (Y_ann[2][ir - 1, 1], Z_ann[2][ir - 1, 1]), (Y_ann[2][ir + 1, 1], Z_ann[2][ir + 1, 1]),
                (Y_ann[3][ir, Ny0], Z_ann[3][ir, Ny0]), (Y_ann[2][ir, 2], Z_ann[2][ir, 2]),
                (Y_ann[3][ir - 1, Ny0], Z_ann[3][ir - 1, Ny0]), (Y_ann[3][ir + 1, Ny0], Z_ann[3][ir + 1, Ny0]),
                (Y_ann[2][ir - 1, 2], Z_ann[2][ir - 1, 2]), (Y_ann[2][ir + 1, 2], Z_ann[2][ir + 1, 2]),
            )
            apply_sor!(Y_ann[2], Z_ann[2], ir, 1, ty, tz)
            Y_ann[3][ir, Ny0 + 1] = Y_ann[2][ir, 1]; Z_ann[3][ir, Ny0 + 1] = Z_ann[2][ir, 1]

            # R4 (pi/4): B2[ir, Nz0+1] == B4[ir, Ny0+1]
            ty, tz = _winslow_9pt_target(
                (Y_ann[2][ir - 1, Nz0 + 1], Z_ann[2][ir - 1, Nz0 + 1]), (Y_ann[2][ir + 1, Nz0 + 1], Z_ann[2][ir + 1, Nz0 + 1]),
                (Y_ann[2][ir, Nz0], Z_ann[2][ir, Nz0]), (Y_ann[4][ir, Ny0], Z_ann[4][ir, Ny0]),
                (Y_ann[2][ir - 1, Nz0], Z_ann[2][ir - 1, Nz0]), (Y_ann[2][ir + 1, Nz0], Z_ann[2][ir + 1, Nz0]),
                (Y_ann[4][ir - 1, Ny0], Z_ann[4][ir - 1, Ny0]), (Y_ann[4][ir + 1, Ny0], Z_ann[4][ir + 1, Ny0]),
            )
            apply_sor!(Y_ann[2], Z_ann[2], ir, Nz0 + 1, ty, tz)
            Y_ann[4][ir, Ny0 + 1] = Y_ann[2][ir, Nz0 + 1]; Z_ann[4][ir, Ny0 + 1] = Z_ann[2][ir, Nz0 + 1]
        end

        # 4. Floating B0-B{1..4} mid-seams (pure unweighted C1 Winslow)
        for t in 2:Nz0
            ty, tz = _winslow_9pt_target(
                (Y_ann[1][2, t], Z_ann[1][2, t]), (Y0[2, t], Z0[2, t]),
                (Y0[1, t - 1], Z0[1, t - 1]), (Y0[1, t + 1], Z0[1, t + 1]),
                (Y_ann[1][2, t - 1], Z_ann[1][2, t - 1]), (Y0[2, t - 1], Z0[2, t - 1]),
                (Y_ann[1][2, t + 1], Z_ann[1][2, t + 1]), (Y0[2, t + 1], Z0[2, t + 1]),
            )
            apply_sor!(Y0, Z0, 1, t, ty, tz)
            Y_ann[1][1, t] = Y0[1, t]; Z_ann[1][1, t] = Z0[1, t]

            ty, tz = _winslow_9pt_target(
                (Y0[Ny0, t], Z0[Ny0, t]), (Y_ann[2][2, t], Z_ann[2][2, t]),
                (Y0[Ny0 + 1, t - 1], Z0[Ny0 + 1, t - 1]), (Y0[Ny0 + 1, t + 1], Z0[Ny0 + 1, t + 1]),
                (Y0[Ny0, t - 1], Z0[Ny0, t - 1]), (Y_ann[2][2, t - 1], Z_ann[2][2, t - 1]),
                (Y0[Ny0, t + 1], Z0[Ny0, t + 1]), (Y_ann[2][2, t + 1], Z_ann[2][2, t + 1]),
            )
            apply_sor!(Y0, Z0, Ny0 + 1, t, ty, tz)
            Y_ann[2][1, t] = Y0[Ny0 + 1, t]; Z_ann[2][1, t] = Z0[Ny0 + 1, t]
        end

        for t in 2:Ny0
            ty, tz = _winslow_9pt_target(
                (Y_ann[3][2, t], Z_ann[3][2, t]), (Y0[t, 2], Z0[t, 2]),
                (Y0[t - 1, 1], Z0[t - 1, 1]), (Y0[t + 1, 1], Z0[t + 1, 1]),
                (Y_ann[3][2, t - 1], Z_ann[3][2, t - 1]), (Y0[t - 1, 2], Z0[t - 1, 2]),
                (Y_ann[3][2, t + 1], Z_ann[3][2, t + 1]), (Y0[t + 1, 2], Z0[t + 1, 2]),
            )
            apply_sor!(Y0, Z0, t, 1, ty, tz)
            Y_ann[3][1, t] = Y0[t, 1]; Z_ann[3][1, t] = Z0[t, 1]

            ty, tz = _winslow_9pt_target(
                (Y0[t, Nz0], Z0[t, Nz0]), (Y_ann[4][2, t], Z_ann[4][2, t]),
                (Y0[t - 1, Nz0 + 1], Z0[t - 1, Nz0 + 1]), (Y0[t + 1, Nz0 + 1], Z0[t + 1, Nz0 + 1]),
                (Y0[t - 1, Nz0], Z0[t - 1, Nz0]), (Y_ann[4][2, t - 1], Z_ann[4][2, t - 1]),
                (Y0[t + 1, Nz0], Z0[t + 1, Nz0]), (Y_ann[4][2, t + 1], Z_ann[4][2, t + 1]),
            )
            apply_sor!(Y0, Z0, t, Nz0 + 1, ty, tz)
            Y_ann[4][1, t] = Y0[t, Nz0 + 1]; Z_ann[4][1, t] = Z0[t, Nz0 + 1]
        end

        # 5. Four valence-3 corners: symmetric 3-ray harmonic balance -> 120 deg
        ty = (Y0[1, 2] + Y0[2, 1] + Y_ann[1][2, 1]) / 3.0
        tz = (Z0[1, 2] + Z0[2, 1] + Z_ann[1][2, 1]) / 3.0
        apply_sor!(Y0, Z0, 1, 1, ty, tz)
        Y_ann[1][1, 1] = Y0[1, 1]; Z_ann[1][1, 1] = Z0[1, 1]
        Y_ann[3][1, 1] = Y0[1, 1]; Z_ann[3][1, 1] = Z0[1, 1]

        ty = (Y0[1, Nz0] + Y0[2, Nz0 + 1] + Y_ann[1][2, Nz0 + 1]) / 3.0
        tz = (Z0[1, Nz0] + Z0[2, Nz0 + 1] + Z_ann[1][2, Nz0 + 1]) / 3.0
        apply_sor!(Y0, Z0, 1, Nz0 + 1, ty, tz)
        Y_ann[1][1, Nz0 + 1] = Y0[1, Nz0 + 1]; Z_ann[1][1, Nz0 + 1] = Z0[1, Nz0 + 1]
        Y_ann[4][1, 1] = Y0[1, Nz0 + 1]; Z_ann[4][1, 1] = Z0[1, Nz0 + 1]

        ty = (Y0[Ny0, 1] + Y0[Ny0 + 1, 2] + Y_ann[2][2, 1]) / 3.0
        tz = (Z0[Ny0, 1] + Z0[Ny0 + 1, 2] + Z_ann[2][2, 1]) / 3.0
        apply_sor!(Y0, Z0, Ny0 + 1, 1, ty, tz)
        Y_ann[2][1, 1] = Y0[Ny0 + 1, 1]; Z_ann[2][1, 1] = Z0[Ny0 + 1, 1]
        Y_ann[3][1, Ny0 + 1] = Y0[Ny0 + 1, 1]; Z_ann[3][1, Ny0 + 1] = Z0[Ny0 + 1, 1]

        ty = (Y0[Ny0, Nz0 + 1] + Y0[Ny0 + 1, Nz0] + Y_ann[2][2, Nz0 + 1]) / 3.0
        tz = (Z0[Ny0, Nz0 + 1] + Z0[Ny0 + 1, Nz0] + Z_ann[2][2, Nz0 + 1]) / 3.0
        apply_sor!(Y0, Z0, Ny0 + 1, Nz0 + 1, ty, tz)
        Y_ann[2][1, Nz0 + 1] = Y0[Ny0 + 1, Nz0 + 1]; Z_ann[2][1, Nz0 + 1] = Z0[Ny0 + 1, Nz0 + 1]
        Y_ann[4][1, Ny0 + 1] = Y0[Ny0 + 1, Nz0 + 1]; Z_ann[4][1, Ny0 + 1] = Z0[Ny0 + 1, Nz0 + 1]

        max_delta < tol * R_pipe && break
    end

    # Outer orthogonal polar annulus (ir_lock..N_rad+1):
    # Match exact inner radial spacing across ir_lock along every ray t -> exact 1.00x transition,
    # and match exact dr_outer at the pipe wall R0 -> exact y+.
    N_out = N_rad + 1 - ir_lock
    L_out = R_pipe - r_lock_val
    for b in 1:4
        Nt = N_tan[b]
        for t in 1:Nt
            param = Float64(t - 1) / (Nt - 1)
            th = outer_theta(b, param)
            sn, cs = sin(th), cos(th)
            dr_lk = hypot(Y_ann[b][ir_lock, t] - Y_ann[b][ir_lock - 1, t],
                          Z_ann[b][ir_lock, t] - Z_ann[b][ir_lock - 1, t])
            s_out = _vinokur_normalized_map(N_out, dr_lk / L_out, dr_outer / L_out)
            for k in 1:N_out
                r = r_lock_val + L_out * s_out[k + 1]
                Y_ann[b][ir_lock + k, t] = r * sn
                Z_ann[b][ir_lock + k, t] = r * cs
            end
        end
    end

    return (Y0, Z0, Y_ann, Z_ann, ir_lock)
end

function generate_butterfly_cross_section(
    Ny_b0::Int, Nz_b0::Int, N_rad::Int, dr_outer::Float64;
    r_inner::Float64=r_inner, R0::Float64=R0,
    r_lock_ratio::Float64=0.72,
    smooth_mode::Symbol=:winslow_zonal,
)
    key = (Ny_b0, Nz_b0, N_rad, Float64(dr_outer), Float64(r_inner), Float64(R0), Float64(r_lock_ratio), smooth_mode)
    if haskey(_BUTTERFLY_XSEC_CACHE, key)
        return _BUTTERFLY_XSEC_CACHE[key]
    end
    xsec = if smooth_mode === :legacy
        _build_legacy_xsec(Ny_b0, Nz_b0, N_rad, dr_outer, r_inner, R0)
    elseif smooth_mode === :winslow_zonal
        _build_winslow_zonal_xsec(Ny_b0, Nz_b0, N_rad, dr_outer, r_inner, R0, r_lock_ratio)
    else
        throw(ArgumentError("unsupported smooth_mode=$smooth_mode (expected :winslow_zonal or :legacy)"))
    end
    _BUTTERFLY_XSEC_CACHE[key] = xsec
    return xsec
end

function _extrude_block_from_2d(Nx::Int, Ny::Int, Nz::Int, y2d::AbstractMatrix{Float64}, z2d::AbstractMatrix{Float64}; Lx_val::Float64=Lx)
    x = zeros(Float64, Nx + 1, Ny + 1, Nz + 1)
    y = zeros(Float64, Nx + 1, Ny + 1, Nz + 1)
    z = zeros(Float64, Nx + 1, Ny + 1, Nz + 1)
    for k in 1:Nz+1, j in 1:Ny+1, i in 1:Nx+1
        x[i, j, k] = Lx_val * Float64(i - 1) / Nx
        y[i, j, k] = y2d[j, k]
        z[i, j, k] = z2d[j, k]
    end
    return x, y, z, Nx, Ny, Nz
end

function _annular_block_2d_slice(xsec, bid::Int, N_rad::Int)
    Y_ann = xsec[3][bid]
    Z_ann = xsec[4][bid]
    if bid == 1
        return Y_ann[N_rad+1:-1:1, :], Z_ann[N_rad+1:-1:1, :]
    elseif bid == 2
        return copy(Y_ann), copy(Z_ann)
    elseif bid == 3
        return copy(transpose(Y_ann[N_rad+1:-1:1, :])), copy(transpose(Z_ann[N_rad+1:-1:1, :]))
    else
        return copy(transpose(Y_ann)), copy(transpose(Z_ann))
    end
end

# =============================================================================
# Grid Generation Functions — Real nodes only (Nx+1, Ny+1, Nz+1)
# =============================================================================
function generate_block0(Nx_b, Ny_b0, Nz_b0;
                         N_rad::Int=Ny_b0,
                         dr_outer::Float64=0.00035 * (1024.0 / Nx_b),
                         smooth_mode::Symbol=:winslow_zonal,
                         r_lock_ratio::Float64=0.72)
    xsec = generate_butterfly_cross_section(
        Int(Ny_b0), Int(Nz_b0), Int(N_rad), Float64(dr_outer);
        r_inner=r_inner, R0=R0, r_lock_ratio=r_lock_ratio, smooth_mode=smooth_mode,
    )
    return _extrude_block_from_2d(Int(Nx_b), Int(Ny_b0), Int(Nz_b0), xsec[1], xsec[2])
end

function generate_block1(Nx_b, Ny_b0, Nz_b0, N_rad, dr_outer;
                         smooth_mode::Symbol=:winslow_zonal, r_lock_ratio::Float64=0.72)
    xsec = generate_butterfly_cross_section(
        Int(Ny_b0), Int(Nz_b0), Int(N_rad), Float64(dr_outer);
        r_inner=r_inner, R0=R0, r_lock_ratio=r_lock_ratio, smooth_mode=smooth_mode,
    )
    y2d, z2d = _annular_block_2d_slice(xsec, 1, Int(N_rad))
    return _extrude_block_from_2d(Int(Nx_b), Int(N_rad), Int(Nz_b0), y2d, z2d)
end

function generate_block2(Nx_b, Ny_b0, Nz_b0, N_rad, dr_outer;
                         smooth_mode::Symbol=:winslow_zonal, r_lock_ratio::Float64=0.72)
    xsec = generate_butterfly_cross_section(
        Int(Ny_b0), Int(Nz_b0), Int(N_rad), Float64(dr_outer);
        r_inner=r_inner, R0=R0, r_lock_ratio=r_lock_ratio, smooth_mode=smooth_mode,
    )
    y2d, z2d = _annular_block_2d_slice(xsec, 2, Int(N_rad))
    return _extrude_block_from_2d(Int(Nx_b), Int(N_rad), Int(Nz_b0), y2d, z2d)
end

function generate_block3(Nx_b, Ny_b0, Nz_b0, N_rad, dr_outer;
                         smooth_mode::Symbol=:winslow_zonal, r_lock_ratio::Float64=0.72)
    xsec = generate_butterfly_cross_section(
        Int(Ny_b0), Int(Nz_b0), Int(N_rad), Float64(dr_outer);
        r_inner=r_inner, R0=R0, r_lock_ratio=r_lock_ratio, smooth_mode=smooth_mode,
    )
    y2d, z2d = _annular_block_2d_slice(xsec, 3, Int(N_rad))
    return _extrude_block_from_2d(Int(Nx_b), Int(Ny_b0), Int(N_rad), y2d, z2d)
end

function generate_block4(Nx_b, Ny_b0, Nz_b0, N_rad, dr_outer;
                         smooth_mode::Symbol=:winslow_zonal, r_lock_ratio::Float64=0.72)
    xsec = generate_butterfly_cross_section(
        Int(Ny_b0), Int(Nz_b0), Int(N_rad), Float64(dr_outer);
        r_inner=r_inner, R0=R0, r_lock_ratio=r_lock_ratio, smooth_mode=smooth_mode,
    )
    y2d, z2d = _annular_block_2d_slice(xsec, 4, Int(N_rad))
    return _extrude_block_from_2d(Int(Nx_b), Int(Ny_b0), Int(N_rad), y2d, z2d)
end

function generate_butterfly_blocks(Nx_b, Ny_b0, Nz_b0, N_rad, dr_outer;
                                   Lx_val::Float64=Lx,
                                   r_inner_val::Float64=r_inner,
                                   R0_val::Float64=R0,
                                   r_lock_ratio::Float64=0.72,
                                   smooth_mode::Symbol=:winslow_zonal)
    xsec = generate_butterfly_cross_section(
        Int(Ny_b0), Int(Nz_b0), Int(N_rad), Float64(dr_outer);
        r_inner=r_inner_val, R0=R0_val, r_lock_ratio=r_lock_ratio, smooth_mode=smooth_mode,
    )
    blocks = Any[
        _extrude_block_from_2d(Int(Nx_b), Int(Ny_b0), Int(Nz_b0), xsec[1], xsec[2]; Lx_val=Lx_val),
    ]
    for b in 1:4
        y2d, z2d = _annular_block_2d_slice(xsec, b, Int(N_rad))
        ny = (b <= 2) ? Int(N_rad) : Int(Ny_b0)
        nz = (b <= 2) ? Int(Nz_b0) : Int(N_rad)
        push!(blocks, _extrude_block_from_2d(Int(Nx_b), ny, nz, y2d, z2d; Lx_val=Lx_val))
    end
    return blocks, xsec[5]
end

# =============================================================================
# Built-in Mesh Quality Audit Gate
# =============================================================================
@inline function _seg_angle_deg(ay::Float64, az::Float64, by::Float64, bz::Float64)::Float64
    na = hypot(ay, az); nb = hypot(by, bz)
    (na > 1e-30 && nb > 1e-30) || return 0.0
    c = clamp((ay * by + az * bz) / (na * nb), -1.0, 1.0)
    return rad2deg(acos(c))
end

function audit_butterfly_mesh_quality(blocks_data;
                                      dr_outer::Union{Nothing,Float64}=nothing,
                                      ir_lock::Int=0,
                                      verbose::Bool=true)
    # Extract slice i=1 (cross-section) for each of the 5 blocks
    Y = [@view(blocks_data[b][2][1, :, :]) for b in 1:5]
    Z = [@view(blocks_data[b][3][1, :, :]) for b in 1:5]
    dims = [(blocks_data[b][5], blocks_data[b][6]) for b in 1:5]
    Ny0, Nz0 = dims[1]
    N_rad = dims[2][1]

    # 1. Minimum positive split-triangle Jacobian area across all 5 blocks
    min_tri_area = Inf
    for b in 1:5
        Ny, Nz = dims[b]
        yb, zb = Y[b], Z[b]
        sign_ref = 0.0
        for k in 1:Nz, j in 1:Ny
            y00, z00 = yb[j, k], zb[j, k]
            y10, z10 = yb[j + 1, k], zb[j + 1, k]
            y11, z11 = yb[j + 1, k + 1], zb[j + 1, k + 1]
            y01, z01 = yb[j, k + 1], zb[j, k + 1]
            t1 = 0.5 * ((y10 - y00) * (z11 - z00) - (z10 - z00) * (y11 - y00))
            t2 = 0.5 * ((y11 - y00) * (z01 - z00) - (z11 - z00) * (y01 - y00))
            if sign_ref == 0.0
                sign_ref = t1 >= 0.0 ? 1.0 : -1.0
            end
            min_tri_area = min(min_tri_area, sign_ref * t1, sign_ref * t2)
        end
    end

    # 2. Shared boundary node coincidence across all 8 seams
    max_seam_gap = 0.0
    for k in 1:(Nz0 + 1)
        max_seam_gap = max(max_seam_gap, hypot(Y[1][1, k] - Y[2][N_rad + 1, k], Z[1][1, k] - Z[2][N_rad + 1, k]))
        max_seam_gap = max(max_seam_gap, hypot(Y[1][Ny0 + 1, k] - Y[3][1, k], Z[1][Ny0 + 1, k] - Z[3][1, k]))
    end
    for j in 1:(Ny0 + 1)
        max_seam_gap = max(max_seam_gap, hypot(Y[1][j, 1] - Y[4][j, N_rad + 1], Z[1][j, 1] - Z[4][j, N_rad + 1]))
        max_seam_gap = max(max_seam_gap, hypot(Y[1][j, Nz0 + 1] - Y[5][j, 1], Z[1][j, Nz0 + 1] - Z[5][j, 1]))
    end
    for r in 1:(N_rad + 1)
        max_seam_gap = max(max_seam_gap, hypot(Y[2][r, 1] - Y[4][1, r], Z[2][r, 1] - Z[4][1, r]))
        max_seam_gap = max(max_seam_gap, hypot(Y[2][r, Nz0 + 1] - Y[5][1, N_rad + 2 - r], Z[2][r, Nz0 + 1] - Z[5][1, N_rad + 2 - r]))
        max_seam_gap = max(max_seam_gap, hypot(Y[3][r, 1] - Y[4][Ny0 + 1, N_rad + 2 - r], Z[3][r, 1] - Z[4][Ny0 + 1, N_rad + 2 - r]))
        max_seam_gap = max(max_seam_gap, hypot(Y[3][r, Nz0 + 1] - Y[5][Ny0 + 1, r], Z[3][r, Nz0 + 1] - Z[5][Ny0 + 1, r]))
    end

    # 3. Cross-seam stretch ratio and C0 extrapolated kink angle across b0-b{1..4} & radial seams
    max_seam_stretch = 1.0
    max_mid_kink_deg = 0.0
    @inline function inspect_pair(y2L, z2L, yL, zL, yC, zC, yR, zR, y2R, z2R, is_mid::Bool)
        vLy, vLz = yC - yL, zC - zL
        vRy, vRz = yR - yC, zR - zC
        dL = hypot(vLy, vLz); dR = hypot(vRy, vRz)
        r_str = max(dL / max(dR, 1e-30), dR / max(dL, 1e-30))
        r_str > max_seam_stretch && (max_seam_stretch = r_str)
        if is_mid
            # Quadratic-exact one-sided tangents at C eliminate smooth circular arc curvature Δθ
            tLy = 1.5 * yC - 2.0 * yL + 0.5 * y2L
            tLz = 1.5 * zC - 2.0 * zL + 0.5 * z2L
            tRy = -1.5 * yC + 2.0 * yR - 0.5 * y2R
            tRz = -1.5 * zC + 2.0 * zR - 0.5 * z2R
            kink = _seg_angle_deg(tLy, tLz, tRy, tRz)
            kink > max_mid_kink_deg && (max_mid_kink_deg = kink)
        end
    end
    corner_margin = min(4, max(2, Ny0 ÷ 4))
    for t in 1:(Nz0 + 1)
        is_mid = (1 + corner_margin) <= t <= (Nz0 + 1 - corner_margin)
        inspect_pair(Y[2][N_rad - 1, t], Z[2][N_rad - 1, t], Y[2][N_rad, t], Z[2][N_rad, t],
                     Y[1][1, t], Z[1][1, t], Y[1][2, t], Z[1][2, t], Y[1][3, t], Z[1][3, t], is_mid)
        inspect_pair(Y[1][Ny0 - 1, t], Z[1][Ny0 - 1, t], Y[1][Ny0, t], Z[1][Ny0, t],
                     Y[1][Ny0 + 1, t], Z[1][Ny0 + 1, t], Y[3][2, t], Z[3][2, t], Y[3][3, t], Z[3][3, t], is_mid)
    end
    for t in 1:(Ny0 + 1)
        is_mid = (1 + corner_margin) <= t <= (Ny0 + 1 - corner_margin)
        inspect_pair(Y[4][t, N_rad - 1], Z[4][t, N_rad - 1], Y[4][t, N_rad], Z[4][t, N_rad],
                     Y[1][t, 1], Z[1][t, 1], Y[1][t, 2], Z[1][t, 2], Y[1][t, 3], Z[1][t, 3], is_mid)
        inspect_pair(Y[1][t, Nz0 - 1], Z[1][t, Nz0 - 1], Y[1][t, Nz0], Z[1][t, Nz0],
                     Y[1][t, Nz0 + 1], Z[1][t, Nz0 + 1], Y[5][t, 2], Z[5][t, 2], Y[5][t, 3], Z[5][t, 3], is_mid)
    end
    for r in 2:N_rad
        # In B1 (Y[2]), r = N_rad + 1 is the inner corner; in B2 (Y[3]), r = 1 is the inner corner.
        is_mid_b1 = ((N_rad + 1) - r) >= corner_margin && r >= 2
        is_mid_b2 = (r - 1) >= corner_margin && r <= N_rad
        inspect_pair(Y[4][3, r], Z[4][3, r], Y[4][2, r], Z[4][2, r],
                     Y[2][r, 1], Z[2][r, 1], Y[2][r, 2], Z[2][r, 2], Y[2][r, 3], Z[2][r, 3], is_mid_b1)
        inspect_pair(Y[2][r, Nz0 - 1], Z[2][r, Nz0 - 1], Y[2][r, Nz0], Z[2][r, Nz0],
                     Y[2][r, Nz0 + 1], Z[2][r, Nz0 + 1],
                     Y[5][2, N_rad + 2 - r], Z[5][2, N_rad + 2 - r],
                     Y[5][3, N_rad + 2 - r], Z[5][3, N_rad + 2 - r], is_mid_b1)
        inspect_pair(Y[4][Ny0 - 1, N_rad + 2 - r], Z[4][Ny0 - 1, N_rad + 2 - r],
                     Y[4][Ny0, N_rad + 2 - r], Z[4][Ny0, N_rad + 2 - r],
                     Y[3][r, 1], Z[3][r, 1], Y[3][r, 2], Z[3][r, 2], Y[3][r, 3], Z[3][r, 3], is_mid_b2)
        inspect_pair(Y[3][r, Nz0 - 1], Z[3][r, Nz0 - 1], Y[3][r, Nz0], Z[3][r, Nz0],
                     Y[3][r, Nz0 + 1], Z[3][r, Nz0 + 1],
                     Y[5][Ny0, r], Z[5][Ny0, r], Y[5][Ny0 - 1, r], Z[5][Ny0 - 1, r], is_mid_b2)
    end

    # 4. Valence-3 corner sector interior angles across all 4 corners
    v3_angles = Float64[]
    corner_rays = (
        ((Y[1][1, 1], Z[1][1, 1]), (Y[1][1, 2], Z[1][1, 2]), (Y[1][2, 1], Z[1][2, 1]), (Y[2][N_rad, 1], Z[2][N_rad, 1])),
        ((Y[1][1, Nz0 + 1], Z[1][1, Nz0 + 1]), (Y[1][1, Nz0], Z[1][1, Nz0]), (Y[1][2, Nz0 + 1], Z[1][2, Nz0 + 1]), (Y[2][N_rad, Nz0 + 1], Z[2][N_rad, Nz0 + 1])),
        ((Y[1][Ny0 + 1, 1], Z[1][Ny0 + 1, 1]), (Y[1][Ny0, 1], Z[1][Ny0, 1]), (Y[1][Ny0 + 1, 2], Z[1][Ny0 + 1, 2]), (Y[3][2, 1], Z[3][2, 1])),
        ((Y[1][Ny0 + 1, Nz0 + 1], Z[1][Ny0 + 1, Nz0 + 1]), (Y[1][Ny0, Nz0 + 1], Z[1][Ny0, Nz0 + 1]), (Y[1][Ny0 + 1, Nz0], Z[1][Ny0 + 1, Nz0]), (Y[3][2, Nz0 + 1], Z[3][2, Nz0 + 1])),
    )
    for (C, P1, P2, P3) in corner_rays
        u1 = (P1[1] - C[1], P1[2] - C[2])
        u2 = (P2[1] - C[1], P2[2] - C[2])
        u3 = (P3[1] - C[1], P3[2] - C[2])
        push!(v3_angles, _seg_angle_deg(u1[1], u1[2], u2[1], u2[2]))
        push!(v3_angles, _seg_angle_deg(u2[1], u2[2], u3[1], u3[2]))
        push!(v3_angles, _seg_angle_deg(u3[1], u3[2], u1[1], u1[2]))
    end

    # 5. Wall cell spacing & lock ring radial transition stretch
    wall_drs = Float64[]
    for t in 1:(Nz0 + 1)
        push!(wall_drs, hypot(Y[2][2, t] - Y[2][1, t], Z[2][2, t] - Z[2][1, t]))
        push!(wall_drs, hypot(Y[3][N_rad + 1, t] - Y[3][N_rad, t], Z[3][N_rad + 1, t] - Z[3][N_rad, t]))
    end
    for t in 1:(Ny0 + 1)
        push!(wall_drs, hypot(Y[4][t, 2] - Y[4][t, 1], Z[4][t, 2] - Z[4][t, 1]))
        push!(wall_drs, hypot(Y[5][t, N_rad + 1] - Y[5][t, N_rad], Z[5][t, N_rad + 1] - Z[5][t, N_rad]))
    end
    actual_dr_wall = sum(wall_drs) / length(wall_drs)
    wall_dr_rel_err = dr_outer === nothing ? 0.0 :
        maximum(abs(d - dr_outer) for d in wall_drs) / max(dr_outer, 1e-30)

    max_lock_stretch = 1.0
    if ir_lock >= 2 && ir_lock <= N_rad
        for t in 1:(Nz0 + 1)
            j1 = N_rad + 2 - ir_lock  # in B1: ir=ir_lock -> j1, ir-1 -> j1+1, ir+1 -> j1-1
            din = hypot(Y[2][j1, t] - Y[2][j1 + 1, t], Z[2][j1, t] - Z[2][j1 + 1, t])
            dout = hypot(Y[2][j1 - 1, t] - Y[2][j1, t], Z[2][j1 - 1, t] - Z[2][j1, t])
            max_lock_stretch = max(max_lock_stretch, din / dout, dout / din)

            din2 = hypot(Y[3][ir_lock, t] - Y[3][ir_lock - 1, t], Z[3][ir_lock, t] - Z[3][ir_lock - 1, t])
            dout2 = hypot(Y[3][ir_lock + 1, t] - Y[3][ir_lock, t], Z[3][ir_lock + 1, t] - Z[3][ir_lock, t])
            max_lock_stretch = max(max_lock_stretch, din2 / dout2, dout2 / din2)
        end
        for t in 1:(Ny0 + 1)
            k1 = N_rad + 2 - ir_lock
            din3 = hypot(Y[4][t, k1] - Y[4][t, k1 + 1], Z[4][t, k1] - Z[4][t, k1 + 1])
            dout3 = hypot(Y[4][t, k1 - 1] - Y[4][t, k1], Z[4][t, k1 - 1] - Z[4][t, k1])
            max_lock_stretch = max(max_lock_stretch, din3 / dout3, dout3 / din3)

            din4 = hypot(Y[5][t, ir_lock] - Y[5][t, ir_lock - 1], Z[5][t, ir_lock] - Z[5][t, ir_lock - 1])
            dout4 = hypot(Y[5][t, ir_lock + 1] - Y[5][t, ir_lock], Z[5][t, ir_lock + 1] - Z[5][t, ir_lock])
            max_lock_stretch = max(max_lock_stretch, din4 / dout4, dout4 / din4)
        end
    end

    if verbose
        println("  [Butterfly Mesh Audit] min_tri_area=$(round(min_tri_area; sigdigits=4)), " *
                "max_seam_gap=$(round(max_seam_gap; sigdigits=3)), " *
                "max_seam_stretch=$(round(max_seam_stretch; digits=4)), " *
                "mid_kink_deg=$(round(max_mid_kink_deg; digits=3)), " *
                "v3_angles=$(round(minimum(v3_angles); digits=2))..$(round(maximum(v3_angles); digits=2)) deg, " *
                "lock_stretch=$(round(max_lock_stretch; digits=4)), " *
                "dr_wall=$(round(actual_dr_wall; sigdigits=5)) (rel_err=$(round(wall_dr_rel_err; sigdigits=3)))")
    end
    min_tri_area > 0.0 || error("Butterfly mesh audit failed: inverted or zero-area cell (min_tri_area=$min_tri_area)")
    return (;
        min_tri_area,
        max_seam_gap,
        max_seam_stretch_ratio=max_seam_stretch,
        mid_seam_kink_deg=max_mid_kink_deg,
        min_v3_corner_angle_deg=minimum(v3_angles),
        max_v3_corner_angle_deg=maximum(v3_angles),
        v3_corner_angles_deg=v3_angles,
        max_lock_ring_stretch_ratio=max_lock_stretch,
        actual_dr_wall,
        wall_dr_rel_err,
    )
end

# =============================================================================
# VTK Export (real nodes only)
# =============================================================================
function export_mesh_vtk(blocks_data, out_dir)
    for bid in 0:4
        x, y, z, Nx, Ny, Nz = blocks_data[bid + 1]
        vtk_grid(joinpath(out_dir, "mesh_debug_b$bid"), x, y, z) do vtk
        end
    end

    vtm_path = joinpath(out_dir, "mesh_debug_all.vtm")
    open(vtm_path, "w") do f
        write(f, "<?xml version=\"1.0\"?>\n")
        write(f, "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n")
        write(f, "  <vtkMultiBlockDataSet>\n")
        for bid in 0:4
            write(f, "    <DataSet index=\"$bid\" name=\"Block_$bid\" file=\"mesh_debug_b$bid.vts\"/>\n")
        end
        write(f, "  </vtkMultiBlockDataSet>\n")
        write(f, "</VTKFile>\n")
    end
end

function build_mesh(out_dir, Nx_b, Ny_b0, Nz_b0, N_rad;
                    smooth_mode::Symbol=:winslow_zonal,
                    dr_outer::Float64=0.00035 * (1024.0 / Nx_b),
                    write_vtk::Bool=vis,
                    audit::Bool=true)
    println("Generating FVM Butterfly Mesh into ", out_dir, " (mode=", smooth_mode, ") ...")
    mkpath(out_dir)

    blocks_data, ir_lock = generate_butterfly_blocks(
        Nx_b, Ny_b0, Nz_b0, N_rad, dr_outer; smooth_mode=smooth_mode,
    )
    if audit
        audit_butterfly_mesh_quality(blocks_data; dr_outer=dr_outer, ir_lock=ir_lock, verbose=true)
    end

    for bid in 0:4
        x, y, z, Nx, Ny, Nz = blocks_data[bid + 1]
        h5open(joinpath(out_dir, "mesh_b$bid.h5"), "w") do f
            f["NG"] = NG
            f["Nx"] = Int64(Nx)
            f["Ny"] = Int64(Ny)
            f["Nz"] = Int64(Nz)
            f["coords"] = Float64.(cat(reshape(x, (1, size(x)...)), reshape(y, (1, size(y)...)), reshape(z, (1, size(z)...)), dims=1))
            f["x"] = Float64.(x)
            f["y"] = Float64.(y)
            f["z"] = Float64.(z)
        end
    end

    connectivity_rows = [
        0 3 1 4; 1 4 0 3; 0 4 2 3; 2 3 0 4;
        0 5 3 6; 3 6 0 5; 0 6 4 5; 4 5 0 6;
        1 5 3 3; 3 3 1 5; 1 6 4 3; 4 3 1 6;
        2 5 3 4; 3 4 2 5; 2 6 4 4; 4 4 2 6
    ]

    function get_tangential_vector(blocks_data, bid, fid)
        x, y, z, Nx, Ny, Nz = blocks_data[bid + 1]
        mid_i = size(x, 1) ÷ 2
        if fid == 3
            j0 = 1; mid_k = (Nz + 2) ÷ 2
            return [y[mid_i, j0, mid_k + 1] - y[mid_i, j0, mid_k],
                    z[mid_i, j0, mid_k + 1] - z[mid_i, j0, mid_k]]
        elseif fid == 4
            j0 = Ny + 1; mid_k = (Nz + 2) ÷ 2
            return [y[mid_i, j0, mid_k + 1] - y[mid_i, j0, mid_k],
                    z[mid_i, j0, mid_k + 1] - z[mid_i, j0, mid_k]]
        elseif fid == 5
            k0 = 1; mid_j = (Ny + 2) ÷ 2
            return [y[mid_i, mid_j + 1, k0] - y[mid_i, mid_j, k0],
                    z[mid_i, mid_j + 1, k0] - z[mid_i, mid_j, k0]]
        elseif fid == 6
            k0 = Nz + 1; mid_j = (Ny + 2) ÷ 2
            return [y[mid_i, mid_j + 1, k0] - y[mid_i, mid_j, k0],
                    z[mid_i, mid_j + 1, k0] - z[mid_i, mid_j, k0]]
        end
    end

    reverse_tan_arr = zeros(Int64, size(connectivity_rows, 1))
    flip_normal_arr = zeros(Int64, size(connectivity_rows, 1))
    for i in 1:size(connectivity_rows, 1)
        b1, f1, b2, f2 = connectivity_rows[i, :]
        t1 = get_tangential_vector(blocks_data, b1, f1)
        t2 = get_tangential_vector(blocks_data, b2, f2)
        reverse_tan_arr[i] = dot(t1, t2) < 0 ? 1 : 0
        f1_is_eta = (f1 == 3 || f1 == 4)
        f1_is_zeta = (f1 == 5 || f1 == 6)
        f2_is_eta = (f2 == 3 || f2 == 4)
        f2_is_zeta = (f2 == 5 || f2 == 6)
        if (f1_is_eta && f2_is_zeta) || (f1_is_zeta && f2_is_eta)
            flip_normal_arr[i] = 1
        end
    end
    axis_map = structured_connectivity_axis_map(connectivity_rows, reverse_tan_arr)

    face_bc = zeros(Int64, 5, 6)
    for bid in 0:4
        face_bc[bid + 1, 1] = 2
        face_bc[bid + 1, 2] = 2
    end
    for i in 1:size(connectivity_rows, 1)
        b1, f1 = connectivity_rows[i, 1], connectivity_rows[i, 2]
        face_bc[b1 + 1, f1] = 0
    end
    face_bc[2, 3] = 1
    face_bc[3, 4] = 1
    face_bc[4, 5] = 1
    face_bc[5, 6] = 1

    bc_params = zeros(FT, 5, 6, 17)
    bc_params[2, 3, 1] = FT(307.0e0)
    bc_params[3, 4, 1] = FT(307.0e0)
    bc_params[4, 5, 1] = FT(307.0e0)
    bc_params[5, 6, 1] = FT(307.0e0)

    h5open(joinpath(out_dir, "block_connectivity.h5"), "w") do f
        f["Nblocks"] = 5
        f["Nx_b"] = fill(Int64(Nx_b), 5)
        f["Ny_b"] = Int64[Ny_b0, N_rad, N_rad, Ny_b0, Ny_b0]
        f["Nz_b"] = Int64[Nz_b0, Nz_b0, Nz_b0, N_rad, N_rad]
        f["connectivity"] = connectivity_rows
        f["reverse_tan"] = reverse_tan_arr
        f["flip_normal"] = flip_normal_arr
        f["axis_map"] = axis_map
        f["face_bc"] = face_bc
        f["bc_params"] = bc_params
    end
    if write_vtk
        export_mesh_vtk(blocks_data, out_dir)
    end
    println("Done '", out_dir, "'!")
    return blocks_data
end

function main()
    build_mesh("MESH_COARSE", 512, 108, 108, 108)
    build_mesh("MESH_FINE", 1024, 216, 216, 216)
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
