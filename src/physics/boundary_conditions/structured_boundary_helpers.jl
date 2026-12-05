if !@isdefined(CT_BACKGROUND_CONFIG_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "config", "ct_background_config.jl"))
end

# =============================================================================
# DSRFG Synthetic Turbulence Inflow Support
#
# =============================================================================
using Random
using Adapt
using StaticArrays
if !isdefined(@__MODULE__, :structured_cell_center_coordinates)
    include(joinpath(@__DIR__, "..", "..", "mesh", "structured", "structured_coordinates.jl"))
end
if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end
if !@isdefined(ct_mode)
    const ct_mode = false
end
if !@isdefined(AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY)
    const AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY = false
end
include(joinpath(@__DIR__, "mhd_boundary_state.jl"))

# In CT mode the boundary kernel owns only the gas primitive state. Magnetic
# ghost values are recovered later from the synchronized staggered face fluxes.
const Nboundary_prim = equation_type == :MHD && ct_mode ? 6 : Nprim

# Boundary construction first sets the fluid state and the MHD stage below
# later inserts the prescribed/reflected magnetic field.  This helper keeps
# the intermediate carrier finite for gamma=1; the old p/(gamma-1) form was
# evaluated even when the isothermal branch was going to overwrite it.
@inline function boundary_hydro_energy_density(rho, u, v, w, pressure)
    return mhd_energy_density_from_primitive(
        rho, u, v, w, pressure, zero(FT), zero(FT), zero(FT), γ,
    )
end

# Independent audit 2026-08-27 (default-path split blowup, boundary half of the
# root-cause class): interior split-path cells carry the TOTAL energy
# U5 = eint + K + M(B0_cell + b) (M = |B|^2/2mu0 of the recovered field in
# Q[QBX..]), but every boundary ghost U5 was built HYDRO-ONLY.  With the
# frozen background M(B0) ~ O(500) J/m^3 inside the nozzle bore, the wall-face
# dissipation 0.5*lambda*|U5_L - U5_R| then drained the wall-adjacent cell at
# ~2.9 J/step (measured at cell (1,9,2), steps 1..60; the fixed 200 run
# aborted at step 131 with eint -> -1.4 J/m^3).  The ghost U5 must embed the
# same magnetic energy as the interior cells for the split-field
# representation to be boundary-consistent.  Gate: same opt-in/off switch as
# the interface reassembly (default ON for the split production path; OFF ->
# pre-fix hydro-only ghosts, bit-identical legacy/off-flag behaviour).
@inline function boundary_split_energy_density(
    rho, u, v, w, pressure, qbx, qby, qbz,
)
    e_hydro = mhd_energy_density_from_primitive(
        rho, u, v, w, pressure, zero(FT), zero(FT), zero(FT), γ,
    )
    @static if ct_mode && !isothermal_mhd
        return e_hydro + FT(0.5) * INV_MU0_SI * (qbx*qbx + qby*qby + qbz*qbz)
    else
        return e_hydro
    end
end

@inline function boundary_split_energy_density(rho, u, v, w, pressure, Q, i, j, k)
    # Branch before accessing magnetic slots: NS has only six primitives and
    # standalone hydrodynamic users need not define QBX/QBY/QBZ at all.
    @static if equation_type == :MHD && ct_mode
        return boundary_split_energy_density(
            rho, u, v, w, pressure, Q[i,j,k,QBX], Q[i,j,k,QBY], Q[i,j,k,QBZ],
        )
    else
        return boundary_hydro_energy_density(rho, u, v, w, pressure)
    end
end

@inline function sheth_magnetic_nozzle_inlet_profile(radius, nozzle_radius, kappa)
    profile_argument = (kappa * radius / nozzle_radius)^2
    return inv(cosh(profile_argument)^2)
end

@inline function sheth_magnetic_nozzle_inlet_cell_radius(x, y, z, i, j, k)
    center = structured_cell_center_coordinates(x, y, z, i, j, k)
    return hypot(center[2], center[3])
end

@inline function boundary_face_center_coordinate(nodes, node_i, node_j, node_k, direction)
    scale = FT(0.25)
    @inbounds if direction == Int32(1)
        return scale * (nodes[node_i,node_j,node_k] + nodes[node_i,node_j+1,node_k] +
            nodes[node_i,node_j,node_k+1] + nodes[node_i,node_j+1,node_k+1])
    elseif direction == Int32(2)
        return scale * (nodes[node_i,node_j,node_k] + nodes[node_i+1,node_j,node_k] +
            nodes[node_i,node_j,node_k+1] + nodes[node_i+1,node_j,node_k+1])
    else
        return scale * (nodes[node_i,node_j,node_k] + nodes[node_i+1,node_j,node_k] +
            nodes[node_i,node_j+1,node_k] + nodes[node_i+1,node_j+1,node_k])
    end
end

struct DSRFGParams{V, FT}
    enabled::Bool
    N::Int32              # Number of Fourier modes
    Lt::FT                # Integral length scale
    TI::FT                # Target turbulence intensity at centerline
    C_sra::FT             # Strong Reynolds Analogy scaling factor
    u_bulk::FT            # Bulk velocity
    R0::FT                # Pipe radius
    # GPU Vectors of size N
    kx::V
    ky::V
    kz::V
    px::V
    py::V
    pz::V
    qx::V
    qy::V
    qz::V
    omega::V
end

# GPU adaptation so that CuArray/ROCArray are converted to CuDeviceArray/ROCDeviceArray inside the struct
Adapt.adapt_structure(to, params::DSRFGParams) = DSRFGParams(
    params.enabled,
    params.N,
    params.Lt,
    params.TI,
    params.C_sra,
    params.u_bulk,
    params.R0,
    adapt(to, params.kx),
    adapt(to, params.ky),
    adapt(to, params.kz),
    adapt(to, params.px),
    adapt(to, params.py),
    adapt(to, params.pz),
    adapt(to, params.qx),
    adapt(to, params.qy),
    adapt(to, params.qz),
    adapt(to, params.omega)
)


"""
    create_dummy_dsrfg_params(FT)

Create a dummy DSRFGParams struct with size 0 vectors of the correct GPU Vector type.
This ensures type stability in the GPU kernel even when DSRFG is disabled.
"""
function create_dummy_dsrfg_params(FT::Type)
    V = GPUVector{FT}
    kx = GPUArray(zeros(FT, 0))
    ky = GPUArray(zeros(FT, 0))
    kz = GPUArray(zeros(FT, 0))
    px = GPUArray(zeros(FT, 0))
    py = GPUArray(zeros(FT, 0))
    pz = GPUArray(zeros(FT, 0))
    qx = GPUArray(zeros(FT, 0))
    qy = GPUArray(zeros(FT, 0))
    qz = GPUArray(zeros(FT, 0))
    omega = GPUArray(zeros(FT, 0))
    
    return DSRFGParams{V, FT}(
        false, Int32(0), zero(FT), zero(FT), zero(FT), zero(FT), zero(FT),
        kx, ky, kz, px, py, pz, qx, qy, qz, omega
    )
end

"""
    init_dsrfg_params(N, Lt, TI, C_sra, u_bulk, Re, R0; seed=42)

Initialize DSRFG parameters on the CPU using the Modified von Kármán spectrum,
apply the divergence-free orthogonal projection, and upload to the GPU.
"""
function init_dsrfg_params(N::Int, Lt::FT, TI::FT, C_sra::FT, u_bulk::FT, Re::FT, R0::FT; seed::Int=42) where {FT}
    # Wavenumber range limits (based on integral scale Lt)
    k_e = FT(9.0) * FT(π) / (FT(55.0) * Lt)
    k_min = FT(0.5) * k_e
    k_max = FT(200.0) * k_e
    
    dk = (k_max - k_min) / FT(N)
    u_rms = TI * u_bulk
    
    # Pre-allocate CPU arrays
    h_kx = zeros(FT, N)
    h_ky = zeros(FT, N)
    h_kz = zeros(FT, N)
    h_px = zeros(FT, N)
    h_py = zeros(FT, N)
    h_pz = zeros(FT, N)
    h_qx = zeros(FT, N)
    h_qy = zeros(FT, N)
    h_qz = zeros(FT, N)
    h_omega = zeros(FT, N)
    
    # Set seed for reproducibility
    rng = Random.MersenneTwister(seed)
    
    for n in 1:N
        k_n = k_min + (FT(n) - FT(0.5)) * dk
        
        # 1. Wavenumber unit vector direction
        theta = acos(FT(2.0) * rand(rng, FT) - FT(1.0))
        phi = FT(2.0) * FT(π) * rand(rng, FT)
        
        kn_x = k_n * sin(theta) * cos(phi)
        kn_y = k_n * sin(theta) * sin(phi)
        kn_z = k_n * cos(theta)
        
        h_kx[n] = kn_x
        h_ky[n] = kn_y
        h_kz[n] = kn_z
        
        # 2. Amplitude based on Modified von Kármán spectrum
        ratio = k_n / k_e
        # Integral of ratio^4 / (1 + ratio^2)^(17/6) from 0 to Inf is ~0.82688
        E_kn = FT(1.5) * (u_rms^2 / k_e) * (ratio^4 / (one(FT) + ratio^2)^(FT(17) / FT(6))) / FT(0.82688)
        sigma_n = sqrt(E_kn * dk)
        
        # 3. Divergence-free projection (p_n and q_n orthogonal to k_n)
        d_x = rand(rng, FT) - FT(0.5)
        d_y = rand(rng, FT) - FT(0.5)
        d_z = rand(rng, FT) - FT(0.5)
        
        # Normalize wavenumber direction
        kx_u = kn_x / k_n
        ky_u = kn_y / k_n
        kz_u = kn_z / k_n
        
        # Cross product: p_vec = d x k_u
        px_val = d_y * kz_u - d_z * ky_u
        py_val = d_z * kx_u - d_x * kz_u
        pz_val = d_x * ky_u - d_y * kx_u
        
        p_mag = sqrt(px_val^2 + py_val^2 + pz_val^2)
        if p_mag < FT(1e-12)
            px_val, py_val, pz_val = -ky_u, kx_u, zero(FT)
            p_mag = sqrt(px_val^2 + py_val^2)
        end
        px_val = (px_val / p_mag) * sigma_n
        py_val = (py_val / p_mag) * sigma_n
        pz_val = (pz_val / p_mag) * sigma_n
        
        h_px[n] = px_val
        h_py[n] = py_val
        h_pz[n] = pz_val
        
        # Cross product: q_vec = k_u x p_vec
        qx_val = ky_u * pz_val - kz_u * py_val
        qy_val = kz_u * px_val - kx_u * pz_val
        qz_val = kx_u * py_val - ky_u * px_val
        
        h_qx[n] = qx_val
        h_qy[n] = qy_val
        h_qz[n] = qz_val
        
        # 4. Temporal frequency
        U_conv = FT(0.8) * u_bulk
        omega_conv = k_n * U_conv
        h_omega[n] = omega_conv + randn(rng, FT) * k_n * u_rms
    end
    
    # 5. Upload to GPU
    V = GPUVector{FT}
    kx = GPUArray(h_kx)
    ky = GPUArray(h_ky)
    kz = GPUArray(h_kz)
    px = GPUArray(h_px)
    py = GPUArray(h_py)
    pz = GPUArray(h_pz)
    qx = GPUArray(h_qx)
    qy = GPUArray(h_qy)
    qz = GPUArray(h_qz)
    omega = GPUArray(h_omega)
    
    return DSRFGParams{V, FT}(
        true, Int32(N), Lt, TI, C_sra, u_bulk, R0,
        kx, ky, kz, px, py, pz, qx, qy, qz, omega
    )
end

"""
    dsrfg_fluctuation(xi, yi, zi, t, params)

GPU device function to calculate DSRFG velocity fluctuations at coordinate (xi, yi, zi) and time t.
Returns (u_pr, v_pr, w_pr) scaled by the radial envelope.
"""
@inline function dsrfg_fluctuation(xi::FT, yi::FT, zi::FT, t::FT, params::DSRFGParams{V, FT}) where {FT, V}
    u_pr = zero(FT)
    v_pr = zero(FT)
    w_pr = zero(FT)
    
    if !params.enabled
        return u_pr, v_pr, w_pr
    end
    
    N = params.N
    @inbounds for n in 1:N
        # arg = k_x * x + k_y * y + k_z * z + ω * t
        arg = params.kx[n] * xi + params.ky[n] * yi + params.kz[n] * zi + params.omega[n] * t
        cos_val = cos(arg)
        sin_val = sin(arg)
        
        u_pr += params.px[n] * cos_val + params.qx[n] * sin_val
        v_pr += params.py[n] * cos_val + params.qy[n] * sin_val
        w_pr += params.pz[n] * cos_val + params.qz[n] * sin_val
    end
    
    # Smooth radial envelope to force fluctuations to zero at the wall (r=R0)
    # peaks at r/R0 = 0.5 with value 1.125 to mimic real wall turbulence intensities
    r2 = yi*yi + zi*zi
    r2_norm = r2 / (params.R0 * params.R0)
    env = max(one(FT) - r2_norm, zero(FT)) * (one(FT) + FT(2.0) * r2_norm)
    
    u_pr *= env
    v_pr *= env
    w_pr *= env
    
    return u_pr, v_pr, w_pr
end


# =============================================================================
# Multi-block boundary conditions — Data-driven BC dispatch (FVM)
# BC types defined in boundary_types.jl, stored per-face in block_connectivity.h5
# =============================================================================

# =============================================================================
# Multi-block boundary conditions — Data-driven BC dispatch (FVM)
# BC types defined in boundary_types.jl, stored per-face in block_connectivity.h5
# =============================================================================

# ─── Differential-rotation wall-BC parameters (module-load-time capture) ───
#
# These constants capture the current case module configuration at load time.
# The native runtime binds diffrot_enabled, x_rot_start, x_rot_end,
# Omega_x_min and Omega_x_max from structured.parameters before loading the
# solver stack. Missing options in a standalone include use the defaults below.
# Changing a case configuration requires a new specialization module.
const diffrot_enabled_bc::Bool = isdefined((@__MODULE__), :diffrot_enabled) ? (@__MODULE__).diffrot_enabled : false
const x_rot_start_bc::Float64 = isdefined((@__MODULE__), :x_rot_start) ? (@__MODULE__).x_rot_start : 0.0
const x_rot_end_bc::Float64 = isdefined((@__MODULE__), :x_rot_end) ? (@__MODULE__).x_rot_end : 0.0
const Omega_x_min_bc::Float64 = isdefined((@__MODULE__), :Omega_x_min) ? (@__MODULE__).Omega_x_min : 0.0
const Omega_x_max_bc::Float64 = isdefined((@__MODULE__), :Omega_x_max) ? (@__MODULE__).Omega_x_max : 0.0

@inline function get_wall_rotation(x_loc::T) where T
    if !diffrot_enabled_bc
        return zero(T)
    end
    if x_loc <= T(x_rot_start_bc)
        return T(Omega_x_min_bc)
    elseif x_loc >= T(x_rot_end_bc)
        return T(Omega_x_max_bc)
    else
        frac = (x_loc - T(x_rot_start_bc)) / T(x_rot_end_bc - x_rot_start_bc)
        return T(Omega_x_min_bc) + frac * T(Omega_x_max_bc - Omega_x_min_bc)
    end
end

# ─── Wall perturbation dispatcher ───
# wall_perturbation_type: 0 = pipe (cylindrical multi-mode), 1 = flat plate (blowing/suction strip)
function _wall_perturbation(x_face, y_face, z_face, tt)
    if !(@isdefined(wall_perturbation) && wall_perturbation)
        return zero(FT), zero(FT), zero(FT)
    end
    if wall_perturbation_type == Int32(1)
        return _wall_perturbation_flatplate(x_face, z_face, tt)
    end
    return _wall_perturbation_pipe(x_face, y_face, z_face, tt)
end

# =============================================================================
# Flat Plate Wall-Normal Blowing/Suction Strip Perturbation
# 
# Targets Mack 2nd mode instability for hypersonic BL transition.
# Only injects wall-normal velocity (v) at the isothermal wall.
#
# v_wall(x, z, t) = A · f_x(x) · f_z(z) · f_t(t) · ramp(t)
#
# - f_x: Gaussian streamwise envelope (narrow strip near inlet)
# - f_z: multi-mode spanwise structure for 3D breakdown
# - f_t: multi-frequency temporal oscillation covering 2nd mode range
# - ramp: smooth onset/shutoff to avoid impulsive transient
#
# Ref: Zhong & Wang (2012) JFM, Franko & Lele (2013) JFM
# =============================================================================
function _wall_perturbation_flatplate(x_loc, z_loc, tt)
    tt_f = FT(tt)

    # ── Reference scales ──
    # Perturbation amplitude: 0.1% of u_inf (small enough for linear receptivity)
    amp = FT(0.001e0) * u_inf_ref

    # ── Streamwise envelope: narrow Gaussian strip ──
    x_center = FT(0.075e0) * Lx_phys             # strip center at 7.5% of actual physical domain
    σ_x = FT(0.02e0) * Lx_phys                   # strip half-width ~ 2% of actual physical domain
    f_x = exp(-FT(0.5) * ((x_loc - x_center) / σ_x)^2)

    # Early exit if far from strip (GPU optimization)
    if f_x < FT(1.0e-6)
        return zero(FT), zero(FT), zero(FT)
    end

    # ── Spanwise structure: multi-mode for oblique breakdown ──
    # β_fund corresponds to spanwise wavelength = Lz_phys (one full wave exactly across physical span).
    # This correctly ensures STRICT periodicity at the domain boundaries.
    β_fund = FT(2.0) * FT(π) / Lz_phys

    f_z = (  FT(0.40e0) * sin(β_fund * z_loc)                            # m=1 fundamental
           + FT(0.30e0) * sin(FT(2.0) * β_fund * z_loc + FT(1.2e0))           # m=2 subharmonic
           + FT(0.20e0) * sin(FT(3.0) * β_fund * z_loc + FT(2.7e0))           # m=3
           + FT(0.10e0) * sin(FT(4.0) * β_fund * z_loc + FT(4.1e0)))          # m=4

    # ── Temporal oscillation: broadband multi-frequency ──
    # For Ma=6, 2nd mode frequency: f ~ u_e / (2δ)
    # Estimate: BL thickness at strip ~ 5·x_strip / √(Re_x_strip)
    μ_w = C_s * Tw * sqrt(Tw) / (Tw + T_s)
    ρ_ref = Re_target * μ_w / (u_inf_ref * FT(2.0) * R0 + FT(1.0e-30))
    x_phys = x_center
    ν_ref = μ_w / (ρ_ref + FT(1.0e-30))
    δ_strip = FT(5.0e0) * sqrt(ν_ref * x_phys / (u_inf_ref + FT(1.0e-30)) + FT(1.0e-30))
    
    # 2nd mode base frequency
    ω_2nd = FT(π) * u_inf_ref / (δ_strip + FT(1.0e-30))

    # Broadband: 5 frequencies
    f_t = (  FT(0.30e0) * sin(FT(0.5) * ω_2nd * tt_f)
           + FT(0.25) * sin(one(FT) * ω_2nd * tt_f + FT(0.9e0))
           + FT(0.20e0) * sin(FT(1.5e0) * ω_2nd * tt_f + FT(1.8e0))
           + FT(0.15e0) * sin(FT(2.0) * ω_2nd * tt_f + FT(3.1e0))
           + FT(0.10e0) * sin(FT(2.5e0) * ω_2nd * tt_f + FT(4.7e0)))

    # ── Temporal ramp: smooth cosine onset over 1 flow-through time ──
    t_conv = Lx_phys / u_inf_ref
    if tt_f < t_conv
        ramp = FT(0.5) * (one(FT) - cos(FT(π) * tt_f / t_conv))
    elseif tt_f < FT(6.0e0) * t_conv
        ramp = one(FT)
    elseif tt_f < FT(8.0e0) * t_conv
        ramp = FT(0.5) * (one(FT) + cos(FT(π) * (tt_f - FT(6.0e0)*t_conv) / (FT(2.0)*t_conv)))
    else
        ramp = zero(FT)                                                         # off
    end

    # Only wall-normal (v) perturbation — pure blowing/suction
    v_turb = amp * f_x * f_z * f_t * ramp

    return zero(FT), v_turb, zero(FT)
end

# =============================================================================
# Pipe Flow Cylindrical Multi-Mode Wall Perturbation (original)
# =============================================================================
function _wall_perturbation_pipe(x_loc, yc_loc, zc_loc, tt)
    tt_f = FT(tt)
    c_wall_val = sqrt(γ * Rg * Tw)
    u_bulk_val = Ma_target * c_wall_val
    amp = FT(0.005e0) * u_bulk_val

    θ = atan(zc_loc, yc_loc)

    α_1 = FT(2.0) * FT(π) / Lx
    α_2 = FT(2.0) * α_1
    α_3 = FT(3.0) * α_1
    α_4 = FT(4.0) * α_1

    ϕ_g = FT(1.6180339887e0)
    c_phase = FT(0.6e0) * u_bulk_val

    ω_1 = α_1 * c_phase
    ω_2 = α_2 * c_phase * FT(0.9e0)
    ω_3 = α_3 * c_phase * FT(1.1e0)
    ω_4 = α_4 * c_phase

    V_wave = (
        FT(0.15e0) * sin(α_1 * x_loc + FT(2.0) * θ - ω_1 * tt_f) +
        FT(0.15e0) * sin(α_1 * x_loc + FT(3.0) * θ - ω_1 * tt_f + ϕ_g) +
        FT(0.12e0) * sin(α_2 * x_loc + FT(4.0) * θ - ω_2 * tt_f + FT(2.0)*ϕ_g) +
        FT(0.12e0) * sin(α_2 * x_loc - FT(3.0) * θ - ω_2 * tt_f + FT(3.0)*ϕ_g) +
        FT(0.10e0) * sin(α_3 * x_loc + FT(6.0e0) * θ - ω_3 * tt_f + FT(4.0)*ϕ_g) +
        FT(0.10e0) * sin(α_3 * x_loc - FT(2.0) * θ - ω_3 * tt_f + FT(5.0e0)*ϕ_g) +
        FT(0.08e0) * sin(α_4 * x_loc + FT(3.0) * θ - ω_4 * tt_f + FT(6.0e0)*ϕ_g) +
        FT(0.08e0) * sin(α_4 * x_loc - FT(4.0) * θ - ω_4 * tt_f + FT(7.0e0)*ϕ_g) +
        FT(0.05e0) * sin(α_1 * x_loc + FT(6.0e0) * θ - ω_1 * tt_f * FT(0.7e0) + FT(8.0e0)*ϕ_g) +
        FT(0.05e0) * sin(α_2 * x_loc + FT(2.0) * θ - ω_2 * tt_f * FT(1.3e0) + FT(9.0e0)*ϕ_g)
    )

    V_wave_θ = (
        FT(0.15e0) * FT(2.0) * cos(α_1 * x_loc + FT(2.0) * θ - ω_1 * tt_f) +
        FT(0.15e0) * FT(3.0) * cos(α_1 * x_loc + FT(3.0) * θ - ω_1 * tt_f + ϕ_g) +
        FT(0.12e0) * FT(4.0) * cos(α_2 * x_loc + FT(4.0) * θ - ω_2 * tt_f + FT(2.0)*ϕ_g) +
        FT(0.12e0) *(-FT(3.0))* cos(α_2 * x_loc - FT(3.0) * θ - ω_2 * tt_f + FT(3.0)*ϕ_g) +
        FT(0.10e0) * FT(6.0e0) * cos(α_3 * x_loc + FT(6.0e0) * θ - ω_3 * tt_f + FT(4.0)*ϕ_g) +
        FT(0.10e0) *(-FT(2.0))* cos(α_3 * x_loc - FT(2.0) * θ - ω_3 * tt_f + FT(5.0e0)*ϕ_g) +
        FT(0.08e0) * FT(3.0) * cos(α_4 * x_loc + FT(3.0) * θ - ω_4 * tt_f + FT(6.0e0)*ϕ_g) +
        FT(0.08e0) *(-FT(4.0))* cos(α_4 * x_loc - FT(4.0) * θ - ω_4 * tt_f + FT(7.0e0)*ϕ_g) +
        FT(0.05e0) * FT(6.0e0) * cos(α_1 * x_loc + FT(6.0e0) * θ - ω_1 * tt_f * FT(0.7e0) + FT(8.0e0)*ϕ_g) +
        FT(0.05e0) * FT(2.0) * cos(α_2 * x_loc + FT(2.0) * θ - ω_2 * tt_f * FT(1.3e0) + FT(9.0e0)*ϕ_g)
    )

    t_conv = Lx / u_bulk_val
    t_factor = tt_f < FT(2.0)*t_conv ? one(FT) : (tt_f <= FT(4.0)*t_conv ? one(FT) - (tt_f - FT(2.0)*t_conv) / (FT(2.0)*t_conv) : zero(FT))

    if t_factor > zero(FT)
        r_inv = one(FT) / sqrt(yc_loc^2 + zc_loc^2 + FT(1.0e-30))
        cos_θ = yc_loc * r_inv
        sin_θ = zc_loc * r_inv
        V_r  = amp * V_wave * t_factor
        V_θ  = amp * V_wave_θ * t_factor * FT(0.15e0)
        u_t = zero(FT)
        v_t = V_r * cos_θ - V_θ * sin_θ
        w_t = V_r * sin_θ + V_θ * cos_θ
        return u_t, v_t, w_t
    end
    return zero(FT), zero(FT), zero(FT)
end

