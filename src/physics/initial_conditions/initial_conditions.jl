if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end
if !isdefined(@__MODULE__, :structured_cell_center_coordinates)
    using StaticArrays
    include(joinpath(@__DIR__, "..", "..", "mesh", "structured", "structured_coordinates.jl"))
end
import Random
const _FFTW_PKGID = Base.PkgId(Base.UUID("7a1cc6ca-52ef-59f5-83cd-3a7055c09341"), "FFTW")
const _FFTW_MOD = Ref{Union{Nothing,Module}}(nothing)

function _require_fftw()
    mod = _FFTW_MOD[]
    mod !== nothing && return mod
    if Base.haskey(Base.loaded_modules, _FFTW_PKGID)
        mod = Base.loaded_modules[_FFTW_PKGID]
    else
        try
            mod = Base.require(_FFTW_PKGID)
        catch err
            error(
                "FFTW.jl is required for spectral solenoidal HIT/MHD turbulence initialization " *
                "but could not be loaded in the active Julia environment: $(sprint(showerror, err))"
            )
        end
    end
    _FFTW_MOD[] = mod
    return mod
end

if !@isdefined(magnetic_nozzle_rho0)
    const magnetic_nozzle_rho0 = FT(5.0e-5)
end
if !@isdefined(magnetic_nozzle_T0)
    const magnetic_nozzle_T0 = FT(1.160451812e6)
end
if !@isdefined(magnetic_nozzle_initial_density)
    const magnetic_nozzle_initial_density = magnetic_nozzle_rho0
end
# Mishra & Gurugubelli (2025) OpenFOAM magnetic-nozzle reproduction.  The
# paper reports the inlet speed but not the initial velocity in the domain, so
# keep those two quantities independent.  The historical default is a uniform
# axial jet at the inlet speed; cases may instead select a quiescent initial
# domain without changing the prescribed inlet boundary.
if !@isdefined(magnetic_nozzle_inlet_velocity)
    const magnetic_nozzle_inlet_velocity = FT(5268.0)
end
if !@isdefined(magnetic_nozzle_initial_velocity)
    const magnetic_nozzle_initial_velocity = magnetic_nozzle_inlet_velocity
end
function init_mishra2025_magnetic_nozzle(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    rho = magnetic_nozzle_rho0
    T = magnetic_nozzle_T0
    p = rho * Rg * T
    u0 = magnetic_nozzle_initial_velocity
    @inbounds begin
        Q[i,j,k,1]=rho; Q[i,j,k,2]=u0; Q[i,j,k,3]=zero(FT); Q[i,j,k,4]=zero(FT)
        Q[i,j,k,5]=p; Q[i,j,k,6]=T
        if equation_type == :MHD
            # B is initialized by the external-field (vector-potential) process
            # after this primitive fill; keep the slots zero here.
            Q[i,j,k,7]=zero(FT); Q[i,j,k,8]=zero(FT); Q[i,j,k,9]=zero(FT); Q[i,j,k,10]=zero(FT)
        end
    end
    return
end

function init_magnetic_nozzle(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    rho = magnetic_nozzle_rho0
    T = magnetic_nozzle_T0
    p = rho * Rg * T
    @inbounds begin
        Q[i,j,k,1]=rho; Q[i,j,k,2]=zero(FT); Q[i,j,k,3]=zero(FT)
        Q[i,j,k,4]=zero(FT); Q[i,j,k,5]=p; Q[i,j,k,6]=T
        if equation_type == :MHD
            Q[i,j,k,7]=zero(FT); Q[i,j,k,8]=zero(FT); Q[i,j,k,9]=zero(FT); Q[i,j,k,10]=zero(FT)
        end
    end
    return
end

function init_sheth_magnetic_nozzle(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    # The paper text specifies rho0, while its t=0 density curve shows rhom.
    # Keep that ambiguity explicit; the inlet profile is imposed only by BC.
    rho = magnetic_nozzle_initial_density
    T = magnetic_nozzle_T0
    p = rho * Rg * T
    @inbounds begin
        Q[i,j,k,1]=rho; Q[i,j,k,2]=zero(FT); Q[i,j,k,3]=zero(FT)
        Q[i,j,k,4]=zero(FT); Q[i,j,k,5]=p; Q[i,j,k,6]=T
        if equation_type == :MHD
            Q[i,j,k,7]=zero(FT); Q[i,j,k,8]=zero(FT); Q[i,j,k,9]=zero(FT); Q[i,j,k,10]=zero(FT)
        end
    end
    return
end

function init_tgv(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    xc, yc, zc = structured_cell_center_coordinates(x, y, z, i, j, k)
    rho = one(FT); V0 = FT(0.1); p0 = one(FT) / γ
    u = V0 * sin(xc) * cos(yc) * cos(zc)
    v = -V0 * cos(xc) * sin(yc) * cos(zc)
    w = zero(FT)
    p = p0 + rho * V0^2 / FT(16.0) *
        (cos(FT(2.0)*xc) + cos(FT(2.0)*yc)) *
        (cos(FT(2.0)*zc) + FT(2.0))
    @inbounds Q[i, j, k, 1] = rho; Q[i, j, k, 2] = u; Q[i, j, k, 3] = v; Q[i, j, k, 4] = w; Q[i, j, k, 5] = p; Q[i, j, k, 6] = p/(rho*Rg)
    return
end

function init_hit(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    # Cell-center coordinates
    xc, yc, zc = structured_cell_center_coordinates(x, y, z, i, j, k)
    
    # Multi-mode initial velocity field (broadband TGV for faster turbulence transition)
    V0 = one(FT); p0 = FT(100.0); rho0 = one(FT)
    
    u = V0 * ( sin(xc)*cos(yc)*cos(zc) + FT(0.5)*sin(FT(2.0)*xc)*cos(FT(2.0)*zc) + FT(0.25)*sin(FT(3.0)*yc)*cos(FT(3.0)*xc))
    v = V0 * (-cos(xc)*sin(yc)*cos(zc) + FT(0.5)*sin(FT(2.0)*yc)*cos(FT(2.0)*xc) + FT(0.25)*sin(FT(3.0)*zc)*cos(FT(3.0)*yc))
    w = V0 * ( FT(0.5)*cos(FT(2.0)*yc)*sin(FT(2.0)*zc) + FT(0.25)*cos(FT(3.0)*xc)*sin(FT(3.0)*zc))
    
    p = p0 + rho0 / FT(16.0e0) * (cos(FT(2.0)*xc) + cos(FT(2.0)*yc)) * (cos(FT(2.0)*zc) + FT(2.0))
    rho = rho0
    
    @inbounds Q[i, j, k, 1] = rho
    @inbounds Q[i, j, k, 2] = u
    @inbounds Q[i, j, k, 3] = v
    @inbounds Q[i, j, k, 4] = w
    @inbounds Q[i, j, k, 5] = p
    @inbounds Q[i, j, k, 6] = p / (rho * Rg)
    return
end

function init_oblique_shock(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    u1 = FT(2.36643e0)
    @inbounds Q[i, j, k, 1] = one(FT); Q[i, j, k, 2] = u1; Q[i, j, k, 3] = zero(FT); Q[i, j, k, 4] = zero(FT); Q[i, j, k, 5] = one(FT); Q[i, j, k, 6] = one(FT)/(one(FT)*Rg)
    return
end

function init_uniform_dimensional(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    rho0 = FT(1.2)
    u0 = FT(100.0)
    T0 = FT(300.0)
    p0 = rho0 * Rg * T0

    @inbounds begin
        Q[i, j, k, 1] = rho0
        Q[i, j, k, 2] = u0
        Q[i, j, k, 3] = zero(FT)
        Q[i, j, k, 4] = zero(FT)
        Q[i, j, k, 5] = p0
        Q[i, j, k, 6] = T0
    end
    return
end

function init_sod(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG || j > nyp+2*NG || k > nzp+2*NG; return; end
    if i < NG+1 || i > nxp+NG || j < NG+1 || j > nyp+NG || k < NG+1 || k > nzp+NG; return; end

    xc, _, _ = structured_cell_center_coordinates(x, y, z, i, j, k)
    if xc < FT(0.5)
        rho = one(FT); u = zero(FT); p = one(FT)
    else
        rho = FT(0.125e0); u = zero(FT); p = FT(0.1)
    end
    @inbounds Q[i, j, k, 1] = rho; Q[i, j, k, 2] = u; Q[i, j, k, 3] = zero(FT); Q[i, j, k, 4] = zero(FT); Q[i, j, k, 5] = p; Q[i, j, k, 6] = p/(rho*Rg)
    return
end

function init_pipe_flow(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32,
                        eddy_pos_x, eddy_pos_y, eddy_pos_z,
                        eddy_sign1, eddy_sign2, eddy_sign3,
                        n_sem::Int32, l_sem::FT, amp_sem::FT,
                        is_visc::Bool, L_domain::FT)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    # Physics-based targets
    c_wall = sqrt(γ*Rg*Tw)
    u_bulk = Ma_target * c_wall
    
    # Hagen-Poiseuille parabolic profile
    xi, yi, zi = structured_cell_center_coordinates(x, y, z, i, j, k)
    r2 = yi*yi + zi*zi
    r2_norm = r2 / (R0*R0)
    
    if is_visc
        u_hp = FT(2.0) * u_bulk * max(one(FT) - r2_norm, zero(FT))
        
        # Temperature with frictional heating profile
        Ma2 = Ma_target * Ma_target
        β = FT(0.5) * Pr * (γ - one(FT)) * Ma2
        T_local = Tw * (one(FT) + β * max(one(FT) - r2_norm*r2_norm, zero(FT)))
        
        # Reference metrics (u_bulk matches Re_target)
        μw = C_s * Tw * sqrt(Tw) / (Tw + T_s)
        ρ_ref = Re_target * μw / (u_bulk * FT(2.0) * R0)
        
        # Analytical correction for volume-averaged density due to viscous heating:
        if β > FT(1e-6)
            A = sqrt(one(FT) + β)
            sqrt_β = sqrt(β)
            integral_factor = (one(FT) / (FT(2.0) * A * sqrt_β)) * log((A + sqrt_β) / (A - sqrt_β))
            p_ref = ρ_ref * Rg * Tw / integral_factor
        else
            p_ref = ρ_ref * Rg * Tw
        end
        
        ρ = p_ref / (Rg * T_local)
        p = p_ref
        
        # ── SEM (Synthetic Eddy Method) perturbation ──────────────────────
        vol_sem = L_domain * (FT(2.0) * R0) * (FT(2.0) * R0)
        upr = zero(FT)
        vpr = zero(FT)
        wpr = zero(FT)
        
        for jj = Int32(1):n_sem
            @inbounds dx_e = abs(xi - eddy_pos_x[jj])
            @inbounds dy_e = abs(yi - eddy_pos_y[jj])
            @inbounds dz_e = abs(zi - eddy_pos_z[jj])
            
            if L_domain > zero(FT)
                dx_e = mod(dx_e, L_domain)
                dx_e = min(dx_e, L_domain - dx_e)
            end
            
            if dx_e < l_sem && dy_e < l_sem && dz_e < l_sem
                ftent = (one(FT) - dx_e/l_sem) * (one(FT) - dy_e/l_sem) * (one(FT) - dz_e/l_sem)
                ftent = ftent / (sqrt(FT(2.0)/FT(3.0) * l_sem))^3
                
                @inbounds upr += eddy_sign1[jj] * ftent
                @inbounds vpr += eddy_sign2[jj] * ftent
                @inbounds wpr += eddy_sign3[jj] * ftent
            end
        end
        
        scale = sqrt(vol_sem / FT(n_sem))
        upr *= scale
        vpr *= scale
        wpr *= scale
        
        envelope = max(one(FT) - r2_norm, zero(FT))
        turb_scale = amp_sem * sqrt(FT(2.0)/FT(3.0) * envelope)
        
        u_final = u_hp  + upr * turb_scale
        v_final = vpr * turb_scale
        w_final = wpr * turb_scale
    else
        u_final = u_bulk
        v_final = zero(FT)
        w_final = zero(FT)
        T_local = Tw
        
        # Consistent initial density/pressure for inviscid cases
        μw = C_s * Tw * sqrt(Tw) / (Tw + T_s)
        ρ_ref = Re_target * μw / (u_bulk * FT(2.0) * R0)
        p_ref = ρ_ref * Rg * Tw
        
        ρ = ρ_ref
        p = p_ref
    end
    
    @inbounds begin
        Q[i, j, k, 1] = ρ
        Q[i, j, k, 2] = u_final
        Q[i, j, k, 3] = v_final
        Q[i, j, k, 4] = w_final
        Q[i, j, k, 5] = p
        Q[i, j, k, 6] = T_local
    end
    return
end

function init_flatplate(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32,
                       T_inf_val::FT, p_inf_val::FT)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    # Freestream conditions
    c_inf = sqrt(γ * Rg * T_inf_val)
    u_inf = Ma_target * c_inf
    ρ_inf = p_inf_val / (Rg * T_inf_val)

    # Cell-center y-coordinate (wall distance)
    xc, yc, _ = structured_cell_center_coordinates(x, y, z, i, j, k)

    # ── Compressible boundary layer profile ──
    # Local BL thickness from flat plate correlation with compressibility correction
    μ_inf_val = C_s * T_inf_val * sqrt(T_inf_val) / (T_inf_val + T_s)
    ν_inf = μ_inf_val / ρ_inf
    if isfinite(ν_inf) && ν_inf > zero(FT)
        δ_star = FT(1000.0) * μ_inf_val / (ρ_inf * u_inf)  # inlet δ*

        # BL thickness grows with sqrt(x), with virtual origin offset
        x_inlet = FT(10.0) * δ_star
        x_local = max(xc + x_inlet, FT(1.0e-10))
        Re_x_local = u_inf * x_local / ν_inf
        # Compressibility correction: δ ~ sqrt(T_ref/T_inf) for high Ma
        T_ref = FT(0.5) * (T_inf_val + Tw) + FT(0.22e0) * FT(0.5) * (γ - one(FT)) * Ma_target^2 * T_inf_val
        comp_factor = sqrt(T_ref / T_inf_val)
        δ_bl = FT(5.0e0) * x_local / (sqrt(Re_x_local) + FT(1.0e-10)) * comp_factor
        δ_bl = max(δ_bl, FT(2.0) * δ_star)

        # Velocity: smooth tanh profile
        η = yc / δ_bl
        u_profile = u_inf * tanh(FT(2.0) * η)

        # Temperature: Crocco-Busemann relation
        u_ratio = u_profile / u_inf
        r_factor = Pr^(one(FT)/FT(3.0))
        T_aw = T_inf_val * (one(FT) + r_factor * FT(0.5) * (γ - one(FT)) * Ma_target^2)
        T_profile = Tw + (T_inf_val - Tw) * u_ratio +
                    (T_aw - T_inf_val) * u_ratio * (one(FT) - u_ratio)
        T_floor = (isfinite(Tw) && Tw > zero(FT) && isfinite(T_inf_val) && T_inf_val > zero(FT)) ?
            FT(0.1) * min(Tw, T_inf_val) : FT(NaN)
        T_profile = max(T_profile, T_floor)

        # Density from EOS (constant pressure across BL)
        ρ_profile = p_inf_val / (Rg * T_profile)
    else
        u_profile = u_inf
        T_profile = T_inf_val
        ρ_profile = ρ_inf
    end

    @inbounds begin
        Q[i, j, k, 1] = ρ_profile
        Q[i, j, k, 2] = u_profile
        Q[i, j, k, 3] = zero(FT)
        Q[i, j, k, 4] = zero(FT)
        Q[i, j, k, 5] = p_inf_val
        Q[i, j, k, 6] = T_profile
    end
    return
end

# ═══════════════════════════════════════════════════════════════════════
# Decaying MHD turbulence — Passot-Pouquet spectrum, divergence-free IC
# ═══════════════════════════════════════════════════════════════════════
# Generates a random solenoidal (divergence-free) velocity and magnetic field
# on the CPU using a Passot-Pouquet energy spectrum
#   E(k) ∝ k^4 · exp(-2 (k/k0)^2)
# peaking at k0, then projects each Fourier mode onto the plane transverse to
# its wavevector k so that ∇·v = 0 and ∇·B = 0 exactly (in spectral space).
# The real-space fields are written into the GPU Q array (including periodic
# ghost-cell fill).
#
# Parameters (read from (@__MODULE__) if defined, else defaults):
#   u_rms  — target RMS velocity (default 1.0)
#   B_rms  — target RMS magnetic field in Tesla (default corresponds to
#            the legacy mu0=1 value 0.5 at p0=1 Pa)
#   k0     — peak wavenumber of the spectrum (default 4.0)
#   rho0   — uniform density (default 1.0)
#   p0     — uniform pressure (default 1.0)
#   seed   — random seed for reproducibility (default 42)
#
# This is a HOST function (not a GPU kernel): it generates the full field on
# the CPU, then copies it into the GPU Q array.
function init_mhd_turbulence_field!(
    Q, x, y, z, nxp, nyp, nzp;
    offsets::NTuple{3,Int}=(0, 0, 0),
    global_dims::NTuple{3,Int}=(nxp, nyp, nzp),
)
    ox, oy, oz = offsets
    nx_g, ny_g, nz_g = global_dims
    (ox >= 0 && oy >= 0 && oz >= 0 &&
     nx_g >= ox + nxp && ny_g >= oy + nyp && nz_g >= oz + nzp) || error(
        "init_mhd_turbulence_field!: subdomain ($ox+$nxp, $oy+$nyp, $oz+$nzp) " *
        "exceeds global_dims=$global_dims",
    )

    # ── Read parameters (with defaults) ──
    u_rms = isdefined((@__MODULE__), :u_rms_init) ? (@__MODULE__).u_rms_init : FT(1.0)
    B_rms = if isdefined((@__MODULE__), :B_rms_physical)
        (@__MODULE__).B_rms_physical
    elseif isdefined((@__MODULE__), :B_rms_init)
        (@__MODULE__).B_rms_init
    else
        FT(0.5) * SQRT_MU0_SI
    end
    k0    = isdefined((@__MODULE__), :k0_init)    ? (@__MODULE__).k0_init    : FT(4.0)
    rho0  = isdefined((@__MODULE__), :rho0_init)  ? (@__MODULE__).rho0_init  : FT(1.0)
    p0    = isdefined((@__MODULE__), :p0_init)    ? (@__MODULE__).p0_init    : FT(1.0)
    seed  = isdefined((@__MODULE__), :seed_init)  ? (@__MODULE__).seed_init  : Int(42)

    # Pull coordinate arrays to host (uniform Cartesian expected)
    x_h = Array(x)
    y_h = Array(y)
    z_h = Array(z)

    # dx measured cell-to-cell (node-based coords → cell center spacing = node spacing)
    dx = x_h[NG+2, NG+1, NG+1] - x_h[NG+1, NG+1, NG+1]
    dy = y_h[NG+1, NG+2, NG+1] - y_h[NG+1, NG+1, NG+1]
    dz = z_h[NG+1, NG+1, NG+2] - z_h[NG+1, NG+1, NG+1]
    # A periodic FFT grid contains nx_g cells, not nx_g-1 intervals.
    Lx = nx_g * dx
    Ly = ny_g * dy
    Lz = nz_g * dz

    Random = (@__MODULE__).Random
    rng = Random.MersenneTwister(seed)

    # ── Generate one divergence-free vector field of given rms and spectrum ──
    # Returns a real Array of size (nx, ny, nz, 3).
    function _gen_solenoidal_field(nx, ny, nz, rms_target)
        # Fourier-space coefficients with Passot-Pouquet amplitude
        # rfft of a real (nx,ny,nz) array has shape (nx÷2+1, ny, nz) complex
        vh = zeros(ComplexF64, nx÷2+1, ny, nz, 3)
        shell_dim = (nx > 1) + (ny > 1) + (nz > 1)
        for kz in 0:nz-1, ky in 0:ny-1, kx in 0:(nx÷2)
            # Physical wavenumber (wrap negative frequencies for ky, kz)
            kxi = kx
            kyi = ky <= ny÷2 ? ky : ky - ny
            kzi = kz <= nz÷2 ? kz : kz - nz
            kx_p = 2π * kxi / Lx
            ky_p = 2π * kyi / Ly
            kz_p = 2π * kzi / Lz
            kmag = sqrt(kx_p^2 + ky_p^2 + kz_p^2)
            if kmag < 1e-12
                continue   # leave DC mode zero (zero mean)
            end
            # Passot-Pouquet: E(k) ∝ k^4 exp(-2(k/k0)^2); divide amplitude by k^((d-1)/2)
            # so summing modes in a d-dimensional shell gives the target 1D spectrum E(k).
            amp = kmag^2 * exp(-(kmag/k0)^2)
            phase = 2π * rand(rng)
            shell_scale = shell_dim == 3 ? kmag : (shell_dim == 2 ? sqrt(kmag) : 1.0)
            coeff = amp * (cos(phase) + im * sin(phase)) / shell_scale
            # Two random transverse unit vectors e1, e2 perpendicular to k
            # Build via Gram-Schmidt against k
            kvec = [
                iseven(nx) && kx == nx÷2 ? 0.0 : kx_p,
                iseven(ny) && ky == ny÷2 ? 0.0 : ky_p,
                iseven(nz) && kz == nz÷2 ? 0.0 : kz_p,
            ]
            if iszero(dot(kvec,kvec))
                kvec = [kx_p, ky_p, kz_p]
            end
            # Pick a vector not parallel to k
            ref = abs(kvec[1]) < 0.7*norm(kvec) ? [1.0,0.0,0.0] : [0.0,1.0,0.0]
            e1 = ref - (dot(ref, kvec)/dot(kvec,kvec)) * kvec
            e1 = e1 / norm(e1)
            e2 = cross(kvec, e1); e2 = e2 / norm(e2)
            # Split energy equally between the two polarizations
            c1 = coeff / sqrt(2.0)
            c2 = coeff / sqrt(2.0) * exp(2π*im*rand(rng))   # independent phase for e2
            vh[kx+1, ky+1, kz+1, 1] = c1*e1[1] + c2*e2[1]
            vh[kx+1, ky+1, kz+1, 2] = c1*e1[2] + c2*e2[2]
            vh[kx+1, ky+1, kz+1, 3] = c1*e1[3] + c2*e2[3]
        end
        for kx in (iseven(nx) ? (0,nx÷2) : (0,)), kz in 0:nz-1, ky in 0:ny-1
            partner_y = mod(-ky,ny)
            partner_z = mod(-kz,nz)
            ky + ny*kz > partner_y + ny*partner_z && continue
            for component in 1:3
                paired = 0.5 * (vh[kx+1,ky+1,kz+1,component] +
                    conj(vh[kx+1,partner_y+1,partner_z+1,component]))
                vh[kx+1,ky+1,kz+1,component] = paired
                vh[kx+1,partner_y+1,partner_z+1,component] = conj(paired)
            end
        end
        # Inverse rfft → real field (each component)
        field = zeros(Float64, nx, ny, nz, 3)
        fftw = _require_fftw()
        for d in 1:3
            field[:,:,:,d] = Base.invokelatest(fftw.irfft, view(vh,:,:,:,d), nx)
        end
        # Scale to target rms
        # rms of a vector field = sqrt(<|v|^2>) = sqrt(mean(vx^2+vy^2+vz^2))
        v2 = sum(@. field[:,:,:,1]^2 + field[:,:,:,2]^2 + field[:,:,:,3]^2)
        rms_current = sqrt(v2 / (nx*ny*nz))
        if rms_current > 1e-12
            field .*= rms_target / rms_current
        end
        return field
    end

    # ── Generate v and B fields on global domain (nx_g×ny_g×nz_g) ──
    v_field = _gen_solenoidal_field(nx_g, ny_g, nz_g, u_rms)
    B_field = _gen_solenoidal_field(nx_g, ny_g, nz_g, B_rms)

    # ── Assemble full Q array on host including periodic/cross-rank ghosts ──
    Q_h = zeros(FT, nxp + 2*NG, nyp + 2*NG, nzp + 2*NG, Nprim)
    T0 = p0 / (rho0 * Rg)
    for gk in 1:(nzp + 2*NG), gj in 1:(nyp + 2*NG), gi in 1:(nxp + 2*NG)
        ig = mod(ox + gi - NG - 1, nx_g) + 1
        jg = mod(oy + gj - NG - 1, ny_g) + 1
        kg = mod(oz + gk - NG - 1, nz_g) + 1
        Q_h[gi, gj, gk, 1] = rho0
        Q_h[gi, gj, gk, 2] = v_field[ig, jg, kg, 1]
        Q_h[gi, gj, gk, 3] = v_field[ig, jg, kg, 2]
        Q_h[gi, gj, gk, 4] = v_field[ig, jg, kg, 3]
        Q_h[gi, gj, gk, 5] = p0
        Q_h[gi, gj, gk, 6] = T0
        Q_h[gi, gj, gk, 7] = B_field[ig, jg, kg, 1]
        Q_h[gi, gj, gk, 8] = B_field[ig, jg, kg, 2]
        Q_h[gi, gj, gk, 9] = B_field[ig, jg, kg, 3]
        Nprim >= 10 && (Q_h[gi, gj, gk, 10] = zero(FT))   # ψ
    end

    # ── Copy host field into the GPU Q array ──
    copyto!(Q, Q_h)
    return
end

@inline function _run_initial_ct_face_flux_process!(
    host_module::Module, blocks, world_rank, Block_Nprocs, block_comms,
)
    if isdefined(host_module, :in_situ_ct_initial_face_flux_process)
        getfield(host_module, :in_situ_ct_initial_face_flux_process)(
            blocks, world_rank, Block_Nprocs, block_comms,
        )
        return true
    end
    return false
end

@inline function _run_initial_ct_edge_integral_process!(
    host_module::Module, blocks, world_rank, Block_Nprocs, block_comms,
    metric_coordinates,
)
    if isdefined(host_module, :in_situ_ct_initial_edge_integral_process)
        process = getfield(
            host_module, :in_situ_ct_initial_edge_integral_process,
        )
        if applicable(
            process, blocks, world_rank, Block_Nprocs, block_comms,
            metric_coordinates,
        )
            process(
                blocks, world_rank, Block_Nprocs, block_comms,
                metric_coordinates,
            )
        else
            process(blocks, world_rank, Block_Nprocs, block_comms)
        end
        return true
    end
    return false
end

function initialize(
    Q, x, y, z, rankx, ranky, Nprocs, nxp, nyp, nzp, bid::Int=0;
    offsets::NTuple{3,Int}=(0, 0, 0),
    global_dims::NTuple{3,Int}=(nxp, nyp, nzp),
)
    nb = (cld(nxp+2*NG, nthreads[1]), cld(nyp+2*NG, nthreads[2]), cld(nzp+2*NG, nthreads[3]))
    if test_case == "Custom"
        initialize_case_state!(Q,x,y,z,rankx,ranky,Nprocs,nxp,nyp,nzp,bid)
    elseif test_case == "TGV"
        @gpu_launch threads=nthreads blocks=nb init_tgv(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "HIT"
        @gpu_launch threads=nthreads blocks=nb init_hit(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "ObliqueShock"
        @gpu_launch threads=nthreads blocks=nb init_oblique_shock(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "Sod"
        @gpu_launch threads=nthreads blocks=nb init_sod(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "FlatPlate"
        # Read freestream T∞ and p∞ from bc_params (supersonic inflow face, block 0)
        fp_bc_params = h5read(connectivity_file, "bc_params")
        fp_T_inf = FT(fp_bc_params[1, 1, BCP_P_INF] / (Rg * fp_bc_params[1, 1, BCP_RHO_INF]))
        fp_p_inf = FT(fp_bc_params[1, 1, BCP_P_INF])
        @gpu_launch threads=nthreads blocks=nb init_flatplate(Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
                                                               fp_T_inf, fp_p_inf)
    elseif test_case == "MagneticNozzle"
        @gpu_launch threads=nthreads blocks=nb init_magnetic_nozzle(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "Mishra2025MagneticNozzle"
        @gpu_launch threads=nthreads blocks=nb init_mishra2025_magnetic_nozzle(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "MagneticNozzleSheth"
        @gpu_launch threads=nthreads blocks=nb init_sheth_magnetic_nozzle(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "PipeFlow"
        # ── SEM: generate synthetic eddies on CPU, transfer to GPU ──
        N_sem = 1000
        l_sem = FT(0.15 * R0)   # eddy size ~ 15% of pipe radius
        amp_sem = FT(0.10 * Ma_target * sqrt(γ * Rg * Tw))  # 10% of u_bulk

        is_cebl = isdefined((@__MODULE__), :cebl_forcing) && Bool((@__MODULE__).cebl_forcing)
        cebl_main = isdefined((@__MODULE__), :Nblocks_main) ? Int(getfield((@__MODULE__), :Nblocks_main)) :
            (isdefined((@__MODULE__), :Nblocks) ? Int(getfield((@__MODULE__), :Nblocks)) : 5)
        is_precursor = is_cebl && (bid >= cebl_main)
        precursor_length = isdefined((@__MODULE__), :cebl_Lx) ? FT((@__MODULE__).cebl_Lx) : Lx
        L_domain = is_precursor ? precursor_length : Lx
        is_visc = isdefined((@__MODULE__), :viscous) ? Bool((@__MODULE__).viscous) : true

        # Fixed deterministic seed so every block and MPI rank shares the global SEM eddy cloud
        pipe_rng = Random.MersenneTwister(20250301)
        pos_x_h = is_precursor ? FT.(rand(pipe_rng, N_sem) .* L_domain .- L_domain) : FT.(rand(pipe_rng, N_sem) .* L_domain)
        pos_y_h = FT.((rand(pipe_rng, N_sem) .- FT(0.5)) .* FT(2.0) .* R0) # y ∈ [-R0, R0]
        pos_z_h = FT.((rand(pipe_rng, N_sem) .- FT(0.5)) .* FT(2.0) .* R0) # z ∈ [-R0, R0]
        
        # Random eddy signs: ±1 for each velocity component
        sign1_h = FT.((rand(pipe_rng, N_sem) .> 0.5) .* 2.0 .- 1.0)
        sign2_h = FT.((rand(pipe_rng, N_sem) .> 0.5) .* 2.0 .- 1.0)
        sign3_h = FT.((rand(pipe_rng, N_sem) .> 0.5) .* 2.0 .- 1.0)
        
        # Transfer to GPU using project's GPUArray abstraction
        pos_x_d = GPUArray(pos_x_h)
        pos_y_d = GPUArray(pos_y_h)
        pos_z_d = GPUArray(pos_z_h)
        sign1_d = GPUArray(sign1_h)
        sign2_d = GPUArray(sign2_h)
        sign3_d = GPUArray(sign3_h)
        
        @gpu_launch threads=nthreads blocks=nb init_pipe_flow(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
            pos_x_d, pos_y_d, pos_z_d,
            sign1_d, sign2_d, sign3_d,
            Int32(N_sem), l_sem, amp_sem, is_visc, FT(L_domain)
        )
    elseif test_case == "BrioWu"
        @gpu_launch threads=nthreads blocks=nb init_brio_wu(Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp))
    elseif test_case == "OrszagTang"
        @gpu_launch threads=nthreads blocks=nb init_orszag_tang(Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp))
    elseif test_case == "OrszagTang3D"
        @gpu_launch threads=nthreads blocks=nb init_orszag_tang_3d(Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp))
    elseif test_case == "MetricCTAlfven"
        @gpu_launch threads=nthreads blocks=nb init_metric_ct_alfven(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "MetricCTUniform"
        @gpu_launch threads=nthreads blocks=nb init_metric_ct_uniform(
            Q, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "UniformDimensional"
        @gpu_launch threads=nthreads blocks=nb init_uniform_dimensional(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
        )
    elseif test_case == "MagneticDecay"
        Lx_val = isdefined((@__MODULE__), :Lx) ? (@__MODULE__).Lx : FT(7.5)
        @gpu_launch threads=nthreads blocks=nb init_magnetic_decay(Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp), Lx_val)
    elseif test_case == "ResistiveCTDecay"
        Lx_val = isdefined((@__MODULE__), :Lx) ? (@__MODULE__).Lx : one(FT)
        amplitude = isdefined((@__MODULE__), :decay_amplitude) ?
            (@__MODULE__).decay_amplitude : FT(0.1) * SQRT_MU0_SI
        @gpu_launch threads=nthreads blocks=nb init_resistive_ct_decay(
            Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp),
            FT(Lx_val), FT(amplitude),
        )
    elseif test_case == "MHDdecay"
        # Decaying MHD turbulence with Passot-Pouquet divergence-free IC (CPU-generated)
        init_mhd_turbulence_field!(
            Q, x, y, z, nxp, nyp, nzp;
            offsets=offsets, global_dims=global_dims,
        )
    elseif test_case == "MHDHIT"
        # Forced MHD turbulence: same Passot-Pouquet IC, but driven by HIT linear forcing
        init_mhd_turbulence_field!(
            Q, x, y, z, nxp, nyp, nzp;
            offsets=offsets, global_dims=global_dims,
        )
    elseif test_case == "Hartmann"
        B0_val = FT(isdefined((@__MODULE__), :B0) ? (@__MODULE__).B0 : SQRT_MU0_SI)
        @gpu_launch threads=nthreads blocks=nb init_hartmann(Q, x, y, z, Int32(nxp), Int32(nyp), Int32(nzp), B0_val)
    else
        throw(ArgumentError("unknown structured test_case: $(repr(test_case))"))
    end
end

const _METRIC_CT_UNIFORM_STATE = isdefined((@__MODULE__), :metric_ct_uniform_state) ?
    (@__MODULE__).metric_ct_uniform_state :
    (one(FT), FT(0.23), FT(-0.17), FT(0.11), one(FT), one(FT),
     FT(0.61) * SQRT_MU0_SI, FT(-0.37) * SQRT_MU0_SI,
     FT(0.29) * SQRT_MU0_SI, zero(FT))

function init_metric_ct_uniform(Q, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i < Int32(NG+1) || i > nxp+Int32(NG) ||
       j < Int32(NG+1) || j > nyp+Int32(NG) ||
       k < Int32(NG+1) || k > nzp+Int32(NG)
        return
    end
    state = _METRIC_CT_UNIFORM_STATE
    rho = state[1]
    pressure = state[5]
    @inbounds begin
        Q[i,j,k,1] = rho
        Q[i,j,k,2] = state[2]
        Q[i,j,k,3] = state[3]
        Q[i,j,k,4] = state[4]
        Q[i,j,k,5] = pressure
        Q[i,j,k,6] = pressure / (rho * Rg)
        Q[i,j,k,7] = state[7]
        Q[i,j,k,8] = state[8]
        Q[i,j,k,9] = state[9]
        Q[i,j,k,10] = state[10]
    end
    return
end

function init_metric_ct_alfven(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i < Int32(NG+1) || i > nxp+Int32(NG) ||
       j < Int32(NG+1) || j > nyp+Int32(NG) ||
       k < Int32(NG+1) || k > nzp+Int32(NG)
        return
    end
    center = metric_ct_cell_center(x, y, z, i, j, k)
    state = metric_ct_alfven_primitive(
        center[1], zero(FT), FT(Rg), metric_ct_alfven_default_amplitude(FT),
    )
    @inbounds for n in 1:10
        Q[i,j,k,n] = state[n]
    end
    return
end

# ═══════════════════════════════════════════════════════════════════════
# Brio-Wu MHD Shock Tube (Brio & Wu, 1988)
# ═══════════════════════════════════════════════════════════════════════
# Standard 1D MHD Riemann problem for validation.
# Domain: x ∈ [0, 1], discontinuity at x = 0.5
# Left:  ρ=1.0,   p=1.0,   u=v=w=0, Bx=0.75, By=1.0,  Bz=0, ψ=0
# Right: ρ=0.125, p=0.1,   u=v=w=0, Bx=0.75, By=-1.0, Bz=0, ψ=0
# The listed field amplitudes are legacy values; the stored fields are Tesla.
# γ = 2.0 (must be set in run script!)
# Q = [ρ, u, v, w, p, T, Bx, By, Bz, ψ]
function init_brio_wu(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    xc, _, _ = structured_cell_center_coordinates(x, y, z, i, j, k)

    if xc < FT(0.5)
        # Left state
        rho = one(FT); u = zero(FT); v = zero(FT); w = zero(FT); p = one(FT)
        Bx = FT(0.75) * SQRT_MU0_SI
        By = SQRT_MU0_SI
        Bz = zero(FT)
    else
        # Right state
        rho = FT(0.125e0); u = zero(FT); v = zero(FT); w = zero(FT); p = FT(0.1)
        Bx = FT(0.75) * SQRT_MU0_SI
        By = -SQRT_MU0_SI
        Bz = zero(FT)
    end

    T = p / (rho * Rg)

    @inbounds begin
        Q[i,j,k,1] = rho; Q[i,j,k,2] = u; Q[i,j,k,3] = v; Q[i,j,k,4] = w
        Q[i,j,k,5] = p;   Q[i,j,k,6] = T
        Q[i,j,k,7] = Bx;  Q[i,j,k,8] = By; Q[i,j,k,9] = Bz
        Q[i,j,k,10] = zero(FT)  # ψ
    end
    return
end

# ═══════════════════════════════════════════════════════════════════════
# Orszag-Tang Vortex (Orszag & Tang, 1979)
# ═══════════════════════════════════════════════════════════════════════
# 2D MHD vortex problem for testing MHD turbulence and shock interactions.
# Domain: [0, 2π] × [0, 2π], periodic BCs
# ρ = γ² (= 25/9 for γ=5/3), p = γ (= 5/3)
# u = -sin(y), v = sin(x), w = 0
# Bx = -sin(y), By = sin(2x), Bz = 0, ψ = 0
# γ = 5/3
function init_orszag_tang(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    center = structured_cell_center_coordinates(x, y, z, i, j, k)
    xc = center[1]
    yc = center[2]

    rho = γ * γ
    p = γ
    u = -sin(yc)
    v = sin(xc)
    w = zero(FT)
    B_scale = SQRT_MU0_SI
    Bx = -B_scale * sin(yc)
    By = B_scale * sin(FT(2.0) * xc)
    Bz = zero(FT)
    T = p / (rho * Rg)

    @inbounds begin
        Q[i,j,k,1] = rho; Q[i,j,k,2] = u; Q[i,j,k,3] = v; Q[i,j,k,4] = w
        Q[i,j,k,5] = p;   Q[i,j,k,6] = T
        Q[i,j,k,7] = Bx;  Q[i,j,k,8] = By; Q[i,j,k,9] = Bz
        Q[i,j,k,10] = zero(FT)  # ψ
    end
    return
end

# ═══════════════════════════════════════════════════════════════════════
# 3D Orszag-Tang Vortex — 3D extension of the classic 2D MHD vortex problem.
# ═══════════════════════════════════════════════════════════════════════
# The 2D Orszag-Tang setup (u=-sin(y), v=sin(x), Bx=-sin(y), By=sin(2x)) is
# invariant along z, so a 3D run would stay 2D unless symmetry is broken by
# numerical noise (slow and ambiguous). Here we add z-dependent modes so the
# problem is genuinely 3D from t=0, producing MHD turbulence + shock
# interactions in all three directions.
#
# Domain: [0, 2π]³, triply periodic, γ = 5/3
# ρ = γ² (= 25/9), p = γ (= 5/3)
# u = -sin(y) - 0.5·sin(2z)
# v =  sin(x)
# w =  sin(2x) + 0.5·sin(z)
# Bx = -sin(y) - 0.5·sin(2z)
# By =  sin(2x)
# Bz =  sin(y) + 0.5·sin(2x)
# ψ = 0
function init_orszag_tang_3d(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    xc, yc, zc = structured_cell_center_coordinates(x, y, z, i, j, k)

    rho = γ * γ
    p = γ
    u = -sin(yc) - FT(0.5) * sin(FT(2.0) * zc)
    v =  sin(xc)
    w =  sin(FT(2.0) * xc) + FT(0.5) * sin(zc)
    B_scale = SQRT_MU0_SI
    Bx = B_scale * (-sin(yc) - FT(0.5) * sin(FT(2.0) * zc))
    By = B_scale * sin(FT(2.0) * xc)
    # Each component is independent of its own coordinate, so div(B)=0
    # analytically and under the Cartesian face-difference CT operator.
    Bz = B_scale * (sin(yc) + FT(0.5) * sin(FT(2.0) * xc))
    T = p / (rho * Rg)

    @inbounds begin
        Q[i,j,k,1] = rho; Q[i,j,k,2] = u; Q[i,j,k,3] = v; Q[i,j,k,4] = w
        Q[i,j,k,5] = p;   Q[i,j,k,6] = T
        Q[i,j,k,7] = Bx;  Q[i,j,k,8] = By; Q[i,j,k,9] = Bz
        Q[i,j,k,10] = zero(FT)  # ψ
    end
    return
end

function init_magnetic_decay(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32, Lx_val::FT)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    xc, _, _ = structured_cell_center_coordinates(x, y, z, i, j, k)

    rho = one(FT)
    u = zero(FT)
    v = zero(FT)
    w = zero(FT)
    p = one(FT)
    T = p / (rho * Rg)

    Bx = zero(FT)
    By = SQRT_MU0_SI * FT(0.1) *
         sin(FT(2.0) * FT(pi) * xc / Lx_val)
    Bz = zero(FT)
    psi = zero(FT)

    @inbounds begin
        Q[i, j, k, 1] = rho
        Q[i, j, k, 2] = u
        Q[i, j, k, 3] = v
        Q[i, j, k, 4] = w
        Q[i, j, k, 5] = p
        Q[i, j, k, 6] = T
        Q[i, j, k, 7] = Bx
        Q[i, j, k, 8] = By
        Q[i, j, k, 9] = Bz
        Q[i, j, k, 10] = psi
    end
    return
end

function init_resistive_ct_decay(
    Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32,
    Lx_val::FT, amplitude::FT,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i < Int32(NG+1) || i > nxp+Int32(NG) ||
       j < Int32(NG+1) || j > nyp+Int32(NG) ||
       k < Int32(NG+1) || k > nzp+Int32(NG)
        return
    end

    xc, _, _ = structured_cell_center_coordinates(x, y, z, i, j, k)
    wave_number = FT(2) * FT(pi) / Lx_val
    phase = wave_number * xc
    rho = one(FT)
    pressure = one(FT)
    @inbounds begin
        Q[i,j,k,1] = rho
        Q[i,j,k,2] = zero(FT)
        Q[i,j,k,3] = zero(FT)
        Q[i,j,k,4] = zero(FT)
        Q[i,j,k,5] = pressure
        Q[i,j,k,6] = pressure / (rho * Rg)
        Q[i,j,k,7] = zero(FT)
        Q[i,j,k,8] = amplitude * sin(phase)
        Q[i,j,k,9] = amplitude * cos(phase)
        Q[i,j,k,10] = zero(FT)
    end
    return
end

function init_hartmann(Q, x, y, z, nxp::Int32, nyp::Int32, nzp::Int32, B0_val::FT)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+Int32(2*NG) || j > nyp+Int32(2*NG) || k > nzp+Int32(2*NG); return; end
    if i < Int32(NG+1) || i > nxp+Int32(NG) || j < Int32(NG+1) || j > nyp+Int32(NG) || k < Int32(NG+1) || k > nzp+Int32(NG); return; end

    rho = one(FT)
    u = FT(0.1)
    v = zero(FT)
    w = zero(FT)
    p = one(FT)
    T = p / (rho * Rg)

    Bx = zero(FT)
    By = B0_val
    Bz = zero(FT)
    psi = zero(FT)

    @inbounds begin
        Q[i, j, k, 1] = rho
        Q[i, j, k, 2] = u
        Q[i, j, k, 3] = v
        Q[i, j, k, 4] = w
        Q[i, j, k, 5] = p
        Q[i, j, k, 6] = T
        Q[i, j, k, 7] = Bx
        Q[i, j, k, 8] = By
        Q[i, j, k, 9] = Bz
        Q[i, j, k, 10] = psi
    end
    return
end
