# =============================================================================
#  Outlet Sponge / Buffer Layer Module
#
#  Implements a Mani-style outlet damping zone (mirror of fringe_source.jl) that
#  absorbs outgoing waves and suppresses mean-pressure drift / backflow
#  feedback near the outlet of each main (non-precursor) block.
#
#  Forcing term: F = σ(x) × (U_target - U)
#
#  σ(x) is zero in the physical zone and ramps up smoothly in the outlet
#  sponge zone (the LAST rise_fraction of the axial extent), reaching σ_max.
#
#  U_target is the running time-averaged / outlet-cross-section-mean profile,
#  so this damps PERTURBATIONS (not a hard Dirichlet target) — no fixed back
#  pressure is imposed.
# =============================================================================

export compute_sponge_sigma_kernel!, update_sponge_U_target_kernel!, sponge_step_kernel!

# ─── Smooth step function S(η) (C∞ ramp), mirror of fringe_source.jl ───
@inline function _sponge_smooth_step(eta::T) where T
    if eta <= zero(T)
        return zero(T)
    elseif eta >= one(T)
        return one(T)
    else
        return one(T) / (one(T) + exp(one(T) / (eta - one(T)) + one(T) / eta))
    end
end

# ─── Pre-compute sponge strength σ(x) into a 3D array ───
# Called once during initialization. σ only depends on the axial coordinate x.
#
#   Physical zone:     x ∈ [0, x_sponge_start]      → σ = 0
#   Rise zone:         x ∈ [x_sponge_start, x_total]  → σ ramps 0→σ_max
#   (x_sponge_start = x_total - rise_fraction*(x_total - x_phys_start))
#
#   x_phys_start : start of the physical domain (usually 0)
#   x_total      : outlet end of the domain
#   rise_fraction: fraction of (x_total - x_phys_start) used for the ramp
#   sigma_max    : plateau damping strength (1/time)
#
@inline function _sponge_cell_center_x(x, i, j, k)
    i1 = min(i + one(i), oftype(i, size(x, 1)))
    j1 = min(j + one(j), oftype(j, size(x, 2)))
    k1 = min(k + one(k), oftype(k, size(x, 3)))
    @inbounds return FT(0.125) * (
        x[i,  j,  k]  + x[i1, j,  k] +
        x[i,  j1, k]  + x[i1, j1, k] +
        x[i,  j,  k1] + x[i1, j,  k1] +
        x[i,  j1, k1] + x[i1, j1, k1]
    )
end

function compute_sponge_sigma_kernel!(sigma, x, nxp, nyp, nzp,
        x_phys_start, x_total, sigma_max, rise_fraction)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp + 2*NG || j > nyp + 2*NG || k > nzp + 2*NG
        return
    end

    x_local = _sponge_cell_center_x(x, i, j, k)

    L_sponge = x_total - x_phys_start
    delta_rise = rise_fraction * L_sponge
    x_sponge_start = x_total - delta_rise

    if !(isfinite(delta_rise) && delta_rise > zero(FT))
        @inbounds sigma[i, j, k] = x_local >= x_total ? sigma_max : zero(FT)
    elseif x_local <= x_sponge_start
        @inbounds sigma[i, j, k] = zero(FT)
    else
        eta = (x_local - x_sponge_start) / delta_rise
        @inbounds sigma[i, j, k] = sigma_max * _sponge_smooth_step(FT(eta))
    end

    return
end

# ─── Running average update: U_target ← (1-α) U_target + α U ───
# Called periodically (every N_avg steps) to slowly adapt the sponge target
# to the current mean state. α small (e.g. 0.01) → slow relaxation, robust.
# Operates ONLY where σ > 0 (sponge zone) so the physical domain is untouched.
function update_sponge_U_target_kernel!(U_target, U, sigma, alpha, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp + 2*NG || j > nyp + 2*NG || k > nzp + 2*NG
        return
    end

    @inbounds s = sigma[i, j, k]
    if s <= FT(1e-10)
        return  # only update inside the sponge zone
    end

    for m in 1:Ncell_cons
        @inbounds U_target[i, j, k, m] = (FT(1) - alpha) * U_target[i, j, k, m] + alpha * U[i, j, k, m]
    end

    return
end

# ─── Operator-split sponge step: U ← U + Δt · σ(x) · (U_target - U) ───
# Called ONCE per RK substep, right after the forcing/update commit, mirroring
# the GLM ψ-damping operator-split pattern in structured_solver.jl. This avoids touching
# the shared_dU_forced accumulation pipeline (which branches into fused/non-fused
# paths) and applies the sponge uniformly to every block regardless of path.
# Uses an exponential-decay stable form: U_new = Ut + (U - Ut)·exp(-σ·Δt).
@inline function _sponge_relaxed_value(current, target, fraction, retention)
    return fraction <= oftype(fraction, 0.5) ?
        muladd(fraction, target-current, current) :
        muladd(retention, current-target, target)
end

function sponge_step_kernel!(
    U, U_target, sigma, dt, nxp, nyp, nzp,
    conditioned_energy=nothing, auxiliary_energy=nothing, background_cell=nothing,
)
    cell_i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    cell_j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    cell_k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if cell_i > nxp + 2*NG || cell_j > nyp + 2*NG || cell_k > nzp + 2*NG
        return
    end
    @inbounds strength = sigma[cell_i, cell_j, cell_k]
    if strength <= FT(1e-10) || iszero(dt)
        return
    end
    fraction = -expm1(-strength*dt)
    retention = exp(-strength*dt)
    energy_increment = zero(FT)
    if conditioned_energy !== nothing && background_cell !== nothing
        @inbounds background_x = background_cell[cell_i, cell_j, cell_k, 1]
        @inbounds background_y = background_cell[cell_i, cell_j, cell_k, 2]
        @inbounds background_z = background_cell[cell_i, cell_j, cell_k, 3]
        magnetic_background_energy = FT(0.5)*INV_MU0_SI*(
            background_x*background_x+background_y*background_y+background_z*background_z)
        @inbounds energy_increment = fraction*(
            (U_target[cell_i, cell_j, cell_k, 5] - magnetic_background_energy) -
            conditioned_energy[cell_i, cell_j, cell_k])
    elseif conditioned_energy !== nothing || auxiliary_energy !== nothing
        @inbounds energy_increment = fraction*(
            U_target[cell_i, cell_j, cell_k, 5]-U[cell_i, cell_j, cell_k, 5])
    end
    if auxiliary_energy !== nothing
        @inbounds density_before = U[cell_i, cell_j, cell_k, 1]
        @inbounds momentum_before_x = U[cell_i, cell_j, cell_k, 2]
        @inbounds momentum_before_y = U[cell_i, cell_j, cell_k, 3]
        @inbounds momentum_before_z = U[cell_i, cell_j, cell_k, 4]
        @inbounds density_increment = fraction*(U_target[cell_i, cell_j, cell_k, 1]-density_before)
        @inbounds momentum_increment_x = fraction*(U_target[cell_i, cell_j, cell_k, 2]-momentum_before_x)
        @inbounds momentum_increment_y = fraction*(U_target[cell_i, cell_j, cell_k, 3]-momentum_before_y)
        @inbounds momentum_increment_z = fraction*(U_target[cell_i, cell_j, cell_k, 4]-momentum_before_z)
    end
    @inbounds for variable in 1:Ncell_cons
        U[cell_i, cell_j, cell_k, variable] = _sponge_relaxed_value(
            U[cell_i, cell_j, cell_k, variable], U_target[cell_i, cell_j, cell_k, variable],
            fraction, retention)
    end
    if conditioned_energy !== nothing
        @inbounds conditioned_energy[cell_i, cell_j, cell_k] += energy_increment
        if background_cell !== nothing
            @inbounds background_x = background_cell[cell_i, cell_j, cell_k, 1]
            @inbounds background_y = background_cell[cell_i, cell_j, cell_k, 2]
            @inbounds background_z = background_cell[cell_i, cell_j, cell_k, 3]
            magnetic_background_energy = FT(0.5)*INV_MU0_SI*(
                background_x*background_x+background_y*background_y+background_z*background_z)
            @inbounds U[cell_i, cell_j, cell_k, 5] =
                magnetic_background_energy+conditioned_energy[cell_i, cell_j, cell_k]
        end
    end
    if auxiliary_energy !== nothing
        velocity_before_x = momentum_before_x/density_before
        velocity_before_y = momentum_before_y/density_before
        velocity_before_z = momentum_before_z/density_before
        @inbounds density_after = U[cell_i, cell_j, cell_k, 1]
        @inbounds velocity_after_x = U[cell_i, cell_j, cell_k, 2]/density_after
        @inbounds velocity_after_y = U[cell_i, cell_j, cell_k, 3]/density_after
        @inbounds velocity_after_z = U[cell_i, cell_j, cell_k, 4]/density_after
        kinetic_increment = FT(0.5)*(
            (velocity_before_x+velocity_after_x)*momentum_increment_x+
            (velocity_before_y+velocity_after_y)*momentum_increment_y+
            (velocity_before_z+velocity_after_z)*momentum_increment_z-
            (velocity_before_x*velocity_after_x+velocity_before_y*velocity_after_y+
                velocity_before_z*velocity_after_z)*density_increment)
        internal_increment = energy_increment - kinetic_increment
        @static if @isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY) &&
                   CT_DUAL_ENERGY_CARRIER_ENTROPY
            if isfinite(density_before) && density_before > zero(FT) &&
               isfinite(density_after) && density_after > zero(FT) &&
               isfinite(internal_increment)
                gamma_m1 = FT(γ) - one(FT)
                @inbounds q_before = auxiliary_energy[cell_i, cell_j, cell_k]
                internal_before = q_before * density_before^gamma_m1 / gamma_m1
                internal_after = internal_before + internal_increment
                @inbounds auxiliary_energy[cell_i, cell_j, cell_k] =
                    internal_after * gamma_m1 * density_after^(-gamma_m1)
            else
                @inbounds auxiliary_energy[cell_i, cell_j, cell_k] = FT(NaN)
            end
        else
            @inbounds auxiliary_energy[cell_i, cell_j, cell_k] += internal_increment
        end
    end
    return
end
