function _ct_reference_step(model, initial, operator, dt::T, cfl::T, spatial_order=1;
    riemann::Symbol=:hll, velocity_reconstruction::Symbol=:velocity) where {T}
    function rhs(state, stage)
        current = stage == 1 ? operator : _rmhd_ct_spatial_operator(
            model, state, stage, spatial_order; riemann, velocity_reconstruction)
        dt * current.max_rate <= cfl * (one(T) + T(64) * eps(T)) ||
            throw(MagneticStepFailure(stage, 0, "two-dimensional stage wave speed exceeds CFL"))
        return current
    end
    advanced = ssprk3_step(initial, dt, rhs; combine=_ct_combination)
    _recover_magnetic_stage(model, _ct_conservative(advanced.state), 4)
    return advanced
end

function evolve_reference_2d(model::GammaLawRMHD{T}, initial::MagneticCTState2D{T};
    final_time::T, cfl::T=T(0.4), max_steps::Int=100000, max_retries::Int=10,
    spatial_order::Int=1, riemann::Symbol=:hll, velocity_reconstruction::Symbol=:velocity) where {T}
    _check_ct_layout(initial)
    _check_ct_divergence(initial)
    isfinite(final_time) && final_time >= 0 || throw(ArgumentError("invalid final_time"))
    isfinite(cfl) && zero(T) < cfl <= T(0.5) || throw(ArgumentError("CT requires 0 < CFL <= 0.5"))
    max_steps > 0 && max_retries >= 0 || throw(ArgumentError("invalid CT step or retry limit"))
    spatial_order in (1, 2, 5) || throw(ArgumentError("CT spatial_order must be 1, 2, or 5"))
    (riemann === :hll || riemann === :hlld) || throw(ArgumentError("unsupported RMHD Riemann solver: $riemann"))
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    state = MagneticCTState2D(copy(initial.cell), copy(initial.x_flux), copy(initial.y_flux), initial.dx, initial.dy)
    _recover_magnetic_stage(model, _ct_conservative(state), 0)
    initial_integral = state.dx * state.dy * sum(state.cell)
    initial_divergence = ct_divergence(state)
    divergence_drift = zero(T)
    time, steps, rejected_steps = zero(T), 0, 0
    while time < final_time
        steps < max_steps || error("RMHD CT solver reached max_steps")
        operator = _rmhd_ct_spatial_operator(model, state, 1, spatial_order; riemann, velocity_reconstruction)
        dt = min(final_time - time, cfl / operator.max_rate)
        accepted = nothing
        for retry in 0:max_retries
            time + dt > time || error("RMHD CT time step cannot advance time")
            try
                accepted = _ct_reference_step(model, state, operator, dt, cfl, spatial_order;
                    riemann, velocity_reconstruction)
                break
            catch failure
                failure isa MagneticStepFailure || rethrow()
                retry < max_retries || error("RMHD CT step $(steps+1) exhausted retries: $(sprint(showerror,failure))")
                rejected_steps += 1
                dt /= T(2)
            end
        end
        state = accepted.state
        time = min(final_time,time+dt)
        steps += 1
        divergence_drift = max(divergence_drift,maximum(abs,ct_divergence(state)-initial_divergence))
    end
    primitive = _recover_magnetic_stage(model,_ct_conservative(state),4)
    return (; state,primitive,time,steps,rejected_steps,initial_integral,
        final_integral=state.dx*state.dy*sum(state.cell),divergence_drift,spatial_order)
end
