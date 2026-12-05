function evolve_reference_1d(model::GammaLawRMHD{T}, initial::Vector{SVector{8,T}};
    dx::T, final_time::T, cfl::T=T(0.4), boundary::Symbol=:outflow,
    max_steps::Int=100000, spatial_order::Int=1, time_integrator::Symbol=:euler,
    max_retries::Int=10, riemann::Symbol=:hll, velocity_reconstruction::Symbol=:velocity) where {T}
    length(initial) >= 2 || throw(ArgumentError("at least two cells are required"))
    isfinite(dx) && dx > zero(T) || throw(ArgumentError("dx must be finite and positive"))
    isfinite(final_time) && final_time >= zero(T) || throw(ArgumentError("invalid final_time"))
    isfinite(cfl) && zero(T) < cfl <= T(0.5) || throw(ArgumentError("RMHD requires 0 < CFL <= 0.5"))
    boundary in (:outflow, :periodic) || throw(ArgumentError("unsupported RMHD boundary"))
    max_steps > 0 && max_retries >= 0 || throw(ArgumentError("invalid step or retry limit"))
    spatial_order in (1, 2, 5) || throw(ArgumentError("spatial_order must be 1, 2, or 5"))
    time_integrator in (:euler, :ssprk3) || throw(ArgumentError("unsupported RMHD integrator"))
    spatial_order >= 2 && time_integrator != :ssprk3 && throw(ArgumentError("MUSCL/WENO5 requires SSP-RK3"))
    spatial_order == 5 && length(initial) < 4 && throw(ArgumentError("WENO5 requires at least four cells"))
    (riemann === :hll || riemann === :hlld) || throw(ArgumentError("unsupported RMHD Riemann solver: $riemann"))
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    all(state -> state[6] == initial[1][6], initial) ||
        throw(ArgumentError("one-dimensional RMHD requires constant Bx; use face CT in multiple dimensions"))
    conservative = [primitive_to_conservative(model, state) for state in initial]
    primitive = _recover_magnetic_stage(model, conservative, 0)
    initial_integral = dx * sum(conservative)
    boundary_exchange = zero(SVector{8,T})
    time, steps, rejected_steps = zero(T), 0, 0
    while time < final_time
        steps < max_steps || error("RMHD reference solver reached max_steps")
        operator = _reference_spatial_operator(model, primitive, dx, boundary, spatial_order;
            riemann, velocity_reconstruction, conservative)
        dt = min(final_time - time, cfl * dx / operator.max_speed)
        accepted = nothing
        for retry in 0:max_retries
            time + dt > time || error("RMHD time step cannot advance time")
            try
                accepted = _rmhd_reference_step(model, conservative, operator, dt, dx, cfl,
                    boundary, spatial_order, time_integrator; riemann, velocity_reconstruction)
                break
            catch failure
                failure isa MagneticStepFailure || rethrow()
                retry < max_retries || error("RMHD step $(steps+1) exhausted retries: $(sprint(showerror,failure))")
                rejected_steps += 1
                dt /= T(2)
            end
        end
        conservative,primitive = accepted.state,accepted.primitive
        boundary_exchange += accepted.boundary_exchange
        time = min(final_time,time+dt)
        steps += 1
    end
    return (; primitive,conservative,time,steps,initial_integral,boundary_exchange,
        final_integral=dx*sum(conservative),spatial_order,time_integrator,rejected_steps)
end
