function evolve_reference_1d(model::GammaLawSRHD{T}, initial::Vector{SVector{5,T}};
    dx::T, final_time::T, cfl::T=T(0.4), boundary::Symbol=:outflow,
    max_steps::Int=100000, spatial_order::Int=1, time_integrator::Symbol=:euler,
    max_retries::Int=10) where {T}
    length(initial) >= 2 || throw(ArgumentError("at least two cells are required"))
    isfinite(dx) && dx > zero(T) || throw(ArgumentError("dx must be finite and positive"))
    isfinite(final_time) && final_time >= zero(T) ||
        throw(ArgumentError("final_time must be finite and nonnegative"))
    isfinite(cfl) && zero(T) < cfl <= T(0.5) ||
        throw(ArgumentError("reference solver requires 0 < CFL <= 0.5"))
    boundary in (:outflow, :periodic) || throw(ArgumentError("boundary must be outflow or periodic"))
    max_steps > 0 || throw(ArgumentError("max_steps must be positive"))
    spatial_order in (1,2) || throw(ArgumentError("spatial_order must be 1 or 2"))
    time_integrator in (:euler,:ssprk3) || throw(ArgumentError("time_integrator must be euler or ssprk3"))
    spatial_order == 2 && time_integrator != :ssprk3 &&
        throw(ArgumentError("MUSCL requires SSP-RK3 in the reference solver"))
    max_retries >= 0 || throw(ArgumentError("max_retries must be nonnegative"))
    primitive = copy(initial)
    conservative = [primitive_to_conservative(model, state) for state in primitive]
    initial_integral = dx * sum(conservative)
    boundary_exchange = zero(SVector{5,T})
    time = zero(T)
    steps = 0
    rejected_steps = 0
    while time < final_time
        steps < max_steps || error("SRHD reference solver reached max_steps before final_time")
        operator = _reference_spatial_operator(model,primitive,dx,boundary,spatial_order)
        dt = min(final_time - time, cfl * dx / operator.max_speed)
        accepted = nothing
        for retry in 0:max_retries
            time + dt > time || error("SRHD reference time step cannot advance time")
            try
                accepted = _reference_step(model,conservative,operator,dt,dx,cfl,
                    boundary,spatial_order,time_integrator)
                break
            catch failure
                failure isa ReferenceStepFailure || rethrow()
                retry < max_retries || error("SRHD step $(steps+1) exhausted retries: $(sprint(showerror,failure))")
                rejected_steps += 1
                dt /= T(2)
            end
        end
        conservative = accepted.state
        primitive = accepted.primitive
        boundary_exchange += accepted.boundary_exchange
        time = min(final_time, time + dt)
        steps += 1
    end
    return (; primitive, conservative, time, steps, initial_integral, boundary_exchange,
        final_integral=dx * sum(conservative), spatial_order, time_integrator, rejected_steps)
end
