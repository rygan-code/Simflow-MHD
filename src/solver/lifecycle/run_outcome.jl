# Shared termination facts. Define this file only in Simflow; specialization
# modules and standalone backend includes import these public bindings.

function _run_outcome_real(value, label; allow_infinite::Bool=false)
    value isa Real && !(value isa Bool) || throw(ArgumentError("$label must be a real number"))
    domain = allow_infinite ? "finite or positive infinity" : "finite"
    value >= 0 && (isfinite(value) || (allow_infinite && value == Inf)) ||
        throw(ArgumentError("$label must be non-negative and $domain"))
    return value
end

function _run_outcome_count(value, label)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("$label must be a non-negative integer representable as Int"))
    return Int(value)
end

"""
    RunOutcome(stop_reason, reached_final_time, accepted_time, accepted_steps, last_dt)

Immutable termination facts shared by all configured case modules. Time retains
the solver's existing time interpretation and precision. `last_dt` is the last
accepted interval recorded by the caller, or zero when no interval is recorded.
Legacy `result.completed` is deliberately separate from these facts.
"""
struct RunOutcome{T<:AbstractFloat}
    stop_reason::Symbol
    reached_final_time::Bool
    accepted_time::T
    accepted_steps::Int
    last_dt::T

    function RunOutcome(stop_reason, reached_final_time, accepted_time, accepted_steps, last_dt)
        stop_reason in (:final_time, :step_limit, :time_limit, :yielded) ||
            throw(ArgumentError("unsupported run stop reason: $stop_reason"))
        reached_final_time isa Bool || throw(ArgumentError("reached_final_time must be Bool"))
        reached_final_time == (stop_reason === :final_time) || throw(ArgumentError(
            "reached_final_time must agree with stop_reason=:final_time"))
        _run_outcome_real(accepted_time, "accepted_time")
        _run_outcome_real(last_dt, "last_dt")
        steps = _run_outcome_count(accepted_steps, "accepted_steps")
        time_value, dt_value = promote(float(accepted_time), float(last_dt))
        _run_outcome_real(time_value, "converted accepted_time")
        _run_outcome_real(dt_value, "converted last_dt")
        steps == 0 && !iszero(dt_value) && throw(ArgumentError(
            "last_dt must be zero when no step has been accepted"))
        return new{typeof(time_value)}(stop_reason, reached_final_time, time_value, steps, dt_value)
    end
end

"""
    run_outcome(; accepted_time, accepted_steps, last_dt=zero(accepted_time),
                final_time, max_steps, time_limit=final_time, yielded=false)

Classify a normal return using the requested goal in the solver's adopted
precision. Precedence is final time, step limit, a smaller physical time limit,
then an explicitly requested yield. `time_limit` is not a wall-clock limit.
Positive infinity remains valid for a step-limited low-level time target.
Returning before every applicable limit requires `yielded=true`; this helper
does not add a segmented advance API or turn solver exceptions into outcomes.
"""
function run_outcome(; accepted_time, accepted_steps, last_dt=zero(accepted_time),
                     final_time, max_steps, time_limit=final_time, yielded=false)
    _run_outcome_real(accepted_time, "accepted_time")
    _run_outcome_real(last_dt, "last_dt")
    _run_outcome_real(final_time, "final_time"; allow_infinite=true)
    _run_outcome_real(time_limit, "time_limit"; allow_infinite=true)
    steps = _run_outcome_count(accepted_steps, "accepted_steps")
    step_limit = _run_outcome_count(max_steps, "max_steps")
    yielded isa Bool || throw(ArgumentError("yielded must be Bool"))
    reached = accepted_time >= final_time
    reason = if reached
        :final_time
    elseif steps >= step_limit
        :step_limit
    elseif time_limit < final_time && accepted_time >= time_limit
        :time_limit
    elseif yielded
        :yielded
    else
        throw(ArgumentError("normal return has not reached final_time, max_steps, or a smaller time_limit; yielded was not requested"))
    end
    return RunOutcome(reason, reached, accepted_time, steps, last_dt)
end

"""
    with_run_outcome(result::NamedTuple, outcome::RunOutcome)

Attach shared facts and top-level aliases while retaining existing payload and
legacy `completed`. Existing `time` and `steps` must match the accepted facts.
"""
function with_run_outcome(result::NamedTuple, outcome::RunOutcome)
    hasproperty(result, :time) && result.time != outcome.accepted_time &&
        throw(ArgumentError("result.time differs from outcome.accepted_time"))
    hasproperty(result, :steps) && result.steps != outcome.accepted_steps &&
        throw(ArgumentError("result.steps differs from outcome.accepted_steps"))
    return merge(result, (
        outcome=outcome,
        stop_reason=outcome.stop_reason,
        reached_final_time=outcome.reached_final_time,
        accepted_time=outcome.accepted_time,
        accepted_steps=outcome.accepted_steps,
        last_dt=outcome.last_dt,
    ))
end
