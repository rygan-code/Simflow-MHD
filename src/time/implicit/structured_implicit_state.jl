# === Implicit physical history and inner-iteration candidate roles ===
# These immutable bundles borrow Block's existing arrays. They neither copy
# state nor make the arrays read-only; writers retain their original windows.

"""Borrow this step's fixed base and the preceding physical layer (with ghosts)."""
@inline implicit_physical_history(block) =
    (step_base=block.Un, previous=block.U_nm1)

"""Borrow the conserved/primitive candidate updated in place by inner work."""
@inline implicit_iteration_candidate(block) =
    (conserved=block.U, primitive=block.Q)

"""Derive values for this physical attempt; RunControl still owns previous dt."""
@inline function implicit_step_parameters(state)
    return (step=state[:tt], start_time=state[:active_time],
        dt=state[:current_dt], result_time=state[:implicit_time],
        coefficients=state[:bdf2_coefficients])
end

"""Seed the fixed physical base, then prepare each block's original diagonal."""
function seed_implicit_physical_history!(blocks, parameters; ch_glm=nothing)
    for (_, block) in blocks
        history = implicit_physical_history(block)
        candidate = implicit_iteration_candidate(block)
        copyto!(history.step_base, candidate.conserved)
        if ch_glm === nothing
            bdf2_prepare_step!(block, parameters.dt; coefficients=parameters.coefficients)
        else
            bdf2_prepare_step!(block, parameters.dt; coefficients=parameters.coefficients, ch_glm=ch_glm)
        end
    end
    return nothing
end

"""
Publish converged BDF history at the original numerical commit window.
The caller owns the convergence guard and subsequent Q checks. Copies retain
their original order and partial-failure behavior; this is not a rollback or
the later post/outer-clock acceptance transaction.
"""
function publish_implicit_physical_history!(blocks, control, parameters)
    for (_, block) in blocks
        history = implicit_physical_history(block)
        copyto!(history.previous, 1, history.step_base, 1, length(history.previous))
    end
    control.bdf2_previous_dt = parameters.dt
    return nothing
end
