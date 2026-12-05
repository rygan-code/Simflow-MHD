# === Implicit global residual, decision barrier and numerical history commit ===
# A graph ordering barrier is not an MPI.Barrier. The original global MAX is
# performed by update before halo; the later decision consumes that same value.

"""Visit every declared iteration slot, even after numerical work has stopped."""
function begin_implicit_inner_iteration!(state, iteration::Integer)
    state[:last_update] = false
    state[:inner_iteration] = iteration
    return !state[:stop]
end

"""Reduce the nonlinear residual in the caller's original communicator/window."""
function reduce_implicit_residual!(state, local_max_res, communicator)
    reduced_local = isfinite(local_max_res) ? local_max_res : oftype(local_max_res, Inf)
    global_max_res = MPI.Allreduce(reduced_local, MPI.MAX, communicator)
    state[:residual] = FT(global_max_res)
    isfinite(global_max_res) || error("Non-finite BDF2 nonlinear residual")
    return global_max_res
end

"""Complete the original inner halo only when this slot performed update work."""
function sync_implicit_inner_halo!(task, state, iteration::Integer)
    state[:last_update] && task.operations.sync_blocks!(
        state[:implicit_time]; step=state[:tt], rk_stage=10 + iteration,
    )
    return nothing
end

"""Decide from the globally reduced residual without publishing physical history."""
function check_inner_convergence!(state, iteration::Integer)
    state[:last_update] || return nothing
    residual = state[:residual]
    is_gmres = isdefined(@__MODULE__, :implicit_solver) &&
               implicit_solver == :gmres
    if state[:bdf2_active]
        converged = residual <= dual_time_tol
        diverged = if iteration <= 1
            false
        elseif is_gmres
            residual > state[:best_residual] * FT(10)
        else
            residual > state[:previous_residual] * FT(2)
        end
        state[:stop] = converged || diverged
        state[:best_residual] = min(state[:best_residual], residual)
        state[:previous_residual] = residual
    end
    state[:converged] = !state[:bdf2_active] || residual <= dual_time_tol
    return nothing
end

"""
Publish BDF history after the original convergence guard, then check Q.
This numerical commit precedes post/outer-clock acceptance and retains partial
copies and already-published dt on failure. It does not add whole-step rollback.
"""
function commit_implicit_step!(task, state)
    if state[:bdf2_active]
        state[:converged] || error(
            "Dual-time step $(state[:tt]) did not converge: residual=$(state[:residual]), tolerance=$dual_time_tol; time history was not advanced",
        )
        publish_implicit_physical_history!(
            task.mesh.blocks, task.control, implicit_step_parameters(state),
        )
    end
    for (_, b) in task.mesh.blocks
        @check_nan(
            b.Q, "Q after taskgraph implicit commit",
            b.id, task.mesh.world_rank, state[:tt], task.diagnostics,
        )
    end
    return nothing
end

"""Keep the declared residual ordering slot; update owns the fused numerical work."""
implicit_residual_ordering_slot() =
    StructuredTaskNoop("implicit_update owns fused residual and update; this node is an ordering slot")
