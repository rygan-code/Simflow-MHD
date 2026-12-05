# === Existing structured explicit tail and physical clock publication ===
# The attempted step and numerical arrays may already be changed. Only
# a successful outer post callback advances the persistent physical clock;
# this boundary does not provide whole-state rollback or rank agreement.

"""Run the original optional resistive tail after the explicit dt is published."""
function run_structured_explicit_resistive_tail!(run_state)
    @static if !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
        if ct_resistive_strang_active
            run_state.run_structured_resistive_taskgraph_step!(
                run_state.tt, run_state.activeTime, run_state.current_dt,
            )
        end
    end
    return nothing
end

"""Perform outer post once, then advance the clock using the current dt."""
function complete_structured_physical_step!(run_state)
    post = run_state.run_structured_post_taskgraph_step!(run_state.tt, run_state.activeTime, run_state.current_dt)
    # A legacy/custom post callback returning nothing has no checkpoint intent.
    checkpoint_epoch = post === nothing ? nothing : _prepare_structured_checkpoint_acceptance(run_state,post)
    run_state.activeTime += run_state.current_dt
    # Once accepted, an I/O failure must not rewind the physical clock.
    checkpoint_epoch === nothing || _publish_accepted_structured_checkpoint!(run_state,checkpoint_epoch)
    return nothing
end
