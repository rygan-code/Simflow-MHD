# === Structured resistive stage reconciliation and split tail ===
# These operations retain the original face/energy recovery, diagnostic
# checks, and split-source write windows. They do not publish the outer
# physical clock or add an atomic state commit/rollback.

"""Check the original post-sync physical state in its selected representation."""
function check_structured_resistive_positivity!(
    task, step::Integer, diagnostic_stage::Integer,
)
    @static if CT_POSITIVITY_DIAGNOSTICS
        for (_, b) in task.mesh.blocks
            b.Bx_face === nothing && continue
            nb_cell = (
                cld(b.Nx, nthreads[1]),
                cld(b.Ny, nthreads[2]),
                cld(b.Nz, nthreads[3]),
            )
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                @gpu_launch threads=nthreads blocks=nb_cell ct_check_point_primitive_positivity_kernel!(
                    task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values,
                    b.Q, task.operations.structured_task_gamma,
                    CT_POS_SITE_POST_CT_SYNC, Int32(0),
                    Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                )
            else
                e_pert = hasproperty(b, :E_pert) ? b.E_pert : nothing
                bg_cell = hasproperty(b, :B0_cell) ? b.B0_cell : nothing
                aux_e = hasproperty(b, :rho_e_aux) ? b.rho_e_aux : nothing
                if e_pert === nothing && bg_cell === nothing && aux_e === nothing
                    @gpu_launch threads=nthreads blocks=nb_cell ct_check_cell_positivity_kernel!(
                        task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values,
                        b.U, b.Q, task.operations.structured_task_gamma,
                        CT_POS_SITE_POST_CT_SYNC, Int32(0),
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                    )
                else
                    @gpu_launch threads=nthreads blocks=nb_cell ct_check_cell_positivity_kernel!(
                        task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values,
                        b.U, b.Q, task.operations.structured_task_gamma,
                        CT_POS_SITE_POST_CT_SYNC, Int32(0),
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                        e_pert, bg_cell, aux_e,
                    )
                end
            end
        end
        gpu_sync()
        ct_check_positivity_or_abort!(
            task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values;
            rank=task.mesh.world_rank, block=-1, step=step,
            rk_stage=diagnostic_stage,
        )
    end
end

"""Finalize one RKL2 face update and recover at its stage abscissa."""
function reconcile_structured_resistive_rkl2_stage!(
    task, state::AbstractDict{Symbol,Any}, stage_abscissa,
    step, diagnostic_stage,
)
    task.operations.finalize_ct_face_b_stage!(
        step=step, rk_stage=diagnostic_stage,
        metadata=(; step, stage=diagnostic_stage - state[:split_half] * 100,
            time=state[:start_time] + stage_abscissa * state[:step_dt],
            dt=state[:current_dt], phase=:resistive),
    )
    @static if CT_RESISTIVE_INTERNAL_ENERGY_LEDGER &&
               ct_primitive_recovery == CT_PRIMITIVE_POINT6
        task.workspace.ct_point6_rkl2_energy_closure_pending[] = true
    end
    task.operations.sync_blocks!(
        state[:start_time] + stage_abscissa * state[:step_dt];
        step=step, rk_stage=diagnostic_stage,
    )
    check_structured_resistive_positivity!(task, step, diagnostic_stage)
    return nothing
end

"""Apply the existing post-only source half and its conditional state sync."""
function reconcile_structured_resistive_split_tail!(
    task, state::AbstractDict{Symbol,Any},
)
    state[:phase] == :post || return nothing
    split_source_active = apply_structured_split_sources!(
        task.mesh.blocks, FT(0.5) * state[:current_dt], nthreads;
        workspace=task.workspace.structured_split_source_buffers,
        time=state[:active_time]+FT(0.5)*state[:current_dt],
        repair_count=hasproperty(task.workspace, :shared_positivity_count) ?
            task.workspace.shared_positivity_count : nothing,
        comm=isdefined(@__MODULE__, :MPI) ? MPI.COMM_WORLD : nothing,
        ch_glm=(hasproperty(task, :control) && hasproperty(task.control, :ch_glm_current) &&
            task.control.ch_glm_current !== nothing ? FT(task.control.ch_glm_current) : zero(FT)),
    )
    state[:split_source_active] = split_source_active
    if split_source_active
        task.operations.sync_blocks!(
            state[:active_time] + state[:current_dt];
            step=state[:tt], rk_stage=4,
        )
    end
    return nothing
end
