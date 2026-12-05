# Loaded after UnstructuredStageContext and the original numerical files.
# Arrays and counts come from the context's native field/range borrows;
# geometry, launch configuration and communication resources retain their owner.

# === Boundary/bootstrap, symmetric source and RK seed ===

# Native startup and typed stage callers share the same original ghost choice.
function _fill_unstructured_ghost!(block, comm, gpu_aware)
    if comm !== nothing
        sync_unstruct_ghost!(block, comm; gpu_aware=gpu_aware)
    else
        fill_unstruct_ghost!(block)
    end
    return nothing
end

fill_unstructured_stage_ghost!(context::UnstructuredStageContext) =
    _fill_unstructured_ghost!(context.block, context.comm, context.gpu_aware)

"""Bootstrap CT after the initial ghost fill, independently of an RK stage.

Skipping the primitive initializer still retains projection, face backup and
startup energy/primitive recovery. This operation is not a restart restore.
"""
function _initialize_unstructured_ct_bootstrap!(block, comm, gpu_aware)
    @static if equation_type == :MHD && ct_mode
        initialize_unstruct_ct!(block; comm_cart=comm, gpu_aware=gpu_aware)
        if comm !== nothing
            sync_unstruct_ct_face_flux!(block,comm;update_backup=true,gpu_aware=gpu_aware)
            unstruct_reconstruct_ct_B!(block;adjust_energy=true,update_primitive=true,comm=comm)
        end
        _fill_unstructured_ghost!(block, comm, gpu_aware)
    end
    return nothing
end

"""Apply the original GLM half source at the caller's pre/post RK boundary."""
function apply_unstructured_glm_half_source!(block, dt::FT, ch_glm::FT)
    @static if equation_type == :MHD && !ct_mode
        unstruct_apply_glm_damping!(block, FT(0.5)*dt, ch_glm)
    end
    return nothing
end

"""Seed the SSP-RK bases from the post-pre-source state, before stage borrows."""
function seed_unstructured_rk_state!(block)
    copyto!(block.Un, block.U)
    @static if equation_type == :MHD && ct_mode
        backup_unstruct_ct!(block)
    end
    return nothing
end

"""Consume actual same-stage transport and native CT fields/ranges.

The shared array operation retains resistive/ideal EMF synchronization, face
RK, periodic/MPI face flux synchronization, and owned cell magnetic recovery.
It does not publish outer accepted metadata or an atomic array commit.
"""
function apply_unstructured_stage_ct_recovery!(context::UnstructuredStageContext)
    @static if equation_type == :MHD && ct_mode
        context.block.ct === nothing && error("unstructured CT topology has not been initialized")
        cells = context.fields.cells
        faces = context.fields.faces
        magnetic = context.fields.magnetic
        _unstruct_ct_stage_arrays!(context.block,
            cells.primitive.values, cells.gradient.values,
            faces.inviscid_flux.values, faces.dissipative_flux.values,
            cells.conservative.values, magnetic.face_flux.values,
            magnetic.face_base.values, magnetic.edge_emf.values,
            length(context.ranges.owned_cells), length(context.ranges.local_faces),
            length(context.ranges.local_edges), context.dt, context.rk_a;
            comm_cart=context.comm, gpu_aware=context.gpu_aware)
    end
    return nothing
end

"""Prepare this stage's native LSQ/MUSCL workspace and its original halo fills.

Order one still needs gradients for viscous/resistive fluxes. Gradient and
limiter communication remain separate transactions, in their original order.
The original block wrappers and these stage operations share array-level
launch functions; no numerical kernel or ghost completion policy is replaced.
"""
function prepare_unstructured_stage_reconstruction!(context::UnstructuredStageContext)
    cells = context.fields.cells
    owned_count = length(context.ranges.owned_cells)
    if context.order == 2 || viscous || resistive
        _compute_unstruct_lsq_gradient_arrays!(context.block,
            cells.primitive.values, cells.gradient.values, owned_count)
        if context.comm !== nothing
            exchange_unstruct_gradient(context.block, context.comm; gpu_aware=context.gpu_aware)
        end
        fill_unstruct_periodic_gradient!(context.block)
    end
    if context.order == 2
        _compute_unstruct_venkat_limiter_arrays!(context.block,
            cells.primitive.values, cells.gradient.values, cells.limiter.values,
            owned_count, VENK_K2_DEFAULT)
        if context.comm !== nothing
            exchange_unstruct_limiter(context.block,context.comm;gpu_aware=context.gpu_aware)
        end
        fill_unstruct_periodic_limiter!(context.block)
    end
    return nothing
end

"""Write the actual same-stage area-scaled inviscid and dissipative face fluxes.

Preserve order/solver selection, CT's authoritative normal phi and the original
unconditional Fv clear. Resistive CT can subsequently modify Fv before the
fused fluid update; this operation does not perform CT or publish a state.
"""
function compute_unstructured_stage_transport!(context::UnstructuredStageContext)
    cells = context.fields.cells
    faces = context.fields.faces
    face_count = length(context.ranges.local_faces)
    _compute_unstruct_face_flux_arrays!(context.block,
        cells.primitive.values, cells.gradient.values, cells.limiter.values,
        faces.inviscid_flux.values, face_count, context.order,
        context.riemann_id, context.ch_glm; magnetic_fields=context.fields.magnetic)
    @static if !@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE ||
               !@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE
        _compute_unstruct_dissipative_flux_arrays!(context.block,
            cells.primitive.values, cells.gradient.values,
            faces.dissipative_flux.values, face_count)
    end
    return nothing
end

"""Apply the original fused divergence/RK/primitive recovery/positivity operation.

This name describes its real granularity. Keep one fused kernel, its temporary
positivity resources, completion/report and possible partial writes; do not
allocate a persistent residual or claim an independent candidate/commit.
CT remains before this operation in the complete step.
"""
function apply_unstructured_stage_divergence_rk_recovery!(context::UnstructuredStageContext)
    cells = context.fields.cells
    faces = context.fields.faces
    return _unstruct_div_rk_recovery_arrays!(context.block,
        cells.conservative.values, cells.rk_base.values, cells.primitive.values,
        faces.inviscid_flux.values, faces.dissipative_flux.values, cells.volume.values,
        length(context.ranges.owned_cells), context.dt, context.rk_a;
        step=context.step, rk_stage=context.stage, comm=context.comm)
end
