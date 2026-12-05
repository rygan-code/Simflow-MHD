# Split sponge candidates hold complete all-local U/carrier values. They are
# privately owned by the numerical workspace and seeded AFTER the existing GLM
# half-source. Successful mathematics and GLM/sponge/c2Prim order are preserved;
# extra copies/device completion deliberately isolate sponge provider failures.

# Low-level operator workers may include this file without the solver stack.
if !@isdefined(SourceContext)
    include(joinpath(@__DIR__, "rk_source_candidate.jl"))
end
if !@isdefined(POSITIVITY_POLICY_LOADED) && !@isdefined(reset_positivity_diagnostics!)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "positivity_policy.jl"))
end

function _validate_split_source_buffers!(buffers, conservative, primitive, energy, internal, label)
    buffers.candidate === nothing && error("Private split source candidate is missing for $label")
    size(buffers.candidate) == size(conservative) || error(
        "RK source scratch shape changed for $label",
    )
    for (candidate, current, name) in (
        (buffers.energy, energy, "energy"), (buffers.internal, internal, "internal"),
    )
        (candidate === nothing) == (current === nothing) || error(
            "Split source $name candidate presence changed for $label",
        )
        current === nothing && continue
        size(candidate) == size(current) || error(
            "Split source $name scratch shape changed for $label",
        )
    end
    _require_private_source_outputs!(buffers.candidate, buffers.energy, buffers.internal,
        conservative, primitive)
    # Distinct publication destinations are necessary as well: otherwise a
    # later carrier copy could overwrite a previously published U/carrier.
    energy === nothing || require_private_source_buffer(energy, conservative, "$label energy/U")
    internal === nothing || require_private_source_buffer(internal, conservative, "$label internal/U")
    energy === nothing || require_private_source_buffer(energy, primitive, "$label energy/Q")
    internal === nothing || require_private_source_buffer(internal, primitive, "$label internal/Q")
    energy === nothing || require_private_source_buffer(energy, internal, "$label energy/internal")
    for (candidate, name) in ((buffers.candidate, "U"), (buffers.energy, "energy"),
                              (buffers.internal, "internal"))
        candidate === nothing && continue
        require_private_source_buffer(candidate, energy, "$label $name/current energy")
        require_private_source_buffer(candidate, internal, "$label $name/current internal")
    end
    return buffers
end

"""The split provider writes only private complete values, never Block state."""
function apply_structured_sponge_candidate!(context::SourceContext, target, sigma, launch_threads;
    background_cell=nothing,
)
    context.phase == :split && context.form == :integrated_map || throw(ArgumentError(
        "Sponge provider requires a split integrated-map context",
    ))
    for (candidate,name) in ((context.candidate,"U"),(context.energy,"energy"),
                             (context.internal,"internal"))
        candidate === nothing && continue
        require_private_source_buffer(candidate,target,"sponge $name/target")
        require_private_source_buffer(candidate,sigma,"sponge $name/sigma")
        require_private_source_buffer(candidate,background_cell,"sponge $name/background")
    end
    nx, ny, nz = context.geometry.dims
    full_blocks = (
        cld(nx+2NG,launch_threads[1]), cld(ny+2NG,launch_threads[2]),
        cld(nz+2NG,launch_threads[3]),
    )
    @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
        @gpu_launch threads=launch_threads blocks=full_blocks sponge_step_kernel!(
            context.candidate,target,sigma,context.interval,nx,ny,nz,
            context.energy,context.internal,background_cell)
    end
    return nothing
end

"""Prevalidate every publication before the first copy; copies are not atomic."""
function publish_split_source_candidate!(conservative, primitive, energy, internal, context::SourceContext)
    context.phase == :split && context.form == :integrated_map || throw(ArgumentError(
        "Split publication requires an integrated-map context",
    ))
    buffers = (candidate=context.candidate, energy=context.energy, internal=context.internal)
    _validate_split_source_buffers!(buffers,conservative,primitive,energy,internal,
        "block $(context.block)")
    copyto!(conservative,context.candidate)
    energy === nothing || copyto!(energy,context.energy)
    internal === nothing || copyto!(internal,context.internal)
    return conservative
end

function apply_structured_split_sources!(blocks,source_dt::FT,launch_threads;
    workspace=nothing, time=zero(FT), phase::Symbol=:split,
    repair_count=nothing, comm=nothing, ch_glm::FT=zero(FT),
)
    source_dt>zero(FT) || return false
    applied=false
    # The old standalone entry retains private candidates but owns only a
    # per-call cache. Production passes its persistent numerical workspace.
    split_buffers = workspace === nothing ? Dict{Int,Any}() :
        workspace isa AbstractDict ? workspace : workspace.structured_split_source_buffers
    pos_count = repair_count === nothing ? gpu_zeros(Int32, 1) : repair_count
    if (!@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE) &&
       _outlet_sponge_active
        reset_positivity_diagnostics!(pos_count)
    end
    for (bid,block) in blocks
        interior_blocks=(
            cld(block.Nx,launch_threads[1]),cld(block.Ny,launch_threads[2]),
            cld(block.Nz,launch_threads[3]))
        @static if !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
            if equation_type==:MHD && !ct_mode
                @gpu_launch threads=launch_threads blocks=interior_blocks glm_source_kernel!(
                    block.U,block.Q,source_dt,ch_glm,cr_glm,
                    block.Nx,block.Ny,block.Nz)
                applied=true
            end
        end
        @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
            if _outlet_sponge_active && block.sponge_sigma!==nothing
                conditioned_energy = @static if equation_type == :MHD && ct_mode &&
                    @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
                    hasproperty(block, :E_pert) ? block.E_pert : nothing
                else
                    nothing
                end
                auxiliary_energy = @static if equation_type == :MHD && ct_mode &&
                    @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
                    hasproperty(block, :rho_e_aux) ? block.rho_e_aux : nothing
                else
                    nothing
                end
                background_cell = conditioned_energy !== nothing && hasproperty(block, :B0_cell) ?
                    block.B0_cell : nothing
                buffers = get!(split_buffers,bid) do
                    (candidate=similar(block.U),
                     energy=conditioned_energy === nothing ? nothing : similar(conditioned_energy),
                     internal=auxiliary_energy === nothing ? nothing : similar(auxiliary_energy))
                end
                _validate_split_source_buffers!(buffers,block.U,block.Q,conditioned_energy,
                    auxiliary_energy,"block $bid")
                # Validate the provider's borrowed inputs too, before any seed or
                # publication can mutate a cached aliased destination.
                for (candidate,name) in ((buffers.candidate,"U"),(buffers.energy,"energy"),
                                         (buffers.internal,"internal"))
                    candidate === nothing && continue
                    require_private_source_buffer(candidate,block.sponge_U_target,"block $bid $name/target")
                    require_private_source_buffer(candidate,block.sponge_sigma,"block $bid $name/sigma")
                    require_private_source_buffer(candidate,background_cell,"block $bid $name/background")
                end
                context = SourceContext(buffers.candidate,block.U;
                    primitive=block.Q,geometry=(dims=(block.Nx,block.Ny,block.Nz),
                        ghost=NG,scope=:all_local),
                    interval=source_dt,time=time,stage=0,weight=one(FT),block=bid,
                    phase=phase,form=:integrated_map,energy=buffers.energy,internal=buffers.internal)
                seed_source_candidate!(context.candidate,block.U,"block $bid")
                conditioned_energy === nothing || copyto!(context.energy,conditioned_energy)
                auxiliary_energy === nothing || copyto!(context.internal,auxiliary_energy)
                full_blocks=(
                    cld(block.Nx+2NG,launch_threads[1]),
                    cld(block.Ny+2NG,launch_threads[2]),
                    cld(block.Nz+2NG,launch_threads[3]))
                apply_structured_sponge_candidate!(context,block.sponge_U_target,block.sponge_sigma,
                    launch_threads;background_cell=background_cell)
                # A device launch alone does not mean that the provider succeeded.
                # A failure here leaves sponge authority unchanged; prior GLM
                # writes remain. Later multi-array copy/c2Prim failures can still
                # leave partial published state; this is not whole-step rollback.
                gpu_sync()
                publish_split_source_candidate!(block.U,block.Q,conditioned_energy,auxiliary_energy,context)
                @static if !(equation_type == :MHD && ct_mode)
                    @gpu_launch threads=launch_threads blocks=full_blocks c2Prim(
                        block.U,block.Q,block.Nx,block.Ny,block.Nz,
                        pos_count,
                        conditioned_energy,auxiliary_energy,background_cell)
                end
                applied=true
            end
        end
    end
    @static if !(equation_type == :MHD && ct_mode) &&
               (!@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE)
        if _outlet_sponge_active
            gpu_sync()
            pos_report = positivity_report_or_throw!(
                pos_count;
                context="split_sources c2Prim", defer_throw=true,
            )
            positivity_abort_collective!(
                pos_report === nothing ? nothing : pos_report.message;
                context="split_sources c2Prim", comm=comm,
            )
        end
    end
    if comm !== nothing && isdefined(@__MODULE__, :MPI) &&
       hasproperty(MPI, :Initialized) && MPI.Initialized() &&
       MPI.Comm_size(comm) > 1
        applied = MPI.Allreduce(applied ? Int32(1) : Int32(0), MPI.MAX, comm) != Int32(0)
    end
    return applied
end
