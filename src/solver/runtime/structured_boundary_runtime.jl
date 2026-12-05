# Private boundary adapters borrow only the fields and geometry consumed by the
# unchanged numerical leaves. Halo traffic and completion remain in callers.
if !@isdefined(BCContext)
    include(joinpath(@__DIR__, "structured_boundary_context.jl"))
end

const BUILTIN_STRUCTURED_BOUNDARY_PROVIDER = StructuredBoundaryProvider()

function initialize_structured_boundary_provider!(run_state)
    run_state.boundary_provider = BUILTIN_STRUCTURED_BOUNDARY_PROVIDER
    return nothing
end

function install_structured_boundary_provider!(run_state, provider::StructuredBoundaryProvider)
    run_state.structured_task_context === nothing || throw(ArgumentError(
        "boundary provider must be selected before the ghost graph is built"))
    run_state.boundary_provider === BUILTIN_STRUCTURED_BOUNDARY_PROVIDER ||
        throw(ArgumentError("one case boundary provider may be selected per solve"))
    run_state.boundary_provider = provider
    return nothing
end

const _BC_FIELD_NAMES = (
    :U, :Q, :Bx_face, :By_face, :Bz_face,
    :B0x_face, :B0y_face, :B0z_face, :Ex_edge, :Ey_edge, :Ez_edge,
)
const _BC_GEOMETRY_NAMES = (
    :Nx, :Ny, :Nz, :x, :y, :z, :Vol,
    :Areai, :Areaj, :Areak,
    :nxi, :nyi, :nzi, :nxj, :nyj, :nzj, :nxk, :nyk, :nzk,
)
_boundary_borrow_field(block, name) = hasproperty(block, name) ? getproperty(block, name) : nothing

function structured_boundary_context(block, face_bc, bc_params, rank_dims;
        step, stage, time, dt, phase, operation, bootstrap=false,
        rank_coords=(block.rx, block.ry, block.rz))
    types, parameters = _structured_face_boundary_data(face_bc, bc_params, block.id)
    faces = StructuredBoundaryFaces(types, parameters, rank_coords, Tuple(rank_dims);
        type_present=ntuple(f -> haskey(face_bc, (block.id, f)), 6),
        parameter_present=ntuple(f -> haskey(bc_params, (block.id, f)), 6))
    fields = NamedTuple{_BC_FIELD_NAMES}(map(name -> _boundary_borrow_field(block, name), _BC_FIELD_NAMES))
    geometry = merge(
        NamedTuple{_BC_GEOMETRY_NAMES}(map(name -> _boundary_borrow_field(block, name), _BC_GEOMETRY_NAMES)),
        (; rx=Int(rank_coords[1]), ry=Int(rank_coords[2]), rz=Int(rank_coords[3])),
    )
    return BCContext(; fields, geometry, faces, block=block.id, step, stage,
        time, dt, phase, operation, bootstrap)
end

function structured_ghost_boundary_context(task, block, node, operation)
    state = task.step
    return structured_boundary_context(
        block, task.mesh.face_bc, task.mesh.bc_params, task.mesh.Block_Nprocs[block.id+1];
        step=state.step, stage=state.rk_stage, time=state.tt_val,
        dt=state.current_dt, phase=node.metadata.phase, operation,
        bootstrap=task.operations.structured_task_ct_active && !task.workspace.ct_face_state_ready[],
        rank_coords=(block.rx, block.ry, block.rz),
    )
end

# Unstaged setup/legacy callers borrow only the outer control. Numerical
# callers pass explicit metadata: active Ref order is not a stage/time contract
# (a resistive transaction can be nested inside the RK transaction).
function structured_boundary_run_metadata(run_state; phase=:ct_face_halo)
    return (; step=run_state.tt, stage=0, time=run_state.activeTime,
        dt=run_state.current_dt, phase)
end

function structured_resistive_boundary_metadata(state, stage::Integer; output=false)
    1 <= stage <= state[:stage_count] || throw(ArgumentError("invalid resistive BC stage"))
    time = if state[:kind] === :rkl2
        coefficients = state[:coefficients]
        abscissa = if output
            stage == 1 ? coefficients.first_abscissa : coefficients.stages[stage-1].abscissa
        else
            stage == 1 ? zero(state[:step_dt]) :
                stage == 2 ? coefficients.first_abscissa : coefficients.stages[stage-2].abscissa
        end
        state[:start_time] + abscissa * state[:step_dt]
    else
        throw(ArgumentError("inactive resistive BC transaction"))
    end
    return (; step=state[:tt], stage=Int(stage), time, dt=state[:current_dt], phase=:resistive)
end

function structured_run_boundary_context(run_state, block, operation;
        metadata=structured_boundary_run_metadata(run_state))
    return structured_boundary_context(
        block, run_state.face_bc, run_state.bc_params, run_state.Block_Nprocs[block.id+1];
        metadata..., operation,
        bootstrap=run_state.structured_task_ct_active && !run_state.ct_face_state_ready[],
    )
end

function apply_structured_fluid_boundary!(provider::StructuredBoundaryProvider,
        context::BCContext, dsrfg, external_field_cache;
        skip_comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
        clamp_comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)))
    context.operation in (:fluid, :point6_fluid_refresh) || throw(ArgumentError(
        "fluid boundary adapter requires a fluid operation"))
    b = boundary_block_borrow(context)
    fill_structured_ghost_cells!(
        b.Q, b.U, context.faces.rank_coords...,
        b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj, b.nxk, b.nyk, b.nzk,
        b.Areai, b.Areaj, b.Areak, b.Vol, context.dt,
        b.x, b.y, b.z, context.block, b.Nx, b.Ny, b.Nz,
        context.faces.rank_dims, context.time,
        boundary_type_table(context), boundary_parameter_table(context),
        dsrfg, external_field_cache;
        skip_comm_faces, clamp_comm_faces,
    )
    return nothing
end

function apply_structured_face_boundary!(provider::StructuredBoundaryProvider,
        context::BCContext, kind::Symbol;
        face::Integer=0, include_normal_face::Bool=false,
        local_periodic=(false,false,false), background_splitting::Bool=false,
        preserve_perturbation::Bool=false)
    context.operation == :face_b || throw(ArgumentError(
        "face boundary adapter requires a face_b operation"))
    b = boundary_block_borrow(context)
    if kind == :zerograd
        ct_fill_zerograd_face_b!(b, b.Nx, b.Ny, b.Nz)
    elseif kind == :periodic
        ct_fill_periodic_face_b!(b, b.Nx, b.Ny, b.Nz, local_periodic)
    else
        face in 1:6 && context.faces.physical[face] || throw(ArgumentError(
            "physical magnetic boundary requires a locally owned physical face"))
        axis = (face+1) ÷ 2
        side = isodd(face) ? 0 : 1
        if kind == :reflecting
            ct_fill_reflecting_wall_face_b!(b, b.Nx, b.Ny, b.Nz, axis, side;
                include_normal_face, boundary_types=context.faces.types,
                physical_faces=context.faces.physical)
        elseif kind == :insulating
            ct_fill_insulating_wall_face_b!(b, b.Nx, b.Ny, b.Nz, axis, side;
                include_normal_face, boundary_types=context.faces.types,
                physical_faces=context.faces.physical)
        elseif kind == :external
            ct_fill_external_field_face_b!(b, b.Nx, b.Ny, b.Nz, axis, side,
                context.faces.parameters[face]; include_normal_face,
                background_splitting, preserve_perturbation)
        else
            throw(ArgumentError("unsupported builtin face boundary operation $kind"))
        end
    end
    return nothing
end

function apply_structured_edge_boundary!(provider::StructuredBoundaryProvider,
        context::BCContext)
    context.operation == :edge_emf || throw(ArgumentError(
        "edge boundary adapter requires an edge_emf operation"))
    ct_enforce_physical_edge_emf!(boundary_block_borrow(context), context.block,
        boundary_type_table(context), boundary_parameter_table(context);
        rank_coords=context.faces.rank_coords, rank_dims=context.faces.rank_dims)
    return nothing
end
