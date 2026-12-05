# RMHD-specific adapters consume shared host registrations without borrowing
# classical U5 units, BC workspaces, callback tables, or source semantics.
mutable struct RMHDRunServices{T}
    method::Simflow.RMHDAlgorithmPlan
    initialization::Any
    extensions::Any
    manifest::Dict{String,Any}
    source_integral::SVector{5,T}
    minimum_theta::T
    limited_cells::Int
    source_calls::Int
    initial_recovery_iterations::Int
end

function _rmhd_builtin_cell_initializer!(context)
    for index in context.owned
        q=rmhd_wave_primitive(context.geometry.wave,context.coordinate(index)[1],zero(eltype(context.primitive)))
        for c in 1:8;context.primitive[index,c]=q[c];end
    end
    return nothing
end

function _prepare_rmhd_case_providers!(case_state,domain=nothing)
    if isdefined(@__MODULE__, :_RMHD_OUTPUT_ROOT)
        getfield(@__MODULE__, :_RMHD_OUTPUT_ROOT)[] = case_state.project_root
    end
    config=case_state.config;method=Simflow.rmhd_algorithm_plan(config)
    method.supports_extensions || return nothing
    mpi=getfield(@__MODULE__,:MPI)
    domain===nothing && (domain=Simflow.MPIFailureDomain(mpi.COMM_WORLD;adapter=Simflow.MPIFailureAdapter(mpi)))
    phase(f,op)=domain.size==1 ? f() : Simflow._mpi_local_agreement!(f,domain;context=(operation=op,))
    phase(:rmhd_provider_preflight) do
        for forbidden in (:configure_case_solver!,:configured_case_diagnostics!)
            isdefined(@__MODULE__,forbidden) && throw(ArgumentError("legacy $forbidden is not an RMHD provider slot"))
        end
        domain.size>1 && isdefined(@__MODULE__,:validate_configured_case!) &&
            throw(ArgumentError("partitioned RMHD accepts declared RMHD provider slots only"))
    end
    init=Simflow.InitializationRegistry()
    for scope in (:owned,:ghost,:all_local);Simflow.register_region!(init,scope;scope);end
    extensions=Simflow.CaseExtensionBuilder()
    for (hook,builder) in ((:configure_case_initialization!,init),(:configure_case_extensions!,extensions))
        contract=Simflow._case_hook_contract!(@__MODULE__,hook,domain)
        contract===:absent && continue
        phase(hook) do
            declarations=isdefined(@__MODULE__,:CASE_HOOK_CONTRACTS) ? CASE_HOOK_CONTRACTS : Dict{Symbol,Symbol}()
            contract===:purelocal && get(declarations,hook,:purelocal)===:purelocal ||
                throw(ArgumentError("RMHD $hook registration must be purelocal"))
            Simflow._runtime_call(@__MODULE__,hook,builder)
        end
    end
    return phase(:rmhd_provider_freeze) do
        _rmhd_freeze_case_providers!(case_state,config,init,extensions)
    end
end

function _rmhd_freeze_case_providers!(case_state,config,init,extensions)
    if init.initializer===nothing
        config.initializer=="RMHDCustom" && throw(ArgumentError("RMHDCustom has no registered initializer"))
        Simflow.register_initializer!(init,Simflow.CellInitializer(Symbol(config.initializer),_rmhd_builtin_cell_initializer!;
            equations=(:RMHD,),devices=(EFFECTIVE_DEVICE,),representation=:primitive_point,origin=:builtin))
    else
        config.initializer=="RMHDCustom" || throw(ArgumentError("registered RMHD initialization requires initializer=RMHDCustom"))
        init.initializer.origin===:registered || throw(ArgumentError("RMHD extension cannot claim builtin initialization"))
    end
    prepared_init=Simflow.freeze_initialization_registry!(init;mesh_type=:structured,equations=:RMHD,device=EFFECTIVE_DEVICE,representation=:primitive_point)
    prepared_ext=Simflow.freeze_case_extensions!(extensions)
    prepared_ext.boundary===nothing || throw(ArgumentError("configured RMHD uses its declared periodic physical boundary"))
    for entry in prepared_ext.entries
        entry.contract===:purelocal && entry.slot in (:rk_source_after,:setup,:operation_observe,:post_observe) ||
            throw(ArgumentError("unsupported RMHD provider slot/contract $(entry.slot)/$(entry.contract)"))
    end
    inputs=[Dict("path"=>String(path),"sha256"=>bytes2hex(SHA.sha256(read(joinpath(case_state.project_root,path)))))
        for path in config.structured.extensions]
    bdesc = if all(==(:periodic), config.mesh.boundaries)
        ("builtin_periodic_same_stage","builtin_planar_periodic_same_stage",
            "builtin_volume_periodic_same_stage")[Simflow._rmhd_dimension(config)]
    else
        "builtin_physical_bc_same_stage"
    end
    manifest=Dict{String,Any}("initialization"=>Dict("name"=>String(prepared_init.initializer.name),
        "version"=>prepared_init.initializer.version,"representation"=>String(prepared_init.representation),
        "origin"=>String(prepared_init.initializer.origin)),
        "entries"=>[Dict("slot"=>String(e.slot),"name"=>String(e.name),"version"=>e.version,"contract"=>String(e.contract)) for e in prepared_ext.entries],
        "inputs"=>inputs,"boundary"=>bdesc,
        "source_units"=>"c1 cell D/S/tau density per normalized time; no magnetic source")
    Core.eval(@__MODULE__,:(const CASE_RMHD_INITIALIZATION=$prepared_init))
    Core.eval(@__MODULE__,:(const CASE_RMHD_EXTENSIONS=$prepared_ext))
    Core.eval(@__MODULE__,:(const CASE_RMHD_PROVIDER_MANIFEST=$manifest))
    return nothing
end

function _new_rmhd_services(config,::Type{T}) where {T}
    method=Simflow.rmhd_algorithm_plan(config)
    method.spatial_order==1 && return nothing
    isdefined(@__MODULE__,:CASE_RMHD_INITIALIZATION) || throw(ArgumentError("RMHD providers must be prepared before allocation"))
    return RMHDRunServices{T}(method,CASE_RMHD_INITIALIZATION,CASE_RMHD_EXTENSIONS,
        deepcopy(CASE_RMHD_PROVIDER_MANIFEST),zero(SVector{5,T}),one(T),0,0,0)
end

const _RMHD_INIT_GL8=(
    (-0.9602898564975363,0.1012285362903763),(-0.7966664774136267,0.2223810344533745),
    (-0.5255324099163290,0.3137066458778873),(-0.1834346424956498,0.3626837833783620),
    (0.1834346424956498,0.3626837833783620),(0.5255324099163290,0.3137066458778873),
    (0.7966664774136267,0.2223810344533745),(0.9602898564975363,0.1012285362903763),
)

function _rmhd_line_cell_mean(model,wave::RMHDPeriodicWave{T},center,dx) where {T}
    mean=zero(SVector{8,T})
    for (node,weight) in _RMHD_INIT_GL8
        sample=rmhd_wave_primitive(wave,center+T(node)*dx/T(2),zero(T))
        mean+=T(weight)*RelativisticHydro.primitive_to_conservative(model,sample)/T(2)
    end
    return mean
end

function _rmhd_line_field_mean(wave::RMHDPeriodicWave{T},center,dx,axis) where {T}
    mean=zero(T)
    for (node,weight) in _RMHD_INIT_GL8
        mean+=T(weight)*rmhd_wave_primitive(wave,center+T(node)*dx/T(2),zero(T))[axis+5]/T(2)
    end
    return mean
end

function _rmhd_initialize_second_order!(run,config)
    T=eltype(run.state.U);state=run.state;geometry=run.geometry;wave=run.wave
    dims=geometry.dimensions;owned=CartesianIndices(ntuple(a->(NG+1):(NG+dims[a]),3))
    dim=Simflow._rmhd_dimension(config)
    all_local=CartesianIndices(size(state.primitive)[1:3])
    coordinate=index->ntuple(a->T(config.mesh.lower[a])+(T(index[a]-NG)-T(.5))*run.spacing[a],3)
    context=Simflow.InitializerContext(;primitive=state.primitive,
        geometry=(;wave,model=run.model,dimensions=dims,spacing=run.spacing),owned,all_local,coordinate,
        topology=(block_id=1,rank=0,world=1),registry=run.services.initialization)
    Simflow.invoke_cell_initializer!(run.services.initialization,context)
    builtin=run.services.initialization.initializer.origin===:builtin
    first_bx=state.primitive[NG+1,NG+1,NG+1,6]
    if dim==1
        first_bx==T(Simflow.rmhd_case_parameter_values(config)[:rmhd_bx]) ||
            throw(ArgumentError("registered RMHD Bx differs from its declared normal field"))
    end
    for index in owned
        q=SVector{8,T}(ntuple(c->state.primitive[index,c],8))
        RelativisticHydro.primitive_is_admissible(run.model,q) && (dim>1 || q[6]==first_bx) ||
            throw(ArgumentError(dim==1 ? "RMHD initialization must be strict c1 primitive data with constant Bx" :
                "RMHD initialization must be strict c1 admissible primitive data"))
        u=if builtin && dim==1
            _rmhd_line_cell_mean(run.model,wave,coordinate(index)[1],run.spacing[1])
        else
            RelativisticHydro.primitive_to_conservative(run.model,q)
        end
        state.U[index,:].=u[1:5]
    end
    bc=rmhd_boundary_spec(config,T)
    for axis in 1:3,face in CartesianIndices(_rmhd_stage_face_dimensions(dims,axis))
        padded=face+CartesianIndex(NG,NG,NG)
        value=if dim==1 && axis==1
            first_bx
        elseif dim==1 && builtin
            center=wave.lower+(T(face[1])-T(.5))*run.spacing[1]
            _rmhd_line_field_mean(wave,center,run.spacing[1],axis)
        elseif axis>dim
            src=CartesianIndex(NG+face[1],dim>=2 ? NG+face[2] : NG+1,NG+1)
            state.primitive[src,axis+5]
        elseif face[axis]==1
            other = (bc===nothing || bc.periodic[axis]) ?
                CartesianIndex(Base.setindex(Tuple(face),dims[axis],axis))+CartesianIndex(NG,NG,NG) :
                padded
            T(0.5)*(state.primitive[other,axis+5]+state.primitive[padded,axis+5])
        elseif face[axis]==dims[axis]+1
            if bc===nothing || bc.periodic[axis]
                first_idx=CartesianIndex(Base.setindex(Tuple(face),1,axis))+CartesianIndex(NG,NG,NG)
                T(0.5)*(state.primitive[padded-CartesianIndex(ntuple(d->Int(d==axis),3)),axis+5]+
                    state.primitive[first_idx,axis+5])
            else
                state.primitive[padded-CartesianIndex(ntuple(d->Int(d==axis),3)),axis+5]
            end
        else
            prev=padded-CartesianIndex(ntuple(d->Int(d==axis),3))
            T(0.5)*(state.primitive[prev,axis+5]+state.primitive[padded,axis+5])
        end
        state.faces[axis][padded]=geometry.metrics[4(axis-1)+1][padded]*value
    end
    if bc!==nothing
        rmhd_stage_boundary_ghosts!(state,geometry,0,zero(T),:faces,bc,run.model)
        run.services.initial_recovery_iterations=_rmhd_recover_stage!(state,run.model,geometry,0;
            rtol=T(32)*eps(T),max_iterations=160,recovery_cells=_rmhd_boundary_recovery_cells(geometry,bc))
        rmhd_stage_boundary_ghosts!(state,geometry,0,zero(T),:primitive,bc,run.model)
    else
        rmhd_periodic_stage_ghosts!(state,geometry,0,zero(T),:faces)
        run.services.initial_recovery_iterations=_rmhd_recover_stage!(state,run.model,geometry,0;rtol=T(32)*eps(T),max_iterations=160)
        rmhd_periodic_stage_ghosts!(state,geometry,0,zero(T),:primitive)
    end
    _rmhd_validate_initial_state(state,run.model,geometry,T(32)*eps(T))
    _rmhd_copy_stage!(run.workspace.base,state);_rmhd_copy_stage!(run.workspace.candidate,state)
    run.initial_integral=rmhd_configured_integral(state,geometry)
    return run
end

_rmhd_entries(run,slot)=Tuple(e for e in run.services.extensions.entries if e.slot===slot)
function _rmhd_observer_fields(state,geometry;transport=nothing,rate=nothing)
    dims=geometry.dimensions;ranges=ntuple(a->(NG+1):(NG+dims[a]),3)
    faces=ntuple(3) do axis
        fr=ntuple(a->(NG+1):(NG+dims[a]+Int(a==axis)),3)
        copy(state.faces[axis][fr...])
    end
    flux=transport===nothing ? nothing : ntuple(3) do axis
        fr=ntuple(d->d==axis ? (1:dims[d]+1) :
            (STRUCTURED_FLUX_TANGENTIAL_HALO+1:STRUCTURED_FLUX_TANGENTIAL_HALO+dims[d]),3)
        copy(transport.fluxes[axis][fr...,:])
    end
    return (U=copy(state.U[ranges...,:]),primitive=copy(state.primitive[ranges...,:]),
        inverse_volume=copy(geometry.inverse_volume[ranges...]),Phi=faces,
        flux=flux,
        emf=transport===nothing ? nothing : map(copy,transport.edges),
        source_rate=rate===nothing ? nothing : copy(rate))
end

function _rmhd_invoke_observers!(run,slot,state,geometry,operation,stage,time,dt,a;
                                  transport=nothing,rate=nothing,accepted=false)
    entries=_rmhd_entries(run,slot);isempty(entries) && return nothing
    fields=_rmhd_observer_fields(state,geometry;transport,rate)
    Simflow.with_structured_observer_event(;
        metadata=(operation=operation,display_label=operation,stage=stage,step=run.steps+Int(!accepted),
            time=time,dt=dt,rk_weight=a,accepted=accepted,units=:c1_RMHD,flux_layout=:owned_faces),
        epochs=(U=accepted ? :accepted : :stage,primitive=:strict_same_stage,Phi=:CT_same_stage,
            flux=transport===nothing ? :absent : :actual_stage,source_rate=rate===nothing ? :absent : :produced),fields) do event
        for entry in entries;Simflow._runtime_invoke(entry.callback,(;event));end
    end
    return nothing
end

function _rmhd_stage_observer(run)
    isempty(_rmhd_entries(run,:operation_observe)) && return nothing
    return (op,state,geometry,transport,rate,stage,time,dt,a)->
        _rmhd_invoke_observers!(run,:operation_observe,state,geometry,op,stage,time,dt,a;transport,rate)
end

function _rmhd_source_provider(run,calls)
    entries=_rmhd_entries(run,:rk_source_after);isempty(entries) && return nothing
    return function(rate,state,geometry,stage,time,dt)
        fields=_rmhd_observer_fields(state,geometry)
        Simflow.with_structured_observer_event(;
            metadata=(operation=:source_input,stage=stage,step=run.steps+1,time=time,dt=dt,units=:c1_RMHD),
            epochs=(U=:stage_input,primitive=:strict_stage_input,Phi=:CT_stage_input),fields) do event
            context=(;rate,event,stage,time,dt,owned=CartesianIndices(geometry.dimensions),spacing=run.spacing)
            for entry in entries;Simflow._runtime_invoke(entry.callback,context);calls[]+=1;end
        end
        return nothing
    end
end
