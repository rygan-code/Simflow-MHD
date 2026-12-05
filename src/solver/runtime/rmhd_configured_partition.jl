struct RMHDConfiguredPartitionRun{R,E,C,I,L,G,B}
    native::R
    exchange::E
    retry::C
    identity::I
    local_lower::L
    gpu::G
    boundary::B
end

_rmhd_configured_partition_local!(f,domain,operation) =
    Simflow._mpi_local_agreement!(f,domain;context=(;operation))

function _rmhd_configured_partition_reduce(domain,value,operator,operation)
    try
        return MPI.Allreduce(value,operator,domain.communicator)
    catch error
        Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();context=(;operation),buffer_refs=(value,))
        rethrow()
    end
end

function _rmhd_partition_initial_fields(wave::RMHDPeriodicWave{T},model,cells,spacing,owned) where {T}
    dx=spacing[1]
    centers=[wave.lower+(T(i)-T(.5))*dx for i in owned[1]]
    areas=map(d -> prod(spacing)/d,spacing)
    samples=[_rmhd_line_cell_mean(model,wave,center,dx) for center in centers]
    means=[sample[c] for sample in samples,c in 1:5]
    faces=(fill(areas[1]*wave.longitudinal_field,length(centers)),
        [areas[2]*_rmhd_line_field_mean(wave,center,dx,2) for center in centers],
        [areas[3]*_rmhd_line_field_mean(wave,center,dx,3) for center in centers])
    return means,faces
end

@static if @isdefined(RMHDPlanarWave)
    function _rmhd_partition_initial_fields(wave::RMHDPlanarWave{T},model,cells,spacing,owned,boundary) where {T}
        x,y,_=owned
        full_faces = boundary!==nothing && !all(boundary.periodic[1:2])
        return _rmhd_planar_cell_means(model,wave,spacing,x,y),
            rmhd_planar_alfven_face_flux(wave,cells,spacing,zero(T);owned=(x,y),full_faces)
    end
end

@static if @isdefined(RMHDVolumeWave)
    function _rmhd_partition_initial_fields(wave::RMHDVolumeWave{T},model,cells,spacing,owned,boundary) where {T}
        full_faces = boundary!==nothing && !all(boundary.periodic)
        return _rmhd_volume_cell_means(model,wave,spacing,owned),
            rmhd_volume_alfven_face_flux(wave,cells,spacing,zero(T);owned,full_faces)
    end
end

function _rmhd_partition_initial_fields(wave::RMHDPeriodicWave{T},model,cells,spacing,owned,boundary) where {T}
    means,phi=_rmhd_partition_initial_fields(wave,model,cells,spacing,owned)
    if boundary!==nothing && boundary.apply_hi[1]
        nx=length(owned[1])
        phi_x=similar(phi[1],nx+1,1,1)
        phi_x[1:nx,1,1].=phi[1]
        phi_x[nx+1,1,1]=phi[1][nx]
        return means,(phi_x,phi[2],phi[3])
    end
    return means,phi
end

function _rmhd_seed_custom_partition!(run,config,plan,exchange,domain,boundary)
    T=eltype(run.state.U); dims=run.geometry.dimensions
    owned_box=CartesianIndices(ntuple(a -> (NG+1):(NG+dims[a]),3))
    all_local=CartesianIndices(size(run.state.primitive)[1:3])
    coordinate=index -> ntuple(a -> T(config.mesh.lower[a])+(T(first(plan.owned[a])-1+index[a]-NG)-T(.5))*run.spacing[a],3)
    context=Simflow.InitializerContext(;primitive=run.state.primitive,
        geometry=(;wave=run.wave,model=run.model,dimensions=dims,spacing=run.spacing),owned=owned_box,all_local,
        coordinate,topology=(block_id=domain.rank+1,rank=domain.rank,world=domain.size),registry=run.services.initialization)
    Simflow.invoke_cell_initializer!(run.services.initialization,context)
    dim=Simflow._rmhd_dimension(config)
    first_bx=run.state.primitive[NG+1,NG+1,NG+1,6]
    if dim==1
        first_bx==T(Simflow.rmhd_case_parameter_values(config)[:rmhd_bx]) ||
            throw(ArgumentError("registered RMHD Bx differs from its declared normal field"))
    end
    for idx in owned_box
        q=SVector{8,T}(ntuple(c -> run.state.primitive[idx,c],8))
        RelativisticHydro.primitive_is_admissible(run.model,q) && (dim>1 || q[6]==first_bx) ||
            throw(ArgumentError("RMHD custom partition initialization requires strict c1 primitive data"))
        run.state.U[idx,:].=RelativisticHydro.primitive_to_conservative(run.model,q)[1:5]
        for a in 1:3; run.state.faces[a][idx]=q[5+a]; end
    end
    # Exchange cell-centered B across peer seams in state.faces so seam faces average identically to serial
    Simflow.with_transport_scope!(exchange.owner;epoch=(step=0,stage=-1)) do
        _exchange_rmhd_lane!(exchange,1,(run.state.U,run.state.faces...);failure_domain=domain,step=0,stage=0)
    end
    rmhd_stage_boundary_ghosts!(run.state,run.geometry,0,zero(T),:faces,boundary,run.model;check_periodic=false,has_halo_exchange=true)
    cell_b=ntuple(a -> copy(run.state.faces[a]),3)
    offset=CartesianIndex(NG,NG,NG)
    for a in 1:3
        area=run.geometry.metrics[4(a-1)+1][NG+1,NG+1,NG+1]
        for face in CartesianIndices(_rmhd_stage_face_dimensions(dims,a))
            p=face+offset
            if dim==1 && a==1
                val=first_bx
            elseif a>dim
                src=CartesianIndex(p[1],dim>=2 ? p[2] : NG+1,NG+1)
                val=cell_b[a][src]
            elseif face[a]==1 && boundary.apply_lo[a]
                val=cell_b[a][p]
            elseif face[a]==dims[a]+1 && boundary.apply_hi[a]
                val=cell_b[a][p-CartesianIndex(ntuple(d->Int(d==a),3))]
            else
                prev=p-CartesianIndex(ntuple(d->Int(d==a),3))
                val=T(0.5)*(cell_b[a][prev]+cell_b[a][p])
            end
            run.state.faces[a][p]=area*val
        end
    end
    return nothing
end

function _rmhd_seed_configured_partition!(run,config,plan,boundary=nothing)
    means,phi=_rmhd_partition_initial_fields(run.wave,run.model,config.mesh.cells,run.spacing,plan.owned,boundary)
    box=map(n -> NG+1:NG+n,run.geometry.dimensions)
    view(run.state.U,box...,:).=reshape(means,run.geometry.dimensions...,5)
    for a in 1:3
        fbox=ntuple(d -> (NG+1):(NG+size(phi[a],d)),3)
        view(run.state.faces[a],fbox...).=reshape(phi[a],ntuple(d -> size(phi[a],d),3))
    end
    return nothing
end

function initialize_rmhd_configured_partition!(case_state,config)
    @static if isdefined(@__MODULE__,:_RMHD_OUTPUT_ROOT)
        _RMHD_OUTPUT_ROOT[]=case_state.project_root
    end
    world=MPI.COMM_WORLD
    layouts=config.structured.rank_layout
    blocks=config.structured.block_grid
    dim=Simflow._rmhd_dimension(config)
    eff_periodic=ntuple(d -> d>dim ? true : config.structured.periodic[d],3)
    owner=case_state.lifecycle.execution_owner
    comm=try
        blocks==(1,1,1) ? MPI.Cart_create(world,collect(only(layouts));periodic=collect(eff_periodic),reorder=true) :
            MPI.Comm_dup(world)
    catch
        MPI.Abort(world,94)
        rethrow()
    end
    Simflow._register_case_resource!(case_state.lifecycle.resources,:rmhd_cartesian_comm,comm;
        phase=:initializing,cleanup=comm->begin
            Simflow.assert_transport_owner_reusable!(owner;context=:rmhd_cartesian_close)
            isempty(Simflow.transport_ledger(owner).active) || throw(ArgumentError("RMHD communicator has active transport"))
            MPI.free(comm)
        end)
    domain=Simflow.MPIFailureDomain(comm;adapter=Simflow.MPIFailureAdapter(MPI),
        terminate_handler=(domain,envelope)->MPI.Abort(domain.communicator,94))
    phase(f,operation)=_rmhd_configured_partition_local!(f,domain,operation)
    run,exchange,identity,local_lower,gpu,boundary=phase(:rmhd_configured_partition_allocate) do
        partition=if blocks==(1,1,1)
            ranks=map(CartesianIndices(only(layouts))) do i
                MPI.Cart_rank(comm,collect(Tuple(i).-1))
            end
            Simflow.RMHDCartesianPartition(config.mesh.cells,ranks)
        else
            Simflow.RMHDTiledPartition(config.mesh.cells,blocks,layouts)
        end
        plan=Simflow.build_rmhd_halo_plan(partition,domain.rank,comm;ghost=NG,periodic=eff_periodic)
        boundary=rmhd_boundary_spec(config,Float64;owned=plan.owned)
        spacing=rmhd_cartesian_spacing(config,Float64)
        geometry=rmhd_cartesian_stage_geometry(map(length,plan.owned),spacing)
        state=RMHDStructuredStageState(geometry)
        model=RelativisticHydro.IdealMagnetofluid(RelativisticHydro.GammaLawEOS(Float64(config.physics.gamma)))
        wave=_rmhd_configured_wave(config,model)
        run=RMHDConfiguredRunState(model,wave,geometry,state,RMHDStageWorkspace(state),spacing,
            zero(SVector{8,Float64}),0.,0,0)
        run.services=_new_rmhd_services(config,Float64)
        run.checkpoint=_new_rmhd_checkpoint_owner(config,case_state.snapshot)
        exchange,gpu=if EFFECTIVE_DEVICE in (:cuda,:rocm)
            config.checkpoint.restart===nothing && _rmhd_seed_configured_partition!(run,config,plan,boundary)
            layout=Simflow.RMHDDeviceLayout(Val(dim),geometry.dimensions;
                ghost=NG,tangential_halo=STRUCTURED_FLUX_TANGENTIAL_HALO)
            workspace=allocate_rmhd_device_workspace!(case_state.lifecycle,layout,state,geometry;
                communicator=comm,global_owned=plan.owned)
            halo=allocate_rmhd_device_halo!(workspace,plan;gpu_aware=config.parallel.gpu_aware)
            transport=allocate_rmhd_device_transport!(workspace;spatial_order=Simflow.rmhd_algorithm_plan(config).spatial_order)
            recovery=allocate_rmhd_device_recovery!(workspace)
            halo,(;workspace,transport,recovery)
        else
            Simflow._bind_execution_domain!(owner,Simflow.ExecutionDevice(:cpu,:host),
                Simflow.RMHDPartitionExecutionBinding(run,comm,NG,plan.owned))
            RMHDHaloExchange(plan,owner,MPI,Float64),nothing
        end
        identity=Dict("algorithm"=>Simflow.rmhd_algorithm_plan_document(config),
            "parameters"=>Dict(String(k)=>v for (k,v) in Simflow.rmhd_case_parameter_values(config)),
            "services"=>run.services.manifest,"periodic"=>collect(eff_periodic))
        local_lower=ntuple(a -> config.mesh.lower[a]+(first(plan.owned[a])-1)*spacing[a],3)
        run,exchange,identity,local_lower,gpu,boundary
    end
    partition=RMHDConfiguredPartitionRun(run,exchange,RMHDPartitionRetryControl(domain),identity,local_lower,gpu,boundary)
    restart=config.checkpoint.restart
    if restart===nothing
        if gpu===nothing
            if config.initializer=="RMHDCustom"
                _rmhd_seed_custom_partition!(run,config,exchange.plan,exchange,domain,boundary)
            else
                phase(:rmhd_configured_partition_seed) do
                    _rmhd_seed_configured_partition!(run,config,exchange.plan,boundary)
                end
            end
            Simflow.with_transport_scope!(owner;epoch=(step=0,stage=0)) do
                _exchange_rmhd_lane!(exchange,1,(run.state.U,run.state.faces...);failure_domain=domain,step=0,stage=0)
            end
            phase(:rmhd_configured_partition_recovery) do
                rmhd_stage_boundary_ghosts!(run.state,run.geometry,0,0.,:faces,boundary,run.model;
                    check_periodic=false,has_halo_exchange=true)
                run.services.initial_recovery_iterations=_rmhd_recover_stage!(run.state,run.model,run.geometry,0;
                    rtol=32eps(Float64),max_iterations=160,recovery_cells=_rmhd_boundary_recovery_cells(run.geometry,boundary))
                rmhd_stage_boundary_ghosts!(run.state,run.geometry,0,0.,:primitive,boundary,run.model;
                    check_periodic=false,has_halo_exchange=true)
                _rmhd_partition_check_divergence!(run.state,run.geometry)
                _rmhd_validate_initial_state(run.state,run.model,run.geometry,32eps(Float64))
            end
        else
            target=phase(_rmhd_dev_op(:partition_seed)) do
                rmhd_device_kernel_parameters(gpu.workspace).candidate
            end
            exchange_rmhd_device_lane!(exchange,1,(target.U,target.faces...),domain;step=0,stage=0)
            phase(_rmhd_dev_op(:partition_initial_recovery)) do
                _rmhd_device_sync_boundary!(target,rmhd_device_kernel_parameters(gpu.workspace).geometry,run.model,
                    gpu.recovery.marks,Int.(rmhd_device_kernel_parameters(gpu.workspace).layout.cells),
                    boundary,:faces;check_periodic=false,has_halo_exchange=true)
                recovery_bounds=_rmhd_boundary_recovery_bounds(run.geometry.dimensions,NG,boundary;include_ghosts=true)
                run.services.initial_recovery_iterations=recover_rmhd_device_candidate!(gpu.workspace,gpu.recovery,run.model;
                    step=0,stage=0,include_ghosts=true,recovery_bounds)
                _rmhd_device_sync_boundary!(target,rmhd_device_kernel_parameters(gpu.workspace).geometry,run.model,
                    gpu.recovery.marks,Int.(rmhd_device_kernel_parameters(gpu.workspace).layout.cells),
                    boundary,:primitive;check_periodic=false,has_halo_exchange=true)
                _rmhd_device_copy_state!(run.state,target)
                _rmhd_partition_check_divergence!(run.state,run.geometry)
            end
            gpu.workspace.state,gpu.workspace.candidate=gpu.workspace.candidate,gpu.workspace.state
        end
        run.initial_integral=_rmhd_configured_partition_integral(run,domain)
    else
        marker=abspath(joinpath(case_state.project_root,restart))
        restored=if gpu===nothing
            restore_rmhd_partition_checkpoint!(run.checkpoint,run.state,run.geometry,run.model,run.spacing,
                exchange,domain,marker;lower=config.mesh.lower,cfl=config.numerics.cfl,identity,boundary)
        else
            restore_rmhd_device_partition_checkpoint!(run.checkpoint,run.state,run.geometry,run.model,run.spacing,
                gpu.workspace,gpu.recovery,exchange,domain,marker;lower=config.mesh.lower,cfl=config.numerics.cfl,identity,boundary)
        end
        control=restored.control
        phase(:rmhd_configured_partition_restore_clock) do
            control.accepted_steps<=config.time.max_steps && control.accepted_time<=config.time.final_time ||
                throw(ArgumentError("RMHD target time or step budget precedes the checkpoint"))
        end
        run.steps=control.accepted_steps
        run.time=control.accepted_time
        run.last_dt=control.last_dt
        run.maximum_iterations=control.maximum_iterations
        integral=_rmhd_configured_partition_integral(run,domain)
        run.initial_integral=SVector{8,Float64}(control.initial_integral...,integral[6:8]...)
        run.services.source_integral=SVector{5,Float64}(control.source_integral)
        run.services.minimum_theta=control.minimum_theta
        run.services.limited_cells=control.limited_cells
        run.services.source_calls=3run.steps*length(_rmhd_entries(run,:rk_source_after))
    end
    phase(:rmhd_configured_partition_setup) do
        _rmhd_invoke_observers!(run,:setup,run.state,run.geometry,:initialized,0,run.time,run.last_dt,1.;accepted=true)
        domain.rank==0 && Simflow._write_rmhd_case_metadata!(case_state,config,run)
    end
    return partition
end

function _rmhd_configured_partition_integral(run,domain)
    local_value=_rmhd_configured_partition_local!(domain,:rmhd_partition_local_integral) do
        collect(rmhd_configured_integral(run.state,run.geometry))
    end
    return SVector{8,Float64}(_rmhd_configured_partition_reduce(domain,local_value,MPI.SUM,:rmhd_partition_integral))
end

function write_rmhd_configured_partition_checkpoint!(partition,config)
    run=partition.native
    run.checkpoint.last_published_step==run.steps && return run.checkpoint.last_published_marker
    control=(accepted_steps=run.steps,accepted_time=run.time,last_dt=run.last_dt,
        initial_integral=run.initial_integral[1:5],source_integral=run.services.source_integral,
        maximum_iterations=run.maximum_iterations,minimum_theta=run.services.minimum_theta,
        limited_cells=run.services.limited_cells)
    if partition.gpu!==nothing
        return write_rmhd_device_partition_checkpoint!(run.checkpoint,run.state,run.geometry,run.model,run.spacing,
            partition.gpu.workspace,partition.exchange,partition.retry.domain;control,lower=config.mesh.lower,
            cfl=config.numerics.cfl,identity=partition.identity,apply_hi=partition.boundary.apply_hi)
    end
    return write_rmhd_partition_checkpoint!(run.checkpoint,run.state,run.geometry,run.model,run.spacing,
        partition.exchange,partition.retry.domain;control,lower=config.mesh.lower,
        cfl=config.numerics.cfl,identity=partition.identity,apply_hi=partition.boundary.apply_hi)
end

function write_rmhd_configured_partition_fields!(case_state,partition)
    domain=partition.retry.domain
    return _rmhd_configured_partition_local!(domain,:rmhd_partition_fields) do
        directory=abspath(joinpath(case_state.project_root,case_state.config.output_directory,"rank-$(domain.rank)"))
        write_rmhd_fields!(case_state;run=partition.native,directory,lower=partition.local_lower)
    end
end

function advance_rmhd_device_partition_with_retry!(partition;dt,cfl,time,step,verify_signature::Bool=true,
    max_retries::Int=10,boundary=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,
    spatial_order::Int=2)
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    control=partition.retry
    gpu=partition.gpu
    run=partition.native
    attempt(interval,check_sig)=advance_rmhd_device_step!(gpu.workspace,gpu.transport,gpu.recovery,run.model,run.spacing;
        dt=interval,cfl,time,step,exchange=partition.exchange,domain=control.domain,verify_signature=check_sig,
        boundary,riemann,velocity_reconstruction,spatial_order)
    Simflow._require_mpi_available(control.domain,(operation=_rmhd_dev_op(:retry_step),))
    control.last_rejection=nothing
    for rejected in 0:max_retries
        domain=control.domain
        try
            result=attempt(dt,rejected==0 ? verify_signature : true)
            return merge(result,(last_dt=dt,rejected_attempts=rejected))
        catch error
            failure=domain.failure
            rejected<max_retries && domain.status===:failed && failure!==nothing &&
                failure.communication===:available || rethrow()
            flux_op=_rmhd_dev_op(:flux)
            recovery_op=_rmhd_dev_op(:recovery)
            recoverable=if failure.rank!=domain.rank
                error isa Simflow.PeerFailure && failure.operation in (flux_op,recovery_op)
            elseif failure.operation===flux_op
                error isa RMHDPartitionCFLRejected
            else
                failure.operation===recovery_op && error isa RMHDDeviceRecoveryFailure && error.stage>0 &&
                    error.diagnostic.result.status in (RelativisticHydro.RecoveryInvalidState,RelativisticHydro.RecoveryNoConvergence)
            end
            ready=recoverable && time+dt/2>time && isempty(domain.pending) &&
                isempty(Simflow.transport_ledger(partition.exchange.owner).active)
            agreed=try
                domain.adapter.minimum(Int(ready),domain.communicator)==1
            catch comm_error
                Simflow._mark_mpi_unusable!(domain,comm_error,catch_backtrace();
                    context=(operation=_rmhd_dev_op(:retry_agreement),))
                throw(error)
            end
            agreed || rethrow()
            control.last_rejection=failure
            control.domain=Simflow.MPIFailureDomain(domain.communicator;adapter=domain.adapter,
                terminate_handler=domain.terminate_handler)
            dt/=2
        end
    end
end
const advance_rmhd_cuda_partition_with_retry! = advance_rmhd_device_partition_with_retry!
const advance_rmhd_rocm_partition_with_retry! = advance_rmhd_device_partition_with_retry!

function _rmhd_partition_accepted_rate(run,domain,active_dim)
    dims=run.geometry.dimensions
    offset=CartesianIndex(NG,NG,NG)
    normals=(SVector{3,Float64}(1,0,0),SVector{3,Float64}(0,1,0),SVector{3,Float64}(0,0,1))
    if active_dim==3
        ax=zeros(Float64,3)
        for cell in CartesianIndices(dims)
            q=SVector{8,Float64}(ntuple(c -> run.state.primitive[cell+offset,c],Val(8)))
            for d in 1:3
                lo,hi=RelativisticHydro.signal_speed_bounds(run.model,q,normals[d])
                ax[d]=max(ax[d],max(-lo,hi)/run.spacing[d])
            end
        end
        return sum(_rmhd_configured_partition_reduce(domain,ax,MPI.MAX,:rmhd_partition_cfl_rate))
    end
    local_rate=0.0
    for cell in CartesianIndices(dims)
        q=SVector{8,Float64}(ntuple(c -> run.state.primitive[cell+offset,c],Val(8)))
        r=0.0
        for d in 1:active_dim
            lo,hi=RelativisticHydro.signal_speed_bounds(run.model,q,normals[d])
            r+=max(-lo,hi)/run.spacing[d]
        end
        local_rate=max(local_rate,r)
    end
    return _rmhd_configured_partition_reduce(domain,local_rate,MPI.MAX,:rmhd_partition_cfl_rate)
end

function advance_rmhd_configured_partition!(partition,config;after_accept=nothing,max_retries::Int=10)
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    run=partition.native
    boundary=partition.boundary
    riemann=config.numerics.riemann
    params=Simflow.rmhd_case_parameter_values(config)
    velocity_reconstruction=Symbol(get(params,:rmhd_velocity_reconstruction,"velocity"))
    cfl_mode=Symbol(get(params,:rmhd_cfl_mode,"wave_speed"))
    c1_dt=_rmhd_c1_dt(config,run.spacing)
    method=Simflow.rmhd_algorithm_plan(config)
    active_dim=Simflow._rmhd_dimension(config)
    source_entries=length(_rmhd_entries(run,:rk_source_after))
    source=_rmhd_source_provider(run,Ref(0))
    observe=_rmhd_stage_observer(run)
    rk_cache=partition.gpu===nothing ? RMHDStructuredStepCache(run.geometry;has_source=source!==nothing) : nothing
    final_time=Float64(config.time.final_time)
    cfl=Float64(config.numerics.cfl)
    retries=0
    session_steps=0
    while run.time<final_time && run.steps<config.time.max_steps
        remaining=final_time-run.time
        domain=partition.retry.domain
        base_dt = if cfl_mode===:light_speed
            c1_dt
        elseif partition.gpu===nothing
            rate=_rmhd_partition_accepted_rate(run,domain,active_dim)
            (!isfinite(rate) || rate<=0.0) ? c1_dt : 0.9*cfl/rate
        else
            rate=rmhd_device_accepted_wave_rate(partition.gpu.workspace,partition.gpu.transport,
                run.model,run.spacing;domain)
            (!isfinite(rate) || rate<=0.0) ? c1_dt : 0.9*cfl/rate
        end
        dt=min(base_dt,remaining)
        check_sig=session_steps==0
        outcome=if partition.gpu===nothing
            advance_rmhd_partition_step_with_retry!(run.state,run.model,run.geometry,run.spacing,
                partition.exchange,partition.retry;dt,cfl,time=run.time,step=run.steps+1,workspace=run.workspace,
                source! = source,observe! = observe,verify_signature=check_sig,rk_cache,
                max_retries,boundary,riemann,velocity_reconstruction,spatial_order=method.spatial_order)
        else
            advance_rmhd_device_partition_with_retry!(partition;dt,cfl,time=run.time,step=run.steps+1,
                verify_signature=check_sig,max_retries,boundary,riemann,velocity_reconstruction,
                spatial_order=method.spatial_order)
        end
        domain=partition.retry.domain
        if source!==nothing
            delta=_rmhd_configured_partition_reduce(domain,collect(outcome.source_exchange),MPI.SUM,:rmhd_partition_source_integral)
            run.services.source_integral+=SVector{5,Float64}(delta)
            run.services.source_calls+=3source_entries
        end
        if hasproperty(outcome,:minimum_theta)
            global_theta=_rmhd_configured_partition_reduce(domain,Float64(outcome.minimum_theta),MPI.MIN,:rmhd_partition_theta)
            global_limited=_rmhd_configured_partition_reduce(domain,Int64(outcome.limited_cells),MPI.SUM,:rmhd_partition_limited)
            run.services.minimum_theta=min(run.services.minimum_theta,global_theta)
            run.services.limited_cells+=Int(global_limited)
        end
        run.time=outcome.last_dt==remaining ? final_time : outcome.time
        run.steps+=1
        session_steps+=1
        run.last_dt=outcome.last_dt
        run.maximum_iterations=max(run.maximum_iterations,outcome.maximum_iterations)
        retries+=outcome.rejected_attempts
        if domain.rank == 0 && (run.steps == 1 || (config.time.output_interval > 0 && run.steps % config.time.output_interval == 0) ||
                run.time >= final_time || run.steps >= config.time.max_steps)
            Simflow.Printf.@printf("Step: %d Time: %.6e dt: %.6e\n",
                run.steps, run.time, run.last_dt)
            flush(stdout)
        end
        mid_output = config.write_output && config.time.output_interval > 0 &&
            run.steps % config.time.output_interval == 0 && method.supports_field_output &&
            isdefined(@__MODULE__, :write_rmhd_fields_for_config!)
        needs_host_state = !isempty(_rmhd_entries(run, :post_observe)) ||
            after_accept !== nothing || mid_output ||
            (config.checkpoint.enabled && run.steps % config.checkpoint.interval == 0)
        if partition.gpu !== nothing && needs_host_state
            _rmhd_configured_partition_local!(domain, :rmhd_partition_device_copy) do
                args = rmhd_device_kernel_parameters(partition.gpu.workspace)
                _rmhd_device_copy_state!(run.state, args.state)
                nothing
            end
        end
        if mid_output
            _rmhd_configured_partition_local!(domain,:rmhd_partition_mid_fields) do
                dir=_rmhd_output_directory(config,"rank-$(domain.rank)")
                write_rmhd_fields_for_config!(config;run,directory=dir,lower=partition.local_lower)
            end
        end
        _rmhd_configured_partition_local!(domain,:rmhd_partition_post_observe) do
            _rmhd_invoke_observers!(run,:post_observe,run.state,run.geometry,:accepted_step,0,run.time,run.last_dt,1.;accepted=true)
        end
        after_accept===nothing || _rmhd_configured_partition_local!(domain,:rmhd_partition_after_accept) do
            after_accept(run)
        end
        config.checkpoint.enabled && run.steps%config.checkpoint.interval==0 &&
            write_rmhd_configured_partition_checkpoint!(partition,config)
    end
    domain=partition.retry.domain
    diagnostics=_rmhd_configured_partition_local!(domain,:rmhd_partition_diagnostics) do
        if partition.gpu!==nothing
            args=rmhd_device_kernel_parameters(partition.gpu.workspace)
            _rmhd_device_copy_state!(run.state,args.state)
        end
        rmhd_configured_diagnostics(run;local_lower=partition.local_lower)
    end
    max_values=_rmhd_configured_partition_reduce(domain,[diagnostics.maximum_divergence,diagnostics.maximum_speed_squared],
        MPI.MAX,:rmhd_partition_max_diagnostics)
    min_values=_rmhd_configured_partition_reduce(domain,[diagnostics.minimum_density,diagnostics.minimum_pressure],
        MPI.MIN,:rmhd_partition_min_diagnostics)
    global_max_iters=_rmhd_configured_partition_reduce(domain,Int64(run.maximum_iterations),MPI.MAX,:rmhd_partition_max_iters)
    run.maximum_iterations=Int(global_max_iters)
    conserved=_rmhd_configured_partition_integral(run,domain)[1:5]
    change=conserved-run.initial_integral[1:5]
    diagnostics=(;maximum_divergence=max_values[1],maximum_speed_squared=max_values[2],minimum_density=min_values[1],
        minimum_pressure=min_values[2],integral=conserved,initial_integral=run.initial_integral[1:5],
        conservation_error=change,budget_residual=change-run.services.source_integral,source_exchange=run.services.source_integral,
        accepted_source_provider_calls=run.services.source_calls,rejected_attempts=retries,
        maximum_iterations=Int(global_max_iters),minimum_reconstruction_theta=run.services.minimum_theta,
        limited_reconstruction_cells=run.services.limited_cells)
    outcome=Simflow.run_outcome(;accepted_time=run.time,accepted_steps=run.steps,last_dt=run.last_dt,
        final_time,max_steps=config.time.max_steps)
    return Simflow.with_run_outcome((blocks=[run.state],time=run.time,steps=run.steps,
        completed=run.time>=final_time || run.steps>=config.time.max_steps,reached_final_time=run.time>=final_time,
        diagnostics,run_state=run),outcome)
end
