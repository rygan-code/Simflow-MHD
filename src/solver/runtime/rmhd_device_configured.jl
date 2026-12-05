struct RMHDDeviceConfiguredRun{H,W,T,R}
    host::H
    workspace::W
    transport::T
    recovery::R
end
const RMHDCUDAConfiguredRun = RMHDDeviceConfiguredRun
const RMHDROCmConfiguredRun = RMHDDeviceConfiguredRun

function initialize_rmhd_device_configured!(state,config)
    @static if isdefined(@__MODULE__, :_RMHD_OUTPUT_ROOT)
        _RMHD_OUTPUT_ROOT[] = state.project_root
    end
    restart=config.checkpoint.restart
    host=restart===nothing ? initialize_rmhd_configured_state(config) : allocate_rmhd_configured_state(config)
    host.checkpoint=_new_rmhd_checkpoint_owner(config,state.snapshot)
    layout=Simflow.RMHDDeviceLayout(Val(Simflow._rmhd_dimension(config)),host.geometry.dimensions;
        ghost=NG,tangential_halo=STRUCTURED_FLUX_TANGENTIAL_HALO)
    workspace=allocate_rmhd_device_workspace!(state.lifecycle,layout,host.state,host.geometry;communicator=MPI.COMM_WORLD)
    transport=allocate_rmhd_device_transport!(workspace;spatial_order=Simflow.rmhd_algorithm_plan(config).spatial_order)
    recovery=allocate_rmhd_device_recovery!(workspace)
    boundary=rmhd_boundary_spec(config,FT)
    if restart===nothing
        host.services.initial_recovery_iterations=initialize_rmhd_device_authority!(workspace,recovery,host.model;boundary)
    else
        _restore_rmhd_device_configured!(state,host,workspace,recovery,abspath(joinpath(state.project_root,restart)))
    end
    Simflow._write_rmhd_case_metadata!(state,config,host)
    return RMHDDeviceConfiguredRun(host,workspace,transport,recovery)
end
const initialize_rmhd_cuda_configured! = initialize_rmhd_device_configured!
const initialize_rmhd_rocm_configured! = initialize_rmhd_device_configured!

function _restore_rmhd_device_configured!(case_state,host,workspace,recovery,marker)
    boundary=rmhd_boundary_spec(case_state.config,FT)
    function rebuild(run,payloads,step)
        detached=_rmhd_snapshot_candidate_authority(run,payloads;periodic=boundary.periodic)
        args=rmhd_device_kernel_parameters(workspace)
        copyto!(args.candidate.U,detached.U)
        foreach(copyto!,args.candidate.faces,detached.faces)
        _rmhd_device_sync_boundary!(args.candidate,args.geometry,run.model,recovery.marks,
            Int.(args.layout.cells),boundary,:faces;check_periodic=true)
        recovery_bounds=_rmhd_boundary_recovery_bounds(Int.(args.layout.cells),Int(args.layout.ghost),boundary;include_ghosts=true)
        iterations=recover_rmhd_device_candidate!(workspace,recovery,run.model;step,stage=0,include_ghosts=true,
            recovery_bounds,rtol=_rmhd_snapshot_rtol(),max_iterations=_RMHD_SNAPSHOT_RECOVERY_ITERATIONS)
        _rmhd_device_sync_boundary!(args.candidate,args.geometry,run.model,recovery.marks,
            Int.(args.layout.cells),boundary,:primitive;check_periodic=false)
        _rmhd_device_copy_state!(detached,args.candidate)
        return (;state=detached,recovery_iterations=iterations)
    end
    function publish!(destination,source)
        _rmhd_copy_stage!(destination,source)
        workspace.state,workspace.candidate=workspace.candidate,workspace.state
        return nothing
    end
    return _restore_rmhd_checkpoint!(case_state,marker,host,rebuild,publish!)
end
const _restore_rmhd_cuda_configured! = _restore_rmhd_device_configured!
const _restore_rmhd_rocm_configured! = _restore_rmhd_device_configured!

function write_rmhd_device_configured_checkpoint!(case_state)
    run=case_state.run_state
    host=run.host
    host.checkpoint.last_published_step==host.steps && return host.checkpoint.last_published_marker
    args=rmhd_device_kernel_parameters(run.workspace)
    _rmhd_device_copy_state!(host.state,args.state)
    return write_rmhd_checkpoint!(case_state;run=host)
end
const write_rmhd_cuda_configured_checkpoint! = write_rmhd_device_configured_checkpoint!
const write_rmhd_rocm_configured_checkpoint! = write_rmhd_device_configured_checkpoint!

function advance_rmhd_device_configured!(run,config;after_accept=nothing,checkpoint_writer=nothing,max_retries::Int=10)
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    host=run.host
    T=typeof(host.time)
    final_time=T(config.time.final_time)
    cfl=T(config.numerics.cfl)
    boundary=rmhd_boundary_spec(config,T)
    riemann=config.numerics.riemann
    params=Simflow.rmhd_case_parameter_values(config)
    velocity_reconstruction=Symbol(get(params,:rmhd_velocity_reconstruction,"velocity"))
    cfl_mode=Symbol(get(params,:rmhd_cfl_mode,"wave_speed"))
    c1_dt=_rmhd_c1_dt(config,host.spacing)
    method=Simflow.rmhd_algorithm_plan(config)
    retries=0
    while host.time<final_time && host.steps<config.time.max_steps
        remaining=final_time-host.time
        base_dt = if cfl_mode===:light_speed
            c1_dt
        else
            rate=rmhd_device_accepted_wave_rate(run.workspace,run.transport,host.model,host.spacing)
            (!isfinite(rate) || rate<=zero(T)) ? c1_dt : T(0.9)*cfl/rate
        end
        dt=min(base_dt,remaining)
        result=advance_rmhd_device_step_with_retry!(run.workspace,run.transport,run.recovery,host.model,host.spacing;
            dt,cfl,time=host.time,step=host.steps+1,max_retries,boundary,riemann,velocity_reconstruction,
            spatial_order=method.spatial_order)
        host.time=result.last_dt==remaining ? final_time : result.time
        host.last_dt=result.last_dt
        host.steps+=1
        host.maximum_iterations=max(host.maximum_iterations,result.maximum_iterations)
        retries+=result.rejected_attempts
        if host.services!==nothing && hasproperty(result,:minimum_theta)
            host.services.minimum_theta=min(host.services.minimum_theta,result.minimum_theta)
            host.services.limited_cells+=result.limited_cells
        end
        if host.steps == 1 || (config.time.output_interval > 0 && host.steps % config.time.output_interval == 0) ||
                host.time >= final_time || host.steps >= config.time.max_steps
            Simflow.Printf.@printf("Step: %d Time: %.6e dt: %.6e\n",
                host.steps, host.time, host.last_dt)
            flush(stdout)
        end
        mid_output = config.write_output && config.time.output_interval > 0 &&
            host.steps % config.time.output_interval == 0 && method.supports_field_output &&
            isdefined(@__MODULE__, :write_rmhd_fields_for_config!)
        if after_accept!==nothing || mid_output
            args=rmhd_device_kernel_parameters(run.workspace)
            _rmhd_device_copy_state!(host.state,args.state)
            mid_output && write_rmhd_fields_for_config!(config;run=host,directory=_rmhd_output_directory(config))
            after_accept!==nothing && after_accept(host)
        end
        checkpoint_writer!==nothing && config.checkpoint.enabled &&
            host.steps % config.checkpoint.interval==0 && checkpoint_writer()
    end
    args=rmhd_device_kernel_parameters(run.workspace)
    _rmhd_device_copy_state!(host.state,args.state)
    diagnostics=merge(rmhd_configured_diagnostics(host),(rejected_attempts=retries,))
    outcome=Simflow.run_outcome(;accepted_time=host.time,accepted_steps=host.steps,last_dt=host.last_dt,
        final_time,max_steps=config.time.max_steps)
    return Simflow.with_run_outcome((blocks=[host.state],time=host.time,steps=host.steps,
        completed=host.time>=final_time || host.steps>=config.time.max_steps,reached_final_time=host.time>=final_time,
        diagnostics,run_state=host),outcome)
end
const advance_rmhd_cuda_configured! = advance_rmhd_device_configured!
const advance_rmhd_rocm_configured! = advance_rmhd_device_configured!
