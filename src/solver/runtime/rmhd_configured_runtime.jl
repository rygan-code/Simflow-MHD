function _rmhd_configured_wave(config,model)
    dimension=Simflow._rmhd_dimension(config)
    @static if @isdefined(rmhd_volume_wave)
        dimension==3 && return rmhd_volume_wave(config,model)
    end
    @static if @isdefined(rmhd_planar_wave)
        dimension==2 && return rmhd_planar_wave(config,model)
    end
    return rmhd_periodic_wave(config,model)
end

function _rmhd_c1_dt(config,spacing)
    dimension=Simflow._rmhd_dimension(config)
    cfl=eltype(spacing)(config.numerics.cfl)
    dimension==1 && return cfl*spacing[1]
    dimension==2 && return cfl/(inv(spacing[1])+inv(spacing[2]))
    return cfl/sum(inv,spacing)
end

function _rmhd_accepted_wave_rate(state::RMHDStructuredStageState{T},model::RelativisticHydro.GammaLawRMHD{T},
    geometry::RMHDStructuredStageGeometry{T},spacing::NTuple{3,T},dimension::Int) where {T}
    dims=geometry.dimensions
    offset=CartesianIndex(NG,NG,NG)
    normals=(SVector{3,T}(1,0,0),SVector{3,T}(0,1,0),SVector{3,T}(0,0,1))
    if dimension==3
        ax=MVector{3,T}(zero(T),zero(T),zero(T))
        for cell in CartesianIndices(dims)
            idx=cell+offset
            q=SVector{8,T}(ntuple(c -> state.primitive[idx,c],Val(8)))
            for d in 1:3
                lo,hi=RelativisticHydro.signal_speed_bounds(model,q,normals[d])
                ax[d]=max(ax[d],max(-lo,hi)/spacing[d])
            end
        end
        return ax[1]+ax[2]+ax[3]
    end
    rate=zero(T)
    for cell in CartesianIndices(dims)
        idx=cell+offset
        q=SVector{8,T}(ntuple(c -> state.primitive[idx,c],Val(8)))
        r=zero(T)
        for d in 1:dimension
            lo,hi=RelativisticHydro.signal_speed_bounds(model,q,normals[d])
            r+=max(-lo,hi)/spacing[d]
        end
        rate=max(rate,r)
    end
    return rate
end

function _rmhd_configured_dt(config,spacing,run=nothing)
    c1_dt=_rmhd_c1_dt(config,spacing)
    run===nothing && return c1_dt
    params=Simflow.rmhd_case_parameter_values(config)
    mode=get(params,:rmhd_cfl_mode,"wave_speed")
    mode=="light_speed" && return c1_dt
    T=eltype(spacing)
    dimension=Simflow._rmhd_dimension(config)
    rate=_rmhd_accepted_wave_rate(run.state,run.model,run.geometry,spacing,dimension)
    (!isfinite(rate) || rate<=zero(T)) && return c1_dt
    return T(0.9)*T(config.numerics.cfl)/rate
end

function validate_rmhd_runtime_config(config)
    model=RelativisticHydro.IdealMagnetofluid(RelativisticHydro.GammaLawEOS(FT(config.physics.gamma)))
    wave=_rmhd_configured_wave(config,model)
    spacing=rmhd_cartesian_spacing(config,FT)
    final_time=FT(config.time.final_time)
    c1_dt=_rmhd_c1_dt(config,spacing)
    isfinite(final_time) && (config.time.final_time==0 || final_time>0) &&
        isfinite(c1_dt) && c1_dt>0 ||
        throw(ArgumentError("RMHD time configuration is not representable in the selected precision"))
    line=_rmhd_base_wave(wave)
    @static if @isdefined(RMHDPlanarWave)
        if line.kind in (:blast,:rotor,:orszag_tang) && isdefined(@__MODULE__,:rmhd_wave_primitive) && wave isa RMHDPlanarWave
            samples=Tuple(rmhd_wave_primitive(wave,wave.origin+FT(fraction)*wave.lengths,zero(FT)) for fraction in (0.1,0.5,0.85))
            for primitive in samples
                conservative=RelativisticHydro.primitive_to_conservative(model,primitive)
                all(isfinite,conservative) || throw(ArgumentError("nonfinite RMHD initial conservative state"))
            end
            return nothing
        end
    end
    @static if @isdefined(RMHDVolumeWave)
        if isdefined(@__MODULE__,:_rmhd_volume_primitive) && wave isa RMHDVolumeWave && line.kind in (:blast,:rotor,:orszag_tang)
            samples=Tuple(_rmhd_volume_primitive(wave,wave.origin+FT(fraction)*wave.lengths) for fraction in (0.1,0.5,0.85))
            for primitive in samples
                conservative=RelativisticHydro.primitive_to_conservative(model,primitive)
                all(isfinite,conservative) || throw(ArgumentError("nonfinite RMHD initial conservative state"))
            end
            return nothing
        end
    end
    samples=line.kind===:riemann ? (line.left,line.right) :
        Tuple(rmhd_wave_primitive(line,line.lower+FT(fraction)*line.length,zero(FT)) for fraction in (0,.25,.75))
    for primitive in samples
        conservative=RelativisticHydro.primitive_to_conservative(model,primitive)
        all(isfinite,conservative) || throw(ArgumentError("nonfinite RMHD initial conservative state"))
    end
    return nothing
end

function rmhd_configured_integral(state::RMHDStructuredStageState{T},geometry) where {T}
    integral=zero(SVector{8,T})
    for cell in CartesianIndices(geometry.dimensions)
        index=cell+CartesianIndex(NG,NG,NG)
        magnetic=_rmhd_stage_cell_magnetic(state,geometry,index)
        integral+=SVector{8,T}(ntuple(component -> component<=5 ?
            state.U[index,component] : magnetic[component-5],8))/geometry.inverse_volume[index]
    end
    return integral
end

"""Allocate an independent target without installing initial U, primitive or faces."""
function allocate_rmhd_configured_state(config)
    model=RelativisticHydro.IdealMagnetofluid(RelativisticHydro.GammaLawEOS(FT(config.physics.gamma)))
    wave=_rmhd_configured_wave(config,model)
    geometry=rmhd_cartesian_stage_geometry(config,FT)
    spacing=rmhd_cartesian_spacing(config,FT)
    state=RMHDStructuredStageState(geometry)
    run=RMHDConfiguredRunState(model,wave,geometry,state,RMHDStageWorkspace(state),spacing,
        zero(SVector{8,FT}),zero(FT),0,0)
    run.services=_new_rmhd_services(config,FT)
    return run
end

function initialize_rmhd_configured_state(config)
    run=allocate_rmhd_configured_state(config)
    boundary=rmhd_boundary_spec(config,FT)
    if config.initializer=="RMHDCustom" && run.services!==nothing
        return _rmhd_initialize_second_order!(run,config)
    end
    @static if @isdefined(RMHDVolumeWave)
        run.wave isa RMHDVolumeWave && return _rmhd_initialize_volume!(run;boundary)
    end
    @static if @isdefined(RMHDPlanarWave)
        run.wave isa RMHDPlanarWave && return _rmhd_initialize_planar!(run;boundary)
    end
    run.services===nothing || return _rmhd_initialize_second_order!(run,config)
    model,wave,geometry,state,spacing=run.model,run.wave,run.geometry,run.state,run.spacing
    for cell in CartesianIndices(geometry.dimensions)
        index=cell+CartesianIndex(NG,NG,NG)
        coordinate=wave.lower+(FT(cell[1])-FT(0.5))*spacing[1]
        primitive=rmhd_wave_primitive(wave,coordinate,zero(FT))
        conservative=RelativisticHydro.primitive_to_conservative(model,primitive)
        state.primitive[index,:] .= primitive
        state.U[index,:] .= conservative[1:5]
    end
    for axis in 1:3, face in CartesianIndices(_rmhd_stage_face_dimensions(geometry.dimensions,axis))
        padded=face+CartesianIndex(NG,NG,NG)
        src_i = (!boundary.periodic[1] && axis==1 && face[1]==geometry.dimensions[1]+1) ?
            NG+geometry.dimensions[1] : NG+mod1(face[1],geometry.dimensions[1])
        source=CartesianIndex(src_i,1+NG,1+NG)
        state.faces[axis][padded]=geometry.metrics[4(axis-1)+1][padded]*state.primitive[source,axis+5]
    end
    rmhd_stage_boundary_ghosts!(state,geometry,0,zero(FT),:faces,boundary,model)
    rmhd_stage_boundary_ghosts!(state,geometry,0,zero(FT),:primitive,boundary,model)
    _rmhd_validate_initial_state(state,model,geometry,FT(32)*eps(FT))
    # Retain the original initialized workspace seed. Restore instead keeps its
    # allocated scratch independent; the first actual step overwrites both.
    _rmhd_copy_stage!(run.workspace.base,state)
    _rmhd_copy_stage!(run.workspace.candidate,state)
    run.initial_integral=rmhd_configured_integral(state,geometry)
    return run
end

function rmhd_configured_diagnostics(run_state::RMHDConfiguredRunState{T};
                                     local_lower=nothing) where {T}
    state,geometry=run_state.state,run_state.geometry
    error=zero(SVector{8,T})
    maximum_divergence=zero(T)
    minimum_density=T(Inf)
    minimum_pressure=T(Inf)
    maximum_speed_squared=zero(T)
    line=run_state.wave isa RMHDPeriodicWave
    analytic=line && run_state.wave.kind in (:alfven,:contact)
    base_lower=analytic ? (local_lower===nothing ? run_state.wave.lower : T(local_lower[1])) : zero(T)
    for cell in CartesianIndices(geometry.dimensions)
        index=cell+CartesianIndex(NG,NG,NG)
        primitive=SVector{8,T}(ntuple(component -> state.primitive[index,component],8))
        if analytic
            coordinate=base_lower+(T(cell[1])-T(0.5))*run_state.spacing[1]
            error+=abs.(primitive-rmhd_wave_primitive(run_state.wave,coordinate,run_state.time))
        end
        divergence=sum(state.faces[axis][index+CartesianIndex(ntuple(direction -> direction==axis ? 1 : 0,3))]-
            state.faces[axis][index] for axis in 1:3)*geometry.inverse_volume[index]
        maximum_divergence=max(maximum_divergence,abs(divergence))
        minimum_density=min(minimum_density,primitive[1])
        minimum_pressure=min(minimum_pressure,primitive[5])
        maximum_speed_squared=max(maximum_speed_squared,sum(abs2,primitive[2:4]))
    end
    integral=rmhd_configured_integral(state,geometry)
    result=(;l1_primitive=error/prod(geometry.dimensions),maximum_divergence,minimum_density,
        minimum_pressure,maximum_speed_squared,integral,initial_integral=run_state.initial_integral,
        conservation_error=integral-run_state.initial_integral,maximum_iterations=run_state.maximum_iterations)
    run_state.services===nothing && return result
    service=run_state.services;source=SVector{8,T}(ntuple(c->c<=5 ? service.source_integral[c] : zero(T),8))
    return merge(result,(l1_primitive=analytic ? result.l1_primitive : nothing,
        analytic_reference=analytic ? :primitive_point_comparison_only : :unavailable,
        source_exchange=service.source_integral,budget_residual=result.conservation_error-source,
        minimum_reconstruction_theta=service.minimum_theta,
        limited_reconstruction_cells=service.limited_cells,accepted_source_provider_calls=service.source_calls,
        initial_recovery_iterations=service.initial_recovery_iterations))
end

function advance_rmhd_configured_state!(run_state::RMHDConfiguredRunState{T},config;
                                        after_accept=nothing,max_retries::Int=10) where {T}
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    method=Simflow.rmhd_algorithm_plan(config)
    dimension=_rmhd_wave_dimension(run_state.wave)
    boundary=rmhd_boundary_spec(config,T)
    riemann=config.numerics.riemann
    params=Simflow.rmhd_case_parameter_values(config)
    velocity_reconstruction=Symbol(get(params,:rmhd_velocity_reconstruction,"velocity"))
    cfl=T(config.numerics.cfl)
    service=run_state.services
    stats=(minimum=Ref(one(T)),limited=Ref(0),source_calls=Ref(0),max_rate=Ref(zero(T)))
    sync_1d=(cand,geom,stage,t,phase) -> rmhd_stage_boundary_ghosts!(cand,geom,stage,t,phase,boundary,run_state.model)
    recovery_1d=_rmhd_boundary_recovery_cells(run_state.geometry,boundary)
    source=service===nothing ? nothing : _rmhd_source_provider(run_state,stats.source_calls)
    observe=service===nothing ? nothing : _rmhd_stage_observer(run_state)
    rk_cache=RMHDStructuredStepCache(run_state.geometry;has_source=source!==nothing)
    final_time=T(config.time.final_time)
    retries=0
    while run_state.time<final_time && run_state.steps<config.time.max_steps
        remaining=final_time-run_state.time
        dt=min(_rmhd_configured_dt(config,run_state.spacing,run_state),remaining)
        step=nothing
        accepted_attempts=0
        for rejected in 0:max_retries
            stats.minimum[]=one(T);stats.limited[]=0;stats.source_calls[]=0;stats.max_rate[]=zero(T)
            controls=(;dt,time=run_state.time,step=run_state.steps+1,workspace=run_state.workspace,
                source! = source,observe! = observe,rk_cache)
            try
                step=if dimension==3
                    advance_rmhd_volume_step!(run_state.state,run_state.model,run_state.geometry,run_state.spacing;
                        controls...,cfl,boundary,riemann,velocity_reconstruction,stats,spatial_order=method.spatial_order)
                elseif dimension==2
                    advance_rmhd_planar_step!(run_state.state,run_state.model,run_state.geometry,run_state.spacing;
                        controls...,cfl,boundary,riemann,velocity_reconstruction,stats,spatial_order=method.spatial_order)
                else
                    producer_1d=(transport,state,stage,time)->begin
                        summary=rmhd_periodic_transport!(transport,state,run_state.model,run_state.geometry,run_state.spacing;
                            spatial_order=method.spatial_order,boundary,riemann,velocity_reconstruction,stats)
                        rate = summary===nothing ? stats.max_rate[] : summary.max_rate
                        dt*rate<=cfl*(one(T)+T(64)*eps(T)) || throw(RMHDPartitionCFLRejected(stage,rate,dt,cfl))
                        if summary!==nothing
                            stats.minimum[]=min(stats.minimum[],summary.minimum_theta);stats.limited[]+=summary.limited_cells
                        end
                        nothing
                    end
                    advance_rmhd_structured_rk3!(run_state.state,run_state.model,run_state.geometry,producer_1d;
                        controls...,synchronize! = sync_1d,recovery_cells=recovery_1d)
                end
                accepted_attempts=rejected
                break
            catch error
                recoverable=isdefined(@__MODULE__, :RMHDStageRecoveryFailure) &&
                    error isa RMHDStageRecoveryFailure && error.stage>0 &&
                    error.recovery.status in (RelativisticHydro.RecoveryInvalidState,RelativisticHydro.RecoveryNoConvergence)
                cfl_rejected=isdefined(@__MODULE__, :RMHDPartitionCFLRejected) && error isa RMHDPartitionCFLRejected
                (cfl_rejected || recoverable) && rejected<max_retries && run_state.time+dt/2>run_state.time || rethrow()
                dt/=2
            end
        end
        retries+=accepted_attempts
        run_state.time=dt==final_time-run_state.time ? final_time : step.time
        run_state.steps+=1
        run_state.maximum_iterations=max(run_state.maximum_iterations,step.maximum_iterations)
        run_state.last_dt=dt
        at_interval = run_state.steps == 1 || (config.time.output_interval > 0 && run_state.steps % config.time.output_interval == 0) ||
            run_state.time >= final_time || run_state.steps >= config.time.max_steps
        if at_interval
            Simflow.Printf.@printf("Step: %d Time: %.6e dt: %.6e\n",
                run_state.steps, run_state.time, run_state.last_dt)
            flush(stdout)
        end
        if config.write_output && config.time.output_interval > 0 && run_state.steps % config.time.output_interval == 0 &&
                method.supports_field_output && isdefined(@__MODULE__, :write_rmhd_fields_for_config!)
            write_rmhd_fields_for_config!(config;run=run_state,directory=_rmhd_output_directory(config))
        end
        if service!==nothing
            source===nothing || (service.source_integral+=step.source_exchange)
            service.minimum_theta=min(service.minimum_theta,stats.minimum[])
            service.limited_cells+=stats.limited[];service.source_calls+=stats.source_calls[]
            _rmhd_invoke_observers!(run_state,:post_observe,run_state.state,run_state.geometry,
                :accepted_step,0,run_state.time,dt,one(T);accepted=true)
        end
        # The numerical step and all persistent controls are accepted before
        # publication. I/O failure does not roll back this accepted epoch.
        after_accept===nothing || after_accept(run_state)
    end
    outcome=Simflow.run_outcome(;accepted_time=run_state.time,accepted_steps=run_state.steps,
        last_dt=run_state.last_dt,final_time=final_time,max_steps=config.time.max_steps)
    return Simflow.with_run_outcome((blocks=[run_state.state],time=run_state.time,steps=run_state.steps,
        completed=run_state.time>=final_time || run_state.steps>=config.time.max_steps,
        reached_final_time=run_state.time>=final_time,
        diagnostics=merge(rmhd_configured_diagnostics(run_state),(rejected_attempts=retries,)),
        run_state=run_state),outcome)
end
