if !@isdefined(RMHDPartitionCFLRejected)
    struct RMHDPartitionCFLRejected{T} <: Exception
        stage::Int
        rate::T
        dt::T
        cfl::T
    end
    function Base.showerror(io::IO,error::RMHDPartitionCFLRejected)
        print(io,"partitioned RMHD stage ",error.stage," wave rate exceeds the CFL limit: dt*rate=",
            error.dt*error.rate," cfl=",error.cfl)
    end
end

"""Advance one common periodic CPU step, keeping accepted arrays private until rank agreement.

The borrowed failure domain must match the halo communicator. The caller owns
the fail-stop handler for an unusable communicator. Source and observer hooks
are synchronous, purely local borrowers of trial state.
"""
function advance_rmhd_partition_step!(state::RMHDStructuredStageState{T},model,
    geometry::RMHDStructuredStageGeometry{T},spacing::NTuple{3,T},exchange::RMHDHaloExchange{T},
    domain::Simflow.MPIFailureDomain;dt::T,cfl::T,time::T=zero(T),step::Integer=1,
    workspace::Union{Nothing,RMHDStageWorkspace{T}}=nothing,source! = nothing,observe! = nothing,
    verify_signature::Bool=true,rk_cache=nothing,boundary=nothing,
    riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,spatial_order::Int=2) where {T}
    domain.communicator===exchange.plan.communicator || throw(ArgumentError("RMHD failure and halo communicators differ"))
    local_phase(f,operation,stage;validate_boundary::Bool=false)=Simflow._mpi_local_agreement!(f,domain;
        context=(;operation,stage,step),validate_boundary)
    work=local_phase(:rmhd_partition_preflight,0;validate_boundary=verify_signature) do
        domain.size==1 || domain.terminate_handler!==nothing ||
            throw(ArgumentError("distributed RMHD requires a process-owner fail-stop handler"))
        exchange.plan.rank==domain.rank && Simflow._rmhd_partition_size(exchange.plan.partition)==domain.size ||
            throw(ArgumentError("RMHD partition and failure domain disagree"))
        cells=exchange.plan.partition.cells
        all(>=(2),cells[1:Simflow._rmhd_dimension(cells)]) && geometry.dimensions==map(length,exchange.plan.owned) ||
            throw(ArgumentError("invalid RMHD partition geometry"))
        zero(T)<cfl<=T(.5) && all(d -> isfinite(d) && d>0,spacing) ||
            throw(ArgumentError("invalid RMHD partition CFL or spacing"))
        Simflow.assert_transport_owner_reusable!(exchange.owner;context=:rmhd_partition_step)
        isempty(Simflow.transport_ledger(exchange.owner).active) ||
            throw(ArgumentError("RMHD partition step requires quiescent transport"))
        workspace===nothing ? RMHDStageWorkspace(state) : workspace
    end
    if verify_signature
        signature=(;step,time,dt,cfl,spacing,cells=exchange.plan.partition.cells,
            topology=Simflow._rmhd_partition_topology(exchange.plan.partition),tag_base=exchange.tag_base,source=source! !== nothing,
            observer=observe! !== nothing,gamma=model.eos.gamma,precision=string(T),
            riemann,velocity_reconstruction,spatial_order)
        canonical=try
            domain.adapter.broadcast(domain.rank==0 ? signature : nothing,0,domain.communicator)
        catch error
            Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();context=(operation=:rmhd_partition_signature,step,stage=0))
            rethrow()
        end
        local_phase(:rmhd_partition_signature,0) do
            isequal(signature,canonical) || throw(ArgumentError("RMHD ranks disagree on the step signature"))
        end
    end
    dimension=Val(Simflow._rmhd_dimension(exchange.plan.partition.cells))
    recovery_cells = boundary === nothing ?
        CartesianIndices(map(n -> (1-NG):(n+NG),geometry.dimensions)) :
        _rmhd_boundary_recovery_cells(geometry,boundary)
    function synchronize!(candidate,local_geometry,stage,at_time,phase)
        if phase===:faces
            Simflow.with_transport_scope!(exchange.owner;epoch=(;step,stage)) do
                _exchange_rmhd_lane!(exchange,1,(candidate.U,candidate.faces...);failure_domain=domain,step,stage,validate_boundary=false)
            end
            if boundary!==nothing
                rmhd_stage_boundary_ghosts!(candidate,local_geometry,stage,at_time,:faces,boundary,model;
                    check_periodic=false,has_halo_exchange=true)
            end
        elseif stage==0
            local_phase(:rmhd_partition_initial_recovery,stage) do
                _rmhd_recover_stage!(candidate,model,local_geometry,stage;
                    rtol=T(32)*eps(T),max_iterations=160,recovery_cells)
            end
            if boundary!==nothing
                rmhd_stage_boundary_ghosts!(candidate,local_geometry,stage,at_time,:primitive,boundary,model;
                    check_periodic=false,has_halo_exchange=true)
            end
        elseif boundary!==nothing
            rmhd_stage_boundary_ghosts!(candidate,local_geometry,stage,at_time,:primitive,boundary,model;
                check_periodic=false,has_halo_exchange=true)
        end
        return nothing
    end
    stats = (minimum=Ref(one(T)),limited=Ref(0))
    function produce!(transport,stage_state,stage,at_time)
        axis_rates=local_phase(:rmhd_partition_owned_transport,stage) do
            rates=_rmhd_partition_owned_transport_rates!(transport,stage_state,model,geometry,spacing,dimension;
                boundary,stats,riemann,velocity_reconstruction,spatial_order)
            all(isfinite,rates) || throw(ArgumentError("nonfinite RMHD partition transport rate"))
            return rates
        end
        if dimension === Val(3)
            global_rates=try
                domain.adapter.maximum(T[axis_rates[1],axis_rates[2],axis_rates[3]],domain.communicator)
            catch error
                Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();
                    context=(operation=:rmhd_partition_owned_transport,step,stage))
                rethrow()
            end
            rate=global_rates[1]+global_rates[2]+global_rates[3]
            if !(dt*rate<=cfl*(one(T)+T(64)*eps(T)))
                local_phase(:rmhd_partition_owned_transport,stage) do
                    throw(RMHDPartitionCFLRejected(stage,rate,dt,cfl))
                end
            end
        else
            global_rates=try
                domain.adapter.maximum(T[only(axis_rates)],domain.communicator)
            catch error
                Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();
                    context=(operation=:rmhd_partition_owned_transport,step,stage))
                rethrow()
            end
            rate=global_rates[1]
            if !(dt*rate<=cfl*(one(T)+T(64)*eps(T)))
                local_phase(:rmhd_partition_owned_transport,stage) do
                    throw(RMHDPartitionCFLRejected(stage,rate,dt,cfl))
                end
            end
        end
        fields=(nothing,nothing,nothing,nothing,transport.fluxes...,transport.edges...)
        Simflow.with_transport_scope!(exchange.owner;epoch=(;step,stage)) do
            _exchange_rmhd_lane!(exchange,2,fields;failure_domain=domain,step,stage,validate_boundary=false)
            _exchange_rmhd_lane!(exchange,3,fields;failure_domain=domain,step,stage,validate_boundary=false)
        end
        return nothing
    end
    step_res = advance_rmhd_structured_rk3!(state,model,geometry,produce!;dt,time,step,workspace=work,
        source!,observe!,synchronize!,commit_at_end=true,local_agreement=local_phase,recovery_cells,rk_cache)
    return merge(step_res,(minimum_theta=stats.minimum[],limited_cells=stats.limited[]))
end

mutable struct RMHDPartitionRetryControl{D}
    domain::D
    last_rejection::Union{Nothing,Simflow.FailureEnvelope}
end
RMHDPartitionRetryControl(domain::Simflow.MPIFailureDomain)=RMHDPartitionRetryControl(domain,nothing)

function _rmhd_partition_can_retry(error,domain,exchange,time,dt)
    failure=domain.failure
    # A completed P5 agreement leaves a closed attempt domain but a usable
    # communicator. Unknown MPI never enters another collective here.
    domain.status===:failed && failure!==nothing && failure.communication===:available || return false
    local_retry = if error isa Simflow.PeerFailure && failure.rank!=domain.rank
        failure.operation in (:rmhd_partition_owned_transport,:rmhd_stage_recovery)
    elseif failure.operation===:rmhd_partition_owned_transport
        error isa RMHDPartitionCFLRejected
    elseif failure.operation===:rmhd_stage_recovery
        error isa RMHDStageRecoveryFailure && error.stage>0 &&
            error.recovery.status in (RelativisticHydro.RecoveryInvalidState,RelativisticHydro.RecoveryNoConvergence)
    else
        false
    end
    safe=local_retry && isempty(domain.pending) && isempty(Simflow.transport_ledger(exchange.owner).active) && time+dt/2>time
    try
        return domain.adapter.minimum(Int(safe),domain.communicator)==1
    catch failure
        Simflow._mark_mpi_unusable!(domain,failure,catch_backtrace();context=(operation=:rmhd_retry_agreement,))
        throw(error)
    end
end

"""Allow bounded common half-step retries for confirmed CFL or strict recovery rejections."""
function advance_rmhd_partition_step_with_retry!(state::RMHDStructuredStageState{T},model,
    geometry,spacing::NTuple{3,T},exchange::RMHDHaloExchange{T},control::RMHDPartitionRetryControl;
    dt::T,time::T=zero(T),verify_signature::Bool=true,max_retries::Int=10,rk_cache=nothing,kwargs...) where {T}
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    Simflow._require_mpi_available(control.domain,(operation=:rmhd_partition_retry_step,))
    control.last_rejection=nothing
    cache = rk_cache === nothing ? RMHDStructuredStepCache(geometry;
        has_source=get(kwargs,:source!,nothing)!==nothing) : rk_cache
    for rejected in 0:max_retries
        domain=control.domain
        try
            result=advance_rmhd_partition_step!(state,model,geometry,spacing,exchange,domain;
                dt,time,verify_signature=rejected==0 ? verify_signature : true,rk_cache=cache,kwargs...)
            return merge(result,(last_dt=dt,rejected_attempts=rejected))
        catch error
            rejected<max_retries && _rmhd_partition_can_retry(error,domain,exchange,time,dt) || rethrow()
            control.last_rejection=domain.failure
            control.domain=Simflow.MPIFailureDomain(domain.communicator;adapter=domain.adapter,terminate_handler=domain.terminate_handler)
            dt/=2
        end
    end
end
