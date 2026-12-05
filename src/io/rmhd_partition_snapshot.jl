# Periodic Cartesian RMHD snapshots store canonical owned authority only.
# MPI collectives exchange identity and control metadata, never physical U/Phi.
const RMHD_PARTITION_SNAPSHOT_SCHEMA_VERSION = 1
_rmhd_partition_member(rank) = "rank_$rank"
_rmhd_partition_member_owner(rank) = "rmhd/cartesian/rank-$rank"
_rmhd_partition_member_file(step,rank) = "chk-$step-b$(rank+1).h5"

function _rmhd_checkpoint_broadcast(domain,exchange,value,operation;root=0)
    context=(;operation)
    return Simflow.with_transport_scope!(exchange.owner;epoch=(:rmhd_checkpoint,operation,root)) do
        handle=nothing
        try
            handle=Simflow.begin_transport!(domain.communicator;buffer_refs=(value,),mode=:checkpoint_metadata,
                receive_required=false,context)
            Simflow.mark_transport_posted!(handle)
            result=domain.adapter.broadcast(domain.rank==root ? value : nothing,root,domain.communicator)
            Simflow.retain_transport_buffers!(handle,result)
            Simflow.mark_transport_mpi_complete!(handle)
            result
        catch error
            Simflow.mark_transport_failed!(handle,error;unknown=true)
            Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();context,buffer_refs=(value,handle))
            rethrow()
        end
    end
end

_rmhd_checkpoint_collect(domain,exchange,value,operation) =
    [_rmhd_checkpoint_broadcast(domain,exchange,value,operation;root) for root in 0:domain.size-1]

function _rmhd_partition_snapshot_scope!(state,geometry,exchange,domain)
    _rmhd_snapshot_require(domain.size>1 && domain.terminate_handler!==nothing && domain.rank==exchange.plan.rank,
        "partition snapshot requires matching multiple ranks and a process-owner fail-stop handler")
    _rmhd_snapshot_require(geometry.dimensions==map(length,exchange.plan.owned),"partition layout disagrees with the rank plan")
    _rmhd_validate_stage_storage(state,geometry)
    Simflow.assert_transport_owner_reusable!(exchange.owner;context=:rmhd_partition_checkpoint)
    _rmhd_snapshot_require(isempty(Simflow.transport_ledger(exchange.owner).active),"partition checkpoint requires quiescent transport")
end

function _rmhd_partition_control(control)
    step,time,dt=control.accepted_steps,control.accepted_time,control.last_dt
    _rmhd_snapshot_require(step isa Integer && !(step isa Bool) && 0<=step<=typemax(Int) &&
        time isa Float64 && dt isa Float64 && isfinite(time) && isfinite(dt) &&
        (step==0 ? iszero(time) && iszero(dt) : 0<dt<=time),"invalid partition accepted clock")
    for values in (control.initial_integral,control.source_integral)
        _rmhd_snapshot_require(length(values)==5 && all(x -> x isa Float64 && isfinite(x),values),
            "partition integrals must be five finite Float64 values")
    end
    _rmhd_snapshot_require(control.initial_integral[1]>0 && control.initial_integral[5]>0,
        "invalid original partition integral")
    max_iters=hasproperty(control,:maximum_iterations) ? Int(control.maximum_iterations) : 0
    min_theta=hasproperty(control,:minimum_theta) ? Float64(control.minimum_theta) : 1.0
    lim_cells=hasproperty(control,:limited_cells) ? Int(control.limited_cells) : 0
    _rmhd_snapshot_require(0<=max_iters<=160 && isfinite(min_theta) && 0.0<=min_theta<=1.0 && lim_cells>=0,
        "invalid partition diagnostic history")
    return (accepted_steps=Int(step),accepted_time=time,last_dt=dt,
        initial_integral=collect(control.initial_integral),source_integral=collect(control.source_integral),
        maximum_iterations=max_iters,minimum_theta=min_theta,limited_cells=lim_cells)
end

function _rmhd_partition_descriptor(geometry,plan)
    return Dict("rank"=>plan.rank,"owned"=>[[first(r),last(r)] for r in plan.owned],
        "cells"=>collect(geometry.dimensions),"geometry_sha256"=>_rmhd_snapshot_digest(Dict(
            "volume"=>_rmhd_snapshot_array_identity(geometry.inverse_volume),
            "face_metrics"=>[_rmhd_snapshot_array_identity(metric) for metric in geometry.metrics])))
end

function _rmhd_partition_snapshot_contract(geometry,model,spacing,lower,cfl,identity,exchange,domain)
    plan=exchange.plan
    partition=plan.partition
    phase(f,op)=Simflow._mpi_local_agreement!(f,domain;context=(operation=op,))
    descriptor,signature,partition_layout=phase(:rmhd_checkpoint_geometry) do
        _rmhd_snapshot_require(all(x->isfinite(x) && x>0,spacing) && all(isfinite,lower) && 0<cfl<=.5,
            "invalid partition checkpoint spacing, origin or CFL")
        dimension=Simflow._rmhd_dimension(partition.cells)
        layout=Dict{String,Any}(String(k)=>v for (k,v) in pairs(Simflow._rmhd_partition_topology(partition)))
        signature=Dict("global_cells"=>collect(partition.cells),"origin"=>collect(lower),"spacing"=>collect(spacing),
            "dimension"=>dimension,
            "ghost"=>plan.ghost,"tangential_halo"=>plan.tangential_halo,"tag_base"=>exchange.tag_base,
            "gamma"=>model.eos.gamma,"cfl"=>cfl,"services"=>Simflow._snapshot_plain(identity))
        _rmhd_partition_descriptor(geometry,plan),merge!(signature,layout),layout
    end
    signatures=_rmhd_checkpoint_collect(domain,exchange,signature,:rmhd_checkpoint_signatures)
    ranks=_rmhd_checkpoint_collect(domain,exchange,descriptor,:rmhd_checkpoint_rank_inventory)
    return phase(:rmhd_checkpoint_contract) do
        _rmhd_snapshot_require(all(==(signature),signatures),"partition checkpoint identity differs across ranks")
        for (i,row) in enumerate(ranks)
            owned=Simflow.rmhd_partition_ranges(plan.partition,i-1)
            _rmhd_snapshot_require(row["rank"]==i-1 && row["owned"]==[[first(r),last(r)] for r in owned] &&
                row["cells"]==collect(map(length,owned)),"inconsistent owned Cartesian inventory")
        end
        dimension=signature["dimension"]
        periodic_axes=if haskey(identity,"periodic")
            Tuple(Bool.(identity["periodic"]))
        else
            (true,true,true)
        end
        topology=merge(partition_layout,Dict("ranks"=>ranks,
            "periodic"=>collect(periodic_axes),"face_owner"=>"positive-side-cell", "edge_owner"=>"positive-transverse-cell"))
        tiled=partition isa Simflow.RMHDTiledPartition
        alg_order = get(get(signature["services"], "algorithm", Dict()), "spatial_order", 2)
        alg_id = if alg_order == 5
            dimension == 1 ? "rmhd_partition_weno5z_ssprk3_ct" : "rmhd_partition_weno5z_uct_ssprk3"
        else
            dimension == 1 ? "rmhd_partition_muscl_mc_hll_ssprk3_ct" : "rmhd_partition_muscl_mc_hll_uct_ssprk3"
        end
        compatibility=Dict{String,Any}(
            "model"=>Dict("system"=>"RMHD","closure"=>"gamma_law_ideal_magnetofluid","units"=>"normalized_c1",
                "parameters"=>Dict("gamma"=>model.eos.gamma,"light_speed"=>1,"spacetime"=>"MinkowskiCartesian")),
            "mesh"=>Dict("kind"=>tiled ? "rmhd_periodic_cartesian_blocks" : "rmhd_periodic_cartesian_partition","dimension"=>dimension,
                "geometry_sha256"=>_rmhd_snapshot_digest(signature),"topology_sha256"=>_rmhd_snapshot_digest(topology)),
            "layout"=>Dict("id"=>"rmhd_partition_owned_U_and_canonical_Phi","version"=>1,"precision"=>"Float64"),
            "algorithm"=>Dict("id"=>alg_id,"version"=>1,
                "parameters"=>Dict("cfl"=>cfl,"strict_zero_floors"=>true,"services"=>signature["services"])),
            "partition"=>Dict("identity"=>_rmhd_snapshot_digest(topology),"rank_space"=>"$(tiled ? "CartesianBlocks" : "Cartesian")/$(domain.size)",
                "blocks"=>[_rmhd_partition_member(r) for r in 0:domain.size-1]),
            "constraints"=>Dict("same_partition_required"=>true,"same_precision_required"=>true,
                "geometry"=>signature,"topology"=>topology))
        EFFECTIVE_DEVICE in (:cuda,:rocm) && (compatibility["constraints"]["execution_backend"]=String(EFFECTIVE_DEVICE))
        specs=Dict{String,Any}()
        members=Dict(_rmhd_partition_member(r)=>_rmhd_partition_member_owner(r) for r in 0:domain.size-1)
        for row in ranks
            r,cells=row["rank"],row["cells"]
            owned=Simflow.rmhd_partition_ranges(plan.partition,r)
            own=_rmhd_partition_member_owner(r)
            specs["r$r.U"]=merge(_rmhd_snapshot_spec("evolved",["D","Sx","Sy","Sz","tau"],"cell",
                "owned cell means; tau excludes D","c1 density","Cartesian components","owned only",(cells...,5),"Float64"),Dict("owner"=>own))
            for (axis,name) in enumerate(_RMHD_SNAPSHOT_FACE_IDS)
                apply_hi_a = !periodic_axes[axis] && last(owned[axis])==partition.cells[axis]
                fshape = ntuple(d -> d==axis ? cells[d]+Int(apply_hi_a) : cells[d],3)
                specs["r$r.$name"]=merge(_rmhd_snapshot_spec("evolved",["Phi"],"face","unique canonical low face",
                    "c1 area-integrated magnetic flux","positive logical axis $axis","owner only; replicas rebuilt",fshape,"Float64"),Dict("owner"=>own))
            end
            for (name,shape,precision) in (("accepted_steps",(1,),"Int64"),("accepted_time",(1,),"Float64"),
                    ("last_dt",(1,),"Float64"),("initial_integral",(5,),"Float64"),("source_integral",(5,),"Float64"),
                    ("maximum_iterations",(1,),"Int64"),("minimum_theta",(1,),"Float64"),("limited_cells",(1,),"Int64"))
                specs["r$r.$name"]=merge(_rmhd_snapshot_spec("control",[name],"global","common accepted $name",
                    "normalized c1", "scalar or Cartesian components","common rank copy",shape,precision),Dict("owner"=>own))
            end
        end
        target=SnapshotRecoveryContract(;id="rmhd-periodic-cartesian-owned-v1",compatibility,
            required_payloads=specs,required_members=members)
        (;target,compatibility,specs,members)
    end
end

function _rmhd_partition_payloads(state,geometry,control,apply_hi::NTuple{3,Bool}=(false,false,false))
    box=ntuple(a->NG+1:NG+geometry.dimensions[a],3)
    payloads=Dict{String,Any}("U"=>copy(view(state.U,box...,:)),
        "accepted_steps"=>Int64[control.accepted_steps],"accepted_time"=>[control.accepted_time],"last_dt"=>[control.last_dt],
        "initial_integral"=>control.initial_integral,"source_integral"=>control.source_integral,
        "maximum_iterations"=>Int64[control.maximum_iterations],"minimum_theta"=>[control.minimum_theta],
        "limited_cells"=>Int64[control.limited_cells])
    for (a,name) in enumerate(_RMHD_SNAPSHOT_FACE_IDS)
        fbox=ntuple(d -> d==a ? (NG+1:NG+geometry.dimensions[d]+Int(apply_hi[a])) : (NG+1:NG+geometry.dimensions[d]),3)
        payloads[name]=copy(view(state.faces[a],fbox...))
    end
    _rmhd_snapshot_require(all(array->all(isfinite,array),values(payloads)),"nonfinite partition authority or control")
    return payloads
end

function _rmhd_partition_manifest(contract,epoch,members,provenance)
    payloads=Dict{String,Any}()
    for (id,spec) in contract.specs
        rank,name=split(id,'.';limit=2)
        payloads[id]=merge(spec,Dict("member"=>_rmhd_partition_member(parse(Int,rank[2:end])),"dataset"=>name))
    end
    return SnapshotManifest(Dict("schema_version"=>1,"epoch"=>epoch,"compatibility"=>contract.compatibility,
        "members"=>Dict(_rmhd_partition_member(i-1)=>member for (i,member) in enumerate(members)),
        "payloads"=>payloads,"provenance"=>provenance))
end

"""Write detached host authority for one same-partition checkpoint group."""
function write_rmhd_partition_checkpoint!(checkpoint::RMHDCheckpointState,state::RMHDStructuredStageState{Float64},
    geometry,model,spacing,exchange,domain::Simflow.MPIFailureDomain;
    control,lower,cfl,identity,apply_hi::NTuple{3,Bool}=(false,false,false))
    domain.communicator===exchange.plan.communicator || throw(ArgumentError("RMHD checkpoint communicator mismatch"))
    phase(f,op)=Simflow._mpi_local_agreement!(f,domain;context=(operation=op,))
    control,payloads=phase(:rmhd_partition_capture) do
        _rmhd_partition_snapshot_scope!(state,geometry,exchange,domain)
        _rmhd_validate_initial_state(state,model,geometry,32eps(eltype(state.U)))
        accepted=_rmhd_partition_control(control)
        accepted,_rmhd_partition_payloads(state,geometry,accepted,apply_hi)
    end
    manager=checkpoint.manager
    common_key=(Simflow._rmhd_partition_topology(exchange.plan.partition),model.eos.gamma,
        collect(Float64.(spacing)),collect(Float64.(lower)),Float64(cfl),
        collect(exchange.plan.partition.cells),exchange.plan.ghost,exchange.plan.tangential_halo,
        exchange.tag_base,domain.size,EFFECTIVE_DEVICE,Simflow._snapshot_plain(identity))
    local_contract_key=(geometry.dimensions,common_key)
    has_cached=checkpoint.cached_contract!==nothing && checkpoint.cached_contract_key==local_contract_key
    policy=(;directory=manager.directory,keep=manager.keep_num,control,common_key)
    canonical=_rmhd_checkpoint_broadcast(domain,exchange,(;policy,run_id=checkpoint.run_id,cached=has_cached),:rmhd_checkpoint_policy)
    phase(:rmhd_checkpoint_policy_check) do
        _rmhd_snapshot_require(policy==canonical.policy,"partition checkpoint destination or accepted control differs across ranks")
        owned=Simflow.rmhd_partition_ranges(exchange.plan.partition,domain.rank)
        _rmhd_snapshot_require(geometry.dimensions==map(length,owned),"inconsistent owned Cartesian inventory")
    end
    all_cached=all(_rmhd_checkpoint_collect(domain,exchange,has_cached,:rmhd_checkpoint_cache_agreement))
    contract=if all_cached
        checkpoint.cached_contract
    else
        computed=_rmhd_partition_snapshot_contract(geometry,model,spacing,lower,cfl,identity,exchange,domain)
        checkpoint.cached_contract_key=local_contract_key
        checkpoint.cached_contract=computed
        computed
    end
    rank,count,step=domain.rank,domain.size,control.accepted_steps
    run_id=canonical.run_id
    epoch=Dict("run_id"=>run_id,"snapshot_id"=>"$run_id:$step","accepted_step"=>step,
        "time"=>control.accepted_time,"dt"=>control.last_dt,"state"=>"accepted")
    names=[_rmhd_partition_member_file(step,r) for r in 0:count-1]
    push!(names,"chk-$step-manifest.toml")
    tx=nothing
    try
        staging=phase(:rmhd_checkpoint_begin) do
            rank==0 || return nothing
            tx=begin_checkpoint!(manager,step,names)
            tx.staging_directory
        end
        staging=_rmhd_checkpoint_broadcast(domain,exchange,staging,:rmhd_checkpoint_staging)
        member=phase(:rmhd_checkpoint_write_rank) do
            name=names[rank+1]
            path=joinpath(staging,name)
            _rmhd_snapshot_h5(path,"w",manager) do file
                file["adapter_schema_version"]=Int32(RMHD_PARTITION_SNAPSHOT_SCHEMA_VERSION)
                file["run_id"]=run_id
                file["snapshot_id"]=epoch["snapshot_id"]
                file["rank"]=Int64(rank)
                for (key,value) in payloads
                    file[key]=value
                end
            end
            Dict("path"=>name,"bytes"=>filesize(path),"sha256"=>_checkpoint_file_sha256(path),
                "owner"=>_rmhd_partition_member_owner(rank),"epoch"=>epoch)
        end
        members=_rmhd_checkpoint_collect(domain,exchange,member,:rmhd_checkpoint_member_inventory)
        phase(:rmhd_checkpoint_publish) do
            rank==0 || return nothing
            for (i,row) in enumerate(members)
                path=joinpath(staging,names[i])
                _rmhd_snapshot_require(row["path"]==names[i] && isfile(path) && !islink(path) &&
                    row["bytes"]==filesize(path),"rank checkpoint member changed before publication")
            end
            provenance=Dict("source"=>"unknown","effective_config"=>Simflow._snapshot_plain(identity),
                "environment"=>(EFFECTIVE_DEVICE===:cuda ? "CUDA/Cartesian MPI" : EFFECTIVE_DEVICE===:rocm ? "ROCm/Cartesian MPI" : "CPU/Cartesian MPI"),
                "external_inputs"=>"unknown","recovery_parent"=>checkpoint.recovery_parent)
            manifest=_rmhd_partition_manifest(contract,epoch,members,provenance)
            open(joinpath(staging,last(names)),"w") do file
                TOML.print(file,snapshot_manifest_document(manifest);sorted=true)
            end
            precomputed=Dict{String,String}(String(row["path"])=>String(row["sha256"]) for row in members)
            commit_checkpoint!(manager,tx,collect(1:count); precomputed_digests=precomputed)
        end
        marker=checkpoint_completion_path(manager,step)
        checkpoint.last_published_step=step
        checkpoint.last_published_marker=marker
        phase(:rmhd_checkpoint_retention) do
            rank==0 && retain_checkpoints!(manager;current_step=step)
        end
        return marker
    catch
        if rank==0 && tx!==nothing && !(tx.status in (:committed,:aborted)) && domain.status!==:unusable
            _attempt_cleanup!(manager.latest_cleanup_failures,:rmhd_partition_checkpoint_abort,() -> abort_checkpoint!(manager,tx))
        end
        rethrow()
    end
end

function _rmhd_partition_check_group!(marker,step,count)
    directory=dirname(marker)
    expected=[_rmhd_partition_member_file(step,r) for r in 0:count-1]
    push!(expected,"chk-$step-manifest.toml")
    group=_checkpoint_manifest(directory,step)
    _rmhd_snapshot_require(group!==nothing && Set(group.block_ids)==Set(1:count) && Set(group.files)==Set(expected),
        "partition completion group is missing or invalid")
    _rmhd_snapshot_require(all(name->isfile(joinpath(directory,name)) && !islink(joinpath(directory,name)),expected),
        "partition completion group has linked or absent members")
end

function _rmhd_partition_read_member(setup,contract,domain,manager)
    manifest=SnapshotManifest(TOML.parsefile(setup.manifest))
    plan=assess_snapshot_recovery(manifest,contract.target)
    _rmhd_snapshot_require(plan.grade===:full_authoritative && isempty(plan.operations),
        "partition checkpoint target rejected: "*join(plan.reasons,", "))
    document=snapshot_manifest_document(manifest)
    _rmhd_snapshot_require(Set(keys(document["payloads"]))==Set(keys(contract.specs)),"unexpected partition payload inventory")
    epoch=document["epoch"]
    _rmhd_snapshot_require(epoch["accepted_step"]==setup.step,"partition manifest epoch disagrees with marker")
    rank=domain.rank
    member_id=_rmhd_partition_member(rank)
    member=document["members"][member_id]
    name=_rmhd_partition_member_file(setup.step,rank)
    path=joinpath(dirname(setup.marker),name)
    _rmhd_snapshot_require(member["path"]==name && isfile(path) && !islink(path) &&
        member["bytes"]==filesize(path) && member["sha256"]==_checkpoint_file_sha256(path),"partition rank file identity mismatch")
    payloads=_rmhd_snapshot_h5(path,"r",manager) do file
        specs=Dict(key[length("r$rank.")+1:end]=>spec for (key,spec) in contract.specs if startswith(key,"r$rank."))
        _rmhd_snapshot_require(Set(keys(file))==union(Set(keys(specs)),Set(["adapter_schema_version","run_id","snapshot_id","rank"])),
            "unexpected partition rank datasets")
        schema,stored_rank=read(file["adapter_schema_version"]),read(file["rank"])
        _rmhd_snapshot_require(schema isa Int32 && schema==RMHD_PARTITION_SNAPSHOT_SCHEMA_VERSION &&
            stored_rank isa Int64 && stored_rank==rank && read(file["run_id"])==epoch["run_id"] &&
            read(file["snapshot_id"])==epoch["snapshot_id"],"partition rank file epoch mismatch")
        data=Dict{String,Any}()
        for (key,spec) in specs
            address=document["payloads"]["r$rank.$key"]
            _rmhd_snapshot_require(address["member"]==member_id && address["dataset"]==key,"partition dataset address mismatch")
            value=read(file[key])
            _rmhd_snapshot_require(value isa AbstractArray && collect(size(value))==spec["shape"] &&
                string(eltype(value))==spec["precision"] && all(isfinite,value),"invalid partition payload $key")
            data[key]=value
        end
        data
    end
    control=_rmhd_partition_control((accepted_steps=only(payloads["accepted_steps"]),accepted_time=only(payloads["accepted_time"]),
        last_dt=only(payloads["last_dt"]),initial_integral=payloads["initial_integral"],source_integral=payloads["source_integral"],
        maximum_iterations=only(payloads["maximum_iterations"]),minimum_theta=only(payloads["minimum_theta"]),
        limited_cells=only(payloads["limited_cells"])))
    _rmhd_snapshot_require(control.accepted_steps==epoch["accepted_step"] && control.accepted_time==epoch["time"] &&
        control.last_dt==epoch["dt"],"partition accepted control disagrees with manifest epoch")
    return (;payloads,control,epoch,plan,path,sha=member["sha256"])
end

function _rmhd_partition_check_divergence!(candidate,geometry)
    offset=CartesianIndex(NG,NG,NG)
    for i in CartesianIndices(geometry.dimensions)
        p=i+offset
        low=ntuple(a -> candidate.faces[a][p],3)
        high=ntuple(a -> candidate.faces[a][p+CartesianIndex(ntuple(d -> Int(d==a),3))],3)
        scale=max(maximum(abs,low),maximum(abs,high))
        _rmhd_snapshot_require(abs(sum(high.-low))<=512eps(eltype(low))*scale,"restored partition Phi violates discrete divergence at $i")
    end
    return nothing
end

function _rmhd_partition_candidate!(candidate,geometry,model;boundary=nothing,accepted_time::Float64=0.0)
    _rmhd_partition_check_divergence!(candidate,geometry)
    recovery_cells = boundary===nothing ?
        CartesianIndices(map(n->(1-NG):(n+NG),geometry.dimensions)) :
        _rmhd_boundary_recovery_cells(geometry,boundary)
    if boundary!==nothing
        rmhd_stage_boundary_ghosts!(candidate,geometry,0,accepted_time,:faces,boundary,model;has_halo_exchange=true)
    end
    iterations=_rmhd_recover_stage!(candidate,model,geometry,0;rtol=32eps(eltype(candidate.U)),max_iterations=160,recovery_cells)
    if boundary!==nothing
        rmhd_stage_boundary_ghosts!(candidate,geometry,0,accepted_time,:primitive,boundary,model;has_halo_exchange=true)
    end
    _rmhd_validate_initial_state(candidate,model,geometry,32eps(eltype(candidate.U)))
    return iterations
end

"""Restore an exact partition identity into a detached candidate, then publish collectively."""
function restore_rmhd_partition_checkpoint!(checkpoint::RMHDCheckpointState,state::RMHDStructuredStageState{Float64},
    geometry,model,spacing,exchange::RMHDHaloExchange{Float64},domain::Simflow.MPIFailureDomain,marker_path;
    lower,cfl,identity,boundary=nothing)
    function exchange_candidate!(candidate,step)
        Simflow.with_transport_scope!(exchange.owner;epoch=(:rmhd_restore,step)) do
            _exchange_rmhd_lane!(exchange,1,(candidate.U,candidate.faces...);failure_domain=domain,step,stage=0)
        end
    end
    validate_candidate! = (candidate,_,accepted_time) -> _rmhd_partition_candidate!(candidate,geometry,model;boundary,accepted_time)
    return _restore_rmhd_partition_checkpoint!(checkpoint,state,geometry,model,spacing,exchange,domain,marker_path,
        exchange_candidate!,validate_candidate!,_rmhd_copy_stage!;lower,cfl,identity,boundary)
end

function _restore_rmhd_partition_checkpoint!(checkpoint,state,geometry,model,spacing,exchange,domain,marker_path,
    exchange_candidate!,validate_candidate!,publish!;lower,cfl,identity,boundary=nothing)
    domain.communicator===exchange.plan.communicator || throw(ArgumentError("RMHD checkpoint communicator mismatch"))
    phase(f,op)=Simflow._mpi_local_agreement!(f,domain;context=(operation=op,))
    setup=phase(:rmhd_restore_preflight) do
        _rmhd_partition_snapshot_scope!(state,geometry,exchange,domain)
        marker=normpath(abspath(marker_path))
        matched=match(r"^chk-(\d+)-complete\.h5$",basename(marker))
        _rmhd_snapshot_require(matched!==nothing && isfile(marker) && !islink(marker),"restore requires a partition completion marker")
        step=tryparse(Int,matched.captures[1])
        _rmhd_snapshot_require(step!==nothing && basename(marker)=="chk-$step-complete.h5","invalid partition marker step")
        manifest=joinpath(dirname(marker),"chk-$step-manifest.toml")
        _rmhd_snapshot_require(isfile(manifest) && !islink(manifest),"partition scientific manifest missing")
        (;marker,step,manifest,marker_sha=_checkpoint_file_sha256(marker),manifest_sha=_checkpoint_file_sha256(manifest))
    end
    canonical=_rmhd_checkpoint_broadcast(domain,exchange,setup,:rmhd_restore_source)
    phase(:rmhd_restore_group) do
        _rmhd_snapshot_require(setup==canonical,"partition restore source differs across ranks")
        domain.rank==0 && _rmhd_partition_check_group!(setup.marker,setup.step,domain.size)
        nothing
    end
    contract=_rmhd_partition_snapshot_contract(geometry,model,spacing,lower,cfl,identity,exchange,domain)
    source=phase(:rmhd_restore_rank_read) do
        _rmhd_partition_read_member(setup,contract,domain,checkpoint.manager)
    end
    controls=_rmhd_checkpoint_broadcast(domain,exchange,source.control,:rmhd_restore_control)
    candidate=phase(:rmhd_restore_candidate) do
        _rmhd_snapshot_require(source.control==controls,"partition checkpoint controls differ across ranks")
        detached=RMHDStructuredStageState(geometry)
        box=ntuple(a->NG+1:NG+geometry.dimensions[a],3)
        view(detached.U,box...,:).=source.payloads["U"]
        apply_hi = boundary===nothing ? (false,false,false) : boundary.apply_hi
        for (a,name) in enumerate(_RMHD_SNAPSHOT_FACE_IDS)
            fbox=ntuple(d -> d==a ? (NG+1:NG+geometry.dimensions[d]+Int(apply_hi[a])) : (NG+1:NG+geometry.dimensions[d]),3)
            view(detached.faces[a],fbox...).=source.payloads[name]
        end
        detached
    end
    exchange_candidate!(candidate,setup.step)
    phase(:rmhd_restore_commit_ready) do
        applicable(validate_candidate!,candidate,setup.step,controls.accepted_time) ?
            validate_candidate!(candidate,setup.step,controls.accepted_time) :
            validate_candidate!(candidate,setup.step)
        _rmhd_snapshot_require(_checkpoint_file_sha256(setup.marker)==setup.marker_sha &&
            _checkpoint_file_sha256(setup.manifest)==setup.manifest_sha &&
            _checkpoint_file_sha256(source.path)==source.sha,"partition checkpoint changed during restore")
        protect_checkpoint_inputs!(checkpoint.manager,setup.step;directory=dirname(setup.marker))
    end
    report=(scope=:actual_restore,grade=:full_authoritative,contract_id=source.plan.contract_id,
        accepted_steps=controls.accepted_steps,accepted_time=controls.accepted_time,last_dt=controls.last_dt,
        source_marker=setup.marker,source_marker_sha256=setup.marker_sha,same_partition=true,
        rank=domain.rank,ranks=domain.size)
    parent=Dict("marker_path"=>setup.marker,"marker_sha256"=>setup.marker_sha,
        "source_run_id"=>source.epoch["run_id"],"source_snapshot_id"=>source.epoch["snapshot_id"])
    publish!(state,candidate)
    checkpoint.recovery_parent=parent
    checkpoint.report=report
    checkpoint.last_published_step=setup.step
    checkpoint.last_published_marker=setup.marker
    return (;control=controls,report)
end
