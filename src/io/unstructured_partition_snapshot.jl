# Same-partition WORLD>1 snapshots. Rank-local serial files share one root
# CheckpointManager transaction. Metadata collectives never gather physical U.
# WORLD1 adapters and their on-disk contracts remain independent.

const UNSTRUCTURED_PARTITION_SNAPSHOT_SCHEMA_VERSION = 1
include(joinpath(@__DIR__, "unstructured_partition_snapshot_candidate.jl"))

_unstructured_partition_snapshot_requested(state) = state.block.partition !== nothing ||
    (state.comm !== nothing && MPI.Comm_size(state.comm) > 1)
_unstructured_partition_rank(state) = MPI.Comm_rank(state.comm)
_unstructured_partition_size(state) = MPI.Comm_size(state.comm)
_unstructured_partition_member(rank) = "rank_$rank"
_unstructured_partition_owner(rank) = "unstructured/world-$rank/block-1"
_unstructured_partition_name(step, rank) = "chk-$step-b$(rank+1).h5"

function _unstructured_partition_local!(operation, state, name)
    state.comm === nothing && return operation()
    domain = _halo_failure_domain(state.comm)
    context = (operation=name, step=state.run_state.accepted_steps)
    try
        return _mpi_local_agreement!(domain;context) do
            try
                operation()
            catch error
                ledger = state.lifecycle.execution_owner.transport_ledger
                if ledger !== nothing && any(handle -> !handle.released &&
                        (handle.unknown || handle.failure !== nothing),ledger.active)
                    # Use this exact agreement domain. If a test termination
                    # policy returns, _mpi_local_agreement! sees :unusable and
                    # preserves the local cause without another reduction.
                    Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();context,
                        requests=(),buffer_refs=(state,ledger))
                end
                rethrow()
            end
        end
    catch error
        lifecycle = state.lifecycle
        if lifecycle.primary_error === nothing
            lifecycle.primary_error,lifecycle.failure = error,domain.failure
        end
        rethrow()
    end
end

# Communication failure is not a coordinated semantic rejection. Follow the
# existing process-owner Abort policy, retaining references even if a test
# termination policy returns. No recovery collective follows an unknown batch.
function _unstructured_partition_communicate!(operation, state, name; refs=())
    domain = _halo_failure_domain(state.comm)
    context = (operation=name, step=state.run_state.accepted_steps)
    owner = state.lifecycle.execution_owner
    return Simflow.with_transport_scope!(owner;
            epoch=(:unstructured_partition_checkpoint, name, state.run_state.accepted_steps)) do
        transport = nothing
        try
            transport = Simflow.begin_transport!(state.comm; requests=(),
                buffer_refs=refs, mode=:checkpoint_metadata, device_required=false,
                receive_required=false, context)
            Simflow.mark_transport_posted!(transport)
            result = operation()
            Simflow.retain_transport_buffers!(transport, result)
            Simflow.mark_transport_mpi_complete!(transport)
            return result
        catch error
            Simflow.mark_transport_failed!(transport, error; unknown=true)
            Simflow._mark_mpi_unusable!(domain, error, catch_backtrace(); context,
                requests=(), buffer_refs=(refs, transport))
            rethrow()
        end
    end
end

# Object bcast is used only for identity/control/shared-face metadata. Global
# ID inventory is replicated O(global IDs); physical U travels only to neighbors.
# Its order is fixed even on a rank without any neighbors.
function _unstructured_partition_collect(state, value, name)
    rank, count = _unstructured_partition_rank(state), _unstructured_partition_size(state)
    return _unstructured_partition_communicate!(state, name; refs=(value,)) do
        Any[MPI.bcast(rank == root ? value : nothing, root, state.comm) for root in 0:count-1]
    end
end

function _unstructured_partition_broadcast(state, value, name)
    return _unstructured_partition_communicate!(state, name; refs=(value,)) do
        MPI.bcast(_unstructured_partition_rank(state) == 0 ? value : nothing, 0, state.comm)
    end
end

function _unstructured_partition_scope!(state)
    _unstructured_snapshot_require(state.checkpoint isa UnstructuredCheckpointState,
        "partition checkpoint requires a configured owner on every rank")
    _unstructured_snapshot_require(FT === Float64 && EFFECTIVE_DEVICE in (:cpu, :cuda, :rocm),
        "partition checkpoint supports explicit native CPU/CUDA/ROCm Float64 only")
    _unstructured_snapshot_require(state.config.parallel.enabled && state.comm !== nothing &&
        !MPI.Finalized() && MPI.Initialized() && state.comm === MPI.COMM_WORLD &&
        _unstructured_partition_size(state) > 1,
        "partition checkpoint requires the configured WORLD communicator with multiple ranks")
    block, metadata = state.block, state.block.partition
    _unstructured_snapshot_require(metadata isa UnstructPartitionMetadata &&
        metadata.rank == _unstructured_partition_rank(state) &&
        metadata.nparts == _unstructured_partition_size(state),
        "partition rank-space metadata disagrees with the live communicator")
    _unstructured_snapshot_require(block.U isa GPUArray{FT,2} && block.Q isa GPUArray{FT,2} &&
        block.id == 1 && block.ncell > 0 && block.nface > 0 &&
        block.ncell_tot == block.ncell + block.nghost &&
        size(block.U) == (block.ncell_tot, Ncons) && size(block.Q) == (block.ncell_tot, Nprim),
        "invalid native partition storage or owned extent")
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    Simflow.assert_transport_owner_reusable!(state.lifecycle.execution_owner;
        context=:unstructured_partition_checkpoint)
    ledger = state.lifecycle.execution_owner.transport_ledger
    _unstructured_snapshot_require(ledger === nothing || isempty(ledger.active),
        "partition checkpoint requires existing transport borrows to be complete")
    refs = block.ct === nothing ? (block.U, block.Q) : (block.U, block.Q, block.ct.phi_faces)
    Simflow.assert_transport_reusable!(refs; access=:host, context=:unstructured_partition_checkpoint)
    return nothing
end

# Called collectively by the lifecycle before any rank can skip a checkpoint
# callback. Factory construction is deliberately local and contains no bcast.
function _unstructured_partition_checkpoint_start!(state)
    state.comm === nothing && return nothing
    _unstructured_partition_size(state) <= 1 && return nothing
    requested = state.checkpoint !== nothing || Simflow._checkpoint_requested(state.config.checkpoint)
    any_requested = _unstructured_partition_communicate!(state,:partition_checkpoint_any_requested;
            refs=(requested,)) do
        MPI.Allreduce(requested ? 1 : 0,MPI.MAX,state.comm)
    end
    iszero(any_requested) && return nothing
    local_policy = _unstructured_partition_local!(state, :partition_checkpoint_policy_local) do
        options = state.config.checkpoint
        Dict{String,Any}("requested"=>requested, "owner"=>state.checkpoint !== nothing,
            "enabled"=>options.enabled, "restart"=>options.restart === nothing ? "none" :
                normpath(abspath(joinpath(state.snapshot.project_root, options.restart))),
            "directory"=>normpath(abspath(joinpath(state.snapshot.project_root, options.directory))),
            "interval"=>options.interval, "keep"=>options.keep,
            "backend"=>String(EFFECTIVE_DEVICE), "max_steps"=>state.run_state.max_steps,
            "final_time"=>state.run_state.final_time)
    end
    policies = _unstructured_partition_collect(state, local_policy, :partition_checkpoint_policy)
    return _unstructured_partition_local!(state, :partition_checkpoint_policy_check) do
        _unstructured_snapshot_require(all(policy -> policy == first(policies), policies) &&
            first(policies)["owner"], "partition checkpoint policy differs across ranks")
        _unstructured_partition_scope!(state)
        nothing
    end
end

function _unstructured_partition_descriptor(state, block)
    metadata = block.partition
    _unstructured_snapshot_require(metadata isa UnstructPartitionMetadata,
        "partition metadata is absent")
    owned = copy(metadata.cell_global_ids[1:block.ncell])
    _unstructured_snapshot_require(length(metadata.cell_global_ids) == block.ncell_tot &&
        all(>(0), owned) && allunique(owned) &&
        length(metadata.face_global_ids) == block.nface &&
        all(>(0), metadata.face_global_ids) && allunique(metadata.face_global_ids) &&
        length(metadata.node_global_ids) == block.nnode && allunique(metadata.node_global_ids),
        "invalid partition global cell/face/node inventory")
    _unstructured_snapshot_require(length(block.mpi_neighbors)+1 == length(metadata.mpi_face_offsets) &&
        length(metadata.mpi_face_list) == length(metadata.mpi_face_keys) == length(metadata.mpi_face_signs) &&
        allunique(block.mpi_neighbors) && all(peer -> 0 <= peer < metadata.nparts && peer != metadata.rank,
            block.mpi_neighbors), "invalid partition neighbor or shared-face inventory")
    partition = Dict{String,Any}("rank"=>metadata.rank, "size"=>metadata.nparts,
        "owned_global_cell_ids"=>owned, "cell_global_ids"=>copy(metadata.cell_global_ids),
        "face_global_ids"=>copy(metadata.face_global_ids), "node_global_ids"=>copy(metadata.node_global_ids),
        "mpi_ghost_count"=>metadata.mpi_ghost_count,
        "neighbors"=>copy(block.mpi_neighbors), "send_offsets"=>copy(block.mpi_send_offsets),
        "recv_offsets"=>copy(block.mpi_recv_offsets), "send_list"=>copy(block.mpi_send_list),
        "recv_list"=>copy(block.mpi_recv_list),
        "send_global_ids"=>copy(metadata.mpi_send_global_ids),
        "recv_global_ids"=>copy(metadata.mpi_recv_global_ids),
        "face_offsets"=>copy(metadata.mpi_face_offsets), "face_list"=>copy(metadata.mpi_face_list),
        "face_keys"=>copy(metadata.mpi_face_keys), "face_signs"=>copy(metadata.mpi_face_signs))
    compatibility = _unstructured_snapshot_compatibility(state; block)
    compatibility["partition"] = Dict("identity"=>_unstructured_snapshot_digest(partition),
        "rank_space"=>"WORLD/$(metadata.nparts)/rank-$(metadata.rank)", "blocks"=>["block-1"])
    compatibility["constraints"]["partition_description"] = partition
    compatibility["constraints"]["checkpoint_backend"] = String(EFFECTIVE_DEVICE)
    return Dict{String,Any}("rank"=>metadata.rank, "partition"=>partition,
        "compatibility"=>compatibility)
end

function _unstructured_partition_inventory!(inventory)
    count = length(inventory)
    _unstructured_snapshot_require(count > 1 && [entry["rank"] for entry in inventory] == collect(0:count-1),
        "partition rank inventory is missing, duplicated or reordered")
    owned = Int64[]
    faces = Dict{Int64,Vector{Tuple{Int,Int,Int8}}}()
    for entry in inventory
        rank, partition = entry["rank"], entry["partition"]
        _unstructured_snapshot_require(partition["size"] == count, "partition size differs across ranks")
        append!(owned, partition["owned_global_cell_ids"])
        signs = Dict{Int,Int8}()
        for (face,key,sign) in zip(partition["face_list"], partition["face_keys"], partition["face_signs"])
            _unstructured_snapshot_require(1 <= face <= length(partition["face_global_ids"]) &&
                partition["face_global_ids"][face] == key && sign in (-1,1) && !haskey(signs,face),
                "invalid canonical shared-face identity or sign")
            signs[face] = Int8(sign)
        end
        for (face,key) in enumerate(partition["face_global_ids"])
            push!(get!(faces,Int64(key),Tuple{Int,Int,Int8}[]),
                (rank,face,get(signs,face,Int8(1))))
        end
        reference = first(inventory)["compatibility"]
        for name in ("model", "layout", "algorithm")
            _unstructured_snapshot_require(entry["compatibility"][name] == reference[name],
                "partition target $name differs across ranks")
        end
    end
    _unstructured_snapshot_require(allunique(owned), "partition owned global cells are duplicated")
    owners = Dict{Int64,Tuple{Int,Int,Int8}}()
    for (key, copies) in faces
        _unstructured_snapshot_require(length(copies) in (1,2), "global face $key has an invalid replica inventory")
        if length(copies) == 2
            left,right = copies
            _unstructured_snapshot_require(left[1] != right[1] && left[3] == -right[3],
                "shared global face $key has inconsistent orientation")
            for (self,peer) in ((left,right),(right,left))
                partition = inventory[self[1]+1]["partition"]
                neighbor_index = findfirst(==(peer[1]),partition["neighbors"])
                _unstructured_snapshot_require(neighbor_index !== nothing,
                    "shared face $key has no reciprocal neighbor")
                entries = partition["face_offsets"][neighbor_index]:partition["face_offsets"][neighbor_index+1]-1
                _unstructured_snapshot_require(self[2] in partition["face_list"][entries],
                    "shared face $key is absent from its neighbor segment")
            end
        else
            partition = inventory[only(copies)[1]+1]["partition"]
            _unstructured_snapshot_require(!(only(copies)[2] in partition["face_list"]),
                "shared global face $key is missing its peer replica")
        end
        owners[key] = copies[argmin(first.(copies))]
    end
    return (; owners, faces, owned=sort!(owned))
end

function _unstructured_partition_compatibility(inventory)
    reference = deepcopy(first(inventory)["compatibility"])
    reference["mesh"]["geometry_sha256"] = _unstructured_snapshot_digest(Dict(
        string(entry["rank"])=>entry["compatibility"]["mesh"]["geometry_sha256"] for entry in inventory))
    reference["mesh"]["topology_sha256"] = _unstructured_snapshot_digest(Dict(
        string(entry["rank"])=>entry["compatibility"]["mesh"]["topology_sha256"] for entry in inventory))
    reference["layout"]["id"] = "unstructured_partition_owned_cell_major"
    reference["partition"] = Dict("identity"=>_unstructured_snapshot_digest(Dict("ranks"=>inventory)),
        "rank_space"=>"WORLD/$(length(inventory))/ordered-ranks",
        "blocks"=>[_unstructured_partition_member(rank) for rank in 0:length(inventory)-1])
    reference["constraints"] = Dict{String,Any}("same_partition_required"=>true,
        "same_precision_required"=>true, "checkpoint_backend"=>String(EFFECTIVE_DEVICE),
        "rank_inventory"=>deepcopy(inventory))
    return reference
end

function _unstructured_partition_local_specs(state, descriptor, map)
    specs = deepcopy(_unstructured_snapshot_specs(state))
    partition = descriptor["partition"]
    count = length(partition["owned_global_cell_ids"])
    specs["U"]["shape"] = [count,Ncons]
    specs["owned_global_cell_ids"] = _unstructured_snapshot_spec("geometry", ["global_cell_id"], "cell",
        "ordered owned cell identity; exact independent target mapping", "dimensionless integer ID",
        "target native owned cell order", (count,), "Int64")
    if state.config.physics.ct
        specs["CT_phi_faces"]["shape"] = [length(partition["face_global_ids"])]
        specs["CT_phi_faces"]["role"] = "derived"
        specs["CT_phi_faces"]["representation"]["meaning"] =
            "exact local witness of owner face authority; never an independent replica authority"
        own = [face for (face,key) in enumerate(partition["face_global_ids"])
            if map.owners[key][1] == descriptor["rank"]]
        specs["CT_owner_count"] = _unstructured_snapshot_spec("control",["owner_face_count"],"global",
            "number of canonical face authorities in this rank member; zero omits both owner arrays",
            "dimensionless integer count","scalar",(1,),"Int64")
        if !isempty(own)
            specs["CT_owner_face_global_ids"] = _unstructured_snapshot_spec("geometry",["global_face_id"],"face",
                "unique owner face identity in target local face order", "dimensionless integer ID",
                "original global face identity",(length(own),),"Int64")
            specs["CT_owner_phi"] = _unstructured_snapshot_spec("evolved",["phi"],"face",
                "unique-owner area-integrated magnetic flux", "tesla m^2",
                "original global face orientation; local phi equals metadata sign times owner phi",
                (length(own),),string(FT))
        end
    end
    for spec in values(specs)
        spec["owner"] = _unstructured_partition_owner(descriptor["rank"])
        spec["representation"]["ghost"] = spec["representation"]["location"] == "cell" ?
            "owned only; MPI and physical ghosts rebuilt on detached candidates" :
            spec["representation"]["location"] == "face" ?
                "local faces; shared owner authority and explicitly derived replica witness" : "none"
    end
    return specs
end

function _unstructured_partition_specs(state, inventory, map)
    specs = Dict{String,Any}()
    for descriptor in inventory
        rank = descriptor["rank"]
        for (id,spec) in _unstructured_partition_local_specs(state,descriptor,map)
            specs["r$(rank).$id"] = spec
        end
    end
    return specs
end

function _unstructured_partition_shared_values(state, phi, descriptor, map; owner_ids=nothing, owner_phi=nothing)
    partition, rank = descriptor["partition"], descriptor["rank"]
    own_faces = [face for (face,key) in enumerate(partition["face_global_ids"]) if map.owners[key][1] == rank]
    own_ids = Int64[partition["face_global_ids"][face] for face in own_faces]
    own_values = FT[map.owners[key][3]*phi[map.owners[key][2]] for key in own_ids]
    if owner_ids !== nothing
        _unstructured_snapshot_require(owner_ids == own_ids && isequal(owner_phi,own_values),
            "canonical owner face inventory or phi disagrees with local witness")
        # Restore from the explicit evolved owner arrays. The local full-face
        # payload above is only a checked witness, even when its bytes agree.
        own_values = copy(owner_phi)
    end
    owner_values = Dict(zip(own_ids,own_values))
    records = Dict{String,Any}[]
    for face in eachindex(phi)
        key = partition["face_global_ids"][face]
        length(map.faces[key]) == 2 || continue
        replica = only(filter(item -> item[1] == rank,map.faces[key]))
        value = map.owners[key][1] == rank ? owner_values[key] : FT(replica[3]*phi[face])
        push!(records,Dict("key"=>key,"rank"=>rank,"canonical_phi"=>value,
            "owner"=>map.owners[key][1] == rank))
    end
    return (; own_ids, own_values, records)
end

function _unstructured_partition_check_shared!(all_records, map)
    records = Dict{Int64,Vector{Any}}()
    for rank_records in all_records, record in rank_records
        push!(get!(records,Int64(record["key"]),Any[]),record)
    end
    expected = Set(key for (key,copies) in map.faces if length(copies) == 2)
    _unstructured_snapshot_require(Set(keys(records)) == expected, "shared face inventory is missing or unexpected")
    authority = Dict{Int64,FT}()
    for key in expected
        copies = records[key]
        _unstructured_snapshot_require(length(copies) == 2 &&
            Set(record["rank"] for record in copies) == Set(item[1] for item in map.faces[key]) &&
            count(record -> record["owner"],copies) == 1,
            "shared face $key owner inventory disagrees")
        owner = only(filter(record -> record["owner"],copies))
        _unstructured_snapshot_require(owner["rank"] == map.owners[key][1] &&
            all(record -> isfinite(record["canonical_phi"]) &&
                isequal(record["canonical_phi"],owner["canonical_phi"]),copies),
            "shared face $key canonical owner/replica phi conflict")
        authority[key] = owner["canonical_phi"]
    end
    return authority
end

struct UnstructuredPartitionCommittedSnapshot
    epoch::Dict{String,Any}
    compatibility::Dict{String,Any}
    payloads::Dict{String,Any}
    specs::Dict{String,Any}
    provenance::Dict{String,Any}
    inventory::Vector{Any}
end

function capture_unstructured_partition_snapshot(state)
    local_capture = _unstructured_partition_local!(state,:partition_checkpoint_capture_local) do
        _unstructured_partition_scope!(state)
        run,block = state.run_state,state.block
        _unstructured_snapshot_require(run.initialized &&
            state.lifecycle.phase in (:ready,:advancing,:finished,:writing),
            "partition capture requires an initialized accepted boundary")
        control = _unstructured_snapshot_control!((accepted_time=run.accepted_time,
            accepted_steps=run.accepted_steps,last_dt=run.last_dt,ch_glm=run.ch_glm,
            last_observed_step=run.last_observed_step))
        descriptor = _unstructured_partition_descriptor(state,block)
        authority = EFFECTIVE_DEVICE === :cpu ?
            (; U=copy(@view(block.U[1:block.ncell,:])),phi=state.config.physics.ct ? copy(block.ct.phi_faces) : nothing) :
            _unstructured_snapshot_device_capture(state)
        if EFFECTIVE_DEVICE === :cpu
            _unstructured_snapshot_primitive(authority.U)
            state.config.physics.ct && _unstructured_snapshot_check_ct!(block,authority.U,authority.phi)
        end
        (; control,descriptor,authority)
    end
    inventory = _unstructured_partition_collect(state,local_capture.descriptor,:partition_checkpoint_inventory)
    controls = _unstructured_partition_collect(state,local_capture.control,:partition_checkpoint_controls)
    map = _unstructured_partition_local!(state,:partition_checkpoint_inventory_check) do
        _unstructured_snapshot_require(all(==(first(controls)),controls), "accepted epoch/control differs across ranks")
        _unstructured_partition_inventory!(inventory)
    end
    shared = _unstructured_partition_local!(state,:partition_checkpoint_shared_local) do
        state.config.physics.ct ? _unstructured_partition_shared_values(state,local_capture.authority.phi,
            local_capture.descriptor,map) : nothing
    end
    if state.config.physics.ct
        shared_records = _unstructured_partition_collect(state,shared.records,:partition_checkpoint_shared_values)
        _unstructured_partition_local!(state,:partition_checkpoint_shared_check) do
            _unstructured_partition_check_shared!(shared_records,map)
        end
    end
    run_id = _unstructured_partition_broadcast(state,state.checkpoint.run_id,:partition_checkpoint_run_id)
    return _unstructured_partition_local!(state,:partition_checkpoint_capture_document) do
        control,authority = local_capture.control,local_capture.authority
        payloads = Dict{String,Any}("U"=>authority.U,
            "owned_global_cell_ids"=>copy(local_capture.descriptor["partition"]["owned_global_cell_ids"]),
            "accepted_time"=>FT[control.accepted_time],"accepted_steps"=>Int64[control.accepted_steps],
            "last_dt"=>FT[control.last_dt],"ch_glm"=>FT[control.ch_glm],
            "last_observed_step"=>Int64[control.last_observed_step])
        if state.config.physics.ct
            payloads["CT_phi_faces"] = authority.phi
            payloads["CT_owner_count"] = Int64[length(shared.own_ids)]
            if !isempty(shared.own_ids)
                payloads["CT_owner_face_global_ids"] = shared.own_ids
                payloads["CT_owner_phi"] = shared.own_values
            end
        end
        epoch = Dict{String,Any}("run_id"=>run_id,"snapshot_id"=>"$run_id-$(control.accepted_steps)",
            "accepted_step"=>control.accepted_steps,"time"=>control.accepted_time,"dt"=>control.last_dt,
            "state"=>"accepted")
        provenance = Dict{String,Any}(
            "source"=>Dict("identity"=>"unknown","reason"=>"runtime source is not attested by this writer"),
            "effective_config"=>Simflow.case_config_document(state.config),
            "environment"=>Dict("julia"=>string(VERSION),"precision"=>string(FT),
                "device"=>String(EFFECTIVE_DEVICE),"world_size"=>length(inventory),
                "captured"=>Simflow.case_snapshot_recorded_environment(state.snapshot)),
            "external_inputs"=>Dict("identity"=>"unknown","actual_mesh_fingerprints_recorded"=>true),
            "recovery_parent"=>deepcopy(state.checkpoint.recovery_parent))
        UnstructuredPartitionCommittedSnapshot(epoch,_unstructured_partition_compatibility(inventory),
            payloads,_unstructured_partition_specs(state,inventory,map),provenance,inventory)
    end
end

function _unstructured_partition_manifest(snapshot, members)
    payloads = Dict{String,Any}()
    for (id,spec) in snapshot.specs
        matched = match(r"^r(\d+)\.(.+)$",id)
        rank,dataset = parse(Int,matched.captures[1]),matched.captures[2]
        payloads[id] = merge(deepcopy(spec),Dict("member"=>_unstructured_partition_member(rank),"dataset"=>dataset))
    end
    return SnapshotManifest(Dict{String,Any}("schema_version"=>1,"epoch"=>snapshot.epoch,
        "compatibility"=>snapshot.compatibility,"members"=>Dict(
            _unstructured_partition_member(rank)=>members[rank+1] for rank in 0:length(members)-1),
        "payloads"=>payloads,"provenance"=>snapshot.provenance))
end

function write_unstructured_partition_checkpoint!(state; manager=state.checkpoint.manager)
    snapshot = capture_unstructured_partition_snapshot(state)
    rank,count = _unstructured_partition_rank(state),_unstructured_partition_size(state)
    step,owner = Int(snapshot.epoch["accepted_step"]),state.checkpoint
    names = [_unstructured_partition_name(step,rank) for rank in 0:count-1]
    push!(names,"chk-$step-manifest.toml")
    tx = nothing
    try
        stage = _unstructured_partition_local!(state,:partition_checkpoint_begin) do
            _unstructured_snapshot_require(manager isa CheckpointManager, "invalid partition checkpoint manager")
            if rank == 0
                if manager !== owner.manager
                    union!(manager.protected_steps,owner.manager.protected_steps)
                    protect_checkpoint_paths!(manager,collect(owner.manager.protected_paths))
                end
                tx = begin_checkpoint!(manager,step,names)
                tx.staging_directory
            else
                nothing
            end
        end
        stage = _unstructured_partition_broadcast(state,stage,:partition_checkpoint_staging_path)
        member = _unstructured_partition_local!(state,:partition_checkpoint_member_write) do
            name = _unstructured_partition_name(step,rank)
            path = joinpath(stage,name)
            _unstructured_snapshot_h5(path,"w",manager) do file
                file["adapter_schema_version"] = Int32(UNSTRUCTURED_PARTITION_SNAPSHOT_SCHEMA_VERSION)
                file["rank"] = Int64(rank)
                file["world_size"] = Int64(count)
                file["run_id"] = snapshot.epoch["run_id"]
                file["snapshot_id"] = snapshot.epoch["snapshot_id"]
                for (id,data) in snapshot.payloads
                    file[id] = data
                end
            end
            Dict{String,Any}("path"=>name,"bytes"=>filesize(path),"sha256"=>_checkpoint_file_sha256(path),
                "owner"=>_unstructured_partition_owner(rank),"epoch"=>deepcopy(snapshot.epoch))
        end
        members = _unstructured_partition_collect(state,member,:partition_checkpoint_member_inventory)
        _unstructured_partition_local!(state,:partition_checkpoint_publish) do
            if rank == 0
                for member in members
                    path = joinpath(stage,member["path"])
                    _unstructured_snapshot_require(isfile(path) && !islink(path) &&
                        member["bytes"] == filesize(path) && member["sha256"] == _checkpoint_file_sha256(path),
                        "partition member changed before common publication")
                end
                manifest = _unstructured_partition_manifest(snapshot,members)
                open(joinpath(stage,"chk-$step-manifest.toml"),"w") do io
                    TOML.print(io,snapshot_manifest_document(manifest);sorted=true)
                end
                precomputed = Dict{String,String}(String(row["path"]) => String(row["sha256"]) for row in members)
                commit_checkpoint!(manager,tx,collect(1:count); precomputed_digests=precomputed)
            end
            nothing
        end
        marker = _unstructured_partition_broadcast(state,
            rank == 0 ? checkpoint_completion_path(manager,step) : nothing,:partition_checkpoint_published_marker)
        owner.last_published_step,owner.last_published_marker = step,marker
        _unstructured_partition_local!(state,:partition_checkpoint_retention) do
            rank == 0 && retain_checkpoints!(manager;current_step=step)
            nothing
        end
        return marker
    catch
        if rank == 0 && tx !== nothing && !(tx.status in (:committed,:aborted))
            _attempt_cleanup!(manager.latest_cleanup_failures,:unstructured_partition_checkpoint_abort,
                () -> abort_checkpoint!(manager,tx))
        end
        rethrow()
    end
end

function _unstructured_partition_target(state, inventory, map)
    return SnapshotRecoveryContract(id="unstructured-partition-owned-v1",version=1,
        compatibility=_unstructured_partition_compatibility(inventory),
        required_payloads=_unstructured_partition_specs(state,inventory,map),
        required_members=Dict(_unstructured_partition_member(rank)=>_unstructured_partition_owner(rank)
            for rank in 0:length(inventory)-1))
end

function _unstructured_partition_read_payloads(state,marker,step,target,inventory,map)
    rank,count = _unstructured_partition_rank(state),length(inventory)
    directory,manager = dirname(marker),state.checkpoint.manager
    expected = Set([[_unstructured_partition_name(step,r) for r in 0:count-1];"chk-$step-manifest.toml"])
    group = _checkpoint_manifest(directory,step)
    _unstructured_snapshot_require(group !== nothing && Set(group.files) == expected &&
        collect(group.block_ids) == collect(1:count),"missing, damaged or unexpected partition completion group")
    for name in [collect(expected);basename(marker)]
        path = joinpath(directory,name)
        _unstructured_snapshot_require(isfile(path) && !islink(path),"linked or absent partition member $name")
    end
    _unstructured_snapshot_h5(marker,"r",manager) do file
        _unstructured_snapshot_require(read(file["schema_version"]) == 2 && read(file["step"]) == step,
            "partition completion requires schema 2 without legacy fallback")
    end
    manifest = SnapshotManifest(TOML.parsefile(joinpath(directory,"chk-$step-manifest.toml")))
    document,plan = snapshot_manifest_document(manifest),assess_snapshot_recovery(manifest,target)
    _unstructured_snapshot_require(plan.grade === :full_authoritative && isempty(plan.operations),
        "partition target compatibility rejected: " * join(plan.reasons,"; "))
    all_specs = _unstructured_partition_specs(state,inventory,map)
    _unstructured_snapshot_require(Set(keys(document["payloads"])) == Set(keys(all_specs)) &&
        Set(keys(document["members"])) == Set(_unstructured_partition_member(r) for r in 0:count-1) &&
        document["epoch"]["accepted_step"] == step,"partition payload inventory or epoch disagrees")
    for r in 0:count-1
        member = document["members"][_unstructured_partition_member(r)]
        path = joinpath(directory,_unstructured_partition_name(step,r))
        _unstructured_snapshot_require(member["path"] == basename(path) &&
            member["bytes"] == filesize(path) && member["sha256"] == _checkpoint_file_sha256(path),
            "partition scientific member bytes disagree with completion group")
    end
    specs = _unstructured_partition_local_specs(state,inventory[rank+1],map)
    payloads = _unstructured_snapshot_h5(joinpath(directory,_unstructured_partition_name(step,rank)),"r",manager) do file
        _unstructured_snapshot_require(Set(keys(file)) == union(Set(keys(specs)),
            Set(["adapter_schema_version","rank","world_size","run_id","snapshot_id"])),
            "unexpected partition HDF5 dataset inventory")
        schema,saved_rank,saved_size = read(file["adapter_schema_version"]),read(file["rank"]),read(file["world_size"])
        _unstructured_snapshot_require(schema isa Int32 && schema == UNSTRUCTURED_PARTITION_SNAPSHOT_SCHEMA_VERSION &&
            saved_rank isa Int64 && saved_rank == rank && saved_size isa Int64 && saved_size == count &&
            read(file["run_id"]) == document["epoch"]["run_id"] &&
            read(file["snapshot_id"]) == document["epoch"]["snapshot_id"],
            "partition payload schema/rank/epoch differs")
        data = Dict{String,Any}()
        for (id,spec) in specs
            claim = document["payloads"]["r$(rank).$id"]
            _unstructured_snapshot_require(claim["member"] == _unstructured_partition_member(rank) &&
                claim["dataset"] == id,"partition payload address disagrees for $id")
            values = read(file[id])
            _unstructured_snapshot_require(values isa Array && collect(size(values)) == spec["shape"] &&
                string(eltype(values)) == spec["precision"],"partition payload storage disagrees for $id")
            data[id] = values
        end
        data
    end
    _unstructured_snapshot_require(payloads["owned_global_cell_ids"] ==
        inventory[rank+1]["partition"]["owned_global_cell_ids"],"owned global cell order or inventory disagrees")
    return (; document,plan,payloads)
end

"""Revalidate the complete source immediately before protection and live writes."""
function _unstructured_partition_recheck_source(state,marker,step,expected_marker_sha)
    _unstructured_snapshot_require(checkpoint_completion_valid(dirname(marker),step) &&
        _checkpoint_file_sha256(marker) == expected_marker_sha,
        "source group changed during partition restore validation")
    return nothing
end

function _unstructured_partition_restore_record(state,setup,source,control,count)
    epoch = source.document["epoch"]
    parent = Dict{String,Any}("marker_path"=>setup.marker,"marker_sha256"=>setup.source_hash,
        "source_run_id"=>epoch["run_id"],"source_snapshot_id"=>epoch["snapshot_id"])
    report = (scope=:actual_restore,grade=:full_authoritative,
        contract_id=source.plan.contract_id,contract_version=source.plan.contract_version,
        source_marker=setup.marker,source_marker_sha256=setup.source_hash,
        accepted_steps=Int(control.accepted_steps),accepted_time=control.accepted_time,last_dt=control.last_dt,
        unknown_provenance=source.plan.unknown_provenance,same_partition=true,
        primitive_recovery=:raw_no_repair,
        magnetic_recovery=state.config.physics.ct ? :canonical_owner_with_exact_replica_check : :not_ct,
        rank=_unstructured_partition_rank(state),world_size=count)
    return (; parent,report)
end

function restore_unstructured_partition_checkpoint!(state, marker_path)
    setup = _unstructured_partition_local!(state,:partition_restore_preflight) do
        _unstructured_partition_scope!(state)
        run,block = state.run_state,state.block
        _unstructured_snapshot_require(state.lifecycle.phase === :initializing && !run.initialized &&
            run.accepted_steps == 0 && iszero(run.accepted_time),"partition restore requires a fresh initializing state")
        marker = normpath(abspath(marker_path))
        matched = match(r"^chk-(\d+)-complete\.h5$",basename(marker))
        _unstructured_snapshot_require(matched !== nothing && isfile(marker) && !islink(marker),
            "partition restart requires an existing completion marker")
        step = tryparse(Int,matched.captures[1])
        _unstructured_snapshot_require(step !== nothing,"partition restart step is not representable")
        target_block = if state.config.physics.ct && block.ct === nothing
            detached = UnstructBlock((getfield(block,name) for name in fieldnames(typeof(block)))...)
            EFFECTIVE_DEVICE === :cpu ? build_unstruct_ct_topology!(detached) :
                _unstructured_snapshot_device_topology!(state,detached)
            detached
        else
            block
        end
        (; marker,step,source_hash=_checkpoint_file_sha256(marker),target_block,
            descriptor=_unstructured_partition_descriptor(state,target_block))
    end
    inventory = _unstructured_partition_collect(state,setup.descriptor,:partition_restore_inventory)
    source_ids = _unstructured_partition_collect(state,(setup.marker,setup.step,setup.source_hash),:partition_restore_source_identity)
    map = _unstructured_partition_local!(state,:partition_restore_inventory_check) do
        _unstructured_snapshot_require(all(==(first(source_ids)),source_ids),"partition source identity differs across ranks")
        _unstructured_partition_inventory!(inventory)
    end
    source = _unstructured_partition_local!(state,:partition_restore_member_read) do
        target = _unstructured_partition_target(state,inventory,map)
        _unstructured_partition_read_payloads(state,setup.marker,setup.step,target,inventory,map)
    end
    control = _unstructured_partition_local!(state,:partition_restore_control) do
        data,epoch = source.payloads,source.document["epoch"]
        control = _unstructured_snapshot_control!((accepted_time=only(data["accepted_time"]),
            accepted_steps=only(data["accepted_steps"]),last_dt=only(data["last_dt"]),
            ch_glm=only(data["ch_glm"]),last_observed_step=only(data["last_observed_step"]));state)
        _unstructured_snapshot_require(control.accepted_steps == epoch["accepted_step"] &&
            control.accepted_time == epoch["time"] && control.last_dt == epoch["dt"],
            "partition payload control and manifest epoch disagree")
        control
    end
    controls = _unstructured_partition_collect(state,control,:partition_restore_common_control)
    _unstructured_partition_local!(state,:partition_restore_control_check) do
        _unstructured_snapshot_require(all(==(first(controls)),controls),"partition accepted control differs across ranks")
    end
    if state.config.physics.ct
        local_faces = _unstructured_partition_local!(state,:partition_restore_owner_faces) do
            data = source.payloads
            own = [face for (face,key) in enumerate(inventory[_unstructured_partition_rank(state)+1]["partition"]["face_global_ids"])
                if map.owners[key][1] == _unstructured_partition_rank(state)]
            _unstructured_snapshot_require(only(data["CT_owner_count"]) == length(own),"canonical owner face count disagrees")
            _unstructured_partition_shared_values(state,data["CT_phi_faces"],inventory[_unstructured_partition_rank(state)+1],map;
                owner_ids=isempty(own) ? Int64[] : data["CT_owner_face_global_ids"],
                owner_phi=isempty(own) ? FT[] : data["CT_owner_phi"])
        end
        shared = _unstructured_partition_collect(state,local_faces.records,:partition_restore_shared_faces)
        _unstructured_partition_local!(state,:partition_restore_shared_check) do
            canonical = _unstructured_partition_check_shared!(shared,map)
            rank = _unstructured_partition_rank(state)
            partition,data = inventory[rank+1]["partition"],source.payloads
            local_owners = Dict(zip(local_faces.own_ids,local_faces.own_values))
            rebuilt = similar(data["CT_phi_faces"])
            for (face,key) in enumerate(partition["face_global_ids"])
                copy = only(filter(item -> item[1] == rank,map.faces[key]))
                value = haskey(local_owners,key) ? local_owners[key] : canonical[key]
                rebuilt[face] = copy[3]*value
            end
            _unstructured_snapshot_require(isequal(rebuilt,data["CT_phi_faces"]),"canonical owner recovery disagrees with local phi witness")
            data["CT_phi_faces"] = rebuilt
        end
    end
    candidate = _unstructured_partition_local!(state,:partition_restore_candidate) do
        _unstructured_partition_candidate_local(state,setup.target_block,source.payloads)
    end
    # This contains the native collectives and their own failure boundaries.
    # It must never execute inside a purely local agreement callback.
    _unstructured_partition_candidate_halo!(state,candidate)
    record = _unstructured_partition_local!(state,:partition_restore_candidate_check) do
        fields = if EFFECTIVE_DEVICE === :cpu
            (; U=Array(candidate.U),Q=Array(candidate.Q),phi=state.config.physics.ct ? Array(candidate.ct.phi_faces) : nothing)
        else
            _unstructured_snapshot_device_operation!(state,:partition_candidate_read;refs=(candidate,)) do handle
                (; U=Array(candidate.U),Q=Array(candidate.Q),phi=state.config.physics.ct ? Array(candidate.ct.phi_faces) : nothing)
            end
        end
        _unstructured_snapshot_require(isequal(fields.U[1:state.block.ncell,:],source.payloads["U"]) &&
            all(isfinite,fields.U) && all(isfinite,fields.Q) &&
            all(>(zero(FT)),@view(fields.Q[:,1])) && all(>(zero(FT)),@view(fields.Q[:,5])),
            "detached partition halo changed authority or produced invalid ghosts")
        state.config.physics.ct && _unstructured_snapshot_require(isequal(fields.phi,source.payloads["CT_phi_faces"]),
            "native shared-face synchronization changed validated phi")
        _unstructured_partition_restore_record(state,setup,source,control,length(inventory))
    end
    _unstructured_partition_local!(state,:partition_restore_source_recheck) do
        _unstructured_partition_recheck_source(state,setup.marker,setup.step,setup.source_hash)
    end
    _unstructured_partition_local!(state,:partition_restore_protect) do
        protect_checkpoint_inputs!(state.checkpoint.manager,setup.step;directory=dirname(setup.marker))
    end
    # Source protection and candidate completion are globally accepted before
    # any live numerical copy. A copy/communication fault after this boundary
    # does not promise distributed atomic rollback.
    _unstructured_partition_local!(state,:partition_restore_live_commit) do
        if EFFECTIVE_DEVICE === :cpu
            copyto!(state.block.U,candidate.U)
            copyto!(state.block.Q,candidate.Q)
            state.config.physics.ct && state.block.ct !== nothing &&
                copyto!(state.block.ct.phi_faces,candidate.ct.phi_faces)
            gpu_sync()
            Simflow.mark_transport_synchronized!(;stream=:default)
        else
            _unstructured_snapshot_device_operation!(state,:partition_commit;refs=(candidate,state.block)) do handle
                copyto!(state.block.U,candidate.U)
                copyto!(state.block.Q,candidate.Q)
                state.config.physics.ct && state.block.ct !== nothing &&
                    copyto!(state.block.ct.phi_faces,candidate.ct.phi_faces)
                nothing
            end
        end
        nothing
    end
    return _unstructured_partition_local!(state,:partition_restore_accept) do
        run,owner = state.run_state,state.checkpoint
        if state.config.physics.ct && state.block.ct === nothing
            state.block.ct = candidate.ct
        end
        if state.config.physics.ct
            # Plans retain indices/routes/workspaces and their live communicator,
            # not the candidate's U/Q/phi arrays. Rebuild/bind them even when a
            # fresh target already had purely constructed CT topology.
            state.block.ct_mpi_plan = candidate.ct_mpi_plan
        end
        run.accepted_time,run.accepted_steps = control.accepted_time,Int(control.accepted_steps)
        run.last_dt,run.ch_glm,run.last_observed_step = control.last_dt,control.ch_glm,Int(control.last_observed_step)
        run.initialized = true
        owner.recovery_parent,owner.report = record.parent,record.report
        owner.last_published_step,owner.last_published_marker = Int(control.accepted_steps),setup.marker
        owner.report
    end
end
