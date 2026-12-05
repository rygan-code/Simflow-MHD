function _structured_checkpoint_manager(; run_state=nothing, manager=nothing)
    directory=_checkpoint_canonical_path(structured_checkpoint_dir())
    resolved=manager!==nothing ? manager :
        (run_state===nothing ? nothing : run_state.checkpoint_manager)
    if resolved===nothing || resolved.directory!=directory
        keep=Int(_structured_config_value(:keep_chk_num,0))
        resolved=CheckpointManager(directory;keep_num=keep)
        if run_state!==nothing
            run_state.checkpoint_manager=resolved
        end
    end
    selection=String(_structured_config_value(:restart,"none"))
    if selection!="none"
        protect_checkpoint_inputs!(resolved,parse(Int,selection))
    end
    return resolved
end

function _publish_checkpoint_completion!(directory,step,block_ids; manager=nothing, run_state=nothing)
    # Caller-created legacy groups use a compatibility inventory. Production
    # checkpointFile passes an explicit transaction inventory instead.
    names=sort(filter(readdir(directory)) do name
        matched=match(r"^chk-(\d+)-b\d+(?:-r\d+-ctanchor)?\.h5$",name)
        matched!==nothing && parse(Int,matched.captures[1])==step
    end)
    cached=manager!==nothing ? manager :
        (run_state===nothing ? nothing : run_state.checkpoint_manager)
    resolved=cached!==nothing && cached.directory==_checkpoint_canonical_path(directory) ?
        cached : CheckpointManager(directory)
    publish_checkpoint_marker!(resolved,step,block_ids,names)
    return nothing
end

function _cleanup_old_checkpoints!(directory::AbstractString,keep_num::Integer;current_step=nothing, manager=nothing, run_state=nothing)
    # Old standalone consumers keep warning/false behavior; active execution
    # passes its persistent manager, whose protected input groups are retained.
    cached=manager!==nothing ? manager :
        (run_state===nothing ? nothing : run_state.checkpoint_manager)
    resolved=cached!==nothing && cached.directory==_checkpoint_canonical_path(directory) ?
        cached : CheckpointManager(directory;keep_num=keep_num)
    return retain_checkpoints!(resolved;current_step,keep_num=keep_num)
end

function _checkpoint_expected_files(tt,blocks,block_comms,anchors,expected_ids)
    local_names=String[]
    local_error=try
        for (bid,b) in blocks
            anchor=anchors===nothing ? nothing : get(anchors,bid,nothing)
            if equation_type==:MHD && ct_mode && anchor!==nothing
                haskey(block_comms,bid) || error("Missing checkpoint communicator for block $bid")
                block_rank=MPI.Comm_rank(block_comms[bid])
                push!(local_names,"chk-$(tt)-b$(bid)-r$(block_rank)-ctanchor.h5")
            end
        end
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(local_error,"Checkpoint inventory preparation failed")
    world=MPI.COMM_WORLD
    if MPI.Comm_size(world)==1
        return sort(vcat(["chk-$(tt)-b$(bid).h5" for bid in expected_ids],local_names))
    end
    inventories=Simflow._mpi_gather_objects(MPI,local_names,world;root=0)
    names=MPI.Comm_rank(world)==0 ?
        sort(vcat(["chk-$(tt)-b$(bid).h5" for bid in expected_ids],inventories...)) : nothing
    return MPI.bcast(names,0,world)
end

function _checkpoint_parallel_sha256(stage, names, tt, comm)
    manifest_name = "chk-$(tt)-manifest.toml"
    payload_names = String[name for name in names if name != manifest_name]
    isempty(payload_names) && return Dict{String,String}()
    nprocs = MPI.Comm_size(comm)
    rank = MPI.Comm_rank(comm)
    local_pairs = Pair{String,String}[]
    hash_error = try
        for idx in (rank + 1):nprocs:length(payload_names)
            name = payload_names[idx]
            push!(local_pairs, name => _checkpoint_file_sha256(joinpath(stage, name)))
        end
        nothing
    catch err
        err
    end
    _checkpoint_collective_check(hash_error, "Checkpoint metadata write failed")
    if nprocs == 1
        return Dict{String,String}(local_pairs)
    end
    gathered = Simflow._mpi_gather_objects(MPI, local_pairs, comm; root=0)
    if rank == 0
        digests = Dict{String,String}()
        for pairs_list in gathered
            for (k, v) in pairs_list
                digests[k] = v
            end
        end
        return digests
    end
    return nothing
end

function _checkpoint_file(operation,path,mode,comm=nothing;on_collective_error=nothing,cleanup_errors=nothing,manager=nothing,run_state=nothing)
    file=comm===nothing ? h5open(path,mode) : h5open(path,mode,comm)
    result=try
        operation(file)
    catch error
        if comm!==nothing && on_collective_error!==nothing
            # The observer must quarantine the handle before any speculative
            # collective close. Other callers retain their existing protocol.
            on_collective_error(error,catch_backtrace(),file)
        else
            resolved=manager!==nothing ? manager :
                (run_state===nothing ? nothing : run_state.checkpoint_manager)
            failures=cleanup_errors===nothing ?
                (resolved===nothing ? CleanupFailure[] : resolved.latest_cleanup_failures) : cleanup_errors
            closed=_attempt_cleanup!(failures,:checkpoint_file_close,() -> close(file))
            cleanup_errors===nothing || closed || Simflow._retain_case_resource_owner!(file)
        end
        rethrow()
    end
    try
        close(file)
    catch error
        if comm===nothing && cleanup_errors!==nothing
            Simflow._retain_case_resource_owner!(file)
        end
        comm===nothing || on_collective_error===nothing ||
            on_collective_error(error,catch_backtrace(),file)
        rethrow()
    end
    return result
end

function _checkpoint_writer_directory(directory; manager=nothing, run_state=nothing)
    manager=manager!==nothing ? manager :
        (run_state!==nothing ? _structured_checkpoint_manager(; run_state=run_state) : _structured_checkpoint_manager())
    target=_checkpoint_canonical_path(directory)
    target==manager.directory && return manager,true
    # Custom writer paths are private transaction stages, not arbitrary output
    # destinations. Every MPI participant receives this stage from the owner.
    dirname(target)==manager.directory && !islink(directory) && isdir(target) &&
        startswith(basename(target),".simflow-chk-") &&
        isdir(joinpath(manager.directory,".simflow-checkpoint-owner")) ||
        error("Checkpoint writer requires the manager's output or active staging directory")
    return manager,false
end

function validate_checkpoint_restart_group!(manager,step)
    protect_checkpoint_inputs!(manager,step)
    marker=checkpoint_completion_path(manager.directory,step)
    manifest=checkpoint_scientific_manifest_path(manager.directory,step)
    !_checkpoint_exists(marker) &&
        _checkpoint_exists(joinpath(manager.directory,".simflow-checkpoint-owner")) &&
        error("Unmarked checkpoint cannot be adopted while a manager transaction is unfinished")
    _checkpoint_exists(marker) && !checkpoint_completion_valid(manager.directory,step) &&
        error("Checkpoint completion marker is damaged/incomplete at step $step")
    _checkpoint_exists(marker) || error(
        "Structured restart at step $step requires a schema_version=2 checkpoint " *
        "(missing chk-$step-complete.h5 and chk-$step-manifest.toml). " *
        "Migrate legacy v1/unmarked checkpoints offline using: " *
        "python tools/run_stable.py scripts/migrate_checkpoint_v1_to_v2.jl " *
        "--input-dir <v1_chk_dir> --output-dir <v2_chk_dir> --step $step --case-dir <target_v2_case_dir>",
    )
    schema_version=h5open(marker,"r") do file
        Int(_read_h5_scalar(file["schema_version"]))
    end
    (schema_version==2 && _checkpoint_exists(manifest)) || error(
        "Structured restart at step $step requires completion marker schema_version=2 " *
        "and chk-$step-manifest.toml (found schema_version=$schema_version). " *
        "Migrate legacy v1 checkpoints offline using: " *
        "python tools/run_stable.py scripts/migrate_checkpoint_v1_to_v2.jl " *
        "--input-dir <v1_chk_dir> --output-dir <v2_chk_dir> --step $step --case-dir <target_v2_case_dir>",
    )
    return :managed
end

"""Record logical quiescence only at the closed-payload metadata boundary.

This is not device synchronization or permission to ignore unknown requests.
The normal finalizer still checks transport/device completion and child order.
"""
function _checkpoint_metadata_consumers_completed!(owner)
    owner isa Simflow.CommunicatorResources || return false
    owner.closed && return false
    isempty(owner.entries) && return false
    all(item -> item.handle!==nothing && item.size>0 &&
        !Simflow._communicator_chain_has_pending(owner,item.handle),owner.entries) || return false
    Simflow._communicators_completed!(owner)
    return true
end

function _checkpoint_collective_check(local_error, context; completed_metadata_owner=nothing)
    failed = MPI.Allreduce(local_error === nothing ? 0 : 1, +, MPI.COMM_WORLD)
    failed == 0 && return nothing
    if completed_metadata_owner!==nothing
        # Only the metadata caller supplies this owner, after all parallel
        # payload files have closed. The returned WORLD agreement certifies
        # every consumer stopped before any next consumer. A failed Allreduce
        # never reaches this branch; data/file-close failures supply no owner.
        try
            _checkpoint_metadata_consumers_completed!(completed_metadata_owner)
        catch completion_error
            # Completion evidence is supplementary; retain the original I/O
            # error and conservative owner state if inspection itself fails.
            @error "Checkpoint metadata consumer completion unavailable" exception=(completion_error,catch_backtrace())
        end
    end
    local_error === nothing || @error context exception=local_error
    error("$context ($failed rank(s) failed); previous checkpoints retained")
end

function checkpoint_bdf2_previous_dt(file)
    # Legacy current_dt did not certify usable BDF2 history. Do not infer it.
    haskey(file, "implicit_history_schema_version") || return nothing
    read(file["implicit_history_schema_version"]) == 1 || error("Unsupported implicit checkpoint history schema")
    haskey(file, "bdf2_history_valid") && Bool(read(file["bdf2_history_valid"])) || return nothing
    all(name -> haskey(file, name), ("current_dt", "U", "Un", "U_nm1")) ||
        error("Incomplete BDF2 checkpoint history")
    previous = FT(read(file["current_dt"]))
    isfinite(previous) && previous > zero(FT) || error("Invalid accepted dt in BDF2 checkpoint")
    return previous
end

function checkpointFile(
    tt, time, blocks, world_rank, Block_Nprocs, block_comms;
    current_dt=nothing, ct_point6_temporal_anchors=nothing,
    bdf2_history_valid=false, bc_params=nothing, face_bc=nothing, accepted_epoch=nothing, snapshot_topology=nothing,
    metadata_failure_owner=nothing, avg_count::Integer=0,
    manager=nothing, run_state=nothing, run_id=nothing, force=false,
)
    if chk_out && (accepted_epoch !== nothing || force || tt % step_chk == 0 || tt == maxStep)
        manager_error=try
            manager = manager !== nothing ? manager :
                (run_state !== nothing ? _structured_checkpoint_manager(; run_state=run_state) : _structured_checkpoint_manager())
            nothing
        catch error
            error
        end
        _checkpoint_collective_check(manager_error,"Checkpoint manager preparation failed")
        checkpoint_dir=manager.directory
        transaction=nothing
        # Capture ALL local owners before the first file is opened. Writers
        # consume only these detached arrays/layouts, including POINT6 halos.
        payloads=Dict{Int,Any}()
        capture_error=try
            if accepted_epoch !== nothing
                accepted_epoch isa AcceptedStructuredCheckpointEpoch || error("invalid accepted checkpoint token")
                (accepted_epoch.step,accepted_epoch.time,accepted_epoch.dt)==(tt,time,current_dt) ||
                    error("checkpoint arguments differ from accepted epoch")
            end
            for bid in sort!(collect(keys(blocks)))
                haskey(block_comms,bid) || error("Missing checkpoint communicator for block $bid")
                anchor=ct_point6_temporal_anchors===nothing ? nothing : get(ct_point6_temporal_anchors,bid,nothing)
                payload=_prepare_chk_for_block(blocks[bid];bc_params,face_bc,point_anchor=anchor,
                    accepted_epoch,avg_count)
                if accepted_epoch!==nothing && equation_type==:MHD && ct_mode
                    payload.write_ct_state || error("Accepted CT checkpoint requires staggered face state")
                    Bool(payload.ct_metadata.point6_temporal_anchor) && payload.point6===nothing &&
                        error("Accepted POINT6 checkpoint requires every rank's temporal anchor and halos")
                end
                bdf2_history_valid && !payload.write_implicit_history &&
                    error("Accepted BDF2 checkpoint requires complete U/Un/U_nm1 history")
                payloads[bid]=payload
            end
            nothing
        catch error
            error
        end
        _checkpoint_collective_check(capture_error,"Checkpoint snapshot capture failed")
        accepted_epoch===nothing || _checkpoint_agree_epoch(accepted_epoch)
        snapshot_context=accepted_epoch===nothing ? nothing :
            _checkpoint_snapshot_context(accepted_epoch,payloads,block_comms,world_rank,Block_Nprocs,snapshot_topology; run_state=run_state, run_id=run_id)
        # Fix NFS/GPFS directory creation latency by running mkpath on all ranks
        directory_error = try
            mkpath(checkpoint_dir)
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(directory_error, "Checkpoint directory creation failed")

        # Use the partition's global IDs, with the same ordering on every rank.
        # This also avoids communicator-order deadlocks for ranks owning several
        # blocks. Check ownership before entering any block-local collective.
        expected_ids = collect(0:(length(Block_Nprocs)-1))
        for bid in expected_ids
            owners = MPI.Allreduce(haskey(blocks, bid) ? 1 : 0, +, MPI.COMM_WORLD)
            expected_owners = prod(Block_Nprocs[bid+1])
            owners == expected_owners || error(
                "Checkpoint block $bid has $owners owners, expected $expected_owners; previous checkpoints retained",
            )
        end
        captured_layouts=Dict(bid=>payload.layout for (bid,payload) in payloads)
        captured_anchors=Dict(bid=>payload.point6 for (bid,payload) in payloads if payload.point6!==nothing)
        names=_checkpoint_expected_files(tt,captured_layouts,block_comms,captured_anchors,expected_ids)
        accepted_epoch===nothing || push!(names,"chk-$tt-manifest.toml")
        begin_error=try
            world_rank==0 && (transaction=begin_checkpoint!(manager,tt,names))
            nothing
        catch error
            error
        end
        _checkpoint_collective_check(begin_error,"Checkpoint transaction preparation failed")
        stage=world_rank==0 ? transaction.staging_directory : nothing
        stage=MPI.Comm_size(MPI.COMM_WORLD)==1 ? stage : MPI.bcast(stage,0,MPI.COMM_WORLD)
        primary=false
        try
            for bid in expected_ids
                write_error = try
                    if haskey(blocks, bid)
                        _write_chk_for_block(
                            tt, payloads[bid].layout, block_comms[bid]; payload=payloads[bid], directory=stage, manager=manager,
                        )
                    end
                    nothing
                catch err
                    err
                end
                _checkpoint_collective_check(write_error, "Checkpoint block $bid write failed")
            end

            # Finish scalar attributes on Rank 0 and barrier before parallel SHA256
            # so non-root ranks only read settled, closed payload files.
            attr_error = try
                if world_rank == 0
                    for bid in expected_ids
                        chkname = joinpath(stage, "chk-$(tt)-b$(bid).h5")
                        isfile(chkname) || error("Missing checkpoint file $chkname")
                        _checkpoint_file(chkname, "r+"; manager=manager) do f
                            f["step"] = Int64(tt)
                            f["time"] = Float64(time)
                            current_dt === nothing ||
                                (f["current_dt"] = Float64(current_dt))
                            if Bool(_structured_config_value(:dual_time, false))
                                f["implicit_history_schema_version"] = Int32(1)
                                f["bdf2_history_valid"] = Int8(bdf2_history_valid)
                            end
                            if snapshot_context===nothing
                                _write_ct_checkpoint_metadata!(f)
                            elseif equation_type==:MHD && ct_mode
                                descriptor=first(d for d in snapshot_context.descriptors if d["partition"]["block"]==bid)
                                captured_metadata=(; (Symbol(k)=>v for (k,v) in descriptor["ct_metadata"])...)
                                _write_ct_checkpoint_metadata!(f,captured_metadata)
                            end
                        end
                    end
                end
                nothing
            catch err
                err
            end
            _checkpoint_collective_check(attr_error, "Checkpoint metadata write failed")

            precomputed_digests = accepted_epoch === nothing ? nothing :
                _checkpoint_parallel_sha256(stage, names, tt, MPI.COMM_WORLD)

            # Publish success and reclaim old files only after all files and their
            # metadata have been completed. A root-only exception is collective too.
            metadata_error = try
                if world_rank == 0
                    accepted_epoch===nothing || _write_structured_snapshot_manifest!(stage,tt,names,snapshot_context;
                        precomputed_digests=precomputed_digests)
                    commit_checkpoint!(manager,transaction,expected_ids;
                        precomputed_digests=precomputed_digests)
                end
                nothing
            catch err
                err
            end
            _checkpoint_collective_check(metadata_error, "Checkpoint metadata write failed";
                completed_metadata_owner=metadata_failure_owner)
            cleanup_error = try
              if world_rank == 0
                println(">>> Checkpoint saved at step $tt")
                retain_checkpoints!(manager;current_step=tt) ||
                    error("Checkpoint was published but retention cleanup failed; inspect manager.latest_cleanup_failures")
              end
              nothing
            catch err
                err
            end
            _checkpoint_collective_check(cleanup_error, "Checkpoint cleanup failed")
        catch error
            primary=true
            if world_rank==0 && transaction!==nothing
                _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_transaction_abort,
                    () -> abort_checkpoint!(manager,transaction))
            end
            rethrow()
        finally
            if !primary && world_rank==0 && transaction!==nothing
                abort_checkpoint!(manager,transaction) # Idempotent; committed tx is already closed.
            end
        end
    end
end

function _ct_checkpoint_rank_state_path(tt,b,comm;directory=structured_checkpoint_dir())
    block_rank = comm === nothing ? 0 : MPI.Comm_rank(comm)
    return joinpath(
        directory,
        "chk-$(tt)-b$(b.id)-r$(block_rank)-ctanchor.h5",
    )
end

@inline _checkpoint_host_copy(array::Array) = copy(array)
@inline _checkpoint_host_copy(array) = Array(array)

# A POINT6 sidecar is part of the same accepted capture as the main block.
# In particular, the padded arrays must not be read again after the writer
# starts: the temporal anchor and the committed halos form one representation.
function _prepare_ct_point6_anchor_snapshot(b, point_anchor, layout)
    point_anchor === nothing && return nothing
    background = hasproperty(b, :B0x_face) && b.B0x_face !== nothing ? (
        bx=_checkpoint_host_copy(b.B0x_face),
        by=_checkpoint_host_copy(b.B0y_face),
        bz=_checkpoint_host_copy(b.B0z_face),
        cell=_checkpoint_host_copy(b.B0_cell),
    ) : nothing
    return (
        layout=layout,
        point_anchor=_checkpoint_host_copy(point_anchor),
        committed_q=_checkpoint_host_copy(b.Q),
        committed_u=_checkpoint_host_copy(b.U),
        committed_bx_face=_checkpoint_host_copy(b.Bx_face),
        committed_by_face=_checkpoint_host_copy(b.By_face),
        committed_bz_face=_checkpoint_host_copy(b.Bz_face),
        committed_background=background,
        committed_epert=hasproperty(b, :E_pert) && b.E_pert !== nothing ?
            _checkpoint_host_copy(b.E_pert) : nothing,
        committed_rho_e_aux=hasproperty(b, :rho_e_aux) && b.rho_e_aux !== nothing ?
            _checkpoint_host_copy(b.rho_e_aux) : nothing,
    )
end

function _write_ct_point6_anchor_sidecar!(tt,b,comm,point_anchor;
        directory=structured_checkpoint_dir(),snapshot=nothing,manager=nothing,run_state=nothing)
    if snapshot === nothing
        point_anchor === nothing && return nothing
        layout = (id=Int(b.id), ox=Int(b.ox), oy=Int(b.oy), oz=Int(b.oz),
                  Nx=Int(b.Nx), Ny=Int(b.Ny), Nz=Int(b.Nz), ng=Int(NG))
        snapshot = _prepare_ct_point6_anchor_snapshot(b,point_anchor,layout)
    end
    layout = snapshot.layout
    path = _ct_checkpoint_rank_state_path(tt,layout,comm;directory)
    manager,final_directory=_checkpoint_writer_directory(directory; manager=manager, run_state=run_state)
    final_directory && manager_output_preflight!(manager,tt,[basename(path)])
    _checkpoint_file(path,"w"; manager=manager) do file
        file["Q_point_anchor"] = snapshot.point_anchor
        file["Q_committed"] = snapshot.committed_q
        file["U_committed"] = snapshot.committed_u
        # POINT6 restart bypasses the non-idempotent bootstrap ghost refresh.
        # Persist the complete staggered CT state for the same reason as Q/U:
        # rebuilding only its real faces leaves tangential/periodic face halos
        # inconsistent with the committed low-beta energy carriers.
        file["Bx_face_committed"] = snapshot.committed_bx_face
        file["By_face_committed"] = snapshot.committed_by_face
        file["Bz_face_committed"] = snapshot.committed_bz_face
        if snapshot.committed_background !== nothing
            file["B0x_face_committed"] = snapshot.committed_background.bx
            file["B0y_face_committed"] = snapshot.committed_background.by
            file["B0z_face_committed"] = snapshot.committed_background.bz
            file["B0_cell_committed"] = snapshot.committed_background.cell
        end
        if snapshot.committed_epert !== nothing
            file["E_pert_committed"] = snapshot.committed_epert
        end
        if snapshot.committed_rho_e_aux !== nothing
            file["rho_e_aux_committed"] = snapshot.committed_rho_e_aux
        end
        file["block_id"] = Int64(layout.id)
        file["offset"] = Int64[layout.ox, layout.oy, layout.oz]
        file["local_dims"] = Int64[layout.Nx, layout.Ny, layout.Nz]
        file["ng"] = Int64(layout.ng)
        file["representation"] = CT_POINT6_ANCHOR_REPRESENTATION
        file["ct_state_schema_version"] = CT_CHECKPOINT_STATE_SCHEMA_VERSION
    end
    return nothing
end

function _read_ct_point6_anchor_sidecar(tt, b, comm)
    path = _ct_checkpoint_rank_state_path(tt, b, comm)
    isfile(path) || error(
        "CT checkpoint is missing the rank-local POINT6 temporal anchor $path; " *
        "exact restart requires the same block decomposition and its sidecar",
    )
    return h5open(path, "r") do file
        required = (
            "Q_point_anchor", "Q_committed", "U_committed",
            "Bx_face_committed", "By_face_committed", "Bz_face_committed",
            "block_id", "offset", "local_dims", "ng",
            "representation", "ct_state_schema_version",
        )
        missing = filter(name -> !haskey(file, name), required)
        isempty(missing) || error(
            "POINT6 temporal-anchor sidecar $path is missing " * join(missing, ", "),
        )
        Int(_read_h5_scalar(file["ct_state_schema_version"])) ==
            CT_CHECKPOINT_STATE_SCHEMA_VERSION || error(
            "POINT6 temporal-anchor sidecar $path schema mismatch",
        )
        Int(_read_h5_scalar(file["block_id"])) == b.id || error(
            "POINT6 temporal-anchor sidecar $path block mismatch",
        )
        Tuple(Int.(read(file["offset"]))) == (b.ox, b.oy, b.oz) || error(
            "POINT6 temporal-anchor sidecar $path decomposition offset mismatch",
        )
        Tuple(Int.(read(file["local_dims"]))) == (b.Nx, b.Ny, b.Nz) || error(
            "POINT6 temporal-anchor sidecar $path local-dimension mismatch",
        )
        Int(_read_h5_scalar(file["ng"])) == NG || error(
            "POINT6 temporal-anchor sidecar $path ghost-width mismatch",
        )
        String(_read_h5_scalar(file["representation"])) ==
            CT_POINT6_ANCHOR_REPRESENTATION || error(
            "POINT6 temporal-anchor sidecar $path representation mismatch",
        )
        point_anchor = read(file["Q_point_anchor"])
        committed_q = read(file["Q_committed"])
        committed_u = read(file["U_committed"])
        committed_bx_face = read(file["Bx_face_committed"])
        committed_by_face = read(file["By_face_committed"])
        committed_bz_face = read(file["Bz_face_committed"])
        size(point_anchor) == size(b.Q) || error(
            "POINT6 temporal-anchor sidecar $path shape mismatch: " *
            "checkpoint=$(size(point_anchor)), current=$(size(b.Q))",
        )
        size(committed_q) == size(b.Q) || error(
            "POINT6 committed-Q sidecar $path shape mismatch: " *
            "checkpoint=$(size(committed_q)), current=$(size(b.Q))",
        )
        size(committed_u) == size(b.U) || error(
            "POINT6 committed-U sidecar $path shape mismatch: " *
            "checkpoint=$(size(committed_u)), current=$(size(b.U))",
        )
        for (name, payload, field) in (
            ("Bx", committed_bx_face, b.Bx_face),
            ("By", committed_by_face, b.By_face),
            ("Bz", committed_bz_face, b.Bz_face),
        )
            size(payload) == size(field) || error(
                "POINT6 committed-$name-face sidecar $path shape mismatch: " *
                "checkpoint=$(size(payload)), current=$(size(field))",
            )
        end
        committed_background = if hasproperty(b, :B0x_face) &&
                                  b.B0x_face !== nothing
            background_names = (
                "B0x_face_committed", "B0y_face_committed",
                "B0z_face_committed", "B0_cell_committed",
            )
            missing_background = filter(
                name -> !haskey(file, name), background_names,
            )
            isempty(missing_background) || error(
                "POINT6 sidecar $path is missing the committed background " *
                join(missing_background, ", "),
            )
            payloads = (
                bx=read(file[background_names[1]]),
                by=read(file[background_names[2]]),
                bz=read(file[background_names[3]]),
                cell=read(file[background_names[4]]),
            )
            for (name, payload, field) in (
                ("B0x", payloads.bx, b.B0x_face),
                ("B0y", payloads.by, b.B0y_face),
                ("B0z", payloads.bz, b.B0z_face),
                ("B0_cell", payloads.cell, b.B0_cell),
            )
                size(payload) == size(field) || error(
                    "POINT6 committed-$name sidecar $path shape mismatch: " *
                    "checkpoint=$(size(payload)), current=$(size(field))",
                )
            end
            payloads
        else
            nothing
        end
        committed_epert = if hasproperty(b, :E_pert) && b.E_pert !== nothing
            haskey(file, "E_pert_committed") || error(
                "POINT6 sidecar $path is missing the committed E_pert halo",
            )
            payload = read(file["E_pert_committed"])
            size(payload) == size(b.E_pert) || error(
                "POINT6 committed-E_pert sidecar $path shape mismatch",
            )
            payload
        else
            nothing
        end
        committed_rho_e_aux = if hasproperty(b, :rho_e_aux) &&
                                 b.rho_e_aux !== nothing
            haskey(file, "rho_e_aux_committed") || error(
                "POINT6 sidecar $path is missing the committed rho_e_aux halo",
            )
            payload = read(file["rho_e_aux_committed"])
            size(payload) == size(b.rho_e_aux) || error(
                "POINT6 committed-rho_e_aux sidecar $path shape mismatch",
            )
            payload
        else
            nothing
        end
        (
            point_anchor=point_anchor,
            committed_q=committed_q,
            committed_u=committed_u,
            committed_bx_face=committed_bx_face,
            committed_by_face=committed_by_face,
            committed_bz_face=committed_bz_face,
            committed_background=committed_background,
            committed_epert=committed_epert,
            committed_rho_e_aux=committed_rho_e_aux,
        )
    end
end

# Geometry is not written by CHK. Record its identity during the same capture
# without retaining another complete host mesh. Missing fields are explicit for
# legacy/synthetic callers; an accepted scientific manifest requires all fields.
function _checkpoint_geometry_identity(b)
    names = (:x,:y,:z,:Vol,:Areai,:nxi,:nyi,:nzi,
             :Areaj,:nxj,:nyj,:nzj,:Areak,:nxk,:nyk,:nzk)
    fields = Dict{String,Any}()
    missing = String[]
    for name in names
        if !hasproperty(b,name) || getproperty(b,name) === nothing
            push!(missing,String(name))
            continue
        end
        host = _checkpoint_host_copy(getproperty(b,name))
        context = SHA.SHA2_256_CTX()
        header = "$(name)|$(eltype(host))|$(join(size(host),','))|$(Base.ENDIAN_BOM)\n"
        SHA.update!(context,codeunits(header))
        SHA.update!(context,reinterpret(UInt8,vec(host)))
        fields[String(name)] = Dict{String,Any}(
            "shape"=>collect(size(host)), "precision"=>string(eltype(host)),
            "sha256"=>bytes2hex(SHA.digest!(context)),
        )
    end
    return Dict{String,Any}(
        "available"=>isempty(missing), "fields"=>fields,
        "missing_fields"=>missing, "byte_order"=>string(Base.ENDIAN_BOM),
    )
end

function _prepare_chk_for_block(b; bc_params=nothing, face_bc=nothing,
                                point_anchor=nothing,accepted_epoch=nothing,
                                avg_count::Integer=0)
    Q_interior = Array(@view b.Q[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :])
    write_ct_state = equation_type == :MHD && ct_mode &&
                     b.Bx_face !== nothing
    write_implicit_history = Bool(_structured_config_value(:dual_time, false)) &&
        hasproperty(b, :Un) && b.Un !== nothing &&
        hasproperty(b, :U_nm1) && b.U_nm1 !== nothing
    U_interior = write_ct_state || write_implicit_history ? Array(@view b.U[
        1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :,
    ]) : nothing
    write_epert = write_ct_state &&
        Bool(_structured_config_value(:CT_LOWBETA_CONDITIONING, false)) &&
        Bool(_structured_config_value(
            :external_magnetic_background_splitting, false,
        ))
    write_rho_e_aux = write_ct_state &&
        Bool(_structured_config_value(:CT_DUAL_INTERNAL_ENERGY, false))
    write_epert && (!hasproperty(b, :E_pert) || b.E_pert === nothing) && error(
        "CT low-beta checkpoint requires an allocated E_pert state",
    )
    write_rho_e_aux &&
        (!hasproperty(b, :rho_e_aux) || b.rho_e_aux === nothing) && error(
        "CT dual-energy checkpoint requires an allocated rho_e_aux state",
    )
    E_pert_interior = write_epert ? Array(@view b.E_pert[
        1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG,
    ]) : nothing
    rho_e_aux_interior = write_rho_e_aux ? Array(@view b.rho_e_aux[
        1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG,
    ]) : nothing
    Un_interior = write_implicit_history ? Array(@view b.Un[
        1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :,
    ]) : nothing
    U_nm1_interior = write_implicit_history ? Array(@view b.U_nm1[
        1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :,
    ]) : nothing
    sponge_target_interior = hasproperty(b, :sponge_U_target) &&
        b.sponge_U_target !== nothing ? Array(@view b.sponge_U_target[
            1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :,
        ]) : nothing
    write_q_avg = Bool(_structured_config_value(:average, false)) &&
        hasproperty(b, :Q_avg) && b.Q_avg !== nothing
    Q_avg_interior = write_q_avg ? Array(@view b.Q_avg[
        1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :,
    ]) : nothing
    avg_count = write_q_avg ? Int64(avg_count) : Int64(0)
    avg_density_weighted_flag = write_q_avg && isdefined((@__MODULE__), :avg_density_weighted) &&
        Bool((@__MODULE__).avg_density_weighted)

    lox = b.ox + 1; hix = b.ox + b.Nx
    loy = b.oy + 1; hiy = b.oy + b.Ny
    loz = b.oz + 1; hiz = b.oz + b.Nz

    local Nx_b, Ny_b, Nz_b
    cebl_main = _cebl_main_block_count()
    if isdefined((@__MODULE__), :Nx_b) && length((@__MODULE__).Nx_b) >= b.id + 1
        Nx_b = (@__MODULE__).Nx_b[b.id + 1]
        Ny_b = (@__MODULE__).Ny_b[b.id + 1]
        Nz_b = (@__MODULE__).Nz_b[b.id + 1]
    elseif b.id >= cebl_main && isdefined((@__MODULE__), :cebl_Nx) && isdefined((@__MODULE__), :Ny_b)
        Nx_b = (@__MODULE__).cebl_Nx
        Ny_b = (@__MODULE__).Ny_b[b.id - cebl_main + 1]
        Nz_b = (@__MODULE__).Nz_b[b.id - cebl_main + 1]
    else
        Nx_b = b.Nx; Ny_b = b.Ny; Nz_b = b.Nz
    end

    faces = Dict{String,Array{FT,3}}()
    if write_ct_state
        for (name, axis) in ((:Bx_face,1),(:By_face,2),(:Bz_face,3),
                             (:B0x_face,1),(:B0y_face,2),(:B0z_face,3))
            hasproperty(b,name) && getproperty(b,name) !== nothing || continue
            extent = (b.Nx,b.Ny,b.Nz)
            indices = ntuple(d -> NG+1:NG+extent[d]+(d==axis),3)
            faces[String(name)] = Array(view(getproperty(b,name),indices...))
        end
        all(name -> haskey(faces,name), ("Bx_face","By_face","Bz_face")) ||
            error("CT checkpoint requires all three face fields")
        haskey(faces,"B0x_face") &&
            !all(name -> haskey(faces,name), ("B0y_face","B0z_face")) &&
            error("CT checkpoint requires all three background face fields")
    end
    size(Q_interior,4) == Nprim || error("Checkpoint primitive width mismatch")
    all(extent -> 1 <= extent[1] <= extent[2] <= extent[3],
        ((lox,hix,Nx_b),(loy,hiy,Ny_b),(loz,hiz,Nz_b))) ||
        error("Checkpoint block extent lies outside its global dimensions")
    layout = (
        id=Int(b.id), Nx=Int(b.Nx), Ny=Int(b.Ny), Nz=Int(b.Nz),
        ox=Int(b.ox), oy=Int(b.oy), oz=Int(b.oz), ng=Int(NG),
        rx=hasproperty(b,:rx) ? Int(b.rx) : nothing,
        ry=hasproperty(b,:ry) ? Int(b.ry) : nothing,
        rz=hasproperty(b,:rz) ? Int(b.rz) : nothing,
        Nx_b=Int(Nx_b), Ny_b=Int(Ny_b), Nz_b=Int(Nz_b),
        gather_precursor=Bool(_structured_config_value(:cebl_forcing,false)) &&
            b.id >= cebl_main && !write_ct_state,
    )
    point6 = write_ct_state ?
        _prepare_ct_point6_anchor_snapshot(b,point_anchor,layout) : nothing
    payload = (; Q_interior, write_ct_state, write_implicit_history, U_interior,
             write_epert, write_rho_e_aux, E_pert_interior, rho_e_aux_interior,
             Un_interior, U_nm1_interior, sponge_target_interior,
             Q_avg_interior, avg_count, avg_density_weighted_flag, lox,hix,loy,hiy,loz,hiz,
             Nx_b,Ny_b,Nz_b,faces,layout,point6,
             geometry_identity=_checkpoint_geometry_identity(b),
             ct_metadata=write_ct_state ? _ct_checkpoint_metadata_values() : nothing,
             runtime_controls=_checkpoint_control_payload(b.id,bc_params,face_bc))
    return payload
end

function _write_chk_for_block(tt,b,comm;point_anchor=nothing,payload=nothing,
                              directory=structured_checkpoint_dir(),on_collective_error=nothing,cleanup_errors=nothing,
                              avg_count::Integer=0,manager=nothing,run_state=nothing)
    if payload === nothing
        local_error = try
            payload = _prepare_chk_for_block(b;point_anchor,avg_count)
            nothing
        catch err
            err
        end
        local_failed = local_error === nothing ? 0 : 1
        failed = MPI.Comm_size(comm) == 1 ? local_failed : MPI.Allreduce(local_failed, +, comm)
        failed == 0 || error("Checkpoint payload preparation failed on $failed rank(s)")
    end
    (; Q_interior, write_ct_state, write_implicit_history, U_interior,
       write_epert, write_rho_e_aux, E_pert_interior, rho_e_aux_interior,
       Un_interior, U_nm1_interior, sponge_target_interior, lox,hix,loy,hiy,loz,hiz,
       Nx_b,Ny_b,Nz_b,faces,layout,point6) = payload
    Q_avg_interior = hasproperty(payload, :Q_avg_interior) ? payload.Q_avg_interior : nothing
    avg_count = hasproperty(payload, :avg_count) ? payload.avg_count : Int64(0)
    avg_density_weighted_flag = hasproperty(payload, :avg_density_weighted_flag) ?
        Bool(payload.avg_density_weighted_flag) : false
    point6_ok = (point_anchor === nothing || point6 !== nothing) ? 1 : 0
    if MPI.Comm_size(comm) > 1
        point6_ok = MPI.Allreduce(point6_ok, min, comm)
    end
    point6_ok == 1 || error("POINT6 anchor was not captured in checkpoint payload")
    ng = layout.ng
    schema = Int[write_ct_state,write_implicit_history,write_epert,write_rho_e_aux,
                 haskey(faces,"B0x_face"),Nx_b,Ny_b,Nz_b,size(Q_interior,4),
                 U_interior === nothing ? 0 : size(U_interior,4),
                 sponge_target_interior === nothing ? 0 : size(sponge_target_interior,4),
                 Q_avg_interior === nothing ? 0 : size(Q_avg_interior,4)]
    if MPI.Comm_size(comm) > 1
        MPI.Allreduce(schema,min,comm) == MPI.Allreduce(schema,max,comm) ||
            error("Checkpoint schema differs between ranks of block $(layout.id)")
    end
    destination_error=try
        manager,final_directory=_checkpoint_writer_directory(directory; manager=manager, run_state=run_state)
        final_directory && manager_output_preflight!(manager,tt,["chk-$(tt)-b$(layout.id).h5"])
        nothing
    catch error
        error
    end
    destination_failed=destination_error===nothing ? 0 : 1
    failed=MPI.Comm_size(comm)==1 ? destination_failed : MPI.Allreduce(destination_failed,+,comm)
    failed==0 || error("Checkpoint destination validation failed on $failed rank(s)")
    chkname = joinpath(directory,"chk-$(tt)-b$(layout.id).h5")
    if layout.gather_precursor
        # Legacy hydro precursor output uses serial HDF5 after gathering.
        # Generic blocks (including CT blocks) use the complete writer below.
        g_Q = _gather_block_data(Q_interior, layout, comm, Nx_b, Ny_b, Nz_b)
        g_U = write_implicit_history ?
            _gather_block_data(U_interior, layout, comm, Nx_b, Ny_b, Nz_b) : nothing
        g_Un = write_implicit_history ?
            _gather_block_data(Un_interior, layout, comm, Nx_b, Ny_b, Nz_b) : nothing
        g_U_nm1 = write_implicit_history ?
            _gather_block_data(U_nm1_interior, layout, comm, Nx_b, Ny_b, Nz_b) : nothing
        g_sponge_target = sponge_target_interior === nothing ? nothing :
            _gather_block_data(sponge_target_interior, layout, comm, Nx_b, Ny_b, Nz_b)
        g_Q_avg = Q_avg_interior === nothing ? nothing :
            _gather_block_data(Q_avg_interior, layout, comm, Nx_b, Ny_b, Nz_b)
        precursor_err = nothing
        if MPI.Comm_rank(comm) == 0
            try
                _checkpoint_file(chkname,"w"; manager=manager) do _h5f
                    _h5f["Q"] = g_Q
                    g_sponge_target === nothing || (_h5f["sponge_U_target"] = g_sponge_target)
                    g_Q_avg === nothing || (_h5f["Q_avg"] = g_Q_avg)
                    if write_implicit_history
                        _h5f["U"] = g_U
                        _h5f["Un"] = g_Un
                        _h5f["U_nm1"] = g_U_nm1
                    end
                end
            catch err
                precursor_err = err
            end
        end
        p_flag = precursor_err === nothing ? 0 : 1
        p_failed = MPI.Comm_size(comm) == 1 ? p_flag : MPI.Allreduce(p_flag, +, comm)
        if p_failed != 0
            precursor_err !== nothing ? throw(precursor_err) : error("Precursor checkpoint rank-0 HDF5 write failed for block $(layout.id)")
        end
    else
        # Main-flow checkpoint: Parallel collective HDF5
        single_rank = MPI.Comm_size(comm) == 1
        _checkpoint_file(chkname,"w",single_rank ? nothing : comm;on_collective_error,cleanup_errors,manager=manager) do _h5f
            if single_rank
                _h5f["Q"] = Array(Q_interior)
                U_interior === nothing || (_h5f["U"] = U_interior)
                sponge_target_interior === nothing ||
                    (_h5f["sponge_U_target"] = sponge_target_interior)
                Q_avg_interior === nothing || (_h5f["Q_avg"] = Q_avg_interior)
                if write_implicit_history
                    _h5f["Un"] = Un_interior
                    _h5f["U_nm1"] = U_nm1_interior
                end
                if write_ct_state
                    write_epert && (_h5f["E_pert"] = E_pert_interior)
                    write_rho_e_aux &&
                        (_h5f["rho_e_aux"] = rho_e_aux_interior)
                    _h5f["Bx_face"] = faces["Bx_face"]
                    _h5f["By_face"] = faces["By_face"]
                    _h5f["Bz_face"] = faces["Bz_face"]
                    if haskey(faces,"B0x_face")
                        _h5f["B0x_face"] = faces["B0x_face"]
                        _h5f["B0y_face"] = faces["B0y_face"]
                        _h5f["B0z_face"] = faces["B0z_face"]
                    end
                    _write_ct_checkpoint_metadata!(_h5f,payload.ct_metadata)
                end
            else
                dset = create_dataset(
                    _h5f, "Q", datatype(FT),
                    dataspace(Nx_b, Ny_b, Nz_b, Nprim);
                    chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b, Nprim), FT),
                    dxpl_mpio=:collective
                )
                dset[lox:hix, loy:hiy, loz:hiz, :] = Q_interior
                if sponge_target_interior !== nothing
                    components = size(sponge_target_interior, 4)
                    sponge_dset = create_dataset(
                        _h5f, "sponge_U_target", datatype(FT),
                        dataspace(Nx_b, Ny_b, Nz_b, components);
                        chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b, components), FT), dxpl_mpio=:collective,
                    )
                    sponge_dset[lox:hix, loy:hiy, loz:hiz, :] = sponge_target_interior
                end
                if Q_avg_interior !== nothing
                    avg_components = size(Q_avg_interior, 4)
                    q_avg_dset = create_dataset(
                        _h5f, "Q_avg", datatype(FT),
                        dataspace(Nx_b, Ny_b, Nz_b, avg_components);
                        chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b, avg_components), FT),
                        dxpl_mpio=:collective,
                    )
                    q_avg_dset[lox:hix, loy:hiy, loz:hiz, :] = Q_avg_interior
                end
                if write_implicit_history
                    for (name, data) in (("Un", Un_interior),
                                         ("U_nm1", U_nm1_interior))
                        history_dset = create_dataset(
                            _h5f, name, datatype(FT),
                            dataspace(Nx_b, Ny_b, Nz_b, size(data, 4));
                            chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b, size(data, 4)), FT),
                            dxpl_mpio=:collective,
                        )
                        history_dset[lox:hix, loy:hiy, loz:hiz, :] = data
                    end
                end
                if U_interior !== nothing
                    u_dset = create_dataset(
                        _h5f, "U", datatype(FT),
                        dataspace(Nx_b, Ny_b, Nz_b, Ncell_cons);
                        chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b, Ncell_cons), FT),
                        dxpl_mpio=:collective,
                    )
                    u_dset[lox:hix, loy:hiy, loz:hiz, :] = U_interior
                end
                if write_ct_state
                    for (name, data) in (
                        ("E_pert", E_pert_interior),
                        ("rho_e_aux", rho_e_aux_interior),
                    )
                        data === nothing && continue
                        auxiliary_dset = create_dataset(
                            _h5f, name, datatype(FT),
                            dataspace(Nx_b, Ny_b, Nz_b);
                            chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b), FT),
                            dxpl_mpio=:collective,
                        )
                        auxiliary_dset[lox:hix, loy:hiy, loz:hiz] = data
                    end

                    face_specs = (
                        (
                            "Bx_face",
                            (Nx_b+1, Ny_b, Nz_b),
                            (layout.ox == 0 ? ng+1 : ng+2, ng+1, ng+1),
                            (ng+layout.Nx+1, ng+layout.Ny, ng+layout.Nz),
                            (layout.ox == 0 ? layout.ox+1 : layout.ox+2, layout.oy+1, layout.oz+1),
                            (layout.ox+layout.Nx+1, layout.oy+layout.Ny, layout.oz+layout.Nz),
                        ),
                        (
                            "By_face",
                            (Nx_b, Ny_b+1, Nz_b),
                            (ng+1, layout.oy == 0 ? ng+1 : ng+2, ng+1),
                            (ng+layout.Nx, ng+layout.Ny+1, ng+layout.Nz),
                            (layout.ox+1, layout.oy == 0 ? layout.oy+1 : layout.oy+2, layout.oz+1),
                            (layout.ox+layout.Nx, layout.oy+layout.Ny+1, layout.oz+layout.Nz),
                        ),
                        (
                            "Bz_face",
                            (Nx_b, Ny_b, Nz_b+1),
                            (ng+1, ng+1, layout.oz == 0 ? ng+1 : ng+2),
                            (ng+layout.Nx, ng+layout.Ny, ng+layout.Nz+1),
                            (layout.ox+1, layout.oy+1, layout.oz == 0 ? layout.oz+1 : layout.oz+2),
                            (layout.ox+layout.Nx, layout.oy+layout.Ny, layout.oz+layout.Nz+1),
                        ),
                    )
                    if haskey(faces,"B0x_face")
                        face_specs = (
                            face_specs...,
                            (
                                "B0x_face",
                                (Nx_b+1, Ny_b, Nz_b),
                                (layout.ox == 0 ? ng+1 : ng+2, ng+1, ng+1),
                                (ng+layout.Nx+1, ng+layout.Ny, ng+layout.Nz),
                                (layout.ox == 0 ? layout.ox+1 : layout.ox+2, layout.oy+1, layout.oz+1),
                                (layout.ox+layout.Nx+1, layout.oy+layout.Ny, layout.oz+layout.Nz),
                            ),
                            (
                                "B0y_face",
                                (Nx_b, Ny_b+1, Nz_b),
                                (ng+1, layout.oy == 0 ? ng+1 : ng+2, ng+1),
                                (ng+layout.Nx, ng+layout.Ny+1, ng+layout.Nz),
                                (layout.ox+1, layout.oy == 0 ? layout.oy+1 : layout.oy+2, layout.oz+1),
                                (layout.ox+layout.Nx, layout.oy+layout.Ny+1, layout.oz+layout.Nz),
                            ),
                            (
                                "B0z_face",
                                (Nx_b, Ny_b, Nz_b+1),
                                (ng+1, ng+1, layout.oz == 0 ? ng+1 : ng+2),
                                (ng+layout.Nx, ng+layout.Ny, ng+layout.Nz+1),
                                (layout.ox+1, layout.oy+1, layout.oz == 0 ? layout.oz+1 : layout.oz+2),
                                (layout.ox+layout.Nx, layout.oy+layout.Ny, layout.oz+layout.Nz+1),
                            ),
                        )
                    end
                    for (name, global_dims, local_lo, local_hi,
                         global_lo, global_hi) in face_specs
                        face_dset = create_dataset(
                            _h5f, name, datatype(FT), dataspace(global_dims...);
                            chunk=structured_hdf5_chunk(global_dims, FT), dxpl_mpio=:collective,
                        )
                        face_dset[
                            global_lo[1]:global_hi[1],
                            global_lo[2]:global_hi[2],
                            global_lo[3]:global_hi[3],
                        ] = faces[name][
                            local_lo[1]-ng:local_hi[1]-ng,
                            local_lo[2]-ng:local_hi[2]-ng,
                            local_lo[3]-ng:local_hi[3]-ng,
                        ]
                    end
                end
            end
        end
    end
    MPI.Comm_size(comm) > 1 && MPI.Barrier(comm)
    ctrl_err = nothing
    if MPI.Comm_rank(comm) == 0
        try
            _checkpoint_file(chkname,"r+";cleanup_errors,manager=manager) do file
                _write_structured_control_checkpoint!(file,payload.runtime_controls)
                if Q_avg_interior !== nothing
                    file["global_avg_count"] = Int64(avg_count)
                    file["avg_density_weighted"] = UInt8(avg_density_weighted_flag ? 1 : 0)
                end
            end
        catch err
            ctrl_err = err
        end
    end
    c_flag = ctrl_err === nothing ? 0 : 1
    c_failed = MPI.Comm_size(comm) == 1 ? c_flag : MPI.Allreduce(c_flag, +, comm)
    if c_failed != 0
        ctrl_err !== nothing ? throw(ctrl_err) : error("Checkpoint rank-0 control update failed for block $(layout.id)")
    end
    point6 === nothing || _write_ct_point6_anchor_sidecar!(
        tt,layout,comm,nothing;directory,snapshot=point6,manager=manager,
    )
    Q_interior = nothing; U_interior = nothing
    E_pert_interior = nothing; rho_e_aux_interior = nothing
    GC.gc()
end

