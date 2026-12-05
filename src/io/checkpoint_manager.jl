# A checkpoint is published by its completion marker. File moves are not a
# filesystem transaction, and this contract does not promise crash durability.
import SHA

for checkpoint_binding in (:CleanupFailure,:CleanupFailures,:_attempt_cleanup!,
                           :_throw_cleanup_failures)
    if !isdefined(@__MODULE__,checkpoint_binding)
        if !isdefined(@__MODULE__,:Simflow)
            import Simflow
        end
        @eval import .Simflow: $checkpoint_binding
    end
end

mutable struct CheckpointManager
    directory::String
    keep_num::Int
    protected_steps::Set{Int64}
    protected_paths::Set{String}
    protected_identities::Set{Tuple{UInt,UInt}}
    latest_cleanup_failures::Vector{CleanupFailure}
    move_file::Any
    remove_path::Any
    active_transaction::Any
    owned_staging::Union{Nothing,String}
    owned_staging_identity::Union{Nothing,Tuple{UInt,UInt}}
    owned_lock::Union{Nothing,String}
    owned_lock_identity::Union{Nothing,Tuple{UInt,UInt}}
    lock_cleanup_attempted::Bool
end

mutable struct CheckpointTransaction
    manager::CheckpointManager
    staging_directory::String
    step::Int64
    expected_files::Vector{String}
    status::Symbol
    owner_lock::String
    promoted_files::Vector{Pair{String,Tuple{UInt,UInt}}}
    cleanup_attempted::Bool
end

_checkpoint_identity(path) = let info=stat(path)
    (info.device,info.inode)
end
_checkpoint_exists(path) = ispath(path) || islink(path)

function _checkpoint_canonical_path(path)
    absolute=normpath(abspath(path))
    _checkpoint_exists(absolute) && !islink(absolute) && return realpath(absolute)
    ispath(absolute) && return realpath(absolute)
    parent=dirname(absolute)
    parent==absolute && return absolute
    return joinpath(_checkpoint_canonical_path(parent),basename(absolute))
end

function CheckpointManager(directory::AbstractString;keep_num::Integer=0,
                           protected_steps=Int[],protected_paths=String[],
                           move_file=(source,target)->mv(source,target;force=false),
                           remove_path=(path,recursive)->rm(path;recursive,force=false))
    keep_num>=0 || throw(ArgumentError("checkpoint keep_num must be nonnegative"))
    manager=CheckpointManager(_checkpoint_canonical_path(directory),Int(keep_num),
        Set(Int64.(protected_steps)),Set{String}(),Set{Tuple{UInt,UInt}}(),
        CleanupFailure[],move_file,remove_path,nothing,nothing,nothing,nothing,nothing,false)
    all(>=(0),manager.protected_steps) ||
        throw(ArgumentError("protected checkpoint steps must be nonnegative"))
    for path in protected_paths
        _protect_checkpoint_path!(manager,path)
    end
    return manager
end

checkpoint_completion_path(directory::AbstractString,step::Integer) =
    joinpath(directory,"chk-$step-complete.h5")
checkpoint_completion_path(manager::CheckpointManager,step::Integer) =
    checkpoint_completion_path(manager.directory,step)

checkpoint_scientific_manifest_path(directory::AbstractString,step::Integer) =
    joinpath(directory,"chk-$step-manifest.toml")
checkpoint_scientific_manifest_path(manager::CheckpointManager,step::Integer) =
    checkpoint_scientific_manifest_path(manager.directory,step)

function _checkpoint_file_step(name::AbstractString)
    matched=match(r"^chk-(\d+)-(?:b\d+(?:-r\d+-ctanchor)?\.h5|complete\.h5|manifest\.toml)$",name)
    return matched===nothing ? nothing : tryparse(Int64,matched.captures[1])
end

function _validate_checkpoint_names(step,names)
    step>=0 || throw(ArgumentError("checkpoint step must be nonnegative"))
    !isempty(names) && allunique(names) ||
        throw(ArgumentError("checkpoint needs a nonempty unique file list"))
    for name in names
        matched=match(r"^chk-(\d+)-(?:b\d+(?:-r\d+-ctanchor)?\.h5|manifest\.toml)$",name)
        matched!==nothing && tryparse(Int64,matched.captures[1])==step ||
            throw(ArgumentError("invalid checkpoint member $name for step $step"))
    end
    return nothing
end

_checkpoint_member_block_id(name) = parse(Int64,
    match(r"^chk-\d+-b(\d+)(?:-r\d+-ctanchor)?\.h5$",name).captures[1])

_checkpoint_has_scientific_manifest(step,names) = "chk-$step-manifest.toml" in names
_checkpoint_member_in_group(step,name,block_ids) =
    name=="chk-$step-manifest.toml" || _checkpoint_member_block_id(name) in block_ids

# Scientific metadata is a non-block member of the same group. Keep it after
# every payload for publication AND retention, independent of caller ordering.
function _checkpoint_ordered_members(step,names)
    manifest="chk-$step-manifest.toml"
    payloads=String[name for name in names if name!=manifest]
    manifest in names && push!(payloads,manifest)
    return payloads
end

const _CHECKPOINT_SHA256_CHUNK_BYTES = 4 * 1024 * 1024

_is_valid_sha256_hex(digest::AbstractString) =
    ncodeunits(digest) == 64 && all(c -> ('0' <= c <= '9') || ('a' <= c <= 'f'), digest)
_is_valid_sha256_hex(::Any) = false

function _checkpoint_file_sha256(path)
    ctx = SHA.SHA256_CTX()
    buf = Vector{UInt8}(undef, _CHECKPOINT_SHA256_CHUNK_BYTES)
    open(path, "r") do input
        while !eof(input)
            n = readbytes!(input, buf, length(buf))
            n > 0 && SHA.update!(ctx, view(buf, 1:n))
        end
    end
    return bytes2hex(SHA.digest!(ctx))
end

function _protect_checkpoint_path!(manager,path)
    absolute=normpath(abspath(path))
    push!(manager.protected_paths,absolute)
    push!(manager.protected_paths,_checkpoint_canonical_path(absolute))
    if ispath(absolute)
        identity=_checkpoint_identity(absolute)
        identity[2]!=0 && push!(manager.protected_identities,identity)
    end
    return nothing
end

function protect_checkpoint_paths!(manager::CheckpointManager,paths)
    for path in paths
        _protect_checkpoint_path!(manager,path)
    end
    return manager
end

function protect_checkpoint_inputs!(manager::CheckpointManager,step::Integer;
                                    directory=manager.directory)
    step>=0 || throw(ArgumentError("checkpoint step must be nonnegative"))
    push!(manager.protected_steps,Int64(step))
    source=_checkpoint_canonical_path(directory)
    _protect_checkpoint_path!(manager,checkpoint_completion_path(source,step))
    if isdir(source)
        for name in readdir(source)
            _checkpoint_file_step(name)==step || continue
            _protect_checkpoint_path!(manager,joinpath(source,name))
        end
    end
    return manager
end

function _checkpoint_path_protected(manager,path)
    absolute=normpath(abspath(path))
    absolute in manager.protected_paths && return true
    _checkpoint_canonical_path(absolute) in manager.protected_paths && return true
    if ispath(absolute)
        identity=_checkpoint_identity(absolute)
        return identity[2]!=0 && identity in manager.protected_identities
    end
    return false
end

function manager_output_preflight!(manager::CheckpointManager,step::Integer,names)
    _validate_checkpoint_names(step,names)
    step in manager.protected_steps &&
        error("Checkpoint step $step is a borrowed restart input and cannot be replaced")
    for name in [String.(names);"chk-$step-complete.h5"]
        path=joinpath(manager.directory,name)
        _checkpoint_path_protected(manager,path) &&
            error("Checkpoint output would replace protected input $path")
        _checkpoint_exists(path) && error(
            "Checkpoint destination $path already exists; use a new output branch")
    end
    return nothing
end

function _acquire_checkpoint_lock!(manager)
    manager.owned_lock===nothing || error("Checkpoint manager already owns a transaction")
    manager.owned_staging===nothing || error("Checkpoint manager has unresolved staging cleanup")
    mkpath(manager.directory)
    lock=joinpath(manager.directory,".simflow-checkpoint-owner")
    # mkdir is the ownership claim. Never remove another owner's stale lock.
    mkdir(lock)
    manager.owned_lock=lock
    manager.lock_cleanup_attempted=false
    try
        manager.owned_lock_identity=_checkpoint_identity(lock)
    catch
        _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_owner_lock,
            ()->_release_checkpoint_lock!(manager))
        rethrow()
    end
    return lock
end

function _release_checkpoint_lock!(manager)
    lock=manager.owned_lock
    lock===nothing && return nothing
    manager.lock_cleanup_attempted && return nothing
    manager.lock_cleanup_attempted=true
    expected=manager.owned_lock_identity
    if _checkpoint_exists(lock)
        !islink(lock) && isdir(lock) &&
            (expected===nothing || _checkpoint_identity(lock)==expected) ||
            error("Refusing to remove a foreign checkpoint owner lock $lock")
        manager.remove_path(lock,false)
    end
    manager.owned_lock=nothing
    manager.owned_lock_identity=nothing
    return nothing
end

function begin_checkpoint!(manager::CheckpointManager,step::Integer,
                           expected_files::Vector{String})
    empty!(manager.latest_cleanup_failures)
    manager.active_transaction===nothing || error("Checkpoint transaction is already active")
    manager_output_preflight!(manager,step,expected_files)
    try
        lock=_acquire_checkpoint_lock!(manager)
        # Recheck after taking the shared lock; partial files are never adopted.
        manager_output_preflight!(manager,step,expected_files)
        staging=mktempdir(manager.directory;prefix=".simflow-chk-$step-",cleanup=false)
        manager.owned_staging=staging
        manager.owned_staging_identity=_checkpoint_identity(staging)
        tx=CheckpointTransaction(manager,staging,Int64(step),copy(expected_files),
            :staging,lock,Pair{String,Tuple{UInt,UInt}}[],false)
        manager.active_transaction=tx
        return tx
    catch
        if manager.owned_staging!==nothing
            _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_staging) do
                staging=manager.owned_staging
                dirname(staging)==manager.directory &&
                    startswith(basename(staging),".simflow-chk-$step-") &&
                    !islink(staging) && isdir(staging) ||
                    error("Refusing to remove a foreign checkpoint staging directory")
                identity=manager.owned_staging_identity
                identity!==nothing && identity[2]!=0 && _checkpoint_identity(staging)==identity ||
                    error("Checkpoint staging identity changed before preparation completed")
                manager.remove_path(staging,true)
            end
            if !ispath(manager.owned_staging)
                manager.owned_staging=nothing
                manager.owned_staging_identity=nothing
            end
        end
        _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_owner_lock,
            ()->_release_checkpoint_lock!(manager))
        rethrow()
    end
end

function _require_checkpoint_transaction(manager,tx)
    tx.manager===manager || throw(ArgumentError("transaction belongs to another manager"))
    manager.active_transaction===tx || error("Checkpoint transaction is not owned by this manager")
    staging=tx.staging_directory
    staging==manager.owned_staging && !isempty(staging) &&
        dirname(staging)==manager.directory &&
        startswith(basename(staging),".simflow-chk-$(tx.step)-") ||
        error("Refusing a foreign checkpoint staging directory")
    tx.owner_lock==manager.owned_lock || error("Checkpoint owner lock mismatch")
    return nothing
end

function _cleanup_checkpoint_transaction!(manager,tx;retain_lock::Bool=false)
    _require_checkpoint_transaction(manager,tx)
    tx.cleanup_attempted && return nothing
    tx.cleanup_attempted=true
    _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_staging) do
        staging=tx.staging_directory
        if _checkpoint_exists(staging)
            !islink(staging) && isdir(staging) &&
                manager.owned_staging_identity!==nothing &&
                manager.owned_staging_identity[2]!=0 &&
                _checkpoint_identity(staging)==manager.owned_staging_identity ||
                error("Refusing to remove a foreign checkpoint staging directory")
            manager.remove_path(staging,true)
        end
    end
    if !retain_lock
        _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_owner_lock,
            ()->_release_checkpoint_lock!(manager))
    end
    if !_checkpoint_exists(tx.staging_directory) && manager.owned_lock===nothing
        manager.active_transaction=nothing
        manager.owned_staging=nothing
        manager.owned_staging_identity=nothing
    end
    return nothing
end

function abort_checkpoint!(manager::CheckpointManager,tx::CheckpointTransaction)
    tx.manager===manager || throw(ArgumentError("transaction belongs to another manager"))
    tx.status in (:committed,:aborted) && return nothing
    _cleanup_checkpoint_transaction!(manager,tx)
    tx.status=:aborted
    _throw_cleanup_failures(manager.latest_cleanup_failures)
    return nothing
end

function _checkpoint_manifest(directory,step)
    marker=checkpoint_completion_path(directory,step)
    isfile(marker) || return nothing
    return h5open(marker,"r") do file
        all(name->haskey(file,name),("schema_version","step","block_ids","files","sizes")) ||
            return nothing
        version=read(file["schema_version"])
        version in (1,2) && read(file["step"])==step || return nothing
        ids=read(file["block_ids"])
        names=String.(read(file["files"]))
        sizes=read(file["sizes"])
        !isempty(ids) && allunique(ids) && all(>=(0),ids) &&
            length(names)==length(sizes) || return nothing
        _validate_checkpoint_names(step,names)
        all(bid->"chk-$step-b$bid.h5" in names,ids) || return nothing
        all(name->_checkpoint_member_in_group(step,name,ids),names) || return nothing
        scientific=_checkpoint_has_scientific_manifest(step,names)
        (version==2)==scientific || return nothing
        all(zip(names,sizes)) do (name,bytes)
            bytes>=0 && isfile(joinpath(directory,name)) &&
                filesize(joinpath(directory,name))==bytes
        end || return nothing
        if version==2
            haskey(file,"sha256") || return nothing
            digests=String.(read(file["sha256"]))
            length(digests)==length(names) &&
                all(digest->occursin(r"^[0-9a-f]{64}$",digest),digests) || return nothing
            all(zip(names,digests)) do (name,digest)
                _checkpoint_file_sha256(joinpath(directory,name))==digest
            end || return nothing
        end
        return (block_ids=ids,files=names,sizes=sizes)
    end
end

function checkpoint_completion_valid(directory::AbstractString,step::Integer)
    try
        return _checkpoint_manifest(directory,step)!==nothing
    catch
        return false # Invalid marker never authorizes retention or legacy fallback.
    end
end
checkpoint_completion_valid(manager::CheckpointManager,step::Integer) =
    checkpoint_completion_valid(manager.directory,step)

function _validate_checkpoint_members(directory,step,block_ids,names;exact=false)
    _validate_checkpoint_names(step,names)
    !isempty(block_ids) && allunique(block_ids) && all(>=(0),block_ids) ||
        throw(ArgumentError("checkpoint block IDs must be nonempty, unique and nonnegative"))
    all(bid->"chk-$step-b$bid.h5" in names,block_ids) ||
        error("Cannot publish an incomplete checkpoint at step $step")
    all(name->_checkpoint_member_in_group(step,name,block_ids),names) ||
        error("Checkpoint member block is outside the declared block group")
    exact && Set(readdir(directory))!=Set(names) &&
        error("Checkpoint staging members differ from the declared snapshot group")
    for name in names
        path=joinpath(directory,name)
        isfile(path) && !islink(path) && stat(path).nlink==1 ||
            error("Checkpoint member is missing, linked or not a regular file: $path")
    end
    return nothing
end

function _write_checkpoint_marker!(manager,directory,step,block_ids,names;precomputed_digests=nothing)
    path=checkpoint_completion_path(directory,step)
    temporary=path*".tmp"
    !_checkpoint_exists(path) && !_checkpoint_exists(temporary) ||
        error("Checkpoint marker destination already exists")
    # The caller closes all payload/manifest handles before this boundary.
    # Schema 2 certifies the final bytes, including scientific metadata; the
    # completion marker itself is deliberately outside the hash inventory.
    scientific=_checkpoint_has_scientific_manifest(step,names)
    manifest_name="chk-$step-manifest.toml"
    sizes=Int64[filesize(joinpath(directory,name)) for name in names]
    digests=if scientific
        String[
            if name!=manifest_name && precomputed_digests!==nothing &&
               haskey(precomputed_digests,name) && _is_valid_sha256_hex(precomputed_digests[name])
                String(precomputed_digests[name])
            else
                _checkpoint_file_sha256(joinpath(directory,name))
            end
            for name in names
        ]
    else
        nothing
    end
    file=h5open(temporary,"w")
    primary_failure=false
    try
        file["schema_version"]=Int32(scientific ? 2 : 1)
        file["step"]=Int64(step)
        file["block_ids"]=Int64.(block_ids)
        file["files"]=String.(names)
        file["sizes"]=sizes
        scientific && (file["sha256"]=digests)
    catch
        primary_failure=true
        rethrow()
    finally
        if primary_failure
            _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_marker_close,
                ()->close(file))
        else
            close(file)
        end
    end
    manager.move_file(temporary,path)
    return nothing
end

function publish_checkpoint_marker!(manager::CheckpointManager,step::Integer,
                                    block_ids,expected_names;
                                    directory=manager.directory,
                                    precomputed_digests=nothing)
    target=_checkpoint_canonical_path(directory)
    _validate_checkpoint_members(target,step,block_ids,expected_names)
    path=checkpoint_completion_path(target,step)
    _checkpoint_path_protected(manager,path) && error("Checkpoint marker is protected input")
    step in manager.protected_steps && error("Checkpoint step is protected input")
    staging=manager.active_transaction!==nothing && target==manager.owned_staging
    staging || target==manager.directory || error("Checkpoint marker directory is not manager-owned")
    if staging
        _write_checkpoint_marker!(manager,target,step,block_ids,expected_names;precomputed_digests)
    else
        empty!(manager.latest_cleanup_failures)
        _acquire_checkpoint_lock!(manager)
        try
            _write_checkpoint_marker!(manager,target,step,block_ids,expected_names;precomputed_digests)
        catch
            _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_owner_lock,
                ()->_release_checkpoint_lock!(manager))
            rethrow()
        end
        _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_owner_lock,
            ()->_release_checkpoint_lock!(manager))
        _throw_cleanup_failures(manager.latest_cleanup_failures)
    end
    return nothing
end

"""
    commit_checkpoint!(manager, tx, block_ids; precomputed_digests=nothing)

Publish exactly `tx.expected_files` and the completion marker. To publish a
scientific snapshot, include `chk-<step>-manifest.toml` in `expected_files`
when beginning the transaction, then write and close it in the private staging
directory along with all payloads. Its scientific schema and accepted epoch
are the producer's contract; this manager certifies the complete file bytes.
Such groups use completion schema 2 with SHA256 for every declared member.
Groups without a scientific manifest retain legacy completion schema 1.
"""
function commit_checkpoint!(manager::CheckpointManager,tx::CheckpointTransaction,block_ids;
                            precomputed_digests=nothing)
    _require_checkpoint_transaction(manager,tx)
    tx.status===:staging || error("Checkpoint transaction cannot be committed twice")
    try
        _validate_checkpoint_members(tx.staging_directory,tx.step,block_ids,tx.expected_files;exact=true)
        manager_output_preflight!(manager,tx.step,tx.expected_files)
        publish_checkpoint_marker!(manager,tx.step,block_ids,tx.expected_files;
            directory=tx.staging_directory,precomputed_digests)
        marker="chk-$(tx.step)-complete.h5"
        # Payloads, then scientific metadata, then the visible commit marker.
        for name in [_checkpoint_ordered_members(tx.step,tx.expected_files);marker]
            source=joinpath(tx.staging_directory,name)
            target=joinpath(manager.directory,name)
            !_checkpoint_exists(target) || error("Checkpoint destination appeared during publication")
            push!(tx.promoted_files,target=>_checkpoint_identity(source))
            manager.move_file(source,target)
        end
        tx.status=:committed
    catch
        tx.status=:failed
        for (path,identity) in Iterators.reverse(tx.promoted_files)
            _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_promotion) do
                _checkpoint_exists(path) || return nothing
                !islink(path) && isfile(path) && identity[2]!=0 &&
                    _checkpoint_identity(path)==identity &&
                    !_checkpoint_path_protected(manager,path) ||
                    error("Refusing to remove a foreign promoted checkpoint file $path")
                manager.remove_path(path,false)
            end
        end
        # A failed rollback leaves final-name fragments that an unmarked legacy
        # reader could otherwise mistake for old input. Keep the owned lock and
        # failed transaction reachable until an operator resolves the files.
        unresolved_promotion=any(pair->_checkpoint_exists(first(pair)),tx.promoted_files)
        _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_transaction,
            ()->_cleanup_checkpoint_transaction!(manager,tx;retain_lock=unresolved_promotion))
        tx.status=:aborted
        rethrow()
    end
    _cleanup_checkpoint_transaction!(manager,tx)
    _throw_cleanup_failures(manager.latest_cleanup_failures)
    return nothing
end

function _checkpoint_group_protected(manager,step,manifest)
    step in manager.protected_steps && return true
    for name in [manifest.files;"chk-$step-complete.h5"]
        path=joinpath(manager.directory,name)
        (_checkpoint_path_protected(manager,path) || islink(path) || stat(path).nlink!=1) &&
            return true
    end
    return false
end

function retain_checkpoints!(manager::CheckpointManager;current_step=nothing,
                             keep_num::Integer=manager.keep_num)
    empty!(manager.latest_cleanup_failures)
    keep_num>=0 || throw(ArgumentError("checkpoint keep_num must be nonnegative"))
    keep_num>0 || return true
    acquired=false
    try
        _acquire_checkpoint_lock!(manager)
        acquired=true
        groups=Dict{Int64,Any}()
        for name in readdir(manager.directory)
            matched=match(r"^chk-(\d+)-complete\.h5$",name)
            matched===nothing && continue
            step=tryparse(Int64,matched.captures[1])
            step===nothing && continue
            checkpoint_completion_valid(manager,step) || continue
            manifest=_checkpoint_manifest(manager.directory,step)
            _checkpoint_group_protected(manager,step,manifest) && continue
            groups[step]=manifest
        end
        steps=sort!(collect(keys(groups)))
        keep=Set(last(steps,min(length(steps),keep_num)))
        if current_step!==nothing && haskey(groups,current_step) && !(current_step in keep)
            isempty(keep) || delete!(keep,minimum(keep))
            push!(keep,current_step)
        end
        for step in steps
            step in keep && continue
            manifest=groups[step]
            _checkpoint_group_protected(manager,step,manifest) && continue
            # Keep the marker until every declared payload is removed. If a
            # deletion fails, the now-invalid marker tells readers this is an
            # incomplete managed group, never an unmarked legacy checkpoint.
            # Unknown same-step fragments are never glob-deleted.
            for name in _checkpoint_ordered_members(step,manifest.files)
                path=joinpath(manager.directory,name)
                _checkpoint_path_protected(manager,path) && error("Checkpoint input became protected")
                manager.remove_path(path,false)
            end
            manager.remove_path(checkpoint_completion_path(manager,step),false)
        end
    catch error
        push!(manager.latest_cleanup_failures,CleanupFailure(:checkpoint_retention,error,catch_backtrace()))
    finally
        acquired && _attempt_cleanup!(manager.latest_cleanup_failures,:checkpoint_owner_lock,
            ()->_release_checkpoint_lock!(manager))
    end
    isempty(manager.latest_cleanup_failures) && return true
    try
        @warn "checkpoint retention cleanup failed" directory=manager.directory failures=manager.latest_cleanup_failures
    catch
        # A logger cannot replace the recorded filesystem failure.
    end
    return false
end
