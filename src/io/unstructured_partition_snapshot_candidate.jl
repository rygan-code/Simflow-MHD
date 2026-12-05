# Detached same-partition restart candidates. Geometry/index arrays are borrowed
# read-only; U/Q, CT work and communication buffers belong to the candidate.
# This file is included after the WORLD1 snapshot raw/device helpers.

const UNSTRUCT_PARTITION_SNAPSHOT_U_TAG = 9928

# A completed raw/CT semantic check may be rejected collectively. An exception
# inside an unfinished device operation is different: its actual copies/readers
# are unknown, so the process owner must terminate before any new agreement.
function _unstructured_partition_candidate_device_unknown(state)
    ledger = state.lifecycle.execution_owner.transport_ledger
    return ledger !== nothing && any(handle -> handle.unknown || handle.failure !== nothing,
        ledger.active)
end

function _unstructured_partition_candidate_device_operation!(operation, state, context, domain; refs=())
    try
        return _unstructured_snapshot_device_operation!(operation, state, context; refs)
    catch error
        if _unstructured_partition_candidate_device_unknown(state)
            Simflow._mark_mpi_unusable!(domain, error, catch_backtrace();
                context=(operation=context,), requests=(),
                buffer_refs=(state, refs, state.lifecycle.execution_owner.transport_ledger),
                post_complete=false)
        end
        rethrow()
    end
end

function _unstructured_partition_candidate_ct(handle, source, phi)
    phi_faces = GPUArray(phi)
    _unstructured_snapshot_device_retain!(handle, (phi_faces,))
    phi_backup = gpu_zeros(FT, length(source.phi_backup))
    _unstructured_snapshot_device_retain!(handle, (phi_backup,))
    edge_emf = gpu_zeros(FT, length(source.edge_emf))
    _unstructured_snapshot_device_retain!(handle, (edge_emf,))
    return UnstructCTData((name === :phi_faces ? phi_faces :
        name === :phi_backup ? phi_backup : name === :edge_emf ? edge_emf :
        getfield(source, name) for name in fieldnames(typeof(source)))...)
end

"""Recover owned primitives on separate native storage, without filling ghosts.

`data["CT_phi_faces"]` has already been expanded from the common owner inventory
and checked against every saved replica witness. No owner reconciliation, floor,
initialization, CT bootstrap or conservative reconstruction occurs here.
"""
function _unstructured_partition_candidate_local(state, target_block, data)
    block = state.block
    host_u = zeros(FT, size(block.U))
    host_u[1:block.ncell, :] .= data["U"]
    cpu_q = EFFECTIVE_DEVICE === :cpu ? _unstructured_snapshot_primitive(data["U"]) : nothing
    if EFFECTIVE_DEVICE === :cpu && state.config.physics.ct
        _unstructured_snapshot_check_ct!(target_block, data["U"], data["CT_phi_faces"])
    end
    domain = _halo_failure_domain(state.comm)
    result = _unstructured_partition_candidate_device_operation!(state, :partition_candidate, domain;
            refs=(target_block, data, host_u, cpu_q)) do handle
        U = GPUArray(host_u)
        _unstructured_snapshot_device_retain!(handle, (U,))
        Q = gpu_zeros(FT, size(block.Q)...)
        _unstructured_snapshot_device_retain!(handle, (Q,))
        invalid, recovered, geometry = nothing, nothing, nothing
        if EFFECTIVE_DEVICE === :cpu
            Q[1:block.ncell, :] .= cpu_q
        else
            invalid = _unstructured_snapshot_device_raw!(handle, block, U, Q)
        end
        ct = state.config.physics.ct ?
            _unstructured_partition_candidate_ct(handle, target_block.ct, data["CT_phi_faces"]) : nothing
        _unstructured_snapshot_device_retain!(handle, (ct,))
        if EFFECTIVE_DEVICE !== :cpu && state.config.physics.ct
            recovered = _unstructured_snapshot_device_ct_work!(handle, target_block, U, ct.phi_faces)
            geometry = _unstructured_snapshot_device_ct_geometry(handle, target_block)
        end
        sbuf_h, rbuf_h = zeros(FT, length(block.sbuf_h)), zeros(FT, length(block.rbuf_h))
        sbuf_d = gpu_zeros(FT, length(block.sbuf_d))
        _unstructured_snapshot_device_retain!(handle, (sbuf_h, rbuf_h, sbuf_d))
        rbuf_d = gpu_zeros(FT, length(block.rbuf_d))
        _unstructured_snapshot_device_retain!(handle, (rbuf_d,))
        candidate = UnstructBlock((name === :U ? U : name === :Q ? Q :
            name === :ct ? ct : name === :ct_mpi_plan ? nothing :
            name === :sbuf_h ? sbuf_h : name === :rbuf_h ? rbuf_h :
            name === :sbuf_d ? sbuf_d : name === :rbuf_d ? rbuf_d :
            getfield(target_block, name) for name in fieldnames(typeof(target_block)))...)
        _unstructured_snapshot_device_retain!(handle, (candidate,))
        validate_unstruct_boundary_support(candidate)
        return (; candidate, invalid=invalid === nothing ? nothing : Array(invalid),
            recovered=recovered === nothing ? nothing : Array(recovered), geometry)
    end
    if EFFECTIVE_DEVICE !== :cpu
        _unstructured_snapshot_device_check_primitive!(data["U"], result.invalid)
        state.config.physics.ct && _unstructured_snapshot_device_check_ct!(target_block,
            data["U"], data["CT_phi_faces"], result.recovered, result.geometry)
    end
    return result.candidate
end

# Receive original conservative values into derived MPI ghosts. Owned rows are
# never touched, and no primitive-to-conservative conversion is involved.
function _unstructured_partition_unpack_conservative_kernel!(U, buffer, cells, count::Int)
    entry = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    entry > count && return
    @inbounds cell = cells[entry]
    @inbounds for variable in 1:Ncons
        U[cell, variable] = buffer[(entry-Int32(1))*Ncons+variable]
    end
    return
end

function _unstructured_partition_candidate_halo_preflight!(candidate, comm)
    metadata = candidate.partition
    _unstructured_snapshot_require(metadata !== nothing &&
        metadata.rank == MPI.Comm_rank(comm) && metadata.nparts == MPI.Comm_size(comm),
        "detached candidate partition rank space disagrees")
    neighbors = candidate.mpi_neighbors
    _unstructured_snapshot_require(allunique(neighbors) &&
        all(peer -> 0 <= peer < metadata.nparts && peer != metadata.rank, neighbors),
        "detached candidate has invalid MPI neighbors")
    ns, nr = length(candidate.mpi_send_list), length(candidate.mpi_recv_list)
    _unstructured_snapshot_require(nr == metadata.mpi_ghost_count &&
        sort(candidate.mpi_recv_list) == collect(candidate.ncell+1:candidate.ncell+nr),
        "detached candidate MPI ghost inventory disagrees")
    _unstructured_snapshot_require(length(candidate.mpi_send_offsets) == length(neighbors)+1 &&
        length(candidate.mpi_recv_offsets) == length(neighbors)+1 &&
        first(candidate.mpi_send_offsets) == 1 && last(candidate.mpi_send_offsets) == ns+1 &&
        first(candidate.mpi_recv_offsets) == 1 && last(candidate.mpi_recv_offsets) == nr+1,
        "detached candidate has invalid MPI offsets")
    _unstructured_snapshot_require(all(cell -> 1 <= cell <= candidate.ncell,
        candidate.mpi_send_list) && all(cell -> candidate.ncell < cell <= candidate.ncell_tot,
        candidate.mpi_recv_list) && allunique(candidate.mpi_recv_list),
        "detached candidate has invalid MPI cell indices")
    for index in eachindex(neighbors)
        _unstructured_snapshot_require(candidate.mpi_send_offsets[index+1] > candidate.mpi_send_offsets[index] &&
            candidate.mpi_recv_offsets[index+1] > candidate.mpi_recv_offsets[index],
            "detached candidate has an empty MPI neighbor segment")
    end
    _unstructured_snapshot_require(length(candidate.mpi_send_list_d) == ns &&
        length(candidate.mpi_recv_list_d) == nr &&
        length(candidate.sbuf_h) >= ns*Nprim && length(candidate.sbuf_d) >= ns*Nprim &&
        length(candidate.rbuf_h) >= nr*Nprim && length(candidate.rbuf_d) >= nr*Nprim,
        "detached candidate has insufficient native MPI storage")
    Simflow.assert_transport_communicator_reusable!(comm; context=:partition_candidate_halo)
    return nothing
end

function _unstructured_partition_candidate_u_halo!(state, candidate, domain)
    comm = domain.communicator
    prepared = _mpi_local_agreement!(domain;
            context=(operation=:unstructured_checkpoint_u_pack,)) do
        _unstructured_partition_candidate_halo_preflight!(candidate, comm)
        buffers = _unstructured_partition_candidate_device_operation!(state, :partition_u_pack, domain;
                refs=(candidate,)) do handle
            owned = Array(@view candidate.U[1:candidate.ncell, :])
            send = Vector{FT}(undef, length(candidate.mpi_send_list)*Ncons)
            for (entry, cell) in enumerate(candidate.mpi_send_list), variable in 1:Ncons
                send[(entry-1)*Ncons+variable] = owned[cell, variable]
            end
            receive = zeros(FT, length(candidate.mpi_recv_list)*Ncons)
            receive_device = gpu_zeros(FT, length(receive))
            _unstructured_snapshot_device_retain!(handle, (owned, send, receive, receive_device))
            (; send, receive, receive_device)
        end
        # Allocate/register every handle and reuse claim before the common
        # preparation ACK. After this agreement no peer can still fail here
        # while another peer has already posted a receive.
        requests = MPI.Request[]
        refs = (candidate, buffers.send, buffers.receive, buffers.receive_device)
        context = (operation=:unstructured_checkpoint_u_halo,)
        transport = Simflow.begin_transport!(comm; requests, buffer_refs=refs,
            mode=:host_staging, device_required=true, context)
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=(buffers.send, buffers.receive), reader_refs=(buffers.receive,),
            ordered_refs=(candidate.U, buffers.receive_device))
        (; send=buffers.send, receive=buffers.receive,
            receive_device=buffers.receive_device, requests, refs, transport)
    end
    requests, refs, transport = prepared.requests, prepared.refs, prepared.transport
    context = (operation=:unstructured_checkpoint_u_halo,)
    try
    _post_halo_batch!(requests, domain, context, refs; transport) do
        for index in eachindex(candidate.mpi_neighbors)
            peer = candidate.mpi_neighbors[index]
            first_send = (candidate.mpi_send_offsets[index]-1)*Ncons+1
            last_send = (candidate.mpi_send_offsets[index+1]-1)*Ncons
            first_receive = (candidate.mpi_recv_offsets[index]-1)*Ncons+1
            last_receive = (candidate.mpi_recv_offsets[index+1]-1)*Ncons
            push!(requests, MPI.Irecv!(view(prepared.receive, first_receive:last_receive), comm;
                source=peer, tag=UNSTRUCT_PARTITION_SNAPSHOT_U_TAG))
            push!(requests, MPI.Isend(view(prepared.send, first_send:last_send), comm;
                dest=peer, tag=UNSTRUCT_PARTITION_SNAPSHOT_U_TAG))
        end
    end
    local_error = _complete_halo_batch!(requests, domain, context, refs; transport) do
        nothing
    end
    _agree_halo_callback!(domain, local_error, context)
    _mpi_local_agreement!(domain; context=(operation=:unstructured_checkpoint_u_apply,)) do
        state.lifecycle.device_completion = :unknown
        try
            count = length(candidate.mpi_recv_list)
            if count > 0
                copyto!(prepared.receive_device, prepared.receive)
                @gpu_launch threads=256 blocks=cld(count,256) _unstructured_partition_unpack_conservative_kernel!(
                    candidate.U, prepared.receive_device, candidate.mpi_recv_list_d, count)
            end
            Simflow.mark_transport_device_enqueued!(transport; stream=:default)
            gpu_sync()
            Simflow.mark_transport_synchronized!(transport; stream=:default)
            state.lifecycle.device_completion = :complete
        catch error
            Simflow.mark_transport_failed!(transport, error; unknown=true)
            Simflow._mark_mpi_unusable!(domain, error, catch_backtrace(); context,
                requests, buffer_refs=refs, post_complete=true)
            rethrow()
        end
        nothing
    end
    catch error
        # Also cover post-helper preconditions, tracing and apply-handshake
        # failures: after the preparation ACK a peer may already have posted.
        Simflow.mark_transport_failed!(transport, error; unknown=true)
        if domain.status !== :unusable
            Simflow._mark_mpi_unusable!(domain, error, catch_backtrace(); context,
                requests, buffer_refs=refs, post_complete=transport.posted)
        end
        rethrow()
    end
    return nothing
end

# Once a native operation enters its internal collectives, a local exception
# cannot safely be followed by another agreement: a peer may be inside a receive.
# Preserve the existing process-owner Abort99 policy and every candidate/plan ref.
function _unstructured_partition_candidate_native_collective!(operation, state, candidate, domain, context)
    state.lifecycle.device_completion = :unknown
    try
        result = operation() # Each caller includes the actual gpu_sync/marker.
        state.lifecycle.device_completion = :complete
        return result
    catch error
        refs = (candidate, candidate.ct, candidate.ct_mpi_plan,
            candidate.sbuf_h, candidate.rbuf_h, candidate.sbuf_d, candidate.rbuf_d)
        _retain_unstructured_transport_failure!(domain.communicator, nothing, refs, error, context)
        _mark_mpi_unusable!(domain, error, catch_backtrace();
            context, requests=(), buffer_refs=refs, post_complete=false)
        rethrow()
    end
end

"""Perform real same-communicator halo/CT work on a detached candidate.

This operation contains collectives; callers must not wrap it in a local-only
agreement. All ranks participate, including ranks without neighbors. A matched
data rejection is coordinated before posting; unknown native communication
failure uses the existing MPI job termination policy, never a guessed rollback.
"""
function _unstructured_partition_candidate_halo!(state, candidate)
    comm = state.comm
    _unstructured_snapshot_require(comm !== nothing, "partition candidate requires a communicator")
    owner = state.lifecycle.execution_owner
    epoch = (:unstructured_partition_checkpoint_halo, state.run_state.accepted_steps)
    return Simflow.with_transport_scope!(owner; epoch) do
        domain = _halo_failure_domain(comm)
        _unstructured_partition_candidate_u_halo!(state, candidate, domain)
        _unstructured_partition_candidate_native_collective!(state, candidate, domain,
                (operation=:unstructured_checkpoint_q_halo,)) do
            exchange_unstruct_ghost(candidate, comm; gpu_aware=state.run_state.gpu_aware)
            gpu_sync()
            Simflow.mark_transport_synchronized!(; stream=:default)
            nothing
        end
        if state.config.physics.ct
            _unstructured_partition_candidate_native_collective!(state, candidate, domain,
                    (operation=:unstructured_checkpoint_ct_halo,)) do
                setup_unstruct_ct_mpi_plan!(candidate, comm)
                sync_unstruct_ct_face_flux!(candidate, comm; gpu_aware=state.run_state.gpu_aware)
                gpu_sync()
                Simflow.mark_transport_synchronized!(; stream=:default)
                nothing
            end
        end
        _mpi_local_agreement!(domain; context=(operation=:unstructured_checkpoint_boundary,)) do
            _unstructured_partition_candidate_device_operation!(state, :partition_boundary, domain;
                    refs=(candidate,)) do handle
                fill_unstruct_ghost!(candidate)
                nothing
            end
            nothing
        end
        candidate
    end
end
