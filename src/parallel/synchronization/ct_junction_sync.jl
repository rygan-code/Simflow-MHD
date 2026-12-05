# Transport bookkeeping observes the existing gather/broadcast protocol only.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

# Pack, solve and synchronize generalized CT junction payloads.

@inline function _ct_edge_component(b, edges, axis::Int)
    if edges === nothing
        return axis == 1 ? b.Ex_edge : axis == 2 ? b.Ey_edge : b.Ez_edge
    elseif hasproperty(edges, :ex)
        return axis == 1 ? edges.ex : axis == 2 ? edges.ey : edges.ez
    else
        return axis == 1 ? edges.x : axis == 2 ? edges.y : edges.z
    end
end

@inline function _ct_block_edge_view(
    b, edge::CTBlockEdge, global_i_s, global_i_e; edges=nothing,
)
    axis = _ct_edge_axis(edge)
    offsets = (b.ox, b.oy, b.oz)
    dims = (b.Nx, b.Ny, b.Nz)
    local_s = global_i_s - offsets[axis]
    local_e = global_i_e - offsets[axis]
    indices = ntuple(d -> begin
        d == axis ? (local_s:local_e) :
        (d == (edge.jside + 1) ÷ 2 ?
            (isodd(edge.jside) ? 1 : dims[d] + 1) :
         d == (edge.kside + 1) ÷ 2 ?
            (isodd(edge.kside) ? 1 : dims[d] + 1) : 1)
    end, 3)
    edge_array = _ct_edge_component(b, edges, axis)
    return @view edge_array[indices[1], indices[2], indices[3]]
end

@inline function _ct_junction_local_view(b, job::CTJunctionJob; edges=nothing)
    local_s, local_e = _ct_oriented_edge_extent(
        job.global_i_s, job.global_i_e,
        job.edge_length, job.local_orientation,
    )
    return _ct_block_edge_view(
        b, job.local_edge, local_s, local_e; edges=edges,
    )
end

@inline function _ct_normalize_junction_epoch(epoch)
    length(epoch) == 2 || throw(ArgumentError(
        "CT junction epoch must be (step, rk_stage)",
    ))
    return (Int(epoch[1]), Int(epoch[2]))
end

function _ct_prepare_junction_pack_epoch!(plan::CTJunctionPlan, epoch)
    normalized = _ct_normalize_junction_epoch(epoch)
    if plan.pack_epoch != normalized
        if plan.pack_epoch !== nothing && any(plan.packed_jobs) &&
           plan.solved_epoch != plan.pack_epoch
            error(
                "cannot start CT junction epoch=$normalized before " *
                "epoch=$(plan.pack_epoch) has been solved",
            )
        end
        fill!(plan.packed_jobs, false)
        fill!(plan.resistive_packed_jobs, false)
        plan.pack_epoch = normalized
        plan.solved_epoch = nothing
    end
    return normalized
end

function ct_pack_generalized_junction_payloads!(
    plan::CTJunctionPlan, b, epoch,
    Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z, dt,
)
    plan.generalized || return nothing
    job_indices = findall(job -> job.edge.bid == b.id, plan.local_jobs)
    isempty(job_indices) && return nothing
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;
        context=(operation=:ct_junction_payload_pack,))
    Simflow.assert_transport_reusable!(plan.payload_device_buffers;access=:ordered,
        context=(operation=:ct_junction_payload_pack,epoch=epoch))
    normalized = _ct_prepare_junction_pack_epoch!(plan, epoch)
    any(plan.packed_jobs[index] for index in job_indices) && error(
        "duplicate CT junction payload pack for block=$(b.id) " *
        "epoch=$normalized",
    )

    # Fx/Fy/Fz are rank-shared scratch. Complete their producers before this
    # sparse read, then complete the read before the next block may overwrite
    # the same arrays.
    gpu_sync()
    for index in job_indices
        job = plan.local_jobs[index]
        ct_launch_generalized_junction_payload!(
            plan.payload_device_buffers[index],
            b, Fx, Fy, Fz, rho_sum_x, rho_sum_y, rho_sum_z, dt,
            _ct_edge_axis(job.edge),
            job.local_faces[1], job.local_faces[2],
            job.orientation,
            job.normal_orientations[1], job.normal_orientations[2],
        )
    end
    gpu_sync()
    for index in job_indices
        plan.packed_jobs[index] = true
    end
    return nothing
end

function ct_pack_generalized_junction_resistive_payloads!(
    plan::CTJunctionPlan, b, epoch,
    Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
)
    plan.generalized || return nothing
    job_indices = findall(job -> job.edge.bid == b.id, plan.local_jobs)
    isempty(job_indices) && return nothing
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;
        context=(operation=:ct_junction_resistive_pack,))
    Simflow.assert_transport_reusable!(plan.payload_device_buffers;access=:ordered,
        context=(operation=:ct_junction_resistive_pack,epoch=epoch))
    normalized = _ct_normalize_junction_epoch(epoch)
    plan.pack_epoch == normalized || error(
        "resistive CT junction payload precedes ideal payload for " *
        "block=$(b.id) epoch=$normalized",
    )
    all(plan.packed_jobs[index] for index in job_indices) || error(
        "resistive CT junction payload precedes ideal payload for " *
        "block=$(b.id) epoch=$normalized",
    )
    any(plan.resistive_packed_jobs[index] for index in job_indices) && error(
        "duplicate resistive CT junction payload pack for block=$(b.id) " *
        "epoch=$normalized",
    )
    gpu_sync()
    for index in job_indices
        job = plan.local_jobs[index]
        ct_launch_generalized_junction_resistive_payload!(
            plan.payload_device_buffers[index],
            b, Fv_x, Fv_y, Fv_z, emf_x, emf_y, emf_z,
            _ct_edge_axis(job.edge),
            job.local_faces[1], job.local_faces[2],
            job.orientation,
        )
    end
    gpu_sync()
    for index in job_indices
        plan.resistive_packed_jobs[index] = true
    end
    return nothing
end

function ct_assert_generalized_junction_payload_ready!(
    plan::CTJunctionPlan, epoch; require_resistive::Bool=false,
)
    plan.generalized || return nothing
    normalized = _ct_normalize_junction_epoch(epoch)
    if isempty(plan.local_jobs)
        return normalized
    end
    plan.pack_epoch == normalized || error(
        "CT junction solve epoch=$normalized has no matching payload epoch; " *
        "found $(plan.pack_epoch)",
    )
    all(plan.packed_jobs) || error(
        "CT junction solve epoch=$normalized started before every local " *
        "rk_edge_emf payload was packed",
    )
    if require_resistive && !all(plan.resistive_packed_jobs)
        error(
            "CT junction solve epoch=$normalized started before every local " *
            "resistive payload was packed",
        )
    end
    return normalized
end

function ct_assert_generalized_junction_solution_ready!(
    plan::CTJunctionPlan, epoch,
)
    plan.generalized || return nothing
    normalized = _ct_normalize_junction_epoch(epoch)
    plan.solved_epoch == normalized || error(
        "face-B update epoch=$normalized started before generalized CT " *
        "junction solve; solved_epoch=$(plan.solved_epoch)",
    )
    return nothing
end

@inline function _ct_payload_tuple(buffer, column)
    return ntuple(
        channel -> buffer[channel, column],
        Val(CT_JUNCTION_PAYLOAD_WIDTH),
    )
end

function _ct_topology_sector_faces(topology::CTJunctionTopology, edge)
    indices = Int[]
    for (face_index, face) in enumerate(topology.faces)
        if face.first.edge == edge || face.second.edge == edge
            push!(indices, face_index)
        end
    end
    length(indices) == 2 || error(
        "CT junction sector $edge does not have two physical faces",
    )
    sort!(indices)
    return (indices[1], indices[2])
end

@inline function _ct_payload_face_sample(payload, sector_faces, face_index)
    if sector_faces[1] == face_index
        return (
            payload[CT_JUNCTION_PAYLOAD_FACE1_EMF],
            payload[CT_JUNCTION_PAYLOAD_FACE1_WEIGHT],
            payload[CT_JUNCTION_PAYLOAD_RESISTIVE_FACE1_EMF],
        )
    elseif sector_faces[2] == face_index
        return (
            payload[CT_JUNCTION_PAYLOAD_FACE2_EMF],
            payload[CT_JUNCTION_PAYLOAD_FACE2_WEIGHT],
            payload[CT_JUNCTION_PAYLOAD_RESISTIVE_FACE2_EMF],
        )
    end
    error("face=$face_index is not incident to sector faces=$sector_faces")
end

function _ct_generalized_junction_line_emf_and_scale(
    topology::CTJunctionTopology, sector_payloads,
)
    nsectors = length(topology.edges)
    edge_to_sector = Dict(
        edge => index for (index, edge) in enumerate(topology.edges)
    )
    sector_faces = [
        _ct_topology_sector_faces(topology, edge) for edge in topology.edges
    ]
    cell_emf = [
        sector_payloads[index][CT_JUNCTION_PAYLOAD_CELL_EMF]
        for index in 1:nsectors
    ]
    resistive_cell_emf = [
        sector_payloads[index][CT_JUNCTION_PAYLOAD_RESISTIVE_CELL_EMF]
        for index in 1:nsectors
    ]
    sector_angle = [
        sector_payloads[index][CT_JUNCTION_PAYLOAD_SECTOR_ANGLE]
        for index in 1:nsectors
    ]
    fofc_scale = minimum(
        sector_payloads[index][CT_JUNCTION_PAYLOAD_FOFC_SCALE]
        for index in 1:nsectors
    )
    face_emf = zeros(eltype(cell_emf), nsectors)
    face_weight = zeros(eltype(cell_emf), nsectors)
    resistive_face_emf = zeros(eltype(cell_emf), nsectors)
    negative_sector = zeros(Int, nsectors)
    positive_sector = zeros(Int, nsectors)
    for (face_index, face) in enumerate(topology.faces)
        first_sector = edge_to_sector[face.first.edge]
        second_sector = edge_to_sector[face.second.edge]
        first_sample = _ct_payload_face_sample(
            sector_payloads[first_sector], sector_faces[first_sector],
            face_index,
        )
        second_sample = _ct_payload_face_sample(
            sector_payloads[second_sector], sector_faces[second_sector],
            face_index,
        )
        face_emf[face_index] = (first_sample[1] + second_sample[1]) / 2
        face_weight[face_index] = (first_sample[2] + second_sample[2]) / 2
        resistive_face_emf[face_index] =
            (first_sample[3] + second_sample[3]) / 2
        negative_sector[face_index] = edge_to_sector[face.negative_edge]
        positive_sector[face_index] = edge_to_sector[face.positive_edge]
    end
    ideal = ct_generalized_junction_emf(
        cell_emf, face_emf, face_weight,
        negative_sector, positive_sector, sector_faces, sector_angle,
    )
    resistive = ct_generalized_junction_emf(
        resistive_cell_emf, resistive_face_emf,
        fill(eltype(cell_emf)(0.5), nsectors),
        negative_sector, positive_sector, sector_faces, sector_angle,
    )
    angle_sum = sum(sector_angle)
    edge_length = sum(
        sector_angle[index] *
        sector_payloads[index][CT_JUNCTION_PAYLOAD_EDGE_LENGTH]
        for index in 1:nsectors
    ) / angle_sum
    return (edge_length*fofc_scale*(ideal+resistive), fofc_scale)
end

function _ct_generalized_junction_line_emf(
    topology::CTJunctionTopology, sector_payloads,
)
    return first(_ct_generalized_junction_line_emf_and_scale(
        topology, sector_payloads,
    ))
end

function ct_solve_generalized_junctions!(
    blocks, plan::CTJunctionPlan{T}, epoch;
    require_resistive::Bool=false, additive_edge_emfs=nothing,
) where {T}
    plan.generalized || return ct_sync_junction_edges!(blocks, plan)
    normalized = ct_assert_generalized_junction_payload_ready!(
        plan, epoch; require_resistive=require_resistive,
    )
    if isempty(plan.topologies)
        plan.solved_epoch = normalized
        return nothing
    end

    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;
        context=(operation=:ct_generalized_junction,))
    Simflow.assert_transport_reusable!(plan.payload_device_buffers;access=:ordered,
        context=(operation=:ct_generalized_junction,epoch=normalized))
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    Simflow.assert_transport_reusable!((plan.payload_host_buffers,plan.payload_recv_buffers,
        plan.payload_send_buffers,plan.send_buffers,plan.recv_buffers);access=:host,
        context=(operation=:ct_generalized_junction,epoch=normalized))
    for index in eachindex(plan.local_jobs)
        copyto!(
            plan.payload_host_buffers[index],
            plan.payload_device_buffers[index],
        )
    end
    Payload = NTuple{CT_JUNCTION_PAYLOAD_WIDTH,T}
    sector_payload = Dict{Tuple{Int,CTBlockEdge,Int},Payload}()
    for (job_index, job) in enumerate(plan.local_jobs)
        buffer = plan.payload_host_buffers[job_index]
        for (offset, global_index) in enumerate(
            job.canonical_i_s:job.canonical_i_e
        )
            sector_payload[(job.group_index, job.edge, global_index)] =
                _ct_payload_tuple(buffer, offset)
        end
    end

    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    local_member_buffers = Dict{
        Tuple{CTBlockEdge,CTBlockEdge,Int,Int,Int},Int
    }()
    for (index, job) in enumerate(plan.recv_jobs)
        buffer = plan.payload_recv_buffers[index]
        for (offset, global_index) in enumerate(
            job.global_i_s:job.global_i_e
        )
            payload = sector_payload[
                (job.group_index, job.local_edge, global_index)
            ]
            for channel in 1:CT_JUNCTION_PAYLOAD_WIDTH
                buffer[channel, offset] = payload[channel]
            end
        end
        local_member_buffers[(
            job.remote_edge, job.local_edge,
            job.global_i_s, job.global_i_e, job.tag,
        )] = index
    end

    requests = MPI.Request[]
    gather_transport = Simflow.begin_transport!(MPI.COMM_WORLD;requests=requests,
        buffer_refs=(blocks,plan,plan.payload_host_buffers,plan.payload_recv_buffers,
            plan.payload_send_buffers),mode=:host_staged_generalized_gather,
        device_required=false,receive_required=false,context=(operation=:ct_junction_gather,))
    Simflow.set_transport_reuse_resources!(gather_transport;
        mpi_refs=(plan.payload_send_buffers,plan.payload_recv_buffers))
    try
    for (index, job) in enumerate(plan.send_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Irecv!(
                plan.payload_send_buffers[index], MPI.COMM_WORLD;
                source=job.remote_rank, tag=job.tag,
            ))
        else
            member_index = get(local_member_buffers, (
                job.local_edge, job.remote_edge,
                job.global_i_s, job.global_i_e, job.tag,
            ), 0)
            member_index > 0 || error(
                "missing local generalized CT junction payload for $job",
            )
            copyto!(
                plan.payload_send_buffers[index],
                plan.payload_recv_buffers[member_index],
            )
        end
    end
    for (index, job) in enumerate(plan.recv_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Isend(
                plan.payload_recv_buffers[index], MPI.COMM_WORLD;
                dest=job.remote_rank, tag=job.tag,
            ))
        end
    end
    Simflow.mark_transport_posted!(gather_transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(gather_transport)
    for (index, job) in enumerate(plan.send_jobs)
        buffer = plan.payload_send_buffers[index]
        for (offset, global_index) in enumerate(
            job.global_i_s:job.global_i_e
        )
            sector_payload[
                (job.group_index, job.remote_edge, global_index)
            ] = _ct_payload_tuple(buffer, offset)
        end
    end

    # Gather MPI has completed; request-container reuse does not require the
    # later broadcast's device readers to have finished.
    Simflow.assert_transport_reusable!(requests;access=:requests,
        context=(operation=:ct_junction_broadcast,))
    broadcast_transport = Simflow.begin_transport!(MPI.COMM_WORLD;requests=requests,
        buffer_refs=(blocks,plan,plan.send_buffers,plan.recv_buffers),mode=:host_staged_generalized_broadcast,
        device_required=true,context=(operation=:ct_junction_broadcast,))
    Simflow.set_transport_reuse_resources!(broadcast_transport;
        mpi_refs=(plan.send_buffers,plan.recv_buffers))
    solutions = Dict{Tuple{Int,Int},Tuple{T,T}}()
    for job in plan.send_jobs
        topology = plan.topologies[job.group_index]
        for global_index in job.global_i_s:job.global_i_e
            key = (job.group_index, global_index)
            haskey(solutions, key) && continue
            payloads = Payload[
                sector_payload[(job.group_index, edge, global_index)]
                for edge in topology.edges
            ]
            solutions[key] = _ct_generalized_junction_line_emf_and_scale(
                topology, payloads,
            )
        end
    end
    for (index, job) in enumerate(plan.send_jobs)
        ebuf = additive_edge_emfs === nothing ? nothing :
            get(additive_edge_emfs, Int(job.local_edge.bid), nothing)
        res_canonical = ebuf === nothing ? nothing :
            _ct_pack_junction_local_canonical!(
                Vector{T}(undef, length(job.global_i_s:job.global_i_e)),
                blocks[job.local_edge.bid], job; edges=ebuf,
            )
        for (offset, global_index) in enumerate(
            job.global_i_s:job.global_i_e
        )
            ideal_val, fofc_scale = solutions[(job.group_index, global_index)]
            plan.send_buffers[index][offset] = res_canonical === nothing ?
                ideal_val : ideal_val + fofc_scale * res_canonical[offset]
        end
        _ct_unpack_junction_local_canonical!(
            blocks[job.local_edge.bid], job, plan.send_buffers[index],
        )
    end

    empty!(requests)
    for (index, job) in enumerate(plan.recv_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Irecv!(
                plan.recv_buffers[index], MPI.COMM_WORLD;
                source=job.remote_rank, tag=job.tag,
            ))
        end
    end
    for (index, job) in enumerate(plan.send_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Isend(
                plan.send_buffers[index], MPI.COMM_WORLD;
                dest=job.remote_rank, tag=job.tag,
            ))
        else
            member_index = local_member_buffers[(
                job.local_edge, job.remote_edge,
                job.global_i_s, job.global_i_e, job.tag,
            )]
            copyto!(plan.recv_buffers[member_index], plan.send_buffers[index])
        end
    end
    Simflow.mark_transport_posted!(broadcast_transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(broadcast_transport)
    for (index, job) in enumerate(plan.recv_jobs)
        _ct_unpack_junction_local_canonical!(
            blocks[job.local_edge.bid], job, plan.recv_buffers[index],
        )
    end
    Simflow.mark_transport_device_enqueued!(broadcast_transport;stream=:default)
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
            (blocks,plan,plan.send_buffers,plan.recv_buffers,plan.payload_host_buffers,plan.payload_device_buffers,
             plan.payload_send_buffers,plan.payload_recv_buffers),error;
            context=(operation=:ct_junction_generalized,))
        rethrow()
    end
    plan.solved_epoch = normalized
    return nothing
end

function _ct_pack_junction_local_canonical!(
    buffer, b, job::CTJunctionJob; edges=nothing,
)
    values = vec(Array(_ct_junction_local_view(b, job; edges=edges)))
    if job.local_orientation < 0
        reverse!(values)
        values .*= -one(FT)
    end
    copyto!(buffer, values)
    return buffer
end

function _ct_unpack_junction_local_canonical!(b, job::CTJunctionJob, buffer)
    if job.local_orientation < 0
        values = -reverse(Array(buffer))
    else
        values = buffer
    end
    _ct_copy_host_sheet_to_device!(_ct_junction_local_view(b, job), values)
    return nothing
end

function ct_sync_junction_edges!(
    blocks, plan::CTJunctionPlan;
    edge_merge::Symbol=CT_EDGE_MERGE_AVERAGE,
)
    _ct_validate_edge_merge_mode(edge_merge)
    if isempty(plan.recv_jobs) && isempty(plan.send_jobs)
        return nothing
    end
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;
        context=(operation=:ct_junction_edges,))
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    Simflow.assert_transport_reusable!((plan.send_buffers,plan.recv_buffers);access=:host,
        context=(operation=:ct_junction_edges,))
    local_member_buffers = Dict{
        Tuple{CTBlockEdge,CTBlockEdge,Int,Int,Int},Int
    }()
    for (index, job) in enumerate(plan.recv_jobs)
        _ct_pack_junction_local_canonical!(
            plan.recv_buffers[index], blocks[job.local_edge.bid], job,
        )
        local_member_buffers[(
            job.remote_edge, job.local_edge,
            job.global_i_s, job.global_i_e, job.tag,
        )] = index
    end

    # Gather every non-owner contribution in the owner's canonical orientation.
    requests = MPI.Request[]
    gather_transport = Simflow.begin_transport!(MPI.COMM_WORLD;requests=requests,
        buffer_refs=(blocks,plan,plan.send_buffers,plan.recv_buffers),mode=:host_staged_junction_gather,
        device_required=false,receive_required=false,context=(operation=:ct_junction_gather,))
    Simflow.set_transport_reuse_resources!(gather_transport;
        mpi_refs=(plan.send_buffers,plan.recv_buffers))
    try
    for (index, job) in enumerate(plan.send_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Irecv!(
                plan.send_buffers[index], MPI.COMM_WORLD;
                source=job.remote_rank, tag=job.tag,
            ))
        else
            member_index = get(local_member_buffers, (
                job.local_edge, job.remote_edge,
                job.global_i_s, job.global_i_e, job.tag,
            ), 0)
            member_index > 0 || error(
                "missing local CT junction member buffer for $job",
            )
            copyto!(plan.send_buffers[index], plan.recv_buffers[member_index])
        end
    end
    for (index, job) in enumerate(plan.recv_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Isend(
                plan.recv_buffers[index], MPI.COMM_WORLD;
                dest=job.remote_rank, tag=job.tag,
            ))
        end
    end
    Simflow.mark_transport_posted!(gather_transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(gather_transport)

    # Gather MPI has completed; request-container reuse does not require the
    # later broadcast's device readers to have finished.
    Simflow.assert_transport_reusable!(requests;access=:requests,
        context=(operation=:ct_junction_broadcast,))
    broadcast_transport = Simflow.begin_transport!(MPI.COMM_WORLD;requests=requests,
        buffer_refs=(blocks,plan,plan.send_buffers,plan.recv_buffers),mode=:host_staged_junction_broadcast,
        device_required=true,context=(operation=:ct_junction_broadcast,))
    Simflow.set_transport_reuse_resources!(broadcast_transport;
        mpi_refs=(plan.send_buffers,plan.recv_buffers))
    if edge_merge == CT_EDGE_MERGE_CANONICAL
        for (index, job) in enumerate(plan.send_jobs)
            owner_values = vec(Array(_ct_junction_local_view(
                blocks[job.local_edge.bid], job,
            )))
            if job.local_orientation < 0
                reverse!(owner_values)
                owner_values .*= -one(FT)
            end
            copyto!(plan.send_buffers[index], owner_values)
            _ct_unpack_junction_local_canonical!(
                blocks[job.local_edge.bid], job, plan.send_buffers[index],
            )
        end
    else
        sums = Dict{Tuple{CTBlockEdge,Int},FT}()
        counts = Dict{Tuple{CTBlockEdge,Int},Int}()
        for job in plan.send_jobs
            owner_values = vec(Array(_ct_junction_local_view(
                blocks[job.local_edge.bid], job,
            )))
            if job.local_orientation < 0
                reverse!(owner_values)
                owner_values .*= -one(FT)
            end
            for (offset, global_index) in enumerate(job.global_i_s:job.global_i_e)
                key = (job.local_edge, global_index)
                if !haskey(sums, key)
                    sums[key] = owner_values[offset]
                    counts[key] = 1
                end
            end
        end
        for (index, job) in enumerate(plan.send_jobs)
            for (offset, global_index) in enumerate(job.global_i_s:job.global_i_e)
                key = (job.local_edge, global_index)
                sums[key] += plan.send_buffers[index][offset]
                counts[key] += 1
            end
        end
        for (index, job) in enumerate(plan.send_jobs)
            for (offset, global_index) in enumerate(job.global_i_s:job.global_i_e)
                key = (job.local_edge, global_index)
                plan.send_buffers[index][offset] = sums[key] / FT(counts[key])
            end
            _ct_unpack_junction_local_canonical!(
                blocks[job.local_edge.bid], job, plan.send_buffers[index],
            )
        end
    end

    # Broadcast the sum/count average back to every member, reusing both sets
    # of persistent plan buffers after the gather has completed.
    empty!(requests)
    for (index, job) in enumerate(plan.recv_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Irecv!(
                plan.recv_buffers[index], MPI.COMM_WORLD;
                source=job.remote_rank, tag=job.tag,
            ))
        end
    end
    for (index, job) in enumerate(plan.send_jobs)
        if job.remote_rank != world_rank
            push!(requests, MPI.Isend(
                plan.send_buffers[index], MPI.COMM_WORLD;
                dest=job.remote_rank, tag=job.tag,
            ))
        else
            member_index = local_member_buffers[(
                job.local_edge, job.remote_edge,
                job.global_i_s, job.global_i_e, job.tag,
            )]
            copyto!(plan.recv_buffers[member_index], plan.send_buffers[index])
        end
    end
    Simflow.mark_transport_posted!(broadcast_transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(broadcast_transport)

    for (index, job) in enumerate(plan.recv_jobs)
        _ct_unpack_junction_local_canonical!(
            blocks[job.local_edge.bid], job, plan.recv_buffers[index],
        )
    end
    Simflow.mark_transport_device_enqueued!(broadcast_transport;stream=:default)
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
            (blocks,plan,plan.send_buffers,plan.recv_buffers),error;
            context=(operation=:ct_junction_edges,))
        rethrow()
    end
    return nothing
end
