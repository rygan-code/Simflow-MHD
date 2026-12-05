# Synchronize structured metric edges, faces and ghost layers.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

# Blocking host payloads are local to each call. A transport fault still keeps
# their actual storage/communicator alive and closes subsequent MPI use.
function _structured_metric_sendrecv!(send,receive,comm;kwargs...)
    Simflow.assert_transport_communicator_reusable!(comm;context=:structured_metric_sendrecv)
    Simflow.assert_transport_reusable!((send,receive);access=:host,context=:structured_metric_sendrecv)
    try
        return MPI.Sendrecv!(send,receive,comm;kwargs...)
    catch error
        Simflow.retain_failed_transport!(comm,nothing,(send,receive),error;
            context=:structured_metric_sendrecv)
        rethrow()
    end
end

@inline function _scmm_junction_edge_array_index(
    edge, block, free_axis::Int, edge_cell::Int, ng::Int;
    endpoint::Bool=false,
)
    index = zeros(Int, 3)
    index[free_axis] = ng + edge_cell + (endpoint ? 1 : 0)
    for face in (edge.jside, edge.kside)
        axis = (face + 1) ÷ 2
        ncell = axis == 1 ? block.Nx : axis == 2 ? block.Ny : block.Nz
        index[axis] = isodd(face) ? ng + 1 : ng + ncell + 1
    end
    return Tuple(index)
end

@inline function _scmm_junction_local_cell(
    block, axis::Int, canonical_cell::Int,
    edge_length::Int, orientation::Int8,
)
    global_cell = orientation > 0 ? canonical_cell :
        edge_length - canonical_cell + 1
    offset = axis == 1 ? block.ox : axis == 2 ? block.oy : block.oz
    return global_cell - offset
end

function _pack_scmm_junction_metric_payload(
    metric_auxiliary, blocks, edge, orientation::Int8,
    canonical_start::Int, canonical_end::Int, edge_length::Int, ng::Int,
)
    block = blocks[edge.bid]
    auxiliary = metric_auxiliary[edge.bid]
    coordinates, workspace = auxiliary[1], auxiliary[2]
    axis = _ct_edge_axis(edge)
    count = canonical_end - canonical_start + 1
    payload = zeros(eltype(coordinates.x), 9, count)
    coordinate_arrays = (coordinates.x, coordinates.y, coordinates.z)
    for (column, canonical_cell) in enumerate(canonical_start:canonical_end)
        local_cell = _scmm_junction_local_cell(
            block, axis, canonical_cell, edge_length, orientation,
        )
        1 <= local_cell <= (axis == 1 ? block.Nx : axis == 2 ? block.Ny : block.Nz) ||
            throw(BoundsError("junction cell $canonical_cell is not local to block $(edge.bid)"))
        edge_index = _scmm_junction_edge_array_index(
            edge, block, axis, local_cell, ng,
        )
        start_index = _scmm_junction_edge_array_index(
            edge, block, axis, local_cell, ng;
            endpoint=orientation < 0,
        )
        for component in 1:3
            payload[component,column] = orientation *
                workspace[axis][component][edge_index...]
            payload[3+component,column] = orientation *
                structured_coordinate_edge_displacement(
                    coordinate_arrays[component], axis,
                    edge_index,
                )
            payload[6+component,column] =
                coordinate_arrays[component][start_index...]
        end
    end
    return payload
end

function _unpack_scmm_junction_metric_payload!(
    metric_auxiliary, blocks, edge, orientation::Int8,
    canonical_start::Int, canonical_end::Int, edge_length::Int,
    payload, ng::Int,
)
    block = blocks[edge.bid]
    auxiliary = metric_auxiliary[edge.bid]
    coordinates, workspace = auxiliary[1], auxiliary[2]
    axis = _ct_edge_axis(edge)
    coordinate_arrays = (coordinates.x, coordinates.y, coordinates.z)
    T = eltype(coordinates.x)
    for (column, canonical_cell) in enumerate(canonical_start:canonical_end)
        local_cell = _scmm_junction_local_cell(
            block, axis, canonical_cell, edge_length, orientation,
        )
        edge_index = _scmm_junction_edge_array_index(
            edge, block, axis, local_cell, ng,
        )
        start_index = _scmm_junction_edge_array_index(
            edge, block, axis, local_cell, ng;
            endpoint=orientation < 0,
        )
        local_start = ntuple(
            component -> coordinate_arrays[component][start_index...], 3,
        )
        shift = ntuple(
            component -> local_start[component] - payload[6+component,column], 3,
        )
        canonical = _translated_scmm_edge(
            ntuple(component -> payload[component,column], 3),
            ntuple(component -> payload[3+component,column], 3),
            shift, T,
        )
        for component in 1:3
            workspace[axis][component][edge_index...] =
                orientation * canonical[component]
        end
    end
    return nothing
end

function sync_scmm_junction_metric_edges!(
    metric_auxiliary, blocks, plan::CTJunctionPlan, ng::Int,
)
    isempty(plan.topologies) && return nothing
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:scmm_junction_metrics)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    send_payloads = Vector{Any}(undef, length(plan.send_jobs))
    recv_payloads = Vector{Any}(undef, length(plan.recv_jobs))
    for (index, job) in enumerate(plan.send_jobs)
        send_payloads[index] = _pack_scmm_junction_metric_payload(
            metric_auxiliary, blocks, job.local_edge, job.local_orientation,
            job.global_i_s, job.global_i_e, job.edge_length, ng,
        )
    end
    for (index, job) in enumerate(plan.recv_jobs)
        count = job.global_i_e - job.global_i_s + 1
        coordinates = metric_auxiliary[job.local_edge.bid][1]
        recv_payloads[index] = zeros(eltype(coordinates.x), 9, count)
    end

    requests = MPI.Request[]
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:scmm_junction_metrics)
    try
        for (index, job) in enumerate(plan.recv_jobs)
            job.remote_rank == world_rank && continue
            push!(requests, MPI.Irecv!(
                recv_payloads[index], MPI.COMM_WORLD;
                source=job.remote_rank, tag=job.tag,
            ))
        end
        for (index, job) in enumerate(plan.send_jobs)
            job.remote_rank == world_rank && continue
            push!(requests, MPI.Isend(
                send_payloads[index], MPI.COMM_WORLD;
                dest=job.remote_rank, tag=job.tag,
            ))
        end
        isempty(requests) || MPI.Waitall(requests)
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
            (metric_auxiliary,blocks,plan,send_payloads,recv_payloads),error;
            context=:scmm_junction_metrics)
        rethrow()
    end

    unpack_error = nothing
    try
        for (recv_index, recv_job) in enumerate(plan.recv_jobs)
            if recv_job.remote_rank == world_rank
                send_index = findfirst(eachindex(plan.send_jobs)) do candidate
                    send_job = plan.send_jobs[candidate]
                    send_job.local_edge == recv_job.remote_edge &&
                        send_job.remote_edge == recv_job.local_edge &&
                        send_job.global_i_s == recv_job.global_i_s &&
                        send_job.global_i_e == recv_job.global_i_e &&
                        send_job.tag == recv_job.tag
                end
                send_index === nothing && error(
                    "missing local canonical SCMM junction owner for $(recv_job.local_edge)",
                )
                copyto!(recv_payloads[recv_index], send_payloads[send_index])
            end
            _unpack_scmm_junction_metric_payload!(
                metric_auxiliary, blocks,
                recv_job.local_edge, recv_job.local_orientation,
                recv_job.global_i_s, recv_job.global_i_e,
                recv_job.edge_length, recv_payloads[recv_index], ng,
            )
        end
    catch error
        unpack_error = error
    end
    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        if MPI.Allreduce(unpack_error === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
            unpack_error !== nothing && throw(unpack_error)
            error("SCMM junction metric edge synchronization failed on another MPI rank")
        end
    elseif unpack_error !== nothing
        throw(unpack_error)
    end
    MPI.Barrier(MPI.COMM_WORLD)
    return nothing
end


function _ct_sync_host_metric_face!(array, direction, ncell, comm;
    periodic_faces=ntuple(_ -> true, 6))
    Simflow.assert_transport_communicator_reusable!(comm;context=:metric_face)
    src, dst = _structured_masked_cart_shift(comm, direction - 1, 1, periodic_faces)
    send_high = Array(selectdim(array, direction, NG + ncell + 1))
    recv_low = similar(send_high)
    _structured_metric_sendrecv!(send_high, recv_low, comm; dest=dst, source=src)
    if src != MPI.PROC_NULL
        copyto!(selectdim(array, direction, NG + 1), recv_low)
    end
    return nothing
end

function _ct_sync_host_metric_face_vector!(metric_group, direction, ncell, comm;
    periodic_faces=ntuple(_ -> true, 6))
    Simflow.assert_transport_communicator_reusable!(comm;context=:metric_face_vector)
    area, normal_x, normal_y, normal_z = metric_group
    src, dst = _structured_masked_cart_shift(comm, direction - 1, 1, periodic_faces)
    reverse_src, reverse_dst = _structured_masked_cart_shift(comm, direction - 1, -1, periodic_faces)
    low_index = NG + 1
    high_index = NG + ncell + 1

    low_area = selectdim(area, direction, low_index)
    low_nx = selectdim(normal_x, direction, low_index)
    low_ny = selectdim(normal_y, direction, low_index)
    low_nz = selectdim(normal_z, direction, low_index)
    high_area = selectdim(area, direction, high_index)
    high_nx = selectdim(normal_x, direction, high_index)
    high_ny = selectdim(normal_y, direction, high_index)
    high_nz = selectdim(normal_z, direction, high_index)

    send_high = zeros(eltype(area), size(high_area)..., 3)
    send_low = zeros(eltype(area), size(low_area)..., 3)
    recv_from_low = similar(send_high)
    recv_from_high = similar(send_low)
    for I in CartesianIndices(high_area)
        send_high[I, 1] = high_area[I] * high_nx[I]
        send_high[I, 2] = high_area[I] * high_ny[I]
        send_high[I, 3] = high_area[I] * high_nz[I]
    end
    for I in CartesianIndices(low_area)
        send_low[I, 1] = low_area[I] * low_nx[I]
        send_low[I, 2] = low_area[I] * low_ny[I]
        send_low[I, 3] = low_area[I] * low_nz[I]
    end

    # Exchange both sheets before changing either one.  The low rank receives
    # the high rank's low sheet in the second exchange; the high rank receives
    # the low rank's high sheet in the first exchange.
    _structured_metric_sendrecv!(send_high, recv_from_low, comm; dest=dst, source=src)
    _structured_metric_sendrecv!(send_low, recv_from_high, comm; dest=reverse_dst, source=reverse_src)

    function average_face!(area_face, nx_face, ny_face, nz_face, received)
        n1, n2 = size(area_face)
        T = eltype(area_face)
        first_error = nothing
        for face_index in CartesianIndices(area_face)
            i1, i2 = Tuple(face_index)
            in_tangential_ghost = i1 <= NG || i1 > n1 - NG ||
                i2 <= NG || i2 > n2 - NG
            local_x = area_face[face_index] * nx_face[face_index]
            local_y = area_face[face_index] * ny_face[face_index]
            local_z = area_face[face_index] * nz_face[face_index]
            source_x = received[face_index, 1]
            source_y = received[face_index, 2]
            source_z = received[face_index, 3]
            metric_scale = max(abs(local_x), abs(local_y), abs(local_z),
                abs(source_x), abs(source_y), abs(source_z))
            if !isfinite(metric_scale)
                first_error === nothing && (first_error = DomainError(
                    metric_scale, "degenerate rank-interface metric",
                ))
                continue
            end
            if metric_scale == zero(T)
                if !in_tangential_ghost
                    first_error === nothing && (first_error = DomainError(
                        zero(T), "degenerate rank-interface metric",
                    ))
                    continue
                end
                area_face[face_index] = zero(T)
                nx_face[face_index] = one(T)
                ny_face[face_index] = zero(T)
                nz_face[face_index] = zero(T)
                continue
            end
            scaled_x = (local_x / metric_scale + source_x / metric_scale) / 2
            scaled_y = (local_y / metric_scale + source_y / metric_scale) / 2
            scaled_z = (local_z / metric_scale + source_z / metric_scale) / 2
            relative_magnitude = hypot(scaled_x, scaled_y, scaled_z)
            magnitude = metric_scale * relative_magnitude
            if !(isfinite(magnitude) && magnitude > zero(magnitude) &&
                 relative_magnitude > eps(T))
                if !in_tangential_ghost
                    first_error === nothing && (first_error = DomainError(
                        magnitude, "degenerate rank-interface metric",
                    ))
                    continue
                end
                area_face[face_index] = zero(T)
                nx_face[face_index] = one(T)
                ny_face[face_index] = zero(T)
                nz_face[face_index] = zero(T)
                continue
            end
            area_face[face_index] = magnitude
            nx_face[face_index] = scaled_x / relative_magnitude
            ny_face[face_index] = scaled_y / relative_magnitude
            nz_face[face_index] = scaled_z / relative_magnitude
        end
        return first_error
    end

    low_err = src != MPI.PROC_NULL ? average_face!(
        low_area, low_nx, low_ny, low_nz, recv_from_low,
    ) : nothing
    high_err = reverse_src != MPI.PROC_NULL ? average_face!(
        high_area, high_nx, high_ny, high_nz, recv_from_high,
    ) : nothing
    local_err = low_err !== nothing ? low_err : high_err
    if MPI.Comm_size(comm) > 1
        global_bad = MPI.Allreduce(local_err === nothing ? Int32(0) : Int32(1), +, comm)
        if global_bad > 0
            local_err !== nothing && throw(local_err)
            throw(DomainError(zero(eltype(low_area)), "degenerate rank-interface metric on peer rank"))
        end
    elseif local_err !== nothing
        throw(local_err)
    end
    return nothing
end

function _ct_sync_host_metric_halo!(
    array, direction, ncell, staggered, comm;
    periodic_faces=ntuple(_ -> true, 6), rounds=nothing,
)
    Simflow.assert_transport_communicator_reusable!(comm;context=:metric_halo)
    passes = rounds === nothing ? only(_structured_rank_halo_rounds(comm, (ncell,))) : rounds
    for pass in 1:passes
        _ct_sync_host_metric_halo_pass!(array, direction, ncell, staggered, comm; periodic_faces)
    end
    return nothing
end

function _ct_sync_host_metric_halo_pass!(
    array, direction, ncell, staggered, comm;
    periodic_faces=ntuple(_ -> true, 6),
)
    Simflow.assert_transport_communicator_reusable!(comm;context=:metric_halo_pass)
    src, dst = _structured_masked_cart_shift(comm, direction - 1, 1, periodic_faces)
    send_high = Array(selectdim(array, direction, ncell+1:ncell+NG))
    recv_low = similar(send_high)
    _structured_metric_sendrecv!(send_high, recv_low, comm; dest=dst, source=src)
    if src != MPI.PROC_NULL
        copyto!(selectdim(array, direction, 1:NG), recv_low)
    end

    src, dst = _structured_masked_cart_shift(comm, direction - 1, -1, periodic_faces)
    low_source = staggered ? (NG+2:2NG+1) : (NG+1:2NG)
    high_destination = staggered ?
        (ncell+NG+2:ncell+2NG+1) :
        (ncell+NG+1:ncell+2NG)
    send_low = Array(selectdim(array, direction, low_source))
    recv_high = similar(send_low)
    _structured_metric_sendrecv!(send_low, recv_high, comm; dest=dst, source=src)
    if src != MPI.PROC_NULL
        copyto!(selectdim(array, direction, high_destination), recv_high)
    end
    return nothing
end

function ct_sync_rank_metrics!(
    temp_metrics_h, blocks, block_comms, Block_Nprocs; face_bc=nothing,
)
    for bid in sort(collect(keys(temp_metrics_h)))
        b = blocks[bid]
        layout = Block_Nprocs[bid + 1]
        if all(layout .== 1)
            continue
        end
        comm = block_comms[bid]
        Simflow.assert_transport_communicator_reusable!(comm;context=:rank_metrics)
        values = temp_metrics_h[bid]
        metric_groups = (
            (values[2], values[3], values[4], values[5]),
            (values[6], values[7], values[8], values[9]),
            (values[10], values[11], values[12], values[13]),
        )
        cell_counts = (b.Nx, b.Ny, b.Nz)
        rounds = _structured_rank_halo_rounds(comm, cell_counts)
        periodic_faces = _structured_block_periodic_faces(face_bc, bid)

        for direction in 1:3
            if layout[direction] <= 1
                continue
            end
            _ct_sync_host_metric_face_vector!(
                metric_groups[direction], direction,
                cell_counts[direction], comm; periodic_faces,
            )
            for component in 1:3, array in metric_groups[component]
                _ct_sync_host_metric_halo!(
                    array, direction, cell_counts[direction],
                    component == direction, comm; periodic_faces, rounds=rounds[direction],
                )
            end
            _ct_sync_host_metric_halo!(
                values[14], direction, cell_counts[direction], false, comm;
                periodic_faces, rounds=rounds[direction],
            )
        end
    end
    return nothing
end

function ct_sync_rank_metric_halos_only!(
    temp_metrics_h, blocks, block_comms, Block_Nprocs; face_bc=nothing,
)
    for bid in sort(collect(keys(temp_metrics_h)))
        block = blocks[bid]
        layout = Block_Nprocs[bid + 1]
        all(layout .== 1) && continue
        communicator = block_comms[bid]
        Simflow.assert_transport_communicator_reusable!(communicator;context=:rank_metric_halos)
        values = temp_metrics_h[bid]
        metric_groups = (
            (values[2], values[3], values[4], values[5]),
            (values[6], values[7], values[8], values[9]),
            (values[10], values[11], values[12], values[13]),
        )
        cell_counts = (block.Nx, block.Ny, block.Nz)
        rounds = _structured_rank_halo_rounds(communicator, cell_counts)
        periodic_faces = _structured_block_periodic_faces(face_bc, bid)
        for direction in 1:3
            layout[direction] <= 1 && continue
            for component in 1:3, array in metric_groups[component]
                _ct_sync_host_metric_halo!(
                    array, direction, cell_counts[direction],
                    component == direction, communicator; periodic_faces, rounds=rounds[direction],
                )
            end
            _ct_sync_host_metric_halo!(
                values[14], direction, cell_counts[direction], false,
                communicator; periodic_faces, rounds=rounds[direction],
            )
        end
    end
    return nothing
end
