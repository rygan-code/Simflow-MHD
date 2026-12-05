# Build oriented multi-block junction topology and exchange jobs.

@inline function _ct_checked_tag(base, code, limit, description)
    tag = base + code
    if tag > limit
        error("Too many $description messages for the reserved MPI tag range: tag=$tag limit=$limit")
    end
    return tag
end

@inline function _ct_block_edge_from_tangent(bid, fid, tangent_axis, endpoint)
    frame = structured_face_frame(fid)
    tangent_axis == frame.u_axis || tangent_axis == frame.v_axis ||
        error("axis $tangent_axis is not tangent to face $fid")
    fixed_axis = tangent_axis
    fixed_face = 2 * fixed_axis - (endpoint == 1 ? 1 : 0)
    return (fid + 1) ÷ 2 < fixed_axis ?
        CTBlockEdge(bid, fid, fixed_face) :
        CTBlockEdge(bid, fixed_face, fid)
end

@inline ct_block_edge_key(edge::CTBlockEdge) = (
    edge.bid, edge.jside, edge.kside,
)

@inline function _ct_connection_transform(fid, conn)
    return conn.transform
end

@inline function _ct_mapped_face_edge(
    bid, fid, conn, local_fixed_axis, endpoint,
)
    transform = _ct_connection_transform(fid, conn)
    peer_frame = structured_face_frame(conn.src_f)
    destination_fixed_axis = if abs(
        transform.source_for_destination[peer_frame.u_axis],
    ) == local_fixed_axis
        peer_frame.u_axis
    elseif abs(transform.source_for_destination[peer_frame.v_axis]) ==
           local_fixed_axis
        peer_frame.v_axis
    else
        error(
            "CT interface transform does not map tangent axis " *
            "$local_fixed_axis on block=$bid face=$fid",
        )
    end
    mapped_fixed_axis = transform.source_for_destination[
        destination_fixed_axis
    ]
    neighbor_endpoint = mapped_fixed_axis < 0 ? 3 - endpoint : endpoint
    local_edge = _ct_block_edge_from_tangent(
        bid, fid, local_fixed_axis, endpoint,
    )
    neighbor_edge = _ct_block_edge_from_tangent(
        conn.src_b, conn.src_f, destination_fixed_axis, neighbor_endpoint,
    )
    local_edge_axis = _ct_edge_axis(local_edge)
    neighbor_edge_axis = _ct_edge_axis(neighbor_edge)
    phys_map = structured_physical_axis_map(
        fid, conn.src_f, transform; require_right_handed=true,
    )
    mapped_edge_axis = phys_map[neighbor_edge_axis]
    abs(mapped_edge_axis) == local_edge_axis || error(
        "CT junction transform does not map edge axes: " *
        "$local_edge -> $neighbor_edge",
    )
    edge_orientation = Int8(mapped_edge_axis < 0 ? -1 : 1)
    normal_orientation = Int8(sign(phys_map[peer_frame.normal_axis]))
    return local_edge, neighbor_edge, edge_orientation, normal_orientation
end

function _ct_edge_adjacency_and_face_relations(connectivity)
    adjacency = Dict{CTBlockEdge,Vector{Tuple{CTBlockEdge,Int8}}}()
    relations = NamedTuple[]
    for ((bid, fid), conn) in connectivity
        if !ct_interface_face_supported(fid) ||
           !ct_interface_face_supported(conn.src_f)
            continue
        end
        local_frame = structured_face_frame(fid)
        for local_fixed_axis in (local_frame.u_axis, local_frame.v_axis)
            for endpoint in 1:2
                local_edge, neighbor_edge, edge_orientation,
                    normal_orientation = _ct_mapped_face_edge(
                        bid, fid, conn, local_fixed_axis, endpoint,
                    )
                push!(
                    get!(adjacency, local_edge,
                         Tuple{CTBlockEdge,Int8}[]),
                    (neighbor_edge, edge_orientation),
                )
                push!(
                    get!(adjacency, neighbor_edge,
                         Tuple{CTBlockEdge,Int8}[]),
                    (local_edge, edge_orientation),
                )
                push!(relations, (
                    local_edge=local_edge,
                    local_face=Int8(fid),
                    neighbor_edge=neighbor_edge,
                    neighbor_face=Int8(conn.src_f),
                    edge_orientation=edge_orientation,
                    normal_orientation=normal_orientation,
                ))
            end
        end
    end
    for neighbors in values(adjacency)
        unique!(neighbors)
    end
    return adjacency, relations
end

function ct_edge_equivalence_groups_with_orientation(connectivity)
    adjacency, _ = _ct_edge_adjacency_and_face_relations(connectivity)

    result = NamedTuple[]
    visited = Set{CTBlockEdge}()
    seeds = sort!(collect(keys(adjacency)), by=ct_block_edge_key)
    for seed in seeds
        seed in visited && continue
        orientations = Dict{CTBlockEdge,Int8}(seed => Int8(1))
        pending = CTBlockEdge[seed]
        edges = CTBlockEdge[]
        while !isempty(pending)
            edge = pop!(pending)
            edge in visited && continue
            push!(visited, edge)
            push!(edges, edge)
            for (neighbor, relation) in adjacency[edge]
                expected = Int8(orientations[edge] * relation)
                if haskey(orientations, neighbor)
                    orientations[neighbor] == expected || error(
                        "inconsistent CT junction orientation cycle at $neighbor",
                    )
                else
                    orientations[neighbor] = expected
                end
                neighbor in visited || push!(pending, neighbor)
            end
        end
        unique!(edges)
        if length(edges) > 1
            sort!(edges, by=ct_block_edge_key)
            owner_sign = orientations[first(edges)]
            if owner_sign != Int8(1)
                for edge in edges
                    orientations[edge] = Int8(orientations[edge] * owner_sign)
                end
            end
            push!(result, (edges=edges, orientations=orientations))
        end
    end
    sort!(result, by=group -> ct_block_edge_key(first(group.edges)))
    return result
end

ct_junction_edge_groups_with_orientation(connectivity) = filter(
    group -> length(group.edges) >= 3,
    ct_edge_equivalence_groups_with_orientation(connectivity),
)

ct_edge_equivalence_groups(connectivity) = [
    group.edges
    for group in ct_edge_equivalence_groups_with_orientation(connectivity)
]

@inline _ct_interface_endpoint_key(edge, face) = (edge.bid, Int(face))

@inline function _ct_physical_face_key(relation)
    local_endpoint = _ct_interface_endpoint_key(
        relation.local_edge, relation.local_face,
    )
    neighbor_endpoint = _ct_interface_endpoint_key(
        relation.neighbor_edge, relation.neighbor_face,
    )
    return minmax(local_endpoint, neighbor_endpoint)
end

@inline function _ct_member_interior_side(member::CTJunctionFaceMember)
    local_side = isodd(member.face) ? Int8(1) : Int8(-1)
    return Int8(local_side * member.normal_orientation)
end

function ct_generalized_junction_topologies(connectivity)
    groups = ct_junction_edge_groups_with_orientation(connectivity)
    _, relations = _ct_edge_adjacency_and_face_relations(connectivity)
    topologies = CTJunctionTopology[]
    for group in groups
        length(group.edges) >= 3 || continue
        edge_set = Set(group.edges)
        face_relations = Dict{Any,Any}()
        for relation in relations
            relation.local_edge in edge_set || continue
            relation.neighbor_edge in edge_set || continue
            key = _ct_physical_face_key(relation)
            if haskey(face_relations, key)
                previous = face_relations[key]
                previous.edge_orientation == relation.edge_orientation ||
                    error("inconsistent CT junction edge orientation for $key")
                previous.normal_orientation == relation.normal_orientation ||
                    error("inconsistent CT junction face orientation for $key")
            else
                face_relations[key] = relation
            end
        end

        faces = CTJunctionPhysicalFace[]
        sector_degree = Dict(edge => 0 for edge in group.edges)
        for key in sort!(collect(keys(face_relations)))
            relation = face_relations[key]
            local_endpoint = _ct_interface_endpoint_key(
                relation.local_edge, relation.local_face,
            )
            local_is_first = local_endpoint == first(key)
            first_member = if local_is_first
                CTJunctionFaceMember(
                    relation.local_edge, relation.local_face, Int8(1),
                )
            else
                CTJunctionFaceMember(
                    relation.neighbor_edge, relation.neighbor_face, Int8(1),
                )
            end
            second_member = if local_is_first
                CTJunctionFaceMember(
                    relation.neighbor_edge, relation.neighbor_face,
                    relation.normal_orientation,
                )
            else
                CTJunctionFaceMember(
                    relation.local_edge, relation.local_face,
                    relation.normal_orientation,
                )
            end
            first_side = _ct_member_interior_side(first_member)
            second_side = _ct_member_interior_side(second_member)
            first_side == -second_side || error(
                "CT junction face does not separate opposite sectors: " *
                "$(first_member.edge) face=$(first_member.face), " *
                "$(second_member.edge) face=$(second_member.face)",
            )
            negative_edge = first_side < 0 ?
                first_member.edge : second_member.edge
            positive_edge = first_side > 0 ?
                first_member.edge : second_member.edge
            push!(faces, CTJunctionPhysicalFace(
                first_member, second_member, negative_edge, positive_edge,
            ))
            sector_degree[first_member.edge] += 1
            sector_degree[second_member.edge] += 1
        end
        length(faces) == length(group.edges) || error(
            "CT junction must form one closed face/sector cycle: " *
            "members=$(length(group.edges)) faces=$(length(faces))",
        )
        all(==(2), values(sector_degree)) || error(
            "every CT junction sector must be incident to exactly two faces",
        )
        push!(topologies, CTJunctionTopology(
            group.edges, group.orientations, faces,
        ))
    end
    return topologies
end

ct_junction_edge_groups(connectivity) = [
    group.edges for group in ct_junction_edge_groups_with_orientation(connectivity)
]

@inline function _ct_oriented_edge_extent(
    first_index, last_index, edge_length, orientation,
)
    return orientation < 0 ?
        (edge_length - last_index + 1, edge_length - first_index + 1) :
        (first_index, last_index)
end

@inline function _ct_nonuniform_extent(rank, rank_count, global_count)
    base = global_count ÷ rank_count
    remainder = global_count % rank_count
    first_index = min(rank, remainder) * (base + 1) +
        max(0, rank - remainder) * base + 1
    last_index = first_index + (rank < remainder ? base : base - 1)
    return first_index, last_index
end

@inline function _ct_edge_rank_coordinates(edge, layout)
    faces = (edge.jside, edge.kside)
    rx = 1 <= faces[1] <= 2 ? (isodd(faces[1]) ? 0 : layout[1] - 1) :
         1 <= faces[2] <= 2 ? (isodd(faces[2]) ? 0 : layout[1] - 1) : -1
    ry = 3 <= faces[1] <= 4 ? (isodd(faces[1]) ? 0 : layout[2] - 1) :
         3 <= faces[2] <= 4 ? (isodd(faces[2]) ? 0 : layout[2] - 1) : -1
    rz = 5 <= faces[1] <= 6 ? (isodd(faces[1]) ? 0 : layout[3] - 1) :
         5 <= faces[2] <= 6 ? (isodd(faces[2]) ? 0 : layout[3] - 1) : -1
    return rx, ry, rz
end

@inline function _ct_edge_rank_global(bid, rx, ry, rz, layout, rank_offsets)
    return rank_offsets[bid + 1] + rx*(layout[2]*layout[3]) +
        ry*layout[3] + rz
end

@inline function _ct_edge_axis(edge::CTBlockEdge)
    n1 = (edge.jside + 1) ÷ 2
    n2 = (edge.kside + 1) ÷ 2
    n1 != n2 || error("CT edge faces must have different normal axes: $edge")
    return only(setdiff((1, 2, 3), (n1, n2)))
end

@inline function _ct_junction_mask_bit(edge::CTBlockEdge)
    axis = _ct_edge_axis(edge)
    transverse_axes = Tuple(filter(!=(axis), (1, 2, 3)))
    faces = (edge.jside, edge.kside)
    first_face = ((faces[1] + 1) ÷ 2) == transverse_axes[1] ?
        faces[1] : faces[2]
    second_face = faces[1] == first_face ? faces[2] : faces[1]
    first_side = isodd(first_face) ? 0 : 1
    second_side = isodd(second_face) ? 0 : 1
    bit_index = 4 * (axis - 1) + 2 * first_side + second_side
    return UInt16(1) << bit_index
end

@inline ct_junction_edge_mask(plan::CTJunctionPlan, bid::Integer) =
    get(plan.junction_masks, Int(bid), UInt16(0))

@inline function _ct_junction_block_dims(bid::Integer, Nx_b, Ny_b, Nz_b)
    nx = Nx_b[bid + 1]
    return (
        nx,
        Ny_b === nothing ? nx : Ny_b[bid + 1],
        Nz_b === nothing ? nx : Nz_b[bid + 1],
    )
end

function _ct_junction_local_job(
    group_index, topology, edge, block, Block_Nprocs, Nx_b, Ny_b, Nz_b,
)
    layout = Tuple(Int.(Block_Nprocs[edge.bid + 1]))
    edge_axis = _ct_edge_axis(edge)
    global_dims = _ct_junction_block_dims(edge.bid, Nx_b, Ny_b, Nz_b)
    rank_axis = edge_axis == 1 ? block.rx :
                (edge_axis == 2 ? block.ry : block.rz)
    local_i_s, local_i_e = _ct_nonuniform_extent(
        rank_axis, layout[edge_axis], global_dims[edge_axis],
    )
    orientation = topology.orientations[edge]
    canonical_i_s, canonical_i_e = _ct_oriented_edge_extent(
        local_i_s, local_i_e, global_dims[edge_axis], orientation,
    )
    incidence = Tuple{Int,Int8,Int8}[]
    for (face_index, physical_face) in enumerate(topology.faces)
        for member in (physical_face.first, physical_face.second)
            member.edge == edge || continue
            push!(incidence, (
                face_index, member.face, member.normal_orientation,
            ))
        end
    end
    length(incidence) == 2 || error(
        "CT junction sector $edge must have exactly two face incidences",
    )
    sort!(incidence, by=first)
    return CTJunctionLocalJob(
        group_index, edge, canonical_i_s, canonical_i_e,
        global_dims[edge_axis], orientation,
        (incidence[1][1], incidence[2][1]),
        (incidence[1][2], incidence[2][2]),
        (incidence[1][3], incidence[2][3]),
    )
end

function build_ct_junction_plan(
    blocks, connectivity, Block_Nprocs, rank_offsets, Nx_b,
    Ny_b=nothing, Nz_b=nothing,
)
    topologies = ct_generalized_junction_topologies(connectivity)
    groups = [
        (edges=topology.edges, orientations=topology.orientations)
        for topology in topologies
    ]
    send_jobs = CTJunctionJob[]
    recv_jobs = CTJunctionJob[]
    tag_codes = Dict{Tuple{Int,CTBlockEdge},Int}()
    next_tag_code = 0
    for (group_index, group) in enumerate(groups)
        edges = group.edges
        for remote_edge in edges[2:end]
            tag_codes[(group_index, remote_edge)] = next_tag_code
            next_tag_code += 1
        end
    end

    for (group_index, group) in enumerate(groups)
        edges = group.edges
        orientations = group.orientations
        owner = first(edges)
        owner_layout = Tuple(Int.(Block_Nprocs[owner.bid + 1]))
        owner_rx, owner_ry, owner_rz = _ct_edge_rank_coordinates(owner, owner_layout)
        for local_edge in edges
            if !haskey(blocks, local_edge.bid)
                continue
            end
            b = blocks[local_edge.bid]
            local_layout = Tuple(Int.(Block_Nprocs[local_edge.bid + 1]))
            local_rx, local_ry, local_rz = _ct_edge_rank_coordinates(
                local_edge, local_layout,
            )
            if (local_rx >= 0 && b.rx != local_rx) ||
               (local_ry >= 0 && b.ry != local_ry) ||
               (local_rz >= 0 && b.rz != local_rz)
                continue
            end
            local_axis = _ct_edge_axis(local_edge)
            local_global_dims = _ct_junction_block_dims(local_edge.bid, Nx_b, Ny_b, Nz_b)
            local_rank_axis = (local_axis == 1 ? b.rx : local_axis == 2 ? b.ry : b.rz)
            local_layout_axis = local_layout[local_axis]
            local_x_s, local_x_e = _ct_nonuniform_extent(
                local_rank_axis, local_layout_axis, local_global_dims[local_axis],
            )

            if local_edge == owner
                for remote_edge in edges[2:end]
                    remote_layout = Tuple(Int.(Block_Nprocs[remote_edge.bid + 1]))
                    remote_rx_fixed, remote_ry, remote_rz = _ct_edge_rank_coordinates(
                        remote_edge, remote_layout,
                    )
                    remote_axis = _ct_edge_axis(remote_edge)
                    remote_global_dims = _ct_junction_block_dims(remote_edge.bid, Nx_b, Ny_b, Nz_b)
                    edge_length = local_global_dims[local_axis]
                    remote_global_dims[remote_axis] == edge_length || error(
                        "CT junction edges must have equal lengths: " *
                        "$owner has $edge_length, $remote_edge has " *
                        "$(remote_global_dims[remote_axis])",
                    )
                    remote_axis_rank_fixed = remote_axis == 1 ? remote_rx_fixed :
                        remote_axis == 2 ? remote_ry : remote_rz
                    remote_axis_values = remote_axis_rank_fixed >= 0 ?
                        (remote_axis_rank_fixed:remote_axis_rank_fixed) :
                        (0:remote_layout[remote_axis]-1)
                    for remote_axis_rank in remote_axis_values
                        remote_rx = remote_axis == 1 ? remote_axis_rank : remote_rx_fixed
                        remote_ry_use = remote_axis == 2 ? remote_axis_rank : remote_ry
                        remote_rz_use = remote_axis == 3 ? remote_axis_rank : remote_rz
                        remote_local_s, remote_local_e = _ct_nonuniform_extent(
                            remote_axis_rank, remote_layout[remote_axis],
                            remote_global_dims[remote_axis],
                        )
                        remote_x_s, remote_x_e = _ct_oriented_edge_extent(
                            remote_local_s, remote_local_e, edge_length,
                            orientations[remote_edge],
                        )
                        overlap_s = max(local_x_s, remote_x_s)
                        overlap_e = min(local_x_e, remote_x_e)
                        if overlap_s > overlap_e
                            continue
                        end
                        remote_rank = _ct_edge_rank_global(
                            remote_edge.bid, remote_rx, remote_ry_use, remote_rz_use,
                            remote_layout, rank_offsets,
                        )
                        tag = _ct_checked_tag(
                            CT_JUNCTION_TAG_BASE,
                            tag_codes[(group_index, remote_edge)],
                            CT_MPI_TAG_MAX,
                            "CT junction",
                        )
                        push!(send_jobs, CTJunctionJob(
                            local_edge, remote_edge, remote_rank,
                            overlap_s, overlap_e, tag,
                            orientations[local_edge],
                            orientations[remote_edge], edge_length,
                            group_index,
                        ))
                    end
                end
            else
                owner_rx_fixed, owner_ry, owner_rz = _ct_edge_rank_coordinates(
                    owner, owner_layout,
                )
                owner_axis = _ct_edge_axis(owner)
                owner_global_dims = _ct_junction_block_dims(owner.bid, Nx_b, Ny_b, Nz_b)
                edge_length = owner_global_dims[owner_axis]
                local_global_dims[local_axis] == edge_length || error(
                    "CT junction edges must have equal lengths: " *
                    "$owner has $edge_length, $local_edge has " *
                    "$(local_global_dims[local_axis])",
                )
                local_x_s, local_x_e = _ct_oriented_edge_extent(
                    local_x_s, local_x_e, edge_length,
                    orientations[local_edge],
                )
                owner_axis_rank_fixed = owner_axis == 1 ? owner_rx_fixed :
                    owner_axis == 2 ? owner_ry : owner_rz
                owner_axis_values = owner_axis_rank_fixed >= 0 ?
                    (owner_axis_rank_fixed:owner_axis_rank_fixed) :
                    (0:owner_layout[owner_axis]-1)
                for owner_axis_rank in owner_axis_values
                    owner_rx = owner_axis == 1 ? owner_axis_rank : owner_rx_fixed
                    owner_ry_use = owner_axis == 2 ? owner_axis_rank : owner_ry
                    owner_rz_use = owner_axis == 3 ? owner_axis_rank : owner_rz
                    owner_x_s, owner_x_e = _ct_nonuniform_extent(
                        owner_axis_rank, owner_layout[owner_axis],
                        owner_global_dims[owner_axis],
                    )
                    overlap_s = max(local_x_s, owner_x_s)
                    overlap_e = min(local_x_e, owner_x_e)
                    if overlap_s > overlap_e
                        continue
                    end
                    owner_rank = _ct_edge_rank_global(
                        owner.bid, owner_rx, owner_ry_use, owner_rz_use,
                        owner_layout, rank_offsets,
                    )
                    tag = _ct_checked_tag(
                        CT_JUNCTION_TAG_BASE,
                        tag_codes[(group_index, local_edge)],
                        CT_MPI_TAG_MAX,
                        "CT junction",
                    )
                    push!(recv_jobs, CTJunctionJob(
                        local_edge, owner, owner_rank,
                        overlap_s, overlap_e, tag,
                        orientations[local_edge],
                        orientations[owner], edge_length,
                        group_index,
                    ))
                end
            end
        end
    end

    sort!(send_jobs, by=job -> (
        job.remote_rank, job.tag, job.global_i_s,
    ))
    sort!(recv_jobs, by=job -> (
        job.remote_rank, job.tag, job.global_i_s,
    ))
    send_buffers = [Vector{FT}(undef, job.global_i_e-job.global_i_s+1)
                    for job in send_jobs]
    recv_buffers = [Vector{FT}(undef, job.global_i_e-job.global_i_s+1)
                    for job in recv_jobs]
    local_jobs = CTJunctionLocalJob[]
    junction_masks = Dict{Int,UInt16}()
    for (group_index, topology) in enumerate(topologies)
        for edge in topology.edges
            haskey(blocks, edge.bid) || continue
            block = blocks[edge.bid]
            layout = Tuple(Int.(Block_Nprocs[edge.bid + 1]))
            edge_rx, edge_ry, edge_rz = _ct_edge_rank_coordinates(edge, layout)
            if (edge_rx >= 0 && block.rx != edge_rx) ||
               (edge_ry >= 0 && block.ry != edge_ry) ||
               (edge_rz >= 0 && block.rz != edge_rz)
                continue
            end
            push!(local_jobs, _ct_junction_local_job(
                group_index, topology, edge, block,
                Block_Nprocs, Nx_b, Ny_b, Nz_b,
            ))
            junction_masks[edge.bid] = get(
                junction_masks, edge.bid, UInt16(0),
            ) | _ct_junction_mask_bit(edge)
        end
    end
    sort!(local_jobs, by=job -> (
        job.group_index, ct_block_edge_key(job.edge), job.canonical_i_s,
    ))
    payload_device_buffers = Any[
        gpu_zeros(
            FT, CT_JUNCTION_PAYLOAD_WIDTH,
            job.canonical_i_e-job.canonical_i_s+1,
        ) for job in local_jobs
    ]
    payload_host_buffers = [
        zeros(
            FT, CT_JUNCTION_PAYLOAD_WIDTH,
            job.canonical_i_e-job.canonical_i_s+1,
        ) for job in local_jobs
    ]
    payload_send_buffers = [
        zeros(
            FT, CT_JUNCTION_PAYLOAD_WIDTH,
            job.global_i_e-job.global_i_s+1,
        ) for job in send_jobs
    ]
    payload_recv_buffers = [
        zeros(
            FT, CT_JUNCTION_PAYLOAD_WIDTH,
            job.global_i_e-job.global_i_s+1,
        ) for job in recv_jobs
    ]
    return CTJunctionPlan{FT}(
        send_jobs, recv_jobs, send_buffers, recv_buffers,
        topologies, local_jobs, payload_device_buffers,
        payload_host_buffers, payload_send_buffers, payload_recv_buffers,
        junction_masks, nothing, falses(length(local_jobs)),
        falses(length(local_jobs)), nothing, true,
    )
end
