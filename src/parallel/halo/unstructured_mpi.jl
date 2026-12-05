# unstructured_mpi.jl — MPI ghost cell exchange for unstructured FVM
# Part of the second-order unstructured FVM branch
#
# Shared infrastructure (must be included BEFORE this file):
#   gpu_backend.jl, case-module physics constants, boundary_types.jl, unstructured_mesh.jl
#
# For unstructured meshes, ghost exchange is based on cell index lists
# (CSR-like) rather than structured i/j/k ranges.
#
# Design:
#   - partition_unstruct_mesh: called at setup, builds send/recv cell lists
#   - exchange_unstruct_ghost: called every RK substep, packs Q → sends → unpacks
#
# Supports both GPU-aware MPI and CPU-staged (D2H → MPI → H2D) modes,
# mirroring the structured_mpi.jl pattern.

using MPI
if !isdefined(@__MODULE__, :_halo_failure_domain)
    include(joinpath(@__DIR__, "mpi_overlap_failure.jl"))
end
if !isdefined(@__MODULE__, :_unstruct_wall_scatter_accumulate)
    include(joinpath(@__DIR__, "..", "..", "numerics", "ct", "magnetic", "unstructured_ct_wall_projection.jl"))
end

const UNSTRUCT_CT_COUNT_TAG = 9910
const UNSTRUCT_CT_DESCRIPTOR_TAG = 9911
const UNSTRUCT_CT_FACE_TAG = 9912
const UNSTRUCT_CT_EDGE_OWNER_TAG = 9913
const UNSTRUCT_CT_EDGE_VALUE_TAG = 9914
const UNSTRUCT_CT_IDEAL_METADATA_TAG = 9915
const UNSTRUCT_CT_IDEAL_SELECTION_TAG = 9916
const UNSTRUCT_CT_IDEAL_VALUE_TAG = 9917
const UNSTRUCT_CT_PROJ_TAG = 9918
const UNSTRUCT_CT_RESISTIVE_VALUE_TAG = 9919
const UNSTRUCT_CT_PERIODIC_METADATA_TAG = 9920
const UNSTRUCT_CT_PERIODIC_GATHER_TAG = 9921
const UNSTRUCT_CT_PERIODIC_SCATTER_TAG = 9922
const UNSTRUCT_CT_RESISTIVE_STRIDE = 19

# Protect only these actual transfer workspaces. A Block is retained as its
# owner key; this does not turn all of its physical fields into staging readers.
_unstruct_halo_buffers(block)=(block,block.sbuf_d,block.rbuf_d,block.sbuf_h,block.rbuf_h)
_unstruct_ct_route_buffers(routes)=Tuple((route.send_device,route.recv_device,
    route.send_host,route.recv_host) for route in routes)

# No completion/cancellation is attempted after an unknown raw operation.
# The package keeps a process-lifetime quarantine even for legacy no-scope calls.
function _retain_unstructured_transport_failure!(comm,requests,refs,error,context)
    Simflow.retain_failed_transport!(comm,requests,refs,error;context)
    return nothing
end

function _unstructured_raw_transport!(
    operation, comm, requests, refs, context;
    agreed_callback_failure::Union{Nothing,Base.RefValue{Bool}}=nothing,
)
    Simflow.assert_transport_communicator_reusable!(comm; context)
    try
        return operation()
    catch error
        if !(agreed_callback_failure !== nothing && agreed_callback_failure[])
            _retain_unstructured_transport_failure!(comm, requests, refs, error, context)
        end
        rethrow()
    end
end

@inline function _canonical_face_sign(nx, ny, nz)
    tolerance = FT(64)*eps(FT)
    abs(nx) > tolerance && return nx > zero(FT) ? Int8(1) : Int8(-1)
    abs(ny) > tolerance && return ny > zero(FT) ? Int8(1) : Int8(-1)
    abs(nz) > tolerance && return nz > zero(FT) ? Int8(1) : Int8(-1)
    error("cannot orient a degenerate MPI-CT interface face")
end

function _canonical_edge_descriptor(geometry,edge)
    node_start=geometry.edge_node_start[edge]
    node_end=geometry.edge_node_end[edge]
    start_point=(geometry.node_x[node_start],geometry.node_y[node_start],geometry.node_z[node_start])
    end_point=(geometry.node_x[node_end],geometry.node_y[node_end],geometry.node_z[node_end])
    if isless(end_point, start_point)
        return (end_point..., start_point...), Int8(-1)
    end
    return (start_point..., end_point...), Int8(1)
end

function _ct_host_geometry(block)
    ct = block.ct
    return (
        face_area=Array(block.face_area),
        face_center=collect(zip(Array(block.face_cx),Array(block.face_cy),Array(block.face_cz))),
        face_normal=collect(zip(Array(block.face_nx),Array(block.face_ny),Array(block.face_nz))),
        face_edge_offset=Array(ct.face_edge_offset),face_edge_list=Array(ct.face_edge_list),
        edge_node_start=Array(ct.edge_node_start),edge_node_end=Array(ct.edge_node_end),
        node_x=Array(block.node_x),node_y=Array(block.node_y),node_z=Array(block.node_z),
    )
end

function _partition_ct_interface_faces(block,neighbor_index,geometry)
    metadata=block.partition
    first_face=metadata.mpi_face_offsets[neighbor_index]
    last_face=metadata.mpi_face_offsets[neighbor_index+1]-1
    first_face<=last_face || error(
        "MPI-CT neighbor $(block.mpi_neighbors[neighbor_index]) has no shared faces")
    faces=metadata.mpi_face_list[first_face:last_face]
    face_signs=metadata.mpi_face_signs[first_face:last_face]
    keys=metadata.mpi_face_keys[first_face:last_face]
    permutation=sortperm(keys)
    faces=faces[permutation]
    face_signs=face_signs[permutation]
    face_keys=[(
        geometry.face_center[face]...,geometry.face_area[face],
        abs.(geometry.face_normal[face])...,
    ) for face in faces]
    descriptors=reduce(vcat,(collect(key) for key in face_keys);init=FT[])
    return faces,face_signs,descriptors
end

function _mpi_ct_interface_edges(faces,geometry)
    edges = Int[]
    for face in faces
        append!(edges, geometry.face_edge_list[
            geometry.face_edge_offset[face]:(geometry.face_edge_offset[face+1]-1)
        ])
    end
    unique!(edges)
    edge_descriptors=Vector{NTuple{6,FT}}(undef,length(edges))
    edge_signs=Vector{Int8}(undef,length(edges))
    for index in eachindex(edges)
        edge_descriptors[index],edge_signs[index]=
            _canonical_edge_descriptor(geometry,edges[index])
    end
    permutation=sortperm(edge_descriptors)
    descriptors=reduce(vcat,
        (collect(edge_descriptors[index]) for index in permutation);init=FT[])
    return edges[permutation],edge_signs[permutation],descriptors
end

function _ct_interface_segment(block,neighbor_index,geometry)
    metadata=block.partition
    metadata!==nothing && length(metadata.mpi_face_offsets)==length(block.mpi_neighbors)+1 ||
        throw(ArgumentError(
            "MPI-CT requires partitioned face metadata (use partition_unstruct_mesh or localize_unstruct_partition)"))
    faces,face_signs,face_descriptors=
        _partition_ct_interface_faces(block,neighbor_index,geometry)
    edges,edge_signs,edge_descriptors=_mpi_ct_interface_edges(faces,geometry)
    segment=UnstructCTMPISegment(
        block.mpi_neighbors[neighbor_index],faces,face_signs,edges,edge_signs)
    descriptors=vcat(face_descriptors,edge_descriptors)
    return segment, descriptors
end

function _exchange_ct_plan_metadata!(segments, descriptors, comm_cart)
    count_receives = [zeros(Int, 2) for _ in segments]
    count_sends = [[length(segment.faces), length(segment.edges)] for segment in segments]
    requests = MPI.Request[]
    _unstructured_raw_transport!(comm_cart,requests,(count_receives,count_sends),
            (operation=:unstructured_ct_count_setup,)) do
    for index in eachindex(segments)
        neighbor = segments[index].neighbor
        push!(requests, MPI.Irecv!(count_receives[index], comm_cart;
            source=neighbor, tag=UNSTRUCT_CT_COUNT_TAG))
        push!(requests, MPI.Isend(count_sends[index], comm_cart;
            dest=neighbor, tag=UNSTRUCT_CT_COUNT_TAG))
    end
    isempty(requests) || MPI.Waitall(requests)
    end
    _ct_ideal_local_operation!(comm_cart, (operation=:unstructured_ct_count_verify,)) do
        for index in eachindex(segments)
            count_receives[index] == count_sends[index] || error(
                "MPI-CT topology count mismatch with rank $(segments[index].neighbor): " *
                "local=$(count_sends[index]), remote=$(count_receives[index])",
            )
        end
    end

    descriptor_receives = [similar(values) for values in descriptors]
    Simflow.assert_transport_reusable!((requests,);access=:requests,
        context=(operation=:unstructured_ct_descriptor_setup,))
    empty!(requests)
    _unstructured_raw_transport!(comm_cart,requests,(descriptor_receives,descriptors),
            (operation=:unstructured_ct_descriptor_setup,)) do
    for index in eachindex(segments)
        neighbor = segments[index].neighbor
        push!(requests, MPI.Irecv!(descriptor_receives[index], comm_cart;
            source=neighbor, tag=UNSTRUCT_CT_DESCRIPTOR_TAG))
        push!(requests, MPI.Isend(descriptors[index], comm_cart;
            dest=neighbor, tag=UNSTRUCT_CT_DESCRIPTOR_TAG))
    end
    isempty(requests) || MPI.Waitall(requests)
    end
    _ct_ideal_local_operation!(comm_cart, (operation=:unstructured_ct_geometry_verify,)) do
        for index in eachindex(segments)
            local_values = descriptors[index]
            remote_values = descriptor_receives[index]
            scale = max(maximum(abs, local_values; init=zero(FT)), one(FT))
            tolerance = FT(128)*sqrt(eps(FT))*scale
            all(isapprox.(local_values, remote_values; atol=tolerance, rtol=tolerance)) ||
                error("MPI-CT geometry mismatch with rank $(segments[index].neighbor)")
        end
    end
    return
end

# Resolve owner rank AND its local edge id once, along the verified interface
# graph. This also finds owners that are not direct face neighbors. Only this
# setup phase propagates labels; stages use direct owner-to-sharer routes.
function _ct_edge_owner_labels(segments, comm)
    Simflow.assert_transport_communicator_reusable!(comm;context=:ct_edge_owner_setup)
    rank = MPI.Comm_rank(comm)
    owners = Dict(edge => rank for segment in segments for edge in segment.edges)
    owner_edges = Dict(edge => edge for edge in keys(owners))
    for _ in 1:max(MPI.Comm_size(comm)-1, 0)
        sends = [reduce(vcat, ([owners[e], owner_edges[e]] for e in segment.edges);
                        init=Int[]) for segment in segments]
        receives = similar.(sends)
        requests = MPI.Request[]
        _unstructured_raw_transport!(comm,requests,(sends,receives),
                (operation=:unstructured_ct_owner_setup,)) do
        for (index, segment) in enumerate(segments)
            push!(requests, MPI.Irecv!(receives[index], comm;
                source=segment.neighbor, tag=UNSTRUCT_CT_EDGE_OWNER_TAG))
            push!(requests, MPI.Isend(sends[index], comm;
                dest=segment.neighbor, tag=UNSTRUCT_CT_EDGE_OWNER_TAG))
        end
        isempty(requests) || MPI.Waitall(requests)
        end
        for (index, segment) in enumerate(segments), (position, edge) in enumerate(segment.edges)
            owner, owner_edge = receives[index][2position-1:2position]
            if owner < owners[edge]
                owners[edge], owner_edges[edge] = owner, owner_edge
            end
        end
    end
    return owners, owner_edges
end

function _ct_mpi_route(peer, send_indices, send_signs, recv_indices, recv_signs)
    send_device = gpu_zeros(FT, length(send_indices))
    recv_device = gpu_zeros(FT, length(recv_indices))
    return UnstructCTMPIRoute(peer,
        GPUArray(send_indices), GPUArray(send_signs),
        GPUArray(recv_indices), GPUArray(recv_signs), send_device, recv_device,
        USE_CPU ? send_device : zeros(FT, length(send_indices)),
        USE_CPU ? recv_device : zeros(FT, length(recv_indices)))
end

function _ct_edge_routes(segments, comm; return_ownership::Bool=false)
    Simflow.assert_transport_communicator_reusable!(comm;context=:ct_edge_route_setup)
    rank, nranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    owners, owner_edges = _ct_edge_owner_labels(segments, comm)
    signs = Dict(edge => sign for segment in segments
                 for (edge, sign) in zip(segment.edges, segment.edge_signs))
    # Ask each owner for its local edge ids, retaining a matching local order.
    wanted = [Int[] for _ in 1:nranks]
    local_edges = [Int[] for _ in 1:nranks]
    for edge in sort!(collect(keys(owners)))
        peer = owners[edge]
        peer == rank && continue
        push!(wanted[peer+1], owner_edges[edge])
        push!(local_edges[peer+1], edge)
    end
    count_sends=length.(wanted)
    counts = _unstructured_raw_transport!(comm,nothing,(wanted,count_sends),
            (operation=:unstructured_ct_route_counts,)) do
        MPI.Alltoall(MPI.UBuffer(count_sends, 1), comm)
    end
    requested = [Vector{Int}(undef, count) for count in counts]
    requests = MPI.Request[]
    _unstructured_raw_transport!(comm,requests,(wanted,requested),
            (operation=:unstructured_ct_route_setup,)) do
    for peer in 0:nranks-1
        isempty(requested[peer+1]) || push!(requests,
            MPI.Irecv!(requested[peer+1], comm; source=peer, tag=UNSTRUCT_CT_EDGE_OWNER_TAG))
        isempty(wanted[peer+1]) || push!(requests,
            MPI.Isend(wanted[peer+1], comm; dest=peer, tag=UNSTRUCT_CT_EDGE_OWNER_TAG))
    end
    isempty(requests) || MPI.Waitall(requests)
    end
    routes = _ct_ideal_local_operation!(comm, (operation=:unstructured_ct_route_verify,)) do
        built = UnstructCTMPIRoute[]
        for peer in 0:nranks-1
            sends, receives = requested[peer+1], local_edges[peer+1]
            isempty(sends) && isempty(receives) && continue
            all(edge -> get(owners, edge, -1) == rank, sends) ||
                error("MPI-CT requested an edge from a non-owner rank")
            push!(built, _ct_mpi_route(peer, sends, Int8[signs[e] for e in sends],
                                       receives, Int8[signs[e] for e in receives]))
        end
        return built
    end
    return return_ownership ? (routes,owners,owner_edges,signs) : routes
end

# Global face ids from partitioning are authoritative for MPI-CT.
function _ct_ideal_face_keys(block)
    block.partition === nothing && throw(ArgumentError(
        "MPI-CT requires partitioned global face metadata (block.partition !== nothing)"))
    ids=block.partition.face_global_ids
    length(ids)==block.nface && allunique(ids) || error(
        "MPI-CT requires one unique global id per local face")
    return [Int64[id] for id in ids]
end

function _exchange_ct_ideal_metadata!(sends,comm,tag,requests)
    count_sends=length.(sends)
    counts=_unstructured_raw_transport!(comm,nothing,(sends,count_sends),
            (operation=:unstructured_ct_ideal_counts,tag=tag)) do
        MPI.Alltoall(MPI.UBuffer(count_sends,1),comm)
    end
    receives=[Vector{Int64}(undef,count) for count in counts]
    Simflow.assert_transport_reusable!((requests,);access=:requests,
        context=(operation=:unstructured_ct_ideal_metadata,tag=tag))
    empty!(requests)
    _unstructured_raw_transport!(comm,requests,(sends,receives),
            (operation=:unstructured_ct_ideal_metadata,tag=tag)) do
    for peer in 0:MPI.Comm_size(comm)-1
        isempty(receives[peer+1]) || push!(requests,
            MPI.Irecv!(receives[peer+1],comm;source=peer,tag))
        isempty(sends[peer+1]) || push!(requests,
            MPI.Isend(sends[peer+1],comm;dest=peer,tag))
    end
    isempty(requests) || MPI.Waitall(requests)
    end
    return receives
end

function _ct_ideal_metadata_records(packet)
    records=Tuple{Int,Tuple}[]
    cursor=1
    while cursor<=length(packet)
        cursor+1<=length(packet) || error("truncated MPI-CT contribution metadata")
        edge,key_count=Int(packet[cursor]),Int(packet[cursor+1])
        key_count>0 && cursor+1+key_count<=length(packet) || error(
            "invalid MPI-CT contribution key length")
        push!(records,(edge,Tuple(packet[(cursor+2):(cursor+1+key_count)])))
        cursor+=key_count+2
    end
    return records
end

# Pure-local preparation/validation uses the existing same-domain agreement.
# This does not claim recovery from the raw CT plan/value transport failures.
function _ct_ideal_local_operation!(operation,comm,context)
    domain=_halo_failure_domain(comm)
    return _mpi_local_agreement!(operation,domain;context,
        validate_boundary=false)
end

function _ct_ideal_contribution_route(peer,selected,local_candidates,recv_slots)
    faces=Int[local_candidates[index][1] for index in selected]
    edges=Int[local_candidates[index][2] for index in selected]
    signs=Int8[local_candidates[index][3] for index in selected]
    send_device=gpu_zeros(FT,length(faces))
    recv_device=gpu_zeros(FT,length(recv_slots))
    return UnstructCTIdealContributionRoute(peer,
        GPUArray(faces),GPUArray(edges),GPUArray(signs),
        GPUArray(collect(1:length(faces))),GPUArray(recv_slots),
        send_device,recv_device,
        USE_CPU ? send_device : zeros(FT,length(faces)),
        USE_CPU ? recv_device : zeros(FT,length(recv_slots)))
end

function _ct_ideal_contribution_plan(block,owners,owner_edges,signs,comm,requests)
    Simflow.assert_transport_communicator_reusable!(comm;context=:ct_ideal_plan_setup)
    rank,nranks=MPI.Comm_rank(comm),MPI.Comm_size(comm)
    candidates,packets=_ct_ideal_local_operation!(comm,
            (operation=:ct_ideal_contribution_candidates,)) do
        face_keys=_ct_ideal_face_keys(block)
        offsets=Array(block.ct.edge_face_offset)
        incident=Array(block.ct.edge_face_list)
        # Local candidate order is fixed once. Stage messages contain values only.
        candidates=[Tuple{Int,Int,Int8}[] for _ in 1:nranks]
        packets=[Int64[] for _ in 1:nranks]
        for edge in sort!(collect(keys(owners)))
            peer=owners[edge]
            for entry in offsets[edge]:(offsets[edge+1]-1)
                face=incident[entry]
                push!(candidates[peer+1],(face,edge,signs[edge]))
                key=face_keys[face]
                append!(packets[peer+1],(owner_edges[edge],length(key)))
                append!(packets[peer+1],key)
            end
        end
        return candidates,packets
    end
    incoming=_exchange_ct_ideal_metadata!(packets,comm,
        UNSTRUCT_CT_IDEAL_METADATA_TAG,requests)
    # Deduplicate by (owner edge, global face), choosing the lowest contributor.
    owned,owner_offsets,selected,recv_slots=_ct_ideal_local_operation!(comm,
            (operation=:ct_ideal_contribution_selection,)) do
        chosen=Dict{Tuple{Int,Tuple},Tuple{Int,Int}}()
        for peer in 0:nranks-1
            for (position,key) in enumerate(_ct_ideal_metadata_records(incoming[peer+1]))
                get(owners,key[1],-1)==rank || error(
                    "MPI-CT contribution was addressed to a non-owner edge")
                haskey(chosen,key) || (chosen[key]=(peer,position))
            end
        end
        ordered=sort!(collect(keys(chosen)))
        owned=sort!(unique(first.(ordered)))
        owner_offsets=Int[1]
        cursor=1
        for edge in owned
            while cursor<=length(ordered) && ordered[cursor][1]==edge
                cursor+=1
            end
            push!(owner_offsets,cursor)
        end
        selected=[Int64[] for _ in 1:nranks]
        recv_slots=[Int[] for _ in 1:nranks]
        for (slot,key) in enumerate(ordered)
            peer,position=chosen[key]
            push!(selected[peer+1],position)
            push!(recv_slots[peer+1],slot)
        end
        # Include local sorting/allocation in the agreement before Alltoall.
        for peer in 0:nranks-1
            permutation=sortperm(selected[peer+1])
            selected[peer+1]=selected[peer+1][permutation]
            recv_slots[peer+1]=recv_slots[peer+1][permutation]
        end
        return owned,owner_offsets,selected,recv_slots
    end
    requested=_exchange_ct_ideal_metadata!(selected,comm,
        UNSTRUCT_CT_IDEAL_SELECTION_TAG,requests)
    periodic_flag=length(block.ct.periodic_edge_group_offset)>1 ? 1 : 0
    periodic_publish=_unstructured_raw_transport!(comm,nothing,(block,periodic_flag),
            (operation=:unstructured_ct_periodic_setup,)) do
        MPI.Allreduce(periodic_flag,MPI.MAX,comm)!=0
    end
    return _ct_ideal_local_operation!(comm,
            (operation=:ct_ideal_contribution_buffers,)) do
        routes=UnstructCTIdealContributionRoute[]
        for peer in 0:nranks-1
            peer==rank && continue
            isempty(requested[peer+1]) && isempty(recv_slots[peer+1]) && continue
            push!(routes,_ct_ideal_contribution_route(peer,requested[peer+1],
                candidates[peer+1],recv_slots[peer+1]))
        end
        local_selected=requested[rank+1]
        local_candidates=candidates[rank+1]
        return UnstructCTIdealContributionPlan(routes,
            GPUArray(Int[local_candidates[index][1] for index in local_selected]),
            GPUArray(Int[local_candidates[index][2] for index in local_selected]),
            GPUArray(Int8[local_candidates[index][3] for index in local_selected]),
            GPUArray(recv_slots[rank+1]),GPUArray(owned),
            GPUArray(Int8[signs[edge] for edge in owned]),GPUArray(owner_offsets),
            gpu_zeros(FT,owner_offsets[end]-1),gpu_zeros(FT,length(owned)),periodic_publish)
    end
end

# Cached-only, noncollective check for callers that write before reaching setup.
# Never bind/rebuild here: the original collective setup position must remain.
function assert_unstruct_ct_plan_communicator!(block, comm)
    Simflow.assert_transport_communicator_reusable!(comm;context=:ct_plan_setup)
    plan = block.ct_mpi_plan
    if plan !== nothing
        plan.communicator === nothing && throw(ArgumentError(
            "cached unstructured CT MPI plan has no communicator binding"))
        plan.communicator === comm || throw(ArgumentError(
            "cached unstructured CT MPI plan belongs to a different communicator object; " *
            "its partition rank space cannot be reused"))
    end
    return nothing
end

# Collective on comm, including ranks without interfaces. The plan belongs to
# this block/communicator and must be rebuilt after repartitioning.
function setup_unstruct_ct_mpi_plan!(block::UnstructBlock, comm_cart)
    assert_unstruct_ct_plan_communicator!(block, comm_cart)
    block.ct_mpi_plan === nothing || return block.ct_mpi_plan
    MPI.Comm_size(comm_cart) == 1 && isempty(block.mpi_neighbors) && begin
        block.ct === nothing && error("initialize CT topology before MPI-CT setup")
        return nothing
    end
    rank = MPI.Comm_rank(comm_cart)
    segments, descriptors = _ct_ideal_local_operation!(
        comm_cart, (operation=:unstructured_ct_plan_segments,),
    ) do
        block.ct === nothing && error("initialize CT topology before MPI-CT setup")
        any(==(rank), block.mpi_neighbors) && throw(ArgumentError(
            "MPI-CT neighbor list must not include self rank $rank"))
        allunique(block.mpi_neighbors) || error(
            "MPI-CT currently requires one exchange segment per neighbor rank")
        local_segments = UnstructCTMPISegment[]
        local_descriptors = Vector{FT}[]
        geometry = _ct_host_geometry(block)
        for neighbor_index in eachindex(block.mpi_neighbors)
            segment, descriptor = _ct_interface_segment(block, neighbor_index, geometry)
            push!(local_segments, segment)
            push!(local_descriptors, descriptor)
        end
        return local_segments, local_descriptors
    end
    _exchange_ct_plan_metadata!(segments, descriptors, comm_cart)
    edge_routes,owners,owner_edges,signs =
        _ct_edge_routes(segments, comm_cart;return_ownership=true)
    face_routes = [rank < segment.neighbor ?
        _ct_mpi_route(segment.neighbor, segment.faces, segment.face_signs, Int[], Int8[]) :
        _ct_mpi_route(segment.neighbor, Int[], Int8[], segment.faces, segment.face_signs)
        for segment in segments]
    requests=MPI.Request[]
    ideal_contributions=_ct_ideal_contribution_plan(
        block,owners,owner_edges,signs,comm_cart,requests)
    periodic_edge_plan = ideal_contributions.periodic_publish ?
        _ct_periodic_edge_sync_plan(block, owners, owner_edges, signs, comm_cart, requests) :
        nothing
    block.ct_mpi_plan = UnstructCTMPIPlan(
        segments,edge_routes,face_routes,requests,ideal_contributions,comm_cart,
        nothing, periodic_edge_plan)
    return block.ct_mpi_plan
end

function unstruct_ct_pack_periodic_contrib_kernel!(buffer, slots, edge_emf, edges, elem_signs, n::Int)
    index = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > n && return
    @inbounds buffer[slots[index]] = elem_signs[index] * edge_emf[edges[index]]
    return
end

function unstruct_ct_reduce_periodic_means_kernel!(component_means, contrib_buffer, comp_offsets, n_comps::Int)
    comp = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    comp > n_comps && return
    @inbounds begin
        first_slot = comp_offsets[comp]
        last_slot = comp_offsets[comp + 1] - Int32(1)
        acc = zero(FT)
        for slot in first_slot:last_slot
            acc += contrib_buffer[slot]
        end
        component_means[comp] = acc / FT(last_slot - first_slot + Int32(1))
    end
    return
end

function unstruct_ct_apply_periodic_leader_kernel!(edge_emf, component_means, local_edges, local_signs, local_comp_idx, n::Int)
    index = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > n && return
    @inbounds edge_emf[local_edges[index]] = local_signs[index] * component_means[local_comp_idx[index]]
    return
end

function unstruct_ct_gather_periodic_scatter_kernel!(send_buf, component_means, comp_indices, n::Int)
    index = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    index > n && return
    @inbounds send_buf[index] = component_means[comp_indices[index]]
    return
end

function _ct_periodic_edge_sync_plan(block, owners, owner_edges, signs, comm, requests)
    Simflow.assert_transport_communicator_reusable!(comm; context=:ct_periodic_edge_setup)
    rank, nranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    local_links = _ct_ideal_local_operation!(comm, (operation=:ct_periodic_edge_links,)) do
        ct = block.ct
        offsets = Array(ct.periodic_edge_group_offset)
        elist = Array(ct.periodic_edge_group_list)
        esigns = Array(ct.periodic_edge_group_sign)
        links = Int64[]
        @inline canonical_owner(edge) = haskey(owners, edge) ?
            (owners[edge], owner_edges[edge], signs[edge]) :
            (rank, edge, Int8(1))
        for g in 1:(length(offsets) - 1)
            first_pos = offsets[g]
            last_pos = offsets[g + 1] - 1
            first_pos < last_pos || continue
            edge_a = elist[first_pos]
            sign_a = esigns[first_pos]
            ra, ea, sga = canonical_owner(edge_a)
            for pos in (first_pos + 1):last_pos
                edge_b = elist[pos]
                sign_b = esigns[pos]
                rb, eb, sgb = canonical_owner(edge_b)
                rel = Int(sign_a) * Int(sga) * Int(sign_b) * Int(sgb)
                append!(links, (Int64(ra), Int64(ea), Int64(rb), Int64(eb), Int64(rel)))
            end
        end
        return links
    end
    sends = [peer == rank ? Int64[] : local_links for peer in 0:(nranks - 1)]
    incoming = _exchange_ct_ideal_metadata!(sends, comm, UNSTRUCT_CT_PERIODIC_METADATA_TAG, requests)
    return _ct_ideal_local_operation!(comm, (operation=:ct_periodic_edge_components,)) do
        adj = Dict{Tuple{Int,Int},Vector{Tuple{Tuple{Int,Int},Int8}}}()
        @inline function add_packet_links!(pkt)
            length(pkt) % 5 == 0 || error("truncated MPI periodic CT edge metadata")
            for k in 1:5:length(pkt)
                node_a = (Int(pkt[k]), Int(pkt[k + 1]))
                node_b = (Int(pkt[k + 2]), Int(pkt[k + 3]))
                rel = Int8(pkt[k + 4])
                (rel == Int8(1) || rel == Int8(-1)) || error("invalid MPI periodic CT edge orientation $rel")
                push!(get!(adj, node_a, Tuple{Tuple{Int,Int},Int8}[]), (node_b, rel))
                push!(get!(adj, node_b, Tuple{Tuple{Int,Int},Int8}[]), (node_a, rel))
            end
        end
        add_packet_links!(local_links)
        for peer in 0:(nranks - 1)
            peer == rank && continue
            add_packet_links!(incoming[peer + 1])
        end
        isempty(adj) && return nothing

        all_nodes = sort!(collect(keys(adj)))
        for node in all_nodes
            sort!(adj[node]; by=first)
        end
        visited = Dict{Tuple{Int,Int},Int8}()
        local_groups = Vector{Vector{Int}}()
        local_group_signs = Vector{Vector{Int8}}()
        has_distributed = false

        gather_send_edges_by_peer = Dict{Int,Vector{Int}}()
        gather_send_signs_by_peer = Dict{Int,Vector{Int8}}()
        scatter_recv_edges_by_peer = Dict{Int,Vector{Int}}()
        scatter_recv_signs_by_peer = Dict{Int,Vector{Int8}}()

        gather_local_edges = Int[]
        gather_local_signs = Int8[]
        gather_local_slots = Int[]
        gather_recv_slots_by_peer = Dict{Int,Vector{Int}}()
        scatter_send_comp_idx_by_peer = Dict{Int,Vector{Int}}()
        leader_local_edges = Int[]
        leader_local_signs = Int8[]
        leader_local_comp_idx = Int[]
        comp_offsets = Int[1]
        next_slot = 1
        n_leader_comps = 0

        for root in all_nodes
            haskey(visited, root) && continue
            queue = Tuple{Tuple{Int,Int},Int8}[(root, Int8(1))]
            visited[root] = Int8(1)
            cursor = 1
            while cursor <= length(queue)
                node, s_node = queue[cursor]
                for (nb, rel) in adj[node]
                    expected = Int8(s_node * rel)
                    if !haskey(visited, nb)
                        visited[nb] = expected
                        push!(queue, (nb, expected))
                    elseif visited[nb] != expected
                        error("inconsistent MPI periodic CT edge orientation cycle")
                    end
                end
                cursor += 1
            end
            length(queue) >= 2 || continue
            comp = [(node[1], node[2], s_node) for (node, s_node) in queue]
            sort!(comp; by=entry -> (entry[1], entry[2]))
            leader = comp[1][1]
            same_rank = all(entry -> entry[1] == leader, comp)
            if same_rank
                if leader == rank
                    edges_c = Int[entry[2] for entry in comp]
                    signs_c = Int8[entry[3] * (haskey(owners, entry[2]) ? signs[entry[2]] : Int8(1)) for entry in comp]
                    push!(local_groups, edges_c)
                    push!(local_group_signs, signs_c)
                end
            else
                has_distributed = true
                if leader == rank
                    n_leader_comps += 1
                    comp_idx = n_leader_comps
                    for (r_j, e_j, c_j) in comp
                        slot = next_slot
                        next_slot += 1
                        if r_j == rank
                            s_geo = haskey(owners, e_j) ? signs[e_j] : Int8(1)
                            o_sign = Int8(c_j * s_geo)
                            push!(gather_local_edges, e_j)
                            push!(gather_local_signs, o_sign)
                            push!(gather_local_slots, slot)
                            push!(leader_local_edges, e_j)
                            push!(leader_local_signs, o_sign)
                            push!(leader_local_comp_idx, comp_idx)
                        else
                            push!(get!(gather_recv_slots_by_peer, r_j, Int[]), slot)
                            push!(get!(scatter_send_comp_idx_by_peer, r_j, Int[]), comp_idx)
                        end
                    end
                    push!(comp_offsets, next_slot)
                else
                    for (r_j, e_j, c_j) in comp
                        if r_j == rank
                            s_geo = haskey(owners, e_j) ? signs[e_j] : Int8(1)
                            o_sign = Int8(c_j * s_geo)
                            push!(get!(gather_send_edges_by_peer, leader, Int[]), e_j)
                            push!(get!(gather_send_signs_by_peer, leader, Int8[]), o_sign)
                            push!(get!(scatter_recv_edges_by_peer, leader, Int[]), e_j)
                            push!(get!(scatter_recv_signs_by_peer, leader, Int8[]), o_sign)
                        end
                    end
                end
            end
        end

        local_offsetsHost, local_edgesHost = _csr_from_lists(local_groups)
        local_signsHost = reduce(vcat, local_group_signs; init=Int8[])

        gather_send_routes = [
            begin
                es = gather_send_edges_by_peer[peer]
                ss = gather_send_signs_by_peer[peer]
                sd = gpu_zeros(FT, length(es))
                (
                    peer=peer,
                    send_edges=GPUArray(es),
                    send_signs=GPUArray(ss),
                    send_device=sd,
                    send_host=USE_CPU ? sd : zeros(FT, length(es)),
                )
            end
            for peer in sort!(collect(keys(gather_send_edges_by_peer)))
        ]
        gather_recv_routes = [
            begin
                slots = gather_recv_slots_by_peer[peer]
                rd = gpu_zeros(FT, length(slots))
                (
                    peer=peer,
                    recv_slots=GPUArray(slots),
                    recv_device=rd,
                    recv_host=USE_CPU ? rd : zeros(FT, length(slots)),
                )
            end
            for peer in sort!(collect(keys(gather_recv_slots_by_peer)))
        ]
        scatter_send_routes = [
            begin
                cidx = scatter_send_comp_idx_by_peer[peer]
                sd = gpu_zeros(FT, length(cidx))
                (
                    peer=peer,
                    comp_indices=GPUArray(cidx),
                    send_device=sd,
                    send_host=USE_CPU ? sd : zeros(FT, length(cidx)),
                )
            end
            for peer in sort!(collect(keys(scatter_send_comp_idx_by_peer)))
        ]
        scatter_recv_routes = [
            begin
                es = scatter_recv_edges_by_peer[peer]
                ss = scatter_recv_signs_by_peer[peer]
                rd = gpu_zeros(FT, length(es))
                (
                    peer=peer,
                    recv_edges=GPUArray(es),
                    recv_signs=GPUArray(ss),
                    recv_device=rd,
                    recv_host=USE_CPU ? rd : zeros(FT, length(es)),
                )
            end
            for peer in sort!(collect(keys(scatter_recv_edges_by_peer)))
        ]

        return (
            has_distributed=has_distributed,
            local_offsets=GPUArray(local_offsetsHost),
            local_edges=GPUArray(local_edgesHost),
            local_signs=GPUArray(local_signsHost),
            n_leader_comps=n_leader_comps,
            gather_contrib=gpu_zeros(FT, max(next_slot - 1, 0)),
            component_means=gpu_zeros(FT, n_leader_comps),
            comp_offsets=GPUArray(comp_offsets),
            gather_local_edges=GPUArray(gather_local_edges),
            gather_local_signs=GPUArray(gather_local_signs),
            gather_local_slots=GPUArray(gather_local_slots),
            leader_local_edges=GPUArray(leader_local_edges),
            leader_local_signs=GPUArray(leader_local_signs),
            leader_local_comp_idx=GPUArray(leader_local_comp_idx),
            gather_send_routes=gather_send_routes,
            gather_recv_routes=gather_recv_routes,
            scatter_send_routes=scatter_send_routes,
            scatter_recv_routes=scatter_recv_routes,
        )
    end
end

function unstruct_ct_pack_interface_kernel!(buffer, values, indices, signs, n)
    index = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    index > n && return
    @inbounds buffer[index] = signs[index]*values[indices[index]]
    return
end

function unstruct_ct_unpack_interface_kernel!(values, buffer, indices, signs, n)
    index = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    index > n && return
    @inbounds values[indices[index]] = signs[index]*buffer[index]
    return
end

function unstruct_ct_pack_ideal_contribution_kernel!(buffer,slots,faces,edges,signs,
        F_faces,edge_tx,edge_ty,edge_tz,face_area,face_nx,face_ny,face_nz,n)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>n && return
    @inbounds begin
        face=faces[index];edge=edges[index]
        inverse_area=inv(face_area[face])
        flux_bx=F_faces[face,6]*inverse_area
        flux_by=F_faces[face,7]*inverse_area
        flux_bz=F_faces[face,8]*inverse_area
        nx=face_nx[face];ny=face_ny[face];nz=face_nz[face]
        electric_x=nz*flux_by-ny*flux_bz
        electric_y=nx*flux_bz-nz*flux_bx
        electric_z=ny*flux_bx-nx*flux_by
        value=signs[index]*(electric_x*edge_tx[edge]+
            electric_y*edge_ty[edge]+electric_z*edge_tz[edge])
        buffer[slots[index]]=value
    end
    return
end

function unstruct_ct_save_ideal_base_kernel!(base,edge_emf,owner_edges,additive,n)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>n && return
    @inbounds base[index]=additive ? edge_emf[owner_edges[index]] : zero(FT)
    return
end

function unstruct_ct_complete_ideal_owner_kernel!(edge_emf,contributions,owner_edges,
        owner_signs,owner_offsets,owner_base,edge_length,n)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>n && return
    @inbounds begin
        first_slot=owner_offsets[index]
        last_slot=owner_offsets[index+1]-Int32(1)
        ideal=zero(FT)
        for slot in first_slot:last_slot
            ideal+=contributions[slot]
        end
        edge=owner_edges[index]
        edge_emf[edge]=owner_signs[index]*(ideal/(last_slot-first_slot+Int32(1)))*
            edge_length[edge]+owner_base[index]
    end
    return
end

function _pack_ct_ideal_contributions!(buffer,slots,faces,edges,signs,block,F_faces)
    n=length(faces)
    n==0 && return
    ct=block.ct
    @gpu_launch threads=256 blocks=cld(n,256) unstruct_ct_pack_ideal_contribution_kernel!(
        buffer,slots,faces,edges,signs,F_faces,ct.edge_tx,ct.edge_ty,ct.edge_tz,
        block.face_area,block.face_nx,block.face_ny,block.face_nz,n)
    return
end

# Called before the unchanged local ideal kernel. Only selected same-stage
# face entries are packed; an active resistive owner value is saved separately.
function prepare_unstruct_ct_ideal_contributions!(block,inviscid_flux,edge_emf,
        additive::Bool,comm;gpu_aware::Bool=false)
    comm===nothing && return
    plan=setup_unstruct_ct_mpi_plan!(block,comm)
    plan===nothing && return
    contributions=plan.ideal_contributions
    contributions===nothing && return
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:prepare_unstruct_ct_ideal_contributions,))
    Simflow.assert_transport_reusable!((contributions.contributions,
        contributions.owner_base,_unstruct_ct_route_buffers(contributions.routes));
        access=:ordered,stream=:default,
        context=(operation=:prepare_unstruct_ct_ideal_contributions,))
    refs=(block,edge_emf,inviscid_flux,contributions,contributions.contributions,
        contributions.owner_base,_unstruct_ct_route_buffers(contributions.routes))
    _unstructured_raw_transport!(comm,nothing,refs,
            (operation=:prepare_unstruct_ct_ideal_contributions,)) do
    _pack_ct_ideal_contributions!(contributions.contributions,
        contributions.local_slots,contributions.local_faces,
        contributions.local_edges,contributions.local_signs,block,inviscid_flux)
    for route in contributions.routes
        # Route packing is contiguous; retain its setup-owned index buffer.
        _pack_ct_ideal_contributions!(route.send_device,route.send_slots,
            route.send_faces,route.send_edges,route.send_signs,block,inviscid_flux)
    end
    n=length(contributions.owner_edges)
    if n>0
        @gpu_launch threads=256 blocks=cld(n,256) unstruct_ct_save_ideal_base_kernel!(
            contributions.owner_base,edge_emf,contributions.owner_edges,additive,n)
    end
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    end
    return
end

# The owner restores the complete unique-face average, then the caller retains
# the original periodic averaging and final owner-to-sharer publication.
function complete_unstruct_ct_ideal_emf!(block,edge_emf,comm;gpu_aware::Bool=false)
    comm===nothing && return
    plan=setup_unstruct_ct_mpi_plan!(block,comm)
    plan===nothing && return
    contributions=plan.ideal_contributions
    contributions===nothing && return
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:complete_unstruct_ct_ideal_emf,))
    refs=(block,edge_emf,contributions,contributions.contributions,contributions.owner_base,
        _unstruct_ct_route_buffers(contributions.routes))
    _unstructured_raw_transport!(comm,plan.requests,refs,
            (operation=:complete_unstruct_ct_ideal_emf,)) do
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    Simflow.assert_transport_reusable!((plan.requests,);access=:requests,
        context=(operation=:complete_unstruct_ct_ideal_emf,))
    Simflow.assert_transport_reusable!(refs;access=:host,
        context=(operation=:complete_unstruct_ct_ideal_emf,))
    empty!(plan.requests)
    transport=Simflow.begin_transport!(comm;requests=plan.requests,buffer_refs=refs,
        mode=gpu_aware ? :gpu_aware : :host_staging,device_required=true,
        context=(operation=:complete_unstruct_ct_ideal_emf,))
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=_unstruct_ct_route_buffers(contributions.routes),
        reader_refs=gpu_aware ? () : Tuple(route.recv_host for route in contributions.routes),
        ordered_refs=(edge_emf,contributions.contributions,contributions.owner_base,
            Tuple(route.recv_device for route in contributions.routes)))
    for route in contributions.routes
        send=gpu_aware ? route.send_device : route.send_host
        recv=gpu_aware ? route.recv_device : route.recv_host
        if !isempty(send)
            gpu_aware || copyto!(send,route.send_device)
            push!(plan.requests,MPI.Isend(send,comm;
                dest=route.peer,tag=UNSTRUCT_CT_IDEAL_VALUE_TAG))
        end
        isempty(recv) || push!(plan.requests,MPI.Irecv!(recv,comm;
            source=route.peer,tag=UNSTRUCT_CT_IDEAL_VALUE_TAG))
    end
    Simflow.mark_transport_posted!(transport)
    isempty(plan.requests) || MPI.Waitall(plan.requests)
    Simflow.mark_transport_mpi_complete!(transport)
    for route in contributions.routes
        n=length(route.recv_slots)
        n==0 && continue
        gpu_aware || copyto!(route.recv_device,route.recv_host)
        @gpu_launch threads=256 blocks=cld(n,256) unstruct_ct_scatter_ideal_contribution_kernel!(
            contributions.contributions,route.recv_device,route.recv_slots,n)
    end
    n=length(contributions.owner_edges)
    if n>0
        @gpu_launch threads=256 blocks=cld(n,256) unstruct_ct_complete_ideal_owner_kernel!(
            edge_emf,contributions.contributions,contributions.owner_edges,
            contributions.owner_signs,contributions.owner_offsets,
            contributions.owner_base,block.ct.edge_length,n)
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    end
    if contributions.periodic_publish
        _sync_ct_routes!(edge_emf,plan.edge_routes,plan.requests,comm,
            UNSTRUCT_CT_EDGE_VALUE_TAG;gpu_aware=gpu_aware)
    end
    return
end

function unstruct_ct_scatter_ideal_contribution_kernel!(values,buffer,slots,n)
    index=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    index>n && return
    @inbounds values[slots[index]]=buffer[index]
    return
end

function _exchange_unstruct_scalar_halo!(values::Vector{Float64}, block::UnstructBlock, comm_cart)
    ns = length(block.mpi_send_list)
    nr = length(block.mpi_recv_list)
    (ns == 0 && nr == 0) && return values
    Simflow.assert_transport_communicator_reusable!(comm_cart;
        context=(operation=:exchange_unstruct_scalar_halo,))
    send_buf = Vector{Float64}(undef, ns)
    recv_buf = Vector{Float64}(undef, nr)
    @inbounds for idx in 1:ns
        send_buf[idx] = values[block.mpi_send_list[idx]]
    end
    requests = MPI.Request[]
    _unstructured_raw_transport!(comm_cart, requests, (values, send_buf, recv_buf),
            (operation=:exchange_unstruct_scalar_halo,)) do
        for neighbor_index in eachindex(block.mpi_neighbors)
            neighbor = block.mpi_neighbors[neighbor_index]
            s_first = block.mpi_send_offsets[neighbor_index]
            s_last = block.mpi_send_offsets[neighbor_index + 1] - 1
            r_first = block.mpi_recv_offsets[neighbor_index]
            r_last = block.mpi_recv_offsets[neighbor_index + 1] - 1
            r_first <= r_last && push!(requests, MPI.Irecv!(
                view(recv_buf, r_first:r_last), comm_cart;
                source=neighbor, tag=UNSTRUCT_CT_PROJ_TAG))
            s_first <= s_last && push!(requests, MPI.Isend(
                view(send_buf, s_first:s_last), comm_cart;
                dest=neighbor, tag=UNSTRUCT_CT_PROJ_TAG))
        end
        isempty(requests) || MPI.Waitall(requests)
    end
    @inbounds for idx in 1:nr
        values[block.mpi_recv_list[idx]] = recv_buf[idx]
    end
    return values
end

@inline function _mpi_ct_solve_3x3_sym(m11,m12,m13,m22,m23,m33,b1,b2,b3)
    matrix_scale = max(abs(m11),abs(m22),abs(m33))
    if !(isfinite(matrix_scale) && matrix_scale > zero(FT))
        return FT(NaN),FT(NaN),FT(NaN)
    end
    m11/=matrix_scale; m12/=matrix_scale; m13/=matrix_scale
    m22/=matrix_scale; m23/=matrix_scale; m33/=matrix_scale
    b1/=matrix_scale; b2/=matrix_scale; b3/=matrix_scale
    determinant = m11*(m22*m33-m23*m23)-m12*(m12*m33-m13*m23)+
        m13*(m12*m23-m13*m22)
    if !(isfinite(determinant) && abs(determinant) > FT(100)*eps(FT))
        return FT(NaN),FT(NaN),FT(NaN)
    end
    inv_det = inv(determinant)
    i11 = (m22*m33-m23*m23)*inv_det
    i12 = (m13*m23-m12*m33)*inv_det
    i13 = (m12*m23-m13*m22)*inv_det
    i22 = (m11*m33-m13*m13)*inv_det
    i23 = (m12*m13-m11*m23)*inv_det
    i33 = (m11*m22-m12*m12)*inv_det
    return i11*b1+i12*b2+i13*b3,
        i12*b1+i22*b2+i23*b3,
        i13*b1+i23*b2+i33*b3
end

function unstruct_ct_pack_resistive_contribution_kernel!(
    buffer, slots, faces, edges, Q, grad,
    edge_tx, edge_ty, edge_tz,
    face_L, face_R, face_nx, face_ny, face_nz, face_bc_id,
    cell_cx, cell_cy, cell_cz, n::Int,
)
    index = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    index > n && return
    @inbounds begin
        face = faces[index]
        edge = edges[index]
        tx = edge_tx[edge]; ty = edge_ty[edge]; tz = edge_tz[edge]
        left = face_L[face]
        right = face_R[face]
        boundary_id = face_bc_id[face]
        physical_boundary = boundary_id != 0 && boundary_id != Int(BC_PERIODIC) &&
                            boundary_id != Int(BC_INTERBLOCK)
        if physical_boundary
            dx_dir = face_nx[face]; dy_dir = face_ny[face]; dz_dir = face_nz[face]
            derivative_x = zero(FT)
            derivative_y = zero(FT)
            derivative_z = zero(FT)
        else
            dx = cell_cx[right] - cell_cx[left]
            dy = cell_cy[right] - cell_cy[left]
            dz = cell_cz[right] - cell_cz[left]
            distance_scale = max(abs(dx), max(abs(dy), abs(dz)))
            if !(isfinite(distance_scale) && distance_scale > zero(FT))
                dx_dir = FT(NaN); dy_dir = FT(NaN); dz_dir = FT(NaN)
                derivative_x = FT(NaN); derivative_y = FT(NaN); derivative_z = FT(NaN)
            else
                sx = dx / distance_scale
                sy = dy / distance_scale
                sz = dz / distance_scale
                scaled_length = sqrt(sx*sx + sy*sy + sz*sz)
                if !(isfinite(scaled_length) && scaled_length > zero(FT))
                    dx_dir = FT(NaN); dy_dir = FT(NaN); dz_dir = FT(NaN)
                    derivative_x = FT(NaN); derivative_y = FT(NaN); derivative_z = FT(NaN)
                else
                    dx_dir = sx / scaled_length
                    dy_dir = sy / scaled_length
                    dz_dir = sz / scaled_length
                    tangent_projection = dx_dir*tx + dy_dir*ty + dz_dir*tz
                    proj_gx = FT(0.5)*((grad[left,7,1]+grad[right,7,1])*tx +
                        (grad[left,7,2]+grad[right,7,2])*ty + (grad[left,7,3]+grad[right,7,3])*tz)
                    proj_gy = FT(0.5)*((grad[left,8,1]+grad[right,8,1])*tx +
                        (grad[left,8,2]+grad[right,8,2])*ty + (grad[left,8,3]+grad[right,8,3])*tz)
                    proj_gz = FT(0.5)*((grad[left,9,1]+grad[right,9,1])*tx +
                        (grad[left,9,2]+grad[right,9,2])*ty + (grad[left,9,3]+grad[right,9,3])*tz)
                    derivative_x = ((Q[right,7] - Q[left,7]) / distance_scale) / scaled_length -
                        tangent_projection * proj_gx
                    derivative_y = ((Q[right,8] - Q[left,8]) / distance_scale) / scaled_length -
                        tangent_projection * proj_gy
                    derivative_z = ((Q[right,9] - Q[left,9]) / distance_scale) / scaled_length -
                        tangent_projection * proj_gz
                end
            end
        end
        dot_dt = dx_dir*tx + dy_dir*ty + dz_dir*tz
        td1 = dx_dir - dot_dt*tx
        td2 = dy_dir - dot_dt*ty
        td3 = dz_dir - dot_dt*tz
        base = (slots[index] - 1) * Int(UNSTRUCT_CT_RESISTIVE_STRIDE)
        buffer[base + 1] = td1 * td1
        buffer[base + 2] = td1 * td2
        buffer[base + 3] = td1 * td3
        buffer[base + 4] = td2 * td2
        buffer[base + 5] = td2 * td3
        buffer[base + 6] = td3 * td3
        buffer[base + 7] = derivative_x * td1
        buffer[base + 8] = derivative_x * td2
        buffer[base + 9] = derivative_x * td3
        buffer[base + 10] = derivative_y * td1
        buffer[base + 11] = derivative_y * td2
        buffer[base + 12] = derivative_y * td3
        buffer[base + 13] = derivative_z * td1
        buffer[base + 14] = derivative_z * td2
        buffer[base + 15] = derivative_z * td3
        buffer[base + 16] = physical_boundary ? one(FT) : zero(FT)
        buffer[base + 17] = face_nx[face]
        buffer[base + 18] = face_ny[face]
        buffer[base + 19] = face_nz[face]
    end
    return
end

function unstruct_ct_scatter_resistive_contribution_kernel!(values, buffer, slots, n::Int)
    index = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    index > n && return
    @inbounds begin
        dst_base = (slots[index] - 1) * Int(UNSTRUCT_CT_RESISTIVE_STRIDE)
        src_base = (index - 1) * Int(UNSTRUCT_CT_RESISTIVE_STRIDE)
        for k in 1:Int(UNSTRUCT_CT_RESISTIVE_STRIDE)
            values[dst_base + k] = buffer[src_base + k]
        end
    end
    return
end

function unstruct_ct_complete_resistive_owner_kernel!(
    edge_emf, contributions, owner_edges, owner_offsets,
    edge_tx, edge_ty, edge_tz, edge_length, resistivity::FT, n::Int,
)
    index = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    index > n && return
    @inbounds begin
        edge = owner_edges[index]
        tx = edge_tx[edge]; ty = edge_ty[edge]; tz = edge_tz[edge]
        first_slot = owner_offsets[index]
        last_slot = owner_offsets[index + 1] - Int32(1)
        face_count = FT(last_slot - first_slot + Int32(1))
        m11 = face_count * tx * tx
        m12 = face_count * tx * ty
        m13 = face_count * tx * tz
        m22 = face_count * ty * ty
        m23 = face_count * ty * tz
        m33 = face_count * tz * tz
        rx1 = zero(FT); rx2 = zero(FT); rx3 = zero(FT)
        ry1 = zero(FT); ry2 = zero(FT); ry3 = zero(FT)
        rz1 = zero(FT); rz2 = zero(FT); rz3 = zero(FT)
        for slot in first_slot:last_slot
            base = (slot - 1) * Int(UNSTRUCT_CT_RESISTIVE_STRIDE)
            m11 += contributions[base + 1]
            m12 += contributions[base + 2]
            m13 += contributions[base + 3]
            m22 += contributions[base + 4]
            m23 += contributions[base + 5]
            m33 += contributions[base + 6]
            rx1 += contributions[base + 7]
            rx2 += contributions[base + 8]
            rx3 += contributions[base + 9]
            ry1 += contributions[base + 10]
            ry2 += contributions[base + 11]
            ry3 += contributions[base + 12]
            rz1 += contributions[base + 13]
            rz2 += contributions[base + 14]
            rz3 += contributions[base + 15]
        end
        gx1, gx2, gx3 = _unstruct_ct_spsd_pseudoinverse_solve(m11, m12, m13, m22, m23, m33, rx1, rx2, rx3)
        gy1, gy2, gy3 = _unstruct_ct_spsd_pseudoinverse_solve(m11, m12, m13, m22, m23, m33, ry1, ry2, ry3)
        gz1, gz2, gz3 = _unstruct_ct_spsd_pseudoinverse_solve(m11, m12, m13, m22, m23, m33, rz1, rz2, rz3)
        z = zero(FT)
        w11 = w12 = w13 = w22 = w23 = w33 = z
        wcount = 0
        for slot in first_slot:last_slot
            base = (slot - 1) * Int(UNSTRUCT_CT_RESISTIVE_STRIDE)
            if contributions[base + 16] != z
                w11, w12, w13, w22, w23, w33, wcount =
                    _unstruct_wall_scatter_accumulate(
                        contributions[base + 17],
                        contributions[base + 18],
                        contributions[base + 19],
                        w11, w12, w13, w22, w23, w33, wcount,
                    )
            end
        end
        if wcount > 0
            gx1, gx2, gx3, gy1, gy2, gy3, gz1, gz2, gz3 =
                _unstruct_wall_scatter_project(
                    gx1, gx2, gx3, gy1, gy2, gy3, gz1, gz2, gz3,
                    w11, w12, w13, w22, w23, w33, wcount,
                )
        end
        current_x = gz2 - gy3
        current_y = gx3 - gz1
        current_z = gy1 - gx2
        edge_emf[edge] = resistivity * (current_x*tx + current_y*ty + current_z*tz) * edge_length[edge]
    end
    return
end

function _ensure_unstruct_ct_resistive_buffers!(plan)
    plan.resistive_buffers === nothing || return plan.resistive_buffers
    ic = plan.ideal_contributions
    ic === nothing && return nothing
    nslots = length(ic.contributions)
    routes = map(ic.routes) do r
        nsend = Int(UNSTRUCT_CT_RESISTIVE_STRIDE) * length(r.send_faces)
        nrecv = Int(UNSTRUCT_CT_RESISTIVE_STRIDE) * length(r.recv_slots)
        send_device = gpu_zeros(FT, nsend)
        recv_device = gpu_zeros(FT, nrecv)
        (
            peer=r.peer,
            send_device=send_device,
            recv_device=recv_device,
            send_host=USE_CPU ? send_device : zeros(FT, nsend),
            recv_host=USE_CPU ? recv_device : zeros(FT, nrecv),
        )
    end
    buf = (
        contributions=gpu_zeros(FT, Int(UNSTRUCT_CT_RESISTIVE_STRIDE) * nslots),
        routes=routes,
    )
    plan.resistive_buffers = buf
    return buf
end

function _pack_ct_resistive_contributions!(buffer, slots, faces, edges, block, primitive, gradient)
    n = length(faces)
    n == 0 && return
    ct = block.ct
    @gpu_launch threads=256 blocks=cld(n, 256) unstruct_ct_pack_resistive_contribution_kernel!(
        buffer, slots, faces, edges, primitive, gradient,
        ct.edge_tx, ct.edge_ty, ct.edge_tz,
        block.face_L, block.face_R, block.face_nx, block.face_ny, block.face_nz,
        block.face_bc_id, block.cell_cx, block.cell_cy, block.cell_cz, n,
    )
    return
end

function prepare_unstruct_ct_resistive_contributions!(
    block, primitive, gradient, comm; gpu_aware::Bool=false,
)
    comm === nothing && return
    plan = setup_unstruct_ct_mpi_plan!(block, comm)
    plan === nothing && return
    contributions = plan.ideal_contributions
    contributions === nothing && return
    rbuf = _ensure_unstruct_ct_resistive_buffers!(plan)
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:prepare_unstruct_ct_resistive_contributions,))
    Simflow.assert_transport_reusable!((rbuf.contributions,
        _unstruct_ct_route_buffers(rbuf.routes));
        access=:ordered, stream=:default,
        context=(operation=:prepare_unstruct_ct_resistive_contributions,))
    refs = (block, primitive, gradient, rbuf, rbuf.contributions,
        _unstruct_ct_route_buffers(rbuf.routes))
    _unstructured_raw_transport!(comm, nothing, refs,
            (operation=:prepare_unstruct_ct_resistive_contributions,)) do
        _pack_ct_resistive_contributions!(
            rbuf.contributions, contributions.local_slots,
            contributions.local_faces, contributions.local_edges,
            block, primitive, gradient,
        )
        for (i, route) in enumerate(contributions.routes)
            _pack_ct_resistive_contributions!(
                rbuf.routes[i].send_device, route.send_slots,
                route.send_faces, route.send_edges,
                block, primitive, gradient,
            )
        end
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
    end
    return
end

function complete_unstruct_ct_resistive_emf!(
    block, edge_emf, resistivity::FT, comm; gpu_aware::Bool=false,
)
    comm === nothing && return
    plan = setup_unstruct_ct_mpi_plan!(block, comm)
    plan === nothing && return
    contributions = plan.ideal_contributions
    contributions === nothing && return
    rbuf = _ensure_unstruct_ct_resistive_buffers!(plan)
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:complete_unstruct_ct_resistive_emf,))
    refs = (block, edge_emf, rbuf, rbuf.contributions,
        _unstruct_ct_route_buffers(rbuf.routes))
    _unstructured_raw_transport!(comm, plan.requests, refs,
            (operation=:complete_unstruct_ct_resistive_emf,)) do
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
        Simflow.assert_transport_reusable!((plan.requests,); access=:requests,
            context=(operation=:complete_unstruct_ct_resistive_emf,))
        Simflow.assert_transport_reusable!(refs; access=:host,
            context=(operation=:complete_unstruct_ct_resistive_emf,))
        empty!(plan.requests)
        transport = Simflow.begin_transport!(comm; requests=plan.requests, buffer_refs=refs,
            mode=gpu_aware ? :gpu_aware : :host_staging, device_required=true,
            context=(operation=:complete_unstruct_ct_resistive_emf,))
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=_unstruct_ct_route_buffers(rbuf.routes),
            reader_refs=gpu_aware ? () : Tuple(route.recv_host for route in rbuf.routes),
            ordered_refs=(edge_emf, rbuf.contributions,
                Tuple(route.recv_device for route in rbuf.routes)))
        for route in rbuf.routes
            send = gpu_aware ? route.send_device : route.send_host
            recv = gpu_aware ? route.recv_device : route.recv_host
            if !isempty(send)
                gpu_aware || copyto!(send, route.send_device)
                push!(plan.requests, MPI.Isend(send, comm;
                    dest=route.peer, tag=UNSTRUCT_CT_RESISTIVE_VALUE_TAG))
            end
            isempty(recv) || push!(plan.requests, MPI.Irecv!(recv, comm;
                source=route.peer, tag=UNSTRUCT_CT_RESISTIVE_VALUE_TAG))
        end
        Simflow.mark_transport_posted!(transport)
        isempty(plan.requests) || MPI.Waitall(plan.requests)
        Simflow.mark_transport_mpi_complete!(transport)
        for (i, ic_route) in enumerate(contributions.routes)
            n = length(ic_route.recv_slots)
            n == 0 && continue
            r_route = rbuf.routes[i]
            gpu_aware || copyto!(r_route.recv_device, r_route.recv_host)
            @gpu_launch threads=256 blocks=cld(n, 256) unstruct_ct_scatter_resistive_contribution_kernel!(
                rbuf.contributions, r_route.recv_device, ic_route.recv_slots, n,
            )
        end
        n = length(contributions.owner_edges)
        if n > 0
            @gpu_launch threads=256 blocks=cld(n, 256) unstruct_ct_complete_resistive_owner_kernel!(
                edge_emf, rbuf.contributions, contributions.owner_edges,
                contributions.owner_offsets, block.ct.edge_tx, block.ct.edge_ty,
                block.ct.edge_tz, block.ct.edge_length, resistivity, n,
            )
        end
        Simflow.mark_transport_device_enqueued!(transport; stream=:default)
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
    end
    if contributions.periodic_publish
        _sync_ct_routes!(edge_emf, plan.edge_routes, plan.requests, comm,
            UNSTRUCT_CT_EDGE_VALUE_TAG; gpu_aware=gpu_aware)
    end
    return
end

function _sync_ct_routes!(values, routes, requests, comm, tag; gpu_aware::Bool=false)
    refs=(values,routes,_unstruct_ct_route_buffers(routes))
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:_sync_ct_routes,tag=tag))
    Simflow.assert_transport_reusable!((values,Tuple(route.send_device for route in routes));
        access=:ordered,stream=:default,
        context=(operation=:_sync_ct_routes,tag=tag))
    _unstructured_raw_transport!(comm,requests,refs,
            (operation=:_sync_ct_routes,tag=tag)) do
    threads = 256
    for route in routes
        n = length(route.send_device)
        n == 0 && continue
        @gpu_launch threads=threads blocks=cld(n,threads) unstruct_ct_pack_interface_kernel!(
            route.send_device, values, route.send_indices, route.send_signs, n)
    end
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default) # Pack must complete before MPI (also for GPU-aware buffers).
    Simflow.assert_transport_reusable!((requests,);access=:requests,
        context=(operation=:_sync_ct_routes,tag=tag))
    Simflow.assert_transport_reusable!(refs;access=:host,
        context=(operation=:_sync_ct_routes,tag=tag))
    empty!(requests)
    transport=Simflow.begin_transport!(comm;requests=requests,buffer_refs=refs,
        mode=gpu_aware ? :gpu_aware : :host_staging,device_required=true,
        context=(operation=:_sync_ct_routes,))
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=_unstruct_ct_route_buffers(routes),
        reader_refs=gpu_aware ? () : Tuple(route.recv_host for route in routes),
        ordered_refs=(values,Tuple(route.recv_device for route in routes)))
    for route in routes
        send = gpu_aware ? route.send_device : route.send_host
        recv = gpu_aware ? route.recv_device : route.recv_host
        if !isempty(send)
            gpu_aware || copyto!(send, route.send_device)
            push!(requests, MPI.Isend(send, comm; dest=route.peer, tag=tag))
        end
        isempty(recv) || push!(requests,
            MPI.Irecv!(recv, comm; source=route.peer, tag=tag))
    end
    Simflow.mark_transport_posted!(transport)
    isempty(requests) || MPI.Waitall(requests)
    Simflow.mark_transport_mpi_complete!(transport)
    for route in routes
        n = length(route.recv_device)
        n == 0 && continue
        gpu_aware || copyto!(route.recv_device, route.recv_host)
        @gpu_launch threads=threads blocks=cld(n,threads) unstruct_ct_unpack_interface_kernel!(
            values, route.recv_device, route.recv_indices, route.recv_signs, n)
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    end
    return
end

function sync_unstruct_ct_face_flux!(block::UnstructBlock, comm_cart;
                                     update_backup::Bool=false, gpu_aware::Bool=false,
                                     phi_faces=nothing)
    plan = setup_unstruct_ct_mpi_plan!(block, comm_cart)
    plan === nothing && return
    target = phi_faces === nothing ? block.ct.phi_faces : phi_faces
    _sync_ct_routes!(target, plan.face_routes, plan.requests, comm_cart,
                     UNSTRUCT_CT_FACE_TAG; gpu_aware=gpu_aware)
    update_backup && copyto!(block.ct.phi_backup, target)
    return
end

function _sync_unstruct_ct_periodic_edge_emf!(block, edge_emf, plan, comm; gpu_aware::Bool=false)
    pplan = plan.periodic_edge_plan
    pplan === nothing && return nothing
    ngroups = length(pplan.local_offsets) - 1
    if ngroups > 0
        @gpu_launch threads=block.nthreads_face blocks=cld(ngroups, block.nthreads_face) synchronize_periodic_edge_emf_kernel!(
            edge_emf, pplan.local_offsets, pplan.local_edges, pplan.local_signs, ngroups)
    end
    pplan.has_distributed || return nothing

    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:_sync_unstruct_ct_periodic_edge_emf,))
    threads = 256
    gather_refs = (edge_emf, pplan.gather_contrib, pplan.component_means,
        Tuple((r.send_device, r.send_host) for r in pplan.gather_send_routes),
        Tuple((r.recv_device, r.recv_host) for r in pplan.gather_recv_routes))
    Simflow.assert_transport_reusable!(
        (edge_emf, pplan.gather_contrib, pplan.component_means,
         Tuple(r.send_device for r in pplan.gather_send_routes));
        access=:ordered, stream=:default,
        context=(operation=:_sync_unstruct_ct_periodic_edge_emf_gather,))

    _unstructured_raw_transport!(comm, plan.requests, gather_refs,
            (operation=:_sync_unstruct_ct_periodic_edge_emf_gather,)) do
        n_local = length(pplan.gather_local_edges)
        if n_local > 0
            @gpu_launch threads=threads blocks=cld(n_local, threads) unstruct_ct_pack_periodic_contrib_kernel!(
                pplan.gather_contrib, pplan.gather_local_slots, edge_emf,
                pplan.gather_local_edges, pplan.gather_local_signs, n_local)
        end
        for route in pplan.gather_send_routes
            n = length(route.send_edges)
            n == 0 && continue
            @gpu_launch threads=threads blocks=cld(n, threads) unstruct_ct_pack_interface_kernel!(
                route.send_device, edge_emf, route.send_edges, route.send_signs, n)
        end
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
        Simflow.assert_transport_reusable!((plan.requests,); access=:requests,
            context=(operation=:_sync_unstruct_ct_periodic_edge_emf_gather,))
        Simflow.assert_transport_reusable!(gather_refs; access=:host,
            context=(operation=:_sync_unstruct_ct_periodic_edge_emf_gather,))
        empty!(plan.requests)
        transport = Simflow.begin_transport!(comm; requests=plan.requests, buffer_refs=gather_refs,
            mode=gpu_aware ? :gpu_aware : :host_staging, device_required=true,
            context=(operation=:_sync_unstruct_ct_periodic_edge_emf_gather,))
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=gather_refs,
            reader_refs=gpu_aware ? () : Tuple(r.recv_host for r in pplan.gather_recv_routes),
            ordered_refs=(edge_emf, pplan.gather_contrib, pplan.component_means,
                Tuple(r.recv_device for r in pplan.gather_recv_routes)))
        for route in pplan.gather_send_routes
            send = gpu_aware ? route.send_device : route.send_host
            isempty(send) && continue
            gpu_aware || copyto!(send, route.send_device)
            push!(plan.requests, MPI.Isend(send, comm; dest=route.peer, tag=UNSTRUCT_CT_PERIODIC_GATHER_TAG))
        end
        for route in pplan.gather_recv_routes
            recv = gpu_aware ? route.recv_device : route.recv_host
            isempty(recv) && continue
            push!(plan.requests, MPI.Irecv!(recv, comm; source=route.peer, tag=UNSTRUCT_CT_PERIODIC_GATHER_TAG))
        end
        Simflow.mark_transport_posted!(transport)
        isempty(plan.requests) || MPI.Waitall(plan.requests)
        Simflow.mark_transport_mpi_complete!(transport)
        for route in pplan.gather_recv_routes
            n = length(route.recv_slots)
            n == 0 && continue
            gpu_aware || copyto!(route.recv_device, route.recv_host)
            @gpu_launch threads=threads blocks=cld(n, threads) unstruct_ct_scatter_ideal_contribution_kernel!(
                pplan.gather_contrib, route.recv_device, route.recv_slots, n)
        end
        if pplan.n_leader_comps > 0
            @gpu_launch threads=threads blocks=cld(pplan.n_leader_comps, threads) unstruct_ct_reduce_periodic_means_kernel!(
                pplan.component_means, pplan.gather_contrib, pplan.comp_offsets, pplan.n_leader_comps)
        end
        n_lead_local = length(pplan.leader_local_edges)
        if n_lead_local > 0
            @gpu_launch threads=threads blocks=cld(n_lead_local, threads) unstruct_ct_apply_periodic_leader_kernel!(
                edge_emf, pplan.component_means, pplan.leader_local_edges,
                pplan.leader_local_signs, pplan.leader_local_comp_idx, n_lead_local)
        end
        Simflow.mark_transport_device_enqueued!(transport; stream=:default)
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
    end

    scatter_refs = (edge_emf, pplan.component_means,
        Tuple((r.send_device, r.send_host) for r in pplan.scatter_send_routes),
        Tuple((r.recv_device, r.recv_host) for r in pplan.scatter_recv_routes))
    Simflow.assert_transport_reusable!(
        (edge_emf, pplan.component_means, Tuple(r.send_device for r in pplan.scatter_send_routes));
        access=:ordered, stream=:default,
        context=(operation=:_sync_unstruct_ct_periodic_edge_emf_scatter,))
    _unstructured_raw_transport!(comm, plan.requests, scatter_refs,
            (operation=:_sync_unstruct_ct_periodic_edge_emf_scatter,)) do
        for route in pplan.scatter_send_routes
            n = length(route.comp_indices)
            n == 0 && continue
            @gpu_launch threads=threads blocks=cld(n, threads) unstruct_ct_gather_periodic_scatter_kernel!(
                route.send_device, pplan.component_means, route.comp_indices, n)
        end
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
        Simflow.assert_transport_reusable!((plan.requests,); access=:requests,
            context=(operation=:_sync_unstruct_ct_periodic_edge_emf_scatter,))
        Simflow.assert_transport_reusable!(scatter_refs; access=:host,
            context=(operation=:_sync_unstruct_ct_periodic_edge_emf_scatter,))
        empty!(plan.requests)
        transport = Simflow.begin_transport!(comm; requests=plan.requests, buffer_refs=scatter_refs,
            mode=gpu_aware ? :gpu_aware : :host_staging, device_required=true,
            context=(operation=:_sync_unstruct_ct_periodic_edge_emf_scatter,))
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=scatter_refs,
            reader_refs=gpu_aware ? () : Tuple(r.recv_host for r in pplan.scatter_recv_routes),
            ordered_refs=(edge_emf, Tuple(r.recv_device for r in pplan.scatter_recv_routes)))
        for route in pplan.scatter_send_routes
            send = gpu_aware ? route.send_device : route.send_host
            isempty(send) && continue
            gpu_aware || copyto!(send, route.send_device)
            push!(plan.requests, MPI.Isend(send, comm; dest=route.peer, tag=UNSTRUCT_CT_PERIODIC_SCATTER_TAG))
        end
        for route in pplan.scatter_recv_routes
            recv = gpu_aware ? route.recv_device : route.recv_host
            isempty(recv) && continue
            push!(plan.requests, MPI.Irecv!(recv, comm; source=route.peer, tag=UNSTRUCT_CT_PERIODIC_SCATTER_TAG))
        end
        Simflow.mark_transport_posted!(transport)
        isempty(plan.requests) || MPI.Waitall(plan.requests)
        Simflow.mark_transport_mpi_complete!(transport)
        for route in pplan.scatter_recv_routes
            n = length(route.recv_edges)
            n == 0 && continue
            gpu_aware || copyto!(route.recv_device, route.recv_host)
            @gpu_launch threads=threads blocks=cld(n, threads) unstruct_ct_unpack_interface_kernel!(
                edge_emf, route.recv_device, route.recv_edges, route.recv_signs, n)
        end
        Simflow.mark_transport_device_enqueued!(transport; stream=:default)
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
    end
    return nothing
end

function sync_unstruct_ct_edge_emf!(block::UnstructBlock, comm_cart; gpu_aware::Bool=false,
                                     edge_emf=nothing)
    plan = setup_unstruct_ct_mpi_plan!(block, comm_cart)
    target = edge_emf === nothing ? block.ct.edge_emf : edge_emf
    if plan === nothing
        ct = block.ct
        ngroups = length(ct.periodic_edge_group_offset) - 1
        if ngroups > 0
            @gpu_launch threads=block.nthreads_face blocks=cld(ngroups, block.nthreads_face) synchronize_periodic_edge_emf_kernel!(
                target, ct.periodic_edge_group_offset,
                ct.periodic_edge_group_list, ct.periodic_edge_group_sign, ngroups)
        end
        return
    end
    if hasproperty(plan, :periodic_edge_plan) && plan.periodic_edge_plan !== nothing
        _sync_unstruct_ct_periodic_edge_emf!(block, target, plan, comm_cart; gpu_aware=gpu_aware)
    end
    _sync_ct_routes!(target, plan.edge_routes, plan.requests, comm_cart,
                     UNSTRUCT_CT_EDGE_VALUE_TAG; gpu_aware=gpu_aware)
    return
end


include(joinpath(@__DIR__, "unstructured_mpi_ghost.jl"))
