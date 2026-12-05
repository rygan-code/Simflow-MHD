# No runtime scope means no transport bookkeeping or completion inference.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

# Build CT interface exchanges and synchronize shared face and edge sheets.

if !isdefined(@__MODULE__, :_ct_checked_tag)
    @inline function _ct_checked_tag(base, code, limit, description)
        tag = base + code
        if tag > limit
            error("Too many $description messages for the reserved MPI tag range: tag=$tag limit=$limit")
        end
        return tag
    end
end

@inline function ct_interface_face_flux_sign(fid::Integer, nb_fid::Integer)
    return -(ct_face_side_sign(fid) * ct_face_side_sign(nb_fid))
end

@inline function ct_interface_face_flux_sign(
    fid::Integer, nb_fid::Integer, transform::StructuredFaceTransform,
)
    ((transform.source_face == fid && transform.destination_face == nb_fid) ||
     (transform.source_face == nb_fid && transform.destination_face == fid)) ||
        throw(ArgumentError(
            "transform endpoints ($(transform.source_face), $(transform.destination_face)) " *
            "do not match interface faces ($fid, $nb_fid)",
        ))
    phys_map = structured_physical_axis_map(
        transform.source_face, transform.destination_face, transform;
        require_right_handed=false,
    )
    dest_frame = structured_face_frame(transform.destination_face)
    return Int(sign(phys_map[dest_frame.normal_axis]))
end

@inline function ct_interface_buffer_length(u_len::Integer, v_len::Integer)
    # face flux: u*v; u-edge: u*(v+1); v-edge: (u+1)*v
    return u_len*v_len + u_len*(v_len + 1) + (u_len + 1)*v_len
end

"""
    ct_interface_line_residual(local, peer, u_len, v_len,
                               fid, nb_fid, transform)

Compare independently computed interface edge line integrals after orienting
the peer sheet into the local convention. This observer never mutates either
input buffer and deliberately ignores the face-flux portion of the sheet.
"""
function ct_interface_line_residual(
    local_buffer, peer_buffer, u_len::Integer, v_len::Integer,
    fid::Integer, nb_fid::Integer, transform::StructuredFaceTransform,
)
    u_len > 0 && v_len > 0 || throw(
        ArgumentError("interface dimensions must be positive"),
    )
    expected = ct_interface_buffer_length(u_len, v_len)
    length(local_buffer) == expected || throw(DimensionMismatch(
        "local interface buffer has $(length(local_buffer)) values; expected $expected",
    ))
    length(peer_buffer) == expected || throw(DimensionMismatch(
        "peer interface buffer has $(length(peer_buffer)) values; expected $expected",
    ))
    if !all(isfinite, local_buffer) || !all(isfinite, peer_buffer)
        return (
            absolute=Inf, relative=Inf, nonfinite_flag=Int32(1),
        )
    end

    nface = u_len*v_len
    nuedge = u_len*(v_len + 1)
    local_u = reshape(
        @view(local_buffer[nface+1:nface+nuedge]), u_len, v_len + 1,
    )
    local_v = reshape(
        @view(local_buffer[nface+nuedge+1:expected]), u_len + 1, v_len,
    )
    source_u_len, source_v_len = if (structured_face_transform_code(transform) & 1) != 0
        (v_len, u_len)
    else
        (u_len, v_len)
    end
    source_nface = source_u_len * source_v_len
    source_nuedge = source_u_len * (source_v_len + 1)
    peer_u = reshape(
        @view(peer_buffer[source_nface+1:source_nface+source_nuedge]),
        source_u_len, source_v_len + 1,
    )
    peer_v = reshape(
        @view(peer_buffer[source_nface+source_nuedge+1:expected]),
        source_u_len + 1, source_v_len,
    )
    begin
        peer_face = reshape(
            @view(peer_buffer[1:source_nface]), source_u_len, source_v_len,
        )
        _, peer_u, peer_v = _ct_reorient_interface_sheet(
            peer_face, peer_u, peer_v, transform, u_len, v_len,
        )
    end
    oriented_peer_v = peer_v
    u_absolute = maximum(abs, local_u .- peer_u)
    v_absolute = maximum(abs, local_v .- oriented_peer_v)
    absolute = max(u_absolute, v_absolute)
    scale = max(
        maximum(abs, local_u), maximum(abs, peer_u),
        maximum(abs, local_v), maximum(abs, oriented_peer_v),
    )
    relative = iszero(scale) ? absolute : absolute/scale
    return (
        absolute=Float64(absolute), relative=Float64(relative),
        nonfinite_flag=Int32(0),
    )
end

@inline _ct_canonical_overlap(ex::CTInterfaceExchange) = (
    ex.canonical_u_s, ex.canonical_u_e,
    ex.canonical_v_s, ex.canonical_v_e,
)

function _ct_find_local_peer(exchanges, index, world_rank)
    ex = exchanges[index]
    matches = Int[]
    for candidate in eachindex(exchanges)
        other = exchanges[candidate]
        if other.bid == ex.nb_bid && other.fid == ex.nb_fid &&
           other.nb_bid == ex.bid && other.nb_fid == ex.fid &&
           other.nb_rank == world_rank &&
           _ct_canonical_overlap(other) == _ct_canonical_overlap(ex)
            push!(matches, candidate)
        end
    end
    if length(matches) != 1
        error(
            "Expected exactly one local CT interface peer for " *
            "block=$(ex.bid) face=$(ex.fid) overlap=$(_ct_canonical_overlap(ex)); " *
            "found $(length(matches))",
        )
    end
    return only(matches)
end


function build_ct_sync_plan(
    blocks, face_bc, connectivity, Block_Nprocs, rank_offsets,
    Nx_b, Ny_b, Nz_b,
)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    exchanges = CTInterfaceExchange[]
    interface_keys = Tuple{Int,Int}[]
    for ((bid, fid), conn) in connectivity
        if ct_interface_face_supported(fid) &&
           ct_interface_face_supported(conn.src_f)
            endpoint = bid*6 + fid - 1
            nb_endpoint = conn.src_b*6 + conn.src_f - 1
            push!(interface_keys, minmax(endpoint, nb_endpoint))
        end
    end
    sort!(unique!(interface_keys))
    interface_tag_codes = Dict(
        key => index - 1 for (index, key) in enumerate(interface_keys)
    )

    for bid in sort(collect(keys(blocks)))
        b = blocks[bid]
        px, py, pz = Tuple(Int.(Block_Nprocs[bid + 1]))
        for fid in 1:6
            if get(face_bc, (bid, fid), -1) != 0
                continue
            end
            if !ct_interface_face_supported(fid)
                error("invalid CT inter-block face: block=$bid face=$fid")
            end
            if !_ms_subdomain_touches_face(fid, b.rx, b.ry, b.rz, px, py, pz)
                continue
            end

            conn = connectivity[(bid, fid)]
            nb_bid = conn.src_b
            nb_fid = conn.src_f
            if !ct_interface_face_supported(nb_fid)
                error("invalid CT neighbor inter-block face: block=$nb_bid face=$nb_fid")
            end

            u_d_s, u_d_e, v_d_s, v_d_e, v_total_d = _ms_face_uv_extent(
                fid, b.rx, b.ry, b.rz, px, py, pz,
                Nx_b[bid + 1], Ny_b[bid + 1], Nz_b[bid + 1],
            )
            npx, npy, npz = Tuple(Int.(Block_Nprocs[nb_bid + 1]))
            face_dims = (Nx_b[bid + 1], Ny_b[bid + 1], Nz_b[bid + 1])
            nb_face_dims = (Nx_b[nb_bid + 1], Ny_b[nb_bid + 1], Nz_b[nb_bid + 1])
            u_total_d = fid <= 2 ? face_dims[2] : fid <= 4 ? face_dims[1] : face_dims[1]
            u_total_nb = nb_fid <= 2 ? nb_face_dims[2] : nb_face_dims[1]
            v_total_nb = nb_fid <= 4 ? nb_face_dims[3] : nb_face_dims[2]
            begin
                receive_transform = structured_inverse_face_transform(conn.transform)
                destination_frame = structured_face_frame(fid)
                mapped_u_axis = abs(receive_transform.source_for_destination[destination_frame.u_axis])
                mapped_v_axis = abs(receive_transform.source_for_destination[destination_frame.v_axis])
                u_total_nb = nb_face_dims[mapped_u_axis]
                v_total_nb = nb_face_dims[mapped_v_axis]
            end
            if u_total_d != u_total_nb || v_total_d != v_total_nb
                error(
                    "CT requires conforming inter-block faces; " *
                    "block=$bid face=$fid has ($u_total_d,$v_total_d) cells, " *
                    "neighbor block=$nb_bid face=$nb_fid has " *
                    "($u_total_nb,$v_total_nb)",
                )
            end
            normal_axis = structured_face_normal_axis(fid)
            neighbor_normal_axis = structured_face_normal_axis(nb_fid)
            local_normal_depth = (b.Nx, b.Ny, b.Nz)[normal_axis]
            local_normal_depth >= NG || throw(ArgumentError(
                "CT interface halo requires at least $NG normal cells; " *
                "block=$bid face=$fid has $local_normal_depth",
            ))
            for rank_s in 0:(npx*npy*npz - 1)
                sx = rank_s ÷ (npy*npz)
                sy = (rank_s ÷ npz) % npy
                sz = rank_s % npz
                if !_ms_subdomain_touches_face(nb_fid, sx, sy, sz, npx, npy, npz)
                    continue
                end
                u_s_s, u_s_e, v_s_s, v_s_e, v_total_s = _ms_face_uv_extent(
                    nb_fid, sx, sy, sz, npx, npy, npz,
                    Nx_b[nb_bid + 1], Ny_b[nb_bid + 1], Nz_b[nb_bid + 1],
                )
                mapped_u_s, mapped_u_e, mapped_v_s, mapped_v_e = begin
                    source_ranges = (
                        _ms_nonuniform_extent(sx, npx, Nx_b[nb_bid + 1]),
                        _ms_nonuniform_extent(sy, npy, Ny_b[nb_bid + 1]),
                        _ms_nonuniform_extent(sz, npz, Nz_b[nb_bid + 1]),
                    )
                    mapped = structured_map_face_extent(
                        structured_inverse_face_transform(conn.transform),
                        source_ranges,
                        (Nx_b[nb_bid + 1], Ny_b[nb_bid + 1], Nz_b[nb_bid + 1]),
                    )
                    (mapped[1][1], mapped[1][2], mapped[2][1], mapped[2][2])
                end
                u_int_s = max(u_d_s, mapped_u_s)
                u_int_e = min(u_d_e, mapped_u_e)
                v_int_s = max(v_d_s, mapped_v_s)
                v_int_e = min(v_d_e, mapped_v_e)
                if u_int_s > u_int_e || v_int_s > v_int_e
                    continue
                end

                neighbor_range = _ms_nonuniform_extent(
                    (sx, sy, sz)[neighbor_normal_axis],
                    (npx, npy, npz)[neighbor_normal_axis],
                    nb_face_dims[neighbor_normal_axis],
                )
                neighbor_normal_depth = neighbor_range[2] - neighbor_range[1] + 1
                neighbor_normal_depth >= NG || throw(ArgumentError(
                    "CT interface halo requires at least $NG normal cells; " *
                    "neighbor block=$nb_bid face=$nb_fid rank=$rank_s has " *
                    "$neighbor_normal_depth",
                ))

                local_u_s = u_int_s - u_d_s + 1
                local_u_e = u_int_e - u_d_s + 1
                local_v_s = v_int_s - v_d_s + 1
                local_v_e = v_int_e - v_d_s + 1
                nb_rank = rank_offsets[nb_bid + 1] + rank_s
                endpoint = bid*6 + fid - 1
                nb_endpoint = nb_bid*6 + nb_fid - 1
                interface_key = minmax(endpoint, nb_endpoint)
                tag = _ct_checked_tag(
                    CT_INTERFACE_TAG_BASE,
                    interface_tag_codes[interface_key],
                    CT_JUNCTION_TAG_BASE - 1,
                    "CT interface",
                )
                local_is_canonical = endpoint == first(interface_key)
                canonical_u_s, canonical_u_e, canonical_v_s, canonical_v_e = if local_is_canonical
                    (u_int_s, u_int_e, v_int_s, v_int_e)
                else
                    local_frame = structured_face_frame(fid)
                    local_ranges = ntuple(axis ->
                        axis == local_frame.u_axis ? (u_int_s, u_int_e) :
                        axis == local_frame.v_axis ? (v_int_s, v_int_e) :
                        (1, face_dims[axis]), 3)
                    mapped = structured_map_face_extent(
                        conn.transform, local_ranges, face_dims,
                    )
                    (mapped[1][1], mapped[1][2], mapped[2][1], mapped[2][2])
                end
                push!(exchanges, CTInterfaceExchange(
                    bid, fid, nb_bid, nb_fid, nb_rank,
                    local_u_s, local_u_e, local_v_s, local_v_e,
                    canonical_u_s, canonical_u_e, canonical_v_s, canonical_v_e, tag,
                    conn.transform,
                ))
            end
        end
    end

    sort!(exchanges, by=ex -> (
        ex.nb_rank, ex.bid, ex.fid, ex.nb_bid, ex.nb_fid,
        ex.u_s, ex.v_s,
    ))
    send_buffers = Vector{Vector{FT}}(undef, length(exchanges))
    recv_buffers = Vector{Vector{FT}}(undef, length(exchanges))
    halo_send_buffers = Vector{Vector{FT}}(undef, length(exchanges))
    halo_recv_buffers = Vector{Vector{FT}}(undef, length(exchanges))
    for (index, ex) in enumerate(exchanges)
        u_len = ex.u_e - ex.u_s + 1
        v_len = ex.v_e - ex.v_s + 1
        nvalue = ct_interface_buffer_length(u_len, v_len)
        send_buffers[index] = Vector{FT}(undef, nvalue)
        recv_buffers[index] = Vector{FT}(undef, nvalue)
        halo_nvalue = ct_interface_halo_buffer_length(u_len, v_len)
        halo_send_buffers[index] = Vector{FT}(undef, halo_nvalue)
        halo_recv_buffers[index] = Vector{FT}(undef, halo_nvalue)
    end

    remote_message_keys = Set{Tuple{Int,Int}}()
    for ex in exchanges
        if ex.nb_rank == world_rank
            continue
        end
        message_key = (ex.nb_rank, ex.tag)
        if message_key in remote_message_keys
            error(
                "Ambiguous CT MPI messages to rank=$(ex.nb_rank) tag=$(ex.tag); " *
                "each rank pair must share at most one overlap per interface",
            )
        end
        push!(remote_message_keys, message_key)
    end

    local_peer = fill(0, length(exchanges))
    for (index, ex) in enumerate(exchanges)
        if ex.nb_rank != world_rank
            continue
        end
        local_peer[index] = _ct_find_local_peer(exchanges, index, world_rank)
    end

    return CTSyncPlan(
        exchanges, send_buffers, recv_buffers,
        halo_send_buffers, halo_recv_buffers, local_peer,
        1,
    )
end

@inline function _ct_interface_views(b, fid, u_s, u_e, v_s, v_e)
    if fid == 1 || fid == 2
        face_i = fid == 1 ? NG + 1 : b.Nx + NG + 1
        edge_i = fid == 1 ? 1 : b.Nx + 1
        face = @view b.Bx_face[face_i, u_s+NG:u_e+NG, v_s+NG:v_e+NG]
        u_edge = @view b.Ey_edge[edge_i, u_s:u_e, v_s:v_e+1]
        v_edge = @view b.Ez_edge[edge_i, u_s:u_e+1, v_s:v_e]
    elseif fid == 3 || fid == 4
        face_j = fid == 3 ? NG + 1 : b.Ny + NG + 1
        edge_j = fid == 3 ? 1 : b.Ny + 1
        face = @view b.By_face[u_s+NG:u_e+NG, face_j, v_s+NG:v_e+NG]
        u_edge = @view b.Ex_edge[u_s:u_e, edge_j, v_s:v_e+1]
        v_edge = @view b.Ez_edge[u_s:u_e+1, edge_j, v_s:v_e]
    else
        face_k = fid == 5 ? NG + 1 : b.Nz + NG + 1
        edge_k = fid == 5 ? 1 : b.Nz + 1
        face = @view b.Bz_face[u_s+NG:u_e+NG, v_s+NG:v_e+NG, face_k]
        u_edge = @view b.Ex_edge[u_s:u_e, v_s:v_e+1, edge_k]
        v_edge = @view b.Ey_edge[u_s:u_e+1, v_s:v_e, edge_k]
    end
    return face, u_edge, v_edge
end

@inline _ct_reverse_index(index, extent, reversed) =
    reversed ? extent + 1 - index : index

function _ct_reorient_interface_sheet(
    face_src, u_src, v_src, transform::StructuredFaceTransform,
    u_len::Integer, v_len::Integer,
)
    destination = structured_face_frame(transform.destination_face)
    source = structured_face_frame(transform.source_face)
    map_u = transform.source_for_destination[destination.u_axis]
    map_v = transform.source_for_destination[destination.v_axis]
    source_u_len = size(face_src, 1)
    source_v_len = size(face_src, 2)
    face = similar(face_src, u_len, v_len)
    u_edge = similar(u_src, u_len, v_len + 1)
    v_edge = similar(v_src, u_len + 1, v_len)
    for j in 1:v_len, i in 1:u_len
        source_coordinates = zeros(Int, 3)
        map_u_extent = abs(map_u) == source.u_axis ? source_u_len : source_v_len
        map_v_extent = abs(map_v) == source.u_axis ? source_u_len : source_v_len
        source_coordinates[abs(map_u)] = _ct_reverse_index(
            i, map_u_extent, map_u < 0,
        )
        source_coordinates[abs(map_v)] = _ct_reverse_index(
            j, map_v_extent, map_v < 0,
        )
        face[i, j] = face_src[
            source_coordinates[source.u_axis], source_coordinates[source.v_axis],
        ]
    end
    for j in 1:(v_len + 1), i in 1:u_len
        source_u_edge = abs(map_u) == source.u_axis
        source_segment_extent = source_u_edge ? size(u_src, 1) : size(v_src, 2)
        source_node_extent = source_u_edge ? size(u_src, 2) : size(v_src, 1)
        source_segment = _ct_reverse_index(
            i, source_segment_extent, map_u < 0,
        )
        source_node = _ct_reverse_index(
            j, source_node_extent, map_v < 0,
        )
        if abs(map_u) == source.u_axis
            u_edge[i, j] = FT(map_u < 0 ? -1 : 1) * u_src[source_segment, source_node]
        else
            u_edge[i, j] = FT(map_u < 0 ? -1 : 1) * v_src[source_node, source_segment]
        end
    end
    for j in 1:v_len, i in 1:(u_len + 1)
        source_v_edge = abs(map_v) == source.u_axis
        source_segment_extent = source_v_edge ? size(u_src, 1) : size(v_src, 2)
        source_node_extent = source_v_edge ? size(u_src, 2) : size(v_src, 1)
        source_segment = _ct_reverse_index(
            j, source_segment_extent, map_v < 0,
        )
        source_node = _ct_reverse_index(
            i, source_node_extent, map_u < 0,
        )
        if abs(map_v) == source.u_axis
            v_edge[i, j] = FT(map_v < 0 ? -1 : 1) * u_src[source_segment, source_node]
        else
            v_edge[i, j] = FT(map_v < 0 ? -1 : 1) * v_src[source_node, source_segment]
        end
    end
    return face, u_edge, v_edge
end

function ct_pack_interface_sheet!(
    buffer, b, ex::CTInterfaceExchange;
    sync_face_flux::Bool=true, sync_edges::Bool=true,
)
    face, u_edge, v_edge = _ct_interface_views(
        b, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e,
    )
    offset = 0
    if sync_face_flux
        host_face = Array(face)
        nface = length(host_face)
        copyto!(buffer, offset + 1, vec(host_face), 1, nface)
        offset += nface
    else
        offset += length(face)
    end
    if sync_edges
        for values in (u_edge, v_edge)
            host_values = Array(values)
            nvalue = length(host_values)
            copyto!(buffer, offset + 1, vec(host_values), 1, nvalue)
            offset += nvalue
        end
    end
    return buffer
end

function _ct_copy_host_sheet_to_device!(destination, source)
    # The MPI receive buffer may be reused after its blocking exchange. Give
    # the asynchronous H2D an owning snapshot, retained to the original sync.
    host_source = Array{eltype(source)}(undef, size(source))
    copyto!(host_source, source)
    device_source = GPUArray(host_source)
    Simflow.retain_transport_resources!((destination,host_source,device_source);
        reader_refs=(host_source,device_source),ordered_refs=(destination,))
    copyto!(destination, device_source)
    return nothing
end

@inline function _ct_interface_buffer_views(buffer, u_len, v_len)
    nface = u_len*v_len
    nuedge = u_len*(v_len + 1)
    nvedge = (u_len + 1)*v_len
    length(buffer) == nface + nuedge + nvedge || throw(DimensionMismatch(
        "CT interface buffer has length $(length(buffer)); " *
        "expected $(nface + nuedge + nvedge)",
    ))
    face = reshape(@view(buffer[1:nface]), u_len, v_len)
    u_edge = reshape(
        @view(buffer[nface+1:nface+nuedge]), u_len, v_len + 1,
    )
    v_edge = reshape(
        @view(buffer[nface+nuedge+1:nface+nuedge+nvedge]), u_len + 1, v_len,
    )
    return face, u_edge, v_edge
end

function ct_unpack_interface_sheet!(
    b, ex::CTInterfaceExchange, buffer;
    local_buffer=nothing, sync_face_flux::Bool, sync_edges::Bool,
    edge_merge::Symbol=CT_EDGE_MERGE_AVERAGE,
)
    sync_edges && _ct_validate_edge_merge_mode(edge_merge)
    u_len = ex.u_e - ex.u_s + 1
    v_len = ex.v_e - ex.v_s + 1
    source_u_len, source_v_len = if (structured_face_transform_code(structured_inverse_face_transform(ex.transform)) & 1) != 0
        (v_len, u_len)
    else
        (u_len, v_len)
    end
    face_src, u_edge_src, v_edge_src = _ct_interface_buffer_views(
        buffer, source_u_len, source_v_len,
    )

    face_values, u_edge_values, v_edge_values = _ct_reorient_interface_sheet(
        face_src, u_edge_src, v_edge_src,
        structured_inverse_face_transform(ex.transform), u_len, v_len,
    )
    face_values .*= FT(ct_interface_face_flux_sign(ex.fid, ex.nb_fid, ex.transform))

    face, u_edge, v_edge = _ct_interface_views(
        b, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e,
    )
    local_is_canonical = (ex.bid, ex.fid) < (ex.nb_bid, ex.nb_fid)
    if sync_face_flux && !local_is_canonical
        _ct_copy_host_sheet_to_device!(face, face_values)
    end
    if sync_edges
        if edge_merge == CT_EDGE_MERGE_CANONICAL
            if !local_is_canonical
                _ct_copy_host_sheet_to_device!(u_edge, u_edge_values)
                _ct_copy_host_sheet_to_device!(v_edge, v_edge_values)
            end
        else
            if local_buffer === nothing
                local_u_values = Array(u_edge)
                local_v_values = Array(v_edge)
            else
                _, local_u_values, local_v_values = _ct_interface_buffer_views(
                    local_buffer, u_len, v_len,
                )
            end
            u_edge_values .+= local_u_values
            u_edge_values .*= FT(0.5)
            v_edge_values .+= local_v_values
            v_edge_values .*= FT(0.5)
            _ct_copy_host_sheet_to_device!(u_edge, u_edge_values)
            _ct_copy_host_sheet_to_device!(v_edge, v_edge_values)
        end
    end
    return nothing
end

_ct_pack_interface_sheet_selective!(
    buffer, b, ex::CTInterfaceExchange, sync_face_flux::Bool, sync_edges::Bool,
) = ct_pack_interface_sheet!(buffer, b, ex; sync_face_flux=sync_face_flux, sync_edges=sync_edges)

const _CT_INTERFACE_DEV_BUF_CACHE = Dict{UInt, Tuple{WeakRef, Any}}()

function _ct_cached_dev_staging_buffer(host_buf)
    oid = objectid(host_buf)
    entry = get(_CT_INTERFACE_DEV_BUF_CACHE, oid, nothing)
    if entry !== nothing && entry[1].value === host_buf && length(entry[2]) == length(host_buf)
        return entry[2]
    end
    if length(_CT_INTERFACE_DEV_BUF_CACHE) > 256
        filter!(kv -> kv.second[1].value !== nothing, _CT_INTERFACE_DEV_BUF_CACHE)
    end
    dev_buf = GPUArray{eltype(host_buf)}(undef, length(host_buf))
    fill!(dev_buf, zero(eltype(host_buf)))
    _CT_INTERFACE_DEV_BUF_CACHE[oid] = (WeakRef(host_buf), dev_buf)
    return dev_buf
end

if isdefined(@__MODULE__, Symbol("@gpu_launch"))
    Base.eval(@__MODULE__, quote
        function ct_pack_interface_sheet_kernel!(
            buf, Bx_face, By_face, Bz_face, Ex_edge, Ey_edge, Ez_edge,
            fid::Int32, nx::Int32, ny::Int32, nz::Int32,
            u_s::Int32, v_s::Int32, u_len::Int32, v_len::Int32,
            sync_face_flux::Bool, sync_edges::Bool,
        )
            iu = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            iv = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
            t3 = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
            t3 > Int32(1) && return
            ng = Int32(NG)
            nface = u_len * v_len
            nuedge = u_len * (v_len + Int32(1))
            @inbounds begin
                if fid == Int32(1) || fid == Int32(2)
                    face_i = fid == Int32(1) ? ng + Int32(1) : nx + ng + Int32(1)
                    edge_i = fid == Int32(1) ? Int32(1) : nx + Int32(1)
                    if sync_face_flux && iu <= u_len && iv <= v_len
                        buf[(iv - Int32(1)) * u_len + iu] = Bx_face[face_i, u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1)]
                    end
                    if sync_edges && iu <= u_len && iv <= v_len + Int32(1)
                        buf[nface + (iv - Int32(1)) * u_len + iu] = Ey_edge[edge_i, u_s + iu - Int32(1), v_s + iv - Int32(1)]
                    end
                    if sync_edges && iu <= u_len + Int32(1) && iv <= v_len
                        buf[nface + nuedge + (iv - Int32(1)) * (u_len + Int32(1)) + iu] = Ez_edge[edge_i, u_s + iu - Int32(1), v_s + iv - Int32(1)]
                    end
                elseif fid == Int32(3) || fid == Int32(4)
                    face_j = fid == Int32(3) ? ng + Int32(1) : ny + ng + Int32(1)
                    edge_j = fid == Int32(3) ? Int32(1) : ny + Int32(1)
                    if sync_face_flux && iu <= u_len && iv <= v_len
                        buf[(iv - Int32(1)) * u_len + iu] = By_face[u_s + ng + iu - Int32(1), face_j, v_s + ng + iv - Int32(1)]
                    end
                    if sync_edges && iu <= u_len && iv <= v_len + Int32(1)
                        buf[nface + (iv - Int32(1)) * u_len + iu] = Ex_edge[u_s + iu - Int32(1), edge_j, v_s + iv - Int32(1)]
                    end
                    if sync_edges && iu <= u_len + Int32(1) && iv <= v_len
                        buf[nface + nuedge + (iv - Int32(1)) * (u_len + Int32(1)) + iu] = Ez_edge[u_s + iu - Int32(1), edge_j, v_s + iv - Int32(1)]
                    end
                else
                    face_k = fid == Int32(5) ? ng + Int32(1) : nz + ng + Int32(1)
                    edge_k = fid == Int32(5) ? Int32(1) : nz + Int32(1)
                    if sync_face_flux && iu <= u_len && iv <= v_len
                        buf[(iv - Int32(1)) * u_len + iu] = Bz_face[u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1), face_k]
                    end
                    if sync_edges && iu <= u_len && iv <= v_len + Int32(1)
                        buf[nface + (iv - Int32(1)) * u_len + iu] = Ex_edge[u_s + iu - Int32(1), v_s + iv - Int32(1), edge_k]
                    end
                    if sync_edges && iu <= u_len + Int32(1) && iv <= v_len
                        buf[nface + nuedge + (iv - Int32(1)) * (u_len + Int32(1)) + iu] = Ey_edge[u_s + iu - Int32(1), v_s + iv - Int32(1), edge_k]
                    end
                end
            end
            return
        end

        function ct_unpack_interface_sheet_kernel!(
            Bx_face, By_face, Bz_face, Ex_edge, Ey_edge, Ez_edge,
            peer_buf, local_buf,
            fid::Int32, nx::Int32, ny::Int32, nz::Int32,
            u_s::Int32, v_s::Int32, u_len::Int32, v_len::Int32,
            src_u_len::Int32, src_v_len::Int32,
            u_from_src_u::Bool, rev_u::Bool, rev_v::Bool,
            sign_u::FT, sign_v::FT, flux_sign::FT,
            local_is_canonical::Bool, sync_face_flux::Bool, sync_edges::Bool, average_merge::Bool,
        )
            iu = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            iv = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
            t3 = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
            t3 > Int32(1) && return
            ng = Int32(NG)
            nface = u_len * v_len
            nuedge = u_len * (v_len + Int32(1))
            src_nface = src_u_len * src_v_len
            src_nuedge = src_u_len * (src_v_len + Int32(1))
            @inbounds begin
                if sync_face_flux && !local_is_canonical && iu <= u_len && iv <= v_len
                    si = u_from_src_u ? _ct_reverse_index(iu, src_u_len, rev_u) : _ct_reverse_index(iv, src_u_len, rev_v)
                    sj = u_from_src_u ? _ct_reverse_index(iv, src_v_len, rev_v) : _ct_reverse_index(iu, src_v_len, rev_u)
                    fval = peer_buf[(sj - Int32(1)) * src_u_len + si] * flux_sign
                    if fid == Int32(1) || fid == Int32(2)
                        face_i = fid == Int32(1) ? ng + Int32(1) : nx + ng + Int32(1)
                        Bx_face[face_i, u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1)] = fval
                    elseif fid == Int32(3) || fid == Int32(4)
                        face_j = fid == Int32(3) ? ng + Int32(1) : ny + ng + Int32(1)
                        By_face[u_s + ng + iu - Int32(1), face_j, v_s + ng + iv - Int32(1)] = fval
                    else
                        face_k = fid == Int32(5) ? ng + Int32(1) : nz + ng + Int32(1)
                        Bz_face[u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1), face_k] = fval
                    end
                end
                if sync_edges && (average_merge || !local_is_canonical)
                    if iu <= u_len && iv <= v_len + Int32(1)
                        if u_from_src_u
                            sseg = _ct_reverse_index(iu, src_u_len, rev_u)
                            snode = _ct_reverse_index(iv, src_v_len + Int32(1), rev_v)
                            uval = sign_u * peer_buf[src_nface + (snode - Int32(1)) * src_u_len + sseg]
                        else
                            sseg = _ct_reverse_index(iu, src_v_len, rev_u)
                            snode = _ct_reverse_index(iv, src_u_len + Int32(1), rev_v)
                            uval = sign_u * peer_buf[src_nface + src_nuedge + (sseg - Int32(1)) * (src_u_len + Int32(1)) + snode]
                        end
                        if average_merge
                            lval = local_buf[nface + (iv - Int32(1)) * u_len + iu]
                            uval = (uval + lval) * FT(0.5)
                        end
                        if fid == Int32(1) || fid == Int32(2)
                            edge_i = fid == Int32(1) ? Int32(1) : nx + Int32(1)
                            Ey_edge[edge_i, u_s + iu - Int32(1), v_s + iv - Int32(1)] = uval
                        elseif fid == Int32(3) || fid == Int32(4)
                            edge_j = fid == Int32(3) ? Int32(1) : ny + Int32(1)
                            Ex_edge[u_s + iu - Int32(1), edge_j, v_s + iv - Int32(1)] = uval
                        else
                            edge_k = fid == Int32(5) ? Int32(1) : nz + Int32(1)
                            Ex_edge[u_s + iu - Int32(1), v_s + iv - Int32(1), edge_k] = uval
                        end
                    end
                    if iu <= u_len + Int32(1) && iv <= v_len
                        if !u_from_src_u
                            sseg = _ct_reverse_index(iv, src_u_len, rev_v)
                            snode = _ct_reverse_index(iu, src_v_len + Int32(1), rev_u)
                            vval = sign_v * peer_buf[src_nface + (snode - Int32(1)) * src_u_len + sseg]
                        else
                            sseg = _ct_reverse_index(iv, src_v_len, rev_v)
                            snode = _ct_reverse_index(iu, src_u_len + Int32(1), rev_u)
                            vval = sign_v * peer_buf[src_nface + src_nuedge + (sseg - Int32(1)) * (src_u_len + Int32(1)) + snode]
                        end
                        if average_merge
                            lval = local_buf[nface + nuedge + (iv - Int32(1)) * (u_len + Int32(1)) + iu]
                            vval = (vval + lval) * FT(0.5)
                        end
                        if fid == Int32(1) || fid == Int32(2)
                            edge_i = fid == Int32(1) ? Int32(1) : nx + Int32(1)
                            Ez_edge[edge_i, u_s + iu - Int32(1), v_s + iv - Int32(1)] = vval
                        elseif fid == Int32(3) || fid == Int32(4)
                            edge_j = fid == Int32(3) ? Int32(1) : ny + Int32(1)
                            Ez_edge[u_s + iu - Int32(1), edge_j, v_s + iv - Int32(1)] = vval
                        else
                            edge_k = fid == Int32(5) ? Int32(1) : nz + Int32(1)
                            Ey_edge[u_s + iu - Int32(1), v_s + iv - Int32(1), edge_k] = vval
                        end
                    end
                end
            end
            return
        end

        function _ct_sync_local_interface_sheets_gpu!(
            blocks, plan::CTSyncPlan;
            sync_face_flux::Bool, sync_edges::Bool, edge_merge::Symbol,
        )
            passes = sync_edges ? plan.propagation_passes : 1
            dev_bufs = Any[_ct_cached_dev_staging_buffer(plan.send_buffers[index]) for index in eachindex(plan.exchanges)]
            average_merge = (edge_merge != CT_EDGE_MERGE_CANONICAL)
            for _ in 1:passes
                for (index, ex) in enumerate(plan.exchanges)
                    b = blocks[ex.bid]
                    u_len = Int32(ex.u_e - ex.u_s + 1)
                    v_len = Int32(ex.v_e - ex.v_s + 1)
                    n1, n2 = u_len + Int32(1), v_len + Int32(1)
                    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
                        _ct_coalesced_3d_threads(n1, n2, Int32(1)) : nthreads
                    nb = (cld(n1, th[1]), cld(n2, th[2]), Int32(1))
                    @gpu_launch threads=th blocks=nb ct_pack_interface_sheet_kernel!(
                        dev_bufs[index], b.Bx_face, b.By_face, b.Bz_face,
                        b.Ex_edge, b.Ey_edge, b.Ez_edge,
                        Int32(ex.fid), Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                        Int32(ex.u_s), Int32(ex.v_s), u_len, v_len,
                        sync_face_flux, sync_edges,
                    )
                end
                for (index, ex) in enumerate(plan.exchanges)
                    b = blocks[ex.bid]
                    u_len = Int32(ex.u_e - ex.u_s + 1)
                    v_len = Int32(ex.v_e - ex.v_s + 1)
                    receive_transform = structured_inverse_face_transform(ex.transform)
                    u_from_src_u = (structured_face_transform_code(receive_transform) & 1) == 0
                    src_u_len = u_from_src_u ? u_len : v_len
                    src_v_len = u_from_src_u ? v_len : u_len
                    destination = structured_face_frame(receive_transform.destination_face)
                    map_u = receive_transform.source_for_destination[destination.u_axis]
                    map_v = receive_transform.source_for_destination[destination.v_axis]
                    rev_u = map_u < 0
                    rev_v = map_v < 0
                    sign_u = FT(rev_u ? -1 : 1)
                    sign_v = FT(rev_v ? -1 : 1)
                    flux_sign = FT(ct_interface_face_flux_sign(ex.fid, ex.nb_fid, ex.transform))
                    local_is_canonical = (ex.bid, ex.fid) < (ex.nb_bid, ex.nb_fid)
                    n1, n2 = u_len + Int32(1), v_len + Int32(1)
                    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
                        _ct_coalesced_3d_threads(n1, n2, Int32(1)) : nthreads
                    nb = (cld(n1, th[1]), cld(n2, th[2]), Int32(1))
                    @gpu_launch threads=th blocks=nb ct_unpack_interface_sheet_kernel!(
                        b.Bx_face, b.By_face, b.Bz_face,
                        b.Ex_edge, b.Ey_edge, b.Ez_edge,
                        dev_bufs[plan.local_peer[index]], dev_bufs[index],
                        Int32(ex.fid), Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                        Int32(ex.u_s), Int32(ex.v_s), u_len, v_len,
                        src_u_len, src_v_len,
                        u_from_src_u, rev_u, rev_v, sign_u, sign_v, flux_sign,
                        local_is_canonical, sync_face_flux, sync_edges, average_merge,
                    )
                end
            end
            return nothing
        end
    end)
end

function _ct_can_use_local_gpu_interface_sync(blocks, plan::CTSyncPlan, world_rank::Integer)
    GPUArray === Array && return false
    for ex in plan.exchanges
        ex.nb_rank == world_rank || return false
        b = get(blocks, ex.bid, nothing)
        (b !== nothing && hasproperty(b, :Ex_edge) && !(b.Ex_edge isa Array)) || return false
    end
    return true
end

function ct_sync_interface_sheets!(
    blocks, plan::CTSyncPlan;
    sync_face_flux::Bool=false,
    sync_edges::Bool=true,
    edge_merge::Symbol=CT_EDGE_MERGE_AVERAGE,
)
    sync_edges && _ct_validate_edge_merge_mode(edge_merge)
    if isempty(plan.exchanges)
        return nothing
    end
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;
        context=(operation=:ct_interface_sheets,))
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    if isdefined(@__MODULE__, :_ct_sync_local_interface_sheets_gpu!) &&
       isdefined(@__MODULE__, :_ct_can_use_local_gpu_interface_sync) &&
       _ct_can_use_local_gpu_interface_sync(blocks, plan, world_rank)
        _ct_sync_local_interface_sheets_gpu!(
            blocks, plan;
            sync_face_flux=sync_face_flux,
            sync_edges=sync_edges,
            edge_merge=edge_merge,
        )
        return nothing
    end
    passes = sync_edges ? plan.propagation_passes : 1

    for _ in 1:passes
        Simflow.assert_transport_reusable!((plan.send_buffers,plan.recv_buffers);
            access=:host,context=(operation=:ct_interface_sheets,))
        requests = MPI.Request[]
        transport = Simflow.begin_transport!(MPI.COMM_WORLD; requests=requests,
            buffer_refs=(blocks,plan,plan.send_buffers,plan.recv_buffers), mode=:host_staged_ct_interface,
            device_required=true, context=(operation=:ct_interface_sheets,))
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=(plan.send_buffers,plan.recv_buffers))
        try
        for (index, ex) in enumerate(plan.exchanges)
            if isdefined(@__MODULE__, :_ct_pack_interface_sheet_selective!)
                _ct_pack_interface_sheet_selective!(
                    plan.send_buffers[index], blocks[ex.bid], ex,
                    sync_face_flux, sync_edges,
                )
            else
                ct_pack_interface_sheet!(
                    plan.send_buffers[index], blocks[ex.bid], ex,
                )
            end
        end

        for (index, ex) in enumerate(plan.exchanges)
            if ex.nb_rank != world_rank
                push!(requests, MPI.Irecv!(
                    plan.recv_buffers[index], MPI.COMM_WORLD;
                    source=ex.nb_rank, tag=ex.tag,
                ))
            end
        end
        for (index, ex) in enumerate(plan.exchanges)
            if ex.nb_rank != world_rank
                push!(requests, MPI.Isend(
                    plan.send_buffers[index], MPI.COMM_WORLD;
                    dest=ex.nb_rank, tag=ex.tag,
                ))
            end
        end
        Simflow.mark_transport_posted!(transport)
        if !isempty(requests)
            MPI.Waitall(requests)
        end
        Simflow.mark_transport_mpi_complete!(transport)

        for (index, ex) in enumerate(plan.exchanges)
            source = ex.nb_rank == world_rank ?
                plan.send_buffers[plan.local_peer[index]] : plan.recv_buffers[index]
            ct_unpack_interface_sheet!(
                blocks[ex.bid], ex, source;
                local_buffer=plan.send_buffers[index],
                sync_face_flux=sync_face_flux, sync_edges=sync_edges,
                edge_merge=edge_merge,
            )
        end
        Simflow.mark_transport_device_enqueued!(transport;stream=:default)
        gpu_sync()
        Simflow.mark_transport_synchronized!(;stream=:default)
        catch error
            Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
                (blocks,plan,plan.send_buffers,plan.recv_buffers),error;
                context=(operation=:ct_interface_sheets,))
            rethrow()
        end
    end
    return nothing
end


@inline function _ct_rank_sheet_views(b, direction, side)
    if direction == 1
        face_i = side < 0 ? NG + 1 : b.Nx + NG + 1
        edge_i = side < 0 ? 1 : b.Nx + 1
        face = @view b.Bx_face[face_i, NG+1:NG+b.Ny, NG+1:NG+b.Nz]
        u_edge = @view b.Ey_edge[edge_i, 1:b.Ny, 1:b.Nz+1]
        v_edge = @view b.Ez_edge[edge_i, 1:b.Ny+1, 1:b.Nz]
    elseif direction == 2
        face_j = side < 0 ? NG + 1 : b.Ny + NG + 1
        edge_j = side < 0 ? 1 : b.Ny + 1
        face = @view b.By_face[NG+1:NG+b.Nx, face_j, NG+1:NG+b.Nz]
        u_edge = @view b.Ex_edge[1:b.Nx, edge_j, 1:b.Nz+1]
        v_edge = @view b.Ez_edge[1:b.Nx+1, edge_j, 1:b.Nz]
    else
        face_k = side < 0 ? NG + 1 : b.Nz + NG + 1
        edge_k = side < 0 ? 1 : b.Nz + 1
        face = @view b.Bz_face[NG+1:NG+b.Nx, NG+1:NG+b.Ny, face_k]
        u_edge = @view b.Ex_edge[1:b.Nx, 1:b.Ny+1, edge_k]
        v_edge = @view b.Ey_edge[1:b.Nx+1, 1:b.Ny, edge_k]
    end
    return face, u_edge, v_edge
end

function ct_pack_rank_sheet(b, direction, side)
    face, u_edge, v_edge = _ct_rank_sheet_views(b, direction, side)
    buffer = Vector{FT}(undef, length(face) + length(u_edge) + length(v_edge))
    offset = 0
    for values in (face, u_edge, v_edge)
        host_values = Array(values)
        copyto!(buffer, offset + 1, vec(host_values), 1, length(host_values))
        offset += length(host_values)
    end
    return buffer
end

function ct_unpack_rank_sheet!(
    b, direction, side, buffer;
    local_buffer=nothing, sync_face_flux::Bool, sync_edges::Bool,
    edge_merge::Symbol=CT_EDGE_MERGE_AVERAGE,
    remote_is_canonical::Bool=false,
)
    sync_edges && _ct_validate_edge_merge_mode(edge_merge)
    face, u_edge, v_edge = _ct_rank_sheet_views(b, direction, side)
    nface = length(face)
    nuedge = length(u_edge)
    nvedge = length(v_edge)
    if sync_face_flux
        values = reshape(@view(buffer[1:nface]), size(face))
        _ct_copy_host_sheet_to_device!(face, values)
    end
    if sync_edges
        u_values = Array(reshape(
            @view(buffer[nface+1:nface+nuedge]), size(u_edge),
        ))
        v_values = Array(reshape(
            @view(buffer[nface+nuedge+1:nface+nuedge+nvedge]), size(v_edge),
        ))
        if edge_merge == CT_EDGE_MERGE_CANONICAL
            if remote_is_canonical
                _ct_copy_host_sheet_to_device!(u_edge, u_values)
                _ct_copy_host_sheet_to_device!(v_edge, v_values)
            end
        else
            if local_buffer === nothing
                local_u_values = Array(u_edge)
                local_v_values = Array(v_edge)
            else
                local_u_values = reshape(
                    @view(local_buffer[nface+1:nface+nuedge]), size(u_edge),
                )
                local_v_values = reshape(
                    @view(local_buffer[nface+nuedge+1:nface+nuedge+nvedge]),
                    size(v_edge),
                )
            end
            u_values .+= local_u_values
            u_values .*= FT(0.5)
            v_values .+= local_v_values
            v_values .*= FT(0.5)
            _ct_copy_host_sheet_to_device!(u_edge, u_values)
            _ct_copy_host_sheet_to_device!(v_edge, v_values)
        end
    end
    return nothing
end

function ct_sync_rank_sheets!(
    blocks, block_comms, Block_Nprocs;
    sync_face_flux::Bool=false,
    sync_edges::Bool=true,
    edge_merge::Symbol=CT_EDGE_MERGE_AVERAGE,
    face_bc=nothing,
)
    sync_edges && _ct_validate_edge_merge_mode(edge_merge)
    passes = sync_edges ? 3 : 1
    for _ in 1:passes
        for bid in sort(collect(keys(blocks)))
            b = blocks[bid]
            comm = block_comms[bid]
            Simflow.assert_transport_communicator_reusable!(comm;
                context=(operation=:ct_rank_sheet,block=bid))
            local_rank = MPI.Comm_rank(comm)
            layout = Block_Nprocs[bid + 1]
            periodic_faces = _structured_block_periodic_faces(face_bc, bid)
            for direction in 1:3
                if layout[direction] <= 1
                    continue
                end
                src, dst = _structured_masked_cart_shift(
                    comm, direction - 1, 1, periodic_faces,
                )
                reverse_src, reverse_dst = _structured_masked_cart_shift(
                    comm, direction - 1, -1, periodic_faces,
                )
                if src == dst == reverse_src == reverse_dst == MPI.PROC_NULL
                    continue
                end
                low_buffer = sync_edges ?
                    ct_pack_rank_sheet(b, direction, -1) : nothing
                high_buffer = ct_pack_rank_sheet(b, direction, 1)
                recv_buffer = similar(high_buffer)
                transport = Simflow.begin_transport!(comm;buffer_refs=(b,low_buffer,high_buffer,recv_buffer),
                    mode=:blocking_host_staged_ct_rank,device_required=true,
                    context=(operation=:ct_rank_sheet,block=bid,axis=direction,side=-1))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(low_buffer,high_buffer,recv_buffer))
                try
                MPI.Sendrecv!(
                    high_buffer, recv_buffer, comm; dest=dst, source=src,
                )
                Simflow.mark_transport_posted!(transport)
                Simflow.mark_transport_mpi_complete!(transport)
                if src != MPI.PROC_NULL
                    ct_unpack_rank_sheet!(
                        b, direction, -1, recv_buffer;
                        local_buffer=low_buffer,
                        sync_face_flux=sync_face_flux, sync_edges=sync_edges,
                        edge_merge=edge_merge,
                        remote_is_canonical=src < local_rank,
                    )
                end
                Simflow.mark_transport_device_enqueued!(transport;stream=:default)
                catch error
                    Simflow.retain_failed_transport!(comm,nothing,(b,low_buffer,high_buffer,recv_buffer),error;
                        context=(operation=:ct_rank_sheet,block=bid,axis=direction,side=-1))
                    rethrow()
                end
                if sync_edges
                    Simflow.assert_transport_reusable!((low_buffer,high_buffer,recv_buffer);access=:host,
                        context=(operation=:ct_rank_sheet,block=bid,axis=direction,side=1))
                    reverse_transport = Simflow.begin_transport!(comm;buffer_refs=(b,low_buffer,high_buffer,recv_buffer),
                        mode=:blocking_host_staged_ct_rank,device_required=true,
                        context=(operation=:ct_rank_sheet,block=bid,axis=direction,side=1))
                    Simflow.set_transport_reuse_resources!(reverse_transport;
                        mpi_refs=(low_buffer,high_buffer,recv_buffer))
                    try
                    MPI.Sendrecv!(
                        low_buffer, recv_buffer, comm; dest=reverse_dst, source=reverse_src,
                    )
                    Simflow.mark_transport_posted!(reverse_transport)
                    Simflow.mark_transport_mpi_complete!(reverse_transport)
                    if reverse_src != MPI.PROC_NULL
                        ct_unpack_rank_sheet!(
                            b, direction, 1, recv_buffer;
                            local_buffer=high_buffer,
                            sync_face_flux=false, sync_edges=true,
                            edge_merge=edge_merge,
                            remote_is_canonical=reverse_src < local_rank,
                        )
                    end
                    Simflow.mark_transport_device_enqueued!(reverse_transport;stream=:default)
                    catch error
                        Simflow.retain_failed_transport!(comm,nothing,(b,low_buffer,high_buffer,recv_buffer),error;
                            context=(operation=:ct_rank_sheet,block=bid,axis=direction,side=1))
                        rethrow()
                    end
                end
            end
        end
        gpu_sync()
        Simflow.mark_transport_synchronized!(;stream=:default)
    end
    return nothing
end
