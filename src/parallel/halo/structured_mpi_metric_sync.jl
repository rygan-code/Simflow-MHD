# =============================================================================
# BEGIN FOLDED METRICS SYNC
# Multi-rank interface metric synchronization
#
# =============================================================================
using MPI

# =============================================================================
# pack_face_metrics!
#
# Pack one interblock face's (Area, nx, ny, nz) into a contiguous buffer of
# shape (u_len, v_len, 4) in *local sub-domain* indices [1..u_len, 1..v_len].
#
# Optional sub-range (u_s,u_e,v_s,v_e) restricts packing to a slice of the
# locally-owned face; when omitted the full local face is packed. This is the
# multi-rank-per-block generalization: each rank only owns a sub-domain, so it
# only packs the (u,v) overlap region it shares with a particular neighbor
# sub-rank (computed via _get_face_uv_extents, matching copy_ghost_face!).
#
# The local full-face dimensions (Nx,Ny,Nz) are the *sub-domain* cell counts
# (nxp,nyp,nzp), and the array is padded by NG ghost cells on every side.
# =============================================================================
function pack_face_metrics!(fid, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Nx, Ny, Nz, NG;
                            u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1)
    # Default sub-range = full local face
    if fid == 1 || fid == 2
        U = Ny; V = Nz
    elseif fid == 3 || fid == 4
        U = Nx; V = Nz
    else  # fid == 5 || fid == 6
        U = Nx; V = Ny
    end
    u_s = u_s < 1 ? 1 : u_s
    u_e = u_e < 1 ? U : u_e
    v_s = v_s < 1 ? 1 : v_s
    v_e = v_e < 1 ? V : v_e
    u_len = u_e - u_s + 1
    v_len = v_e - v_s + 1
    buf = zeros(Float64, u_len, v_len, 4)

    if fid == 1 || fid == 2
        i_idx = (fid == 1) ? NG + 1 : Nx + NG + 1
        for kk in 1:v_len, jj in 1:u_len
            j = u_s + jj - 1
            k = v_s + kk - 1
            buf[jj, kk, 1] = Areai[i_idx, j+NG, k+NG]
            buf[jj, kk, 2] = nxi[i_idx, j+NG, k+NG]
            buf[jj, kk, 3] = nyi[i_idx, j+NG, k+NG]
            buf[jj, kk, 4] = nzi[i_idx, j+NG, k+NG]
        end
    elseif fid == 3 || fid == 4
        j_idx = (fid == 3) ? NG + 1 : Ny + NG + 1
        for kk in 1:v_len, ii in 1:u_len
            i = u_s + ii - 1
            k = v_s + kk - 1
            buf[ii, kk, 1] = Areaj[i+NG, j_idx, k+NG]
            buf[ii, kk, 2] = nxj[i+NG, j_idx, k+NG]
            buf[ii, kk, 3] = nyj[i+NG, j_idx, k+NG]
            buf[ii, kk, 4] = nzj[i+NG, j_idx, k+NG]
        end
    else  # fid == 5 || fid == 6
        k_idx = (fid == 5) ? NG + 1 : Nz + NG + 1
        for jj in 1:v_len, ii in 1:u_len
            i = u_s + ii - 1
            j = v_s + jj - 1
            buf[ii, jj, 1] = Areak[i+NG, j+NG, k_idx]
            buf[ii, jj, 2] = nxk[i+NG, j+NG, k_idx]
            buf[ii, jj, 3] = nyk[i+NG, j+NG, k_idx]
            buf[ii, jj, 4] = nzk[i+NG, j+NG, k_idx]
        end
    end
    return buf
end

# =============================================================================
# unpack_and_average_metrics!
#
# Unpack a received face slice into the local metrics array, applying the
# master-block averaging rule: the block with the lower ID wins, so both sides
# of an interblock face end up with identical (Area, n) — this is what makes
# the numerical flux exactly conservative across block interfaces.
#
# (u_s,u_e,v_s,v_e) is the *local sub-domain* index range to write (the
# overlap region this rank shares with the neighbor sub-rank that sent the
# buffer). buf_recv is indexed [1..u_len, 1..v_len].
#
# Tangential index mapping uses the signed canonical face transform.
# =============================================================================
function unpack_and_average_metrics!(fid, nb_fid, buf_recv, bid, nb_bid,
                                     Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
                                     Nx, Ny, Nz, NG;
                                     transform::StructuredFaceTransform,
                                     u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1)
    if fid == 1 || fid == 2
        U = Ny; V = Nz
    elseif fid == 3 || fid == 4
        U = Nx; V = Nz
    else
        U = Nx; V = Ny
    end
    u_s = u_s < 1 ? 1 : u_s
    u_e = u_e < 1 ? U : u_e
    v_s = v_s < 1 ? 1 : v_s
    v_e = v_e < 1 ? V : v_e

    u_len = u_e - u_s + 1
    v_len = v_e - v_s + 1

    # Both sides use their pre-synchronization face vectors.  The received
    # vector is reoriented into the local face convention before averaging.
    sign_my = (fid % 2 == 1) ? -1.0 : 1.0
    sign_nb = (nb_fid % 2 == 1) ? -1.0 : 1.0
    flip_normal = - (sign_my * sign_nb)

    for jj in 1:u_len
        u_loc = u_s + jj - 1
        for kk in 1:v_len
            v_loc = v_s + kk - 1
            # Reorient the neighbor's `(u,v)` sheet through the full signed
            # face transform.
            source_u, source_v = begin
                destination = structured_face_frame(fid)
                source = structured_face_frame(nb_fid)
                map_u = transform.source_for_destination[destination.u_axis]
                map_v = transform.source_for_destination[destination.v_axis]
                source_coordinates = zeros(Int, 3)
                source_dimensions = zeros(Int, 3)
                source_dimensions[source.u_axis] = size(buf_recv, 1)
                source_dimensions[source.v_axis] = size(buf_recv, 2)
                source_coordinates[abs(map_u)] = map_u < 0 ?
                    source_dimensions[abs(map_u)] + 1 - jj : jj
                source_coordinates[abs(map_v)] = map_v < 0 ?
                    source_dimensions[abs(map_v)] + 1 - kk : kk
                (source_coordinates[source.u_axis], source_coordinates[source.v_axis])
            end
            A_nb    = buf_recv[source_u, source_v, 1]
            nx_nb   = buf_recv[source_u, source_v, 2]
            ny_nb   = buf_recv[source_u, source_v, 3]
            nz_nb   = buf_recv[source_u, source_v, 4]

            if fid == 1 || fid == 2
                i_idx = (fid == 1) ? NG + 1 : Nx + NG + 1
                A_local = Areai[i_idx, u_loc+NG, v_loc+NG]
                sx_local = A_local * nxi[i_idx, u_loc+NG, v_loc+NG]
                sy_local = A_local * nyi[i_idx, u_loc+NG, v_loc+NG]
                sz_local = A_local * nzi[i_idx, u_loc+NG, v_loc+NG]
            elseif fid == 3 || fid == 4
                j_idx = (fid == 3) ? NG + 1 : Ny + NG + 1
                A_local = Areaj[u_loc+NG, j_idx, v_loc+NG]
                sx_local = A_local * nxj[u_loc+NG, j_idx, v_loc+NG]
                sy_local = A_local * nyj[u_loc+NG, j_idx, v_loc+NG]
                sz_local = A_local * nzj[u_loc+NG, j_idx, v_loc+NG]
            else
                k_idx = (fid == 5) ? NG + 1 : Nz + NG + 1
                A_local = Areak[u_loc+NG, v_loc+NG, k_idx]
                sx_local = A_local * nxk[u_loc+NG, v_loc+NG, k_idx]
                sy_local = A_local * nyk[u_loc+NG, v_loc+NG, k_idx]
                sz_local = A_local * nzk[u_loc+NG, v_loc+NG, k_idx]
            end

            sx_neighbor = flip_normal * A_nb * nx_nb
            sy_neighbor = flip_normal * A_nb * ny_nb
            sz_neighbor = flip_normal * A_nb * nz_nb
            metric_scale = max(abs(sx_local), abs(sy_local), abs(sz_local),
                abs(sx_neighbor), abs(sy_neighbor), abs(sz_neighbor))
            sx_scaled = (sx_local / metric_scale + sx_neighbor / metric_scale) / 2
            sy_scaled = (sy_local / metric_scale + sy_neighbor / metric_scale) / 2
            sz_scaled = (sz_local / metric_scale + sz_neighbor / metric_scale) / 2
            relative_magnitude = hypot(sx_scaled, sy_scaled, sz_scaled)
            A_avg = metric_scale * relative_magnitude
            isfinite(A_avg) && A_avg > zero(A_avg) &&
                relative_magnitude > eps(eltype(Areai)) || throw(DomainError(
                A_avg,
                "degenerate averaged interface metric at " *
                "block=$bid face=$fid u=$u_loc v=$v_loc " *
                "local=($sx_local,$sy_local,$sz_local) " *
                "neighbor=($(A_nb*nx_nb),$(A_nb*ny_nb),$(A_nb*nz_nb))",
            ))
            nx_avg = sx_scaled / relative_magnitude
            ny_avg = sy_scaled / relative_magnitude
            nz_avg = sz_scaled / relative_magnitude

            if fid == 1 || fid == 2
                i_idx = (fid == 1) ? NG + 1 : Nx + NG + 1
                Areai[i_idx, u_loc+NG, v_loc+NG] = A_avg
                nxi[i_idx, u_loc+NG, v_loc+NG] = nx_avg
                nyi[i_idx, u_loc+NG, v_loc+NG] = ny_avg
                nzi[i_idx, u_loc+NG, v_loc+NG] = nz_avg
            elseif fid == 3 || fid == 4
                j_idx = (fid == 3) ? NG + 1 : Ny + NG + 1
                Areaj[u_loc+NG, j_idx, v_loc+NG] = A_avg
                nxj[u_loc+NG, j_idx, v_loc+NG] = nx_avg
                nyj[u_loc+NG, j_idx, v_loc+NG] = ny_avg
                nzj[u_loc+NG, j_idx, v_loc+NG] = nz_avg
            else
                k_idx = (fid == 5) ? NG + 1 : Nz + NG + 1
                Areak[u_loc+NG, v_loc+NG, k_idx] = A_avg
                nxk[u_loc+NG, v_loc+NG, k_idx] = nx_avg
                nyk[u_loc+NG, v_loc+NG, k_idx] = ny_avg
                nzk[u_loc+NG, v_loc+NG, k_idx] = nz_avg
            end
        end
    end
end

# =============================================================================
# sync_all_interface_metrics!  (multi-rank-per-block aware)
#
# Synchronize interblock face metrics (Area + normal) so that both sides of
# every block-block interface carry identical values (master-block averaging).
# This is required for a conservative numerical flux across interfaces.
#
# Rank matching follows the SAME sub-domain face-overlap logic as
# copy_ghost_face! (structured_mpi.jl): for each interblock face of a block this rank
# owns, compute this rank's (rx,ry,rz) within the block, skip faces the
# sub-domain does not touch, then for each neighbor sub-rank that touches the
# neighbor face compute the (u,v) overlap and exchange only that slice. This
# makes the function correct under standard mode (N_ranks >= N_blocks, blocks
# split into 3D sub-domains) as well as multi-block mode (1 rank per block).
# =============================================================================
const _STRUCTURED_METRIC_MPI_TAG_LIMIT = 32767

function _structured_metric_interface_tags(connectivity, base_tag::Integer)
    0 <= base_tag <= _STRUCTURED_METRIC_MPI_TAG_LIMIT || throw(ArgumentError(
        "metric interface MPI tag base must be in " *
        "0:$(_STRUCTURED_METRIC_MPI_TAG_LIMIT), got $base_tag",
    ))
    interface_keys = Set{Tuple{Int,Int}}()
    for ((bid, fid), connection) in connectivity
        neighbor_bid = Int(connection.src_b)
        neighbor_fid = Int(connection.src_f)
        bid >= 0 && neighbor_bid >= 0 || throw(ArgumentError(
            "metric connectivity block ids must be nonnegative",
        ))
        1 <= fid <= 6 && 1 <= neighbor_fid <= 6 || throw(ArgumentError(
            "metric connectivity face ids must be in 1:6",
        ))
        endpoint = 6Int(bid) + Int(fid) - 1
        neighbor_endpoint = 6neighbor_bid + neighbor_fid - 1
        push!(interface_keys, (
            min(endpoint, neighbor_endpoint),
            max(endpoint, neighbor_endpoint),
        ))
    end
    ordered_keys = sort!(collect(interface_keys))
    highest_tag = base_tag + length(ordered_keys) - 1
    highest_tag <= _STRUCTURED_METRIC_MPI_TAG_LIMIT || throw(ArgumentError(
        "metric interface count $(length(ordered_keys)) exceeds the guaranteed " *
        "MPI tag range at base $base_tag",
    ))
    return Dict(
        key => Int(base_tag) + index - 1
        for (index, key) in enumerate(ordered_keys)
    )
end

function _structured_metric_gate_tolerance(raw_value, variable_name)
    value = tryparse(Float64, strip(string(raw_value)))
    value === nothing && throw(ArgumentError(
        "$variable_name must be a finite nonnegative number, got '$raw_value'",
    ))
    isfinite(value) && value >= 0 || throw(ArgumentError(
        "$variable_name must be a finite nonnegative number, got '$raw_value'",
    ))
    return value
end

@inline function _structured_metric_face_uv_counts(fid::Integer, Nx::Integer, Ny::Integer, Nz::Integer)
    if fid == 1 || fid == 2
        return Ny, Nz
    elseif fid == 3 || fid == 4
        return Nx, Nz
    else
        return Nx, Ny
    end
end

@inline function _structured_metric_source_uv(
    fid::Integer, nb_fid::Integer, jj::Integer, kk::Integer,
    src_u_len::Integer, src_v_len::Integer, transform::StructuredFaceTransform,
)
    destination = structured_face_frame(fid)
    source = structured_face_frame(nb_fid)
    map_u = transform.source_for_destination[destination.u_axis]
    map_v = transform.source_for_destination[destination.v_axis]
    source_coordinates = (0, 0, 0)
    # Build mapped coordinates without heap allocation
    su_idx = abs(map_u)
    sv_idx = abs(map_v)
    src_dim_u = source.u_axis == su_idx ? src_u_len : src_v_len
    src_dim_v = source.u_axis == sv_idx ? src_u_len : src_v_len
    coord_u = map_u < 0 ? (src_dim_u + 1 - jj) : Int(jj)
    coord_v = map_v < 0 ? (src_dim_v + 1 - kk) : Int(kk)
    source_u = source.u_axis == su_idx ? coord_u : coord_v
    source_v = source.v_axis == su_idx ? coord_u : coord_v
    return source_u, source_v
end

function pack_volume_halo!(fid, Vol, Nx, Ny, Nz, NG;
                           u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1)
    U, V = _structured_metric_face_uv_counts(fid, Nx, Ny, Nz)
    u_s = u_s < 1 ? 1 : u_s
    u_e = u_e < 1 ? U : u_e
    v_s = v_s < 1 ? 1 : v_s
    v_e = v_e < 1 ? V : v_e
    u_len = u_e - u_s + 1
    v_len = v_e - v_s + 1
    buf = zeros(Float64, u_len, v_len, NG)
    normal_cells = fid <= 2 ? Nx : (fid <= 4 ? Ny : Nz)
    n_lo = NG + 1
    n_hi = NG + max(1, normal_cells)
    for layer in 1:NG
        raw_n = isodd(fid) ? (NG + layer) : (normal_cells + NG + 1 - layer)
        n_idx = clamp(raw_n, n_lo, n_hi)
        if fid == 1 || fid == 2
            for kk in 1:v_len, jj in 1:u_len
                j = u_s + jj - 1
                k = v_s + kk - 1
                buf[jj, kk, layer] = Float64(Vol[n_idx, j + NG, k + NG])
            end
        elseif fid == 3 || fid == 4
            for kk in 1:v_len, ii in 1:u_len
                i = u_s + ii - 1
                k = v_s + kk - 1
                buf[ii, kk, layer] = Float64(Vol[i + NG, n_idx, k + NG])
            end
        else
            for jj in 1:v_len, ii in 1:u_len
                i = u_s + ii - 1
                j = v_s + jj - 1
                buf[ii, jj, layer] = Float64(Vol[i + NG, j + NG, n_idx])
            end
        end
    end
    return buf
end

function unpack_volume_halo!(fid, nb_fid, buf_recv, Vol,
                             Nx, Ny, Nz, NG;
                             transform::StructuredFaceTransform,
                             u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1)
    U, V = _structured_metric_face_uv_counts(fid, Nx, Ny, Nz)
    u_s = u_s < 1 ? 1 : u_s
    u_e = u_e < 1 ? U : u_e
    v_s = v_s < 1 ? 1 : v_s
    v_e = v_e < 1 ? V : v_e
    u_len = u_e - u_s + 1
    v_len = v_e - v_s + 1
    normal_cells = fid <= 2 ? Nx : (fid <= 4 ? Ny : Nz)
    T = eltype(Vol)
    src_u_len = size(buf_recv, 1)
    src_v_len = size(buf_recv, 2)

    for jj in 1:u_len
        u_loc = u_s + jj - 1
        for kk in 1:v_len
            v_loc = v_s + kk - 1
            source_u, source_v = _structured_metric_source_uv(
                fid, nb_fid, jj, kk, src_u_len, src_v_len, transform,
            )
            for layer in 1:NG
                n_idx = isodd(fid) ? (NG + 1 - layer) : (normal_cells + NG + layer)
                val = T(buf_recv[source_u, source_v, layer])
                if fid == 1 || fid == 2
                    Vol[n_idx, u_loc + NG, v_loc + NG] = val
                elseif fid == 3 || fid == 4
                    Vol[u_loc + NG, n_idx, v_loc + NG] = val
                else
                    Vol[u_loc + NG, v_loc + NG, n_idx] = val
                end
            end
        end
    end
    return nothing
end

function _structured_metric_interface_exchanges(
    local_blocks, array_dict, face_bc, connectivity, rank_offsets,
    Block_Nprocs, Nx_b, Ny_b, Nz_b, context::Symbol,
)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    Nblocks_total = length(Nx_b)
    if length(Ny_b) != Nblocks_total || length(Nz_b) != Nblocks_total
        error(
            "Inconsistent block metadata in metric synchronization ($context): " *
            "Nx_b=$(length(Nx_b)), Ny_b=$(length(Ny_b)), Nz_b=$(length(Nz_b))",
        )
    end
    for ((b, f), conn) in connectivity
        if !(0 <= b < Nblocks_total && 1 <= f <= 6 &&
             0 <= conn.src_b < Nblocks_total && 1 <= conn.src_f <= 6)
            error(
                "Connectivity endpoint outside block metadata in metric synchronization ($context): " *
                "($b,$f) -> ($(conn.src_b),$(conn.src_f)), Nblocks=$Nblocks_total",
            )
        end
    end

    block_layout = _structured_metric_block_layout(
        Nblocks_total, Block_Nprocs, rank_offsets,
    )
    my_exchanges = Vector{NamedTuple}()

    for bid in local_blocks
        if !haskey(array_dict, bid); continue; end

        px, py, pz = block_layout[bid]
        my_local_rank = world_rank - rank_offsets[bid + 1]
        if my_local_rank < 0 || my_local_rank >= px * py * pz; continue; end
        rx = my_local_rank ÷ (py * pz)
        ry = (my_local_rank ÷ pz) % py
        rz = my_local_rank % pz

        ngx, ngy, ngz = Nx_b[bid+1], Ny_b[bid+1], Nz_b[bid+1]
        nxp = ngx ÷ px + (rx < (ngx % px) ? 1 : 0)
        nyp = ngy ÷ py + (ry < (ngy % py) ? 1 : 0)
        nzp = ngz ÷ pz + (rz < (ngz % pz) ? 1 : 0)

        for fid in 1:6
            if !haskey(face_bc, (bid, fid)) || face_bc[(bid, fid)] != 0; continue; end
            if !_ms_subdomain_touches_face(fid, rx, ry, rz, px, py, pz); continue; end
            conn = connectivity[(bid, fid)]
            nb_bid = conn.src_b
            nb_fid = conn.src_f

            u_d_s, u_d_e, v_d_s, v_d_e, _ = _ms_face_uv_extent(
                fid, rx, ry, rz, px, py, pz, Nx_b[bid+1], Ny_b[bid+1], Nz_b[bid+1])

            npx, npy, npz = block_layout[nb_bid]
            npranks = npx * npy * npz
            for rank_s in 0:(npranks - 1)
                sx = rank_s ÷ (npy * npz)
                sy = (rank_s ÷ npz) % npy
                sz = rank_s % npz
                if !_ms_subdomain_touches_face(nb_fid, sx, sy, sz, npx, npy, npz); continue; end

                mapped_u_s, mapped_u_e, mapped_v_s, mapped_v_e = begin
                    source_ranges = (
                        _ms_nonuniform_extent(sx, npx, Nx_b[nb_bid+1]),
                        _ms_nonuniform_extent(sy, npy, Ny_b[nb_bid+1]),
                        _ms_nonuniform_extent(sz, npz, Nz_b[nb_bid+1]),
                    )
                    mapped = structured_map_face_extent(
                        structured_inverse_face_transform(conn.transform), source_ranges,
                        (Nx_b[nb_bid+1], Ny_b[nb_bid+1], Nz_b[nb_bid+1]),
                    )
                    (mapped[1][1], mapped[1][2], mapped[2][1], mapped[2][2])
                end

                u_int_s = max(u_d_s, mapped_u_s); u_int_e = min(u_d_e, mapped_u_e)
                v_int_s = max(v_d_s, mapped_v_s); v_int_e = min(v_d_e, mapped_v_e)
                if u_int_s > u_int_e || v_int_s > v_int_e; continue; end

                local_u_s = u_int_s - u_d_s + 1
                local_u_e = u_int_e - u_d_s + 1
                local_v_s = v_int_s - v_d_s + 1
                local_v_e = v_int_e - v_d_s + 1
                nb_rank_global = rank_offsets[nb_bid + 1] + rank_s

                push!(my_exchanges, (
                    bid=bid, fid=fid, conn=conn,
                    u_s=local_u_s, u_e=local_u_e, v_s=local_v_s, v_e=local_v_e,
                    nxp=nxp, nyp=nyp, nzp=nzp,
                    nb_rank=nb_rank_global, nb_bid=nb_bid, nb_fid=nb_fid,
                ))
            end
        end
    end

    sort!(my_exchanges, by = e -> (e.nb_rank, e.bid, e.fid, e.nb_bid, e.nb_fid))
    return my_exchanges
end

function sync_all_interface_volumes!(local_blocks, temp_metrics_h,
                                     face_bc, connectivity, rank_offsets,
                                     Block_Nprocs, Nx_b, Ny_b, Nz_b, NG)
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD; context=:interface_volumes)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    my_exchanges = _structured_metric_interface_exchanges(
        local_blocks, temp_metrics_h, face_bc, connectivity, rank_offsets,
        Block_Nprocs, Nx_b, Ny_b, Nz_b, :interface_volumes,
    )

    send_bufs = Vector{Array{Float64,3}}(undef, length(my_exchanges))
    recv_bufs = Vector{Array{Float64,3}}(undef, length(my_exchanges))
    tags = Vector{Int}(undef, length(my_exchanges))
    local_peer = fill(0, length(my_exchanges))
    interface_tags = _structured_metric_interface_tags(connectivity, 8500)
    for (i, ex) in enumerate(my_exchanges)
        Vol_h = temp_metrics_h[ex.bid][14]
        send_bufs[i] = pack_volume_halo!(
            ex.fid, Vol_h, ex.nxp, ex.nyp, ex.nzp, NG;
            u_s=ex.u_s, u_e=ex.u_e, v_s=ex.v_s, v_e=ex.v_e,
        )
        recv_bufs[i] = similar(send_bufs[i])
        endpoint = ex.bid * 6 + ex.fid - 1
        nb_endpoint = ex.nb_bid * 6 + ex.nb_fid - 1
        tags[i] = interface_tags[(
            min(endpoint, nb_endpoint), max(endpoint, nb_endpoint),
        )]
    end
    for (i, ex) in enumerate(my_exchanges)
        ex.nb_rank != world_rank && continue
        transform_swaps_tangents =
            (structured_face_transform_code(
                structured_inverse_face_transform(ex.conn.transform),
            ) & 1) != 0
        expected_peer_size = transform_swaps_tangents ?
            (size(recv_bufs[i], 2), size(recv_bufs[i], 1), size(recv_bufs[i], 3)) :
            size(recv_bufs[i])
        peer = findfirst(eachindex(my_exchanges)) do candidate
            other = my_exchanges[candidate]
            other.bid == ex.nb_bid && other.fid == ex.nb_fid &&
                other.nb_bid == ex.bid && other.nb_fid == ex.fid &&
                other.nb_rank == world_rank &&
                size(send_bufs[candidate]) == expected_peer_size
        end
        peer === nothing && error("Missing local volume interface peer for block=$(ex.bid) face=$(ex.fid)")
        local_peer[i] = peer
    end

    reqs = MPI.Request[]
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD; context=:interface_volumes)
    try
        for (i, ex) in enumerate(my_exchanges)
            ex.nb_rank != world_rank && push!(reqs, MPI.Irecv!(
                recv_bufs[i], MPI.COMM_WORLD; source=ex.nb_rank, tag=tags[i],
            ))
        end
        for (i, ex) in enumerate(my_exchanges)
            ex.nb_rank != world_rank && push!(reqs, MPI.Isend(
                send_bufs[i], MPI.COMM_WORLD; dest=ex.nb_rank, tag=tags[i],
            ))
        end
        isempty(reqs) || MPI.Waitall(reqs)
    catch error
        Simflow.retain_failed_transport!(
            MPI.COMM_WORLD, reqs, (send_bufs, recv_bufs), error; context=:interface_volumes,
        )
        rethrow()
    end

    unpack_error = nothing
    try
        for (i, ex) in enumerate(my_exchanges)
            Vol_h = temp_metrics_h[ex.bid][14]
            source = ex.nb_rank == world_rank ? send_bufs[local_peer[i]] : recv_bufs[i]
            transform = structured_inverse_face_transform(ex.conn.transform)
            if (structured_face_transform_code(transform) & 1) != 0 && ex.nb_rank != world_rank
                source = reshape(vec(source), size(source, 2), size(source, 1), size(source, 3))
            end
            unpack_volume_halo!(
                ex.fid, ex.nb_fid, source, Vol_h,
                ex.nxp, ex.nyp, ex.nzp, NG;
                transform=transform,
                u_s=ex.u_s, u_e=ex.u_e, v_s=ex.v_s, v_e=ex.v_e,
            )
        end
    catch error
        unpack_error = error
    end

    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        if MPI.Allreduce(unpack_error === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
            unpack_error !== nothing && throw(unpack_error)
            error("interface volume synchronization failed on another MPI rank")
        end
    elseif unpack_error !== nothing
        throw(unpack_error)
    end
    return nothing
end

function sync_interface_protection_tiers!(
    local_blocks, face_tiers_by_block,
    face_bc, connectivity, rank_offsets,
    Block_Nprocs, Nx_b, Ny_b, Nz_b,
)
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD; context=:interface_tiers)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    my_exchanges = _structured_metric_interface_exchanges(
        local_blocks, face_tiers_by_block, face_bc, connectivity, rank_offsets,
        Block_Nprocs, Nx_b, Ny_b, Nz_b, :interface_tiers,
    )
    filtered = [
        ex for ex in my_exchanges
        if haskey(face_tiers_by_block, ex.bid) && haskey(face_tiers_by_block[ex.bid], ex.fid)
    ]

    send_bufs = Vector{Matrix{Int8}}(undef, length(filtered))
    recv_bufs = Vector{Matrix{Int8}}(undef, length(filtered))
    tags = Vector{Int}(undef, length(filtered))
    local_peer = fill(0, length(filtered))
    interface_tags = _structured_metric_interface_tags(connectivity, 9500)

    for (i, ex) in enumerate(filtered)
        mat = face_tiers_by_block[ex.bid][ex.fid]
        send_bufs[i] = Int8.(mat[ex.u_s:ex.u_e, ex.v_s:ex.v_e])
        recv_bufs[i] = similar(send_bufs[i])
        endpoint = ex.bid * 6 + ex.fid - 1
        nb_endpoint = ex.nb_bid * 6 + ex.nb_fid - 1
        tags[i] = interface_tags[(
            min(endpoint, nb_endpoint), max(endpoint, nb_endpoint),
        )]
    end
    for (i, ex) in enumerate(filtered)
        ex.nb_rank != world_rank && continue
        transform_swaps_tangents =
            (structured_face_transform_code(
                structured_inverse_face_transform(ex.conn.transform),
            ) & 1) != 0
        expected_peer_size = transform_swaps_tangents ?
            (size(recv_bufs[i], 2), size(recv_bufs[i], 1)) :
            size(recv_bufs[i])
        peer = findfirst(eachindex(filtered)) do candidate
            other = filtered[candidate]
            other.bid == ex.nb_bid && other.fid == ex.nb_fid &&
                other.nb_bid == ex.bid && other.nb_fid == ex.fid &&
                other.nb_rank == world_rank &&
                size(send_bufs[candidate]) == expected_peer_size
        end
        peer === nothing && error("Missing local tier interface peer for block=$(ex.bid) face=$(ex.fid)")
        local_peer[i] = peer
    end

    reqs = MPI.Request[]
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD; context=:interface_tiers)
    try
        for (i, ex) in enumerate(filtered)
            ex.nb_rank != world_rank && push!(reqs, MPI.Irecv!(
                recv_bufs[i], MPI.COMM_WORLD; source=ex.nb_rank, tag=tags[i],
            ))
        end
        for (i, ex) in enumerate(filtered)
            ex.nb_rank != world_rank && push!(reqs, MPI.Isend(
                send_bufs[i], MPI.COMM_WORLD; dest=ex.nb_rank, tag=tags[i],
            ))
        end
        isempty(reqs) || MPI.Waitall(reqs)
    catch error
        Simflow.retain_failed_transport!(
            MPI.COMM_WORLD, reqs, (send_bufs, recv_bufs), error; context=:interface_tiers,
        )
        rethrow()
    end

    for (i, ex) in enumerate(filtered)
        mat = face_tiers_by_block[ex.bid][ex.fid]
        source = ex.nb_rank == world_rank ? send_bufs[local_peer[i]] : recv_bufs[i]
        transform = structured_inverse_face_transform(ex.conn.transform)
        if (structured_face_transform_code(transform) & 1) != 0 && ex.nb_rank != world_rank
            source = reshape(vec(source), size(source, 2), size(source, 1))
        end
        u_len = ex.u_e - ex.u_s + 1
        v_len = ex.v_e - ex.v_s + 1
        src_u_len, src_v_len = size(source)
        for kk in 1:v_len, jj in 1:u_len
            su, sv = _structured_metric_source_uv(
                ex.fid, ex.nb_fid, jj, kk, src_u_len, src_v_len, transform,
            )
            u_loc = ex.u_s + jj - 1
            v_loc = ex.v_s + kk - 1
            @inbounds mat[u_loc, v_loc] = max(mat[u_loc, v_loc], source[su, sv])
        end
    end
    return nothing
end

function sync_all_interface_metrics!(local_blocks, temp_metrics_h,
                                     face_bc, connectivity, rank_offsets,
                                     Block_Nprocs, Nx_b, Ny_b, Nz_b, NG)
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:interface_metrics)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    world_size = MPI.Comm_size(MPI.COMM_WORLD)

    if world_rank == 0
        println("Rank 0: Synchronizing interface metrics for $(length(local_blocks)) blocks...")
        flush(stdout)
    end

    my_exchanges = _structured_metric_interface_exchanges(
        local_blocks, temp_metrics_h, face_bc, connectivity, rank_offsets,
        Block_Nprocs, Nx_b, Ny_b, Nz_b, :interface_metrics,
    )

    # ─── Non-blocking 2-phase pattern ───────────────────────────────
    # PHASE 1: Post ALL Irecv first (no blocking, just registers the receive).
    # PHASE 2: Post ALL Isend after.
    # PHASE 3: Waitall.
    # PHASE 4: Unpack.
    #
    # Why this works: every rank pre-posts ALL its receives before sending
    # anything, so by the time any Isend reaches the network, the matching
    # Irecv is already waiting. No deadlock possible from ordering.
    #
    # Tag uniqueness: both ends map the same canonical endpoint pair to the
    # same compact connectivity index. Distinct logical interfaces have
    # distinct tags; MPI source matching separates their sub-rank overlaps.
    #
    # Pre-allocate buffers for each exchange.
    send_bufs = Vector{Array{Float64,3}}(undef, length(my_exchanges))
    recv_bufs = Vector{Array{Float64,3}}(undef, length(my_exchanges))
    tags = Vector{Int}(undef, length(my_exchanges))
    local_peer = fill(0, length(my_exchanges))
    interface_tags = _structured_metric_interface_tags(connectivity, 7000)
    for (i, ex) in enumerate(my_exchanges)
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk = temp_metrics_h[ex.bid]
        send_bufs[i] = pack_face_metrics!(ex.fid,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
            ex.nxp, ex.nyp, ex.nzp, NG;
            u_s=ex.u_s, u_e=ex.u_e, v_s=ex.v_s, v_e=ex.v_e)
        recv_bufs[i] = similar(send_bufs[i])
        endpoint = ex.bid*6 + ex.fid - 1
        nb_endpoint = ex.nb_bid*6 + ex.nb_fid - 1
        tags[i] = interface_tags[(
            min(endpoint, nb_endpoint), max(endpoint, nb_endpoint),
        )]
    end
    for (i, ex) in enumerate(my_exchanges)
        if ex.nb_rank != world_rank
            continue
        end
        transform_swaps_tangents =
            (structured_face_transform_code(
                structured_inverse_face_transform(ex.conn.transform),
            ) & 1) != 0
        expected_peer_size = transform_swaps_tangents ?
            (size(recv_bufs[i], 2), size(recv_bufs[i], 1),
             size(recv_bufs[i], 3)) :
            size(recv_bufs[i])
        peer = findfirst(eachindex(my_exchanges)) do candidate
            other = my_exchanges[candidate]
            other.bid == ex.nb_bid && other.fid == ex.nb_fid &&
                other.nb_bid == ex.bid && other.nb_fid == ex.fid &&
                other.nb_rank == world_rank &&
                size(send_bufs[candidate]) == expected_peer_size
        end
        if peer === nothing
            error("Missing local metric interface peer for block=$(ex.bid) face=$(ex.fid)")
        end
        local_peer[i] = peer
    end

    # PHASE 1: Post all Irecv first.
    reqs = MPI.Request[]
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:interface_metrics)
    try
    for (i, ex) in enumerate(my_exchanges)
        if ex.nb_rank != world_rank
            push!(reqs, MPI.Irecv!(recv_bufs[i], MPI.COMM_WORLD;
                                   source=ex.nb_rank, tag=tags[i]))
        end
    end
    # PHASE 2: Post all Isend after.
    for (i, ex) in enumerate(my_exchanges)
        if ex.nb_rank != world_rank
            push!(reqs, MPI.Isend(send_bufs[i], MPI.COMM_WORLD;
                                  dest=ex.nb_rank, tag=tags[i]))
        end
    end
    # PHASE 3: Wait for all.
    if !isempty(reqs)
        MPI.Waitall(reqs)
    end
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,reqs,
            (send_bufs,recv_bufs),error;context=:interface_metrics)
        rethrow()
    end

    # PHASE 4: Unpack into local metrics arrays.
    unpack_error = nothing
    try
        for (i, ex) in enumerate(my_exchanges)
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk = temp_metrics_h[ex.bid]
            source = ex.nb_rank == world_rank ? send_bufs[local_peer[i]] : recv_bufs[i]
            if (structured_face_transform_code(structured_inverse_face_transform(ex.conn.transform)) & 1) != 0 &&
               ex.nb_rank != world_rank
                source = reshape(vec(source), size(source, 2), size(source, 1), size(source, 3))
            end
            unpack_and_average_metrics!(ex.fid, ex.nb_fid, source,
                ex.bid, ex.nb_bid, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
                ex.nxp, ex.nyp, ex.nzp, NG;
                transform=structured_inverse_face_transform(ex.conn.transform),
                u_s=ex.u_s, u_e=ex.u_e, v_s=ex.v_s, v_e=ex.v_e)
        end
    catch error
        unpack_error = error
    end

    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        if MPI.Allreduce(unpack_error === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
            unpack_error !== nothing && throw(unpack_error)
            error("interface metric synchronization failed on another MPI rank")
        end
    elseif unpack_error !== nothing
        throw(unpack_error)
    end

    MPI.Barrier(MPI.COMM_WORLD)
    if world_rank == 0
        println("Rank 0: Metric synchronization complete ($(length(my_exchanges)) exchanges).")
        flush(stdout)
    end
end

# ─── Local helpers (mirror structured_face_exchange.jl extent conventions
#     / face-touch checks, kept private here to avoid cross-module coupling). ───

# 1-indexed global cell range [lo,hi] for rank r within a block of nprocs over
# nglobal cells (non-uniform: first `rem` ranks get one extra cell). Identical
# to structured_face_exchange.jl _nonuniform_extent.
@inline function _ms_nonuniform_extent(r, nprocs, nglobal)
    base = nglobal ÷ nprocs
    rem  = nglobal % nprocs
    lo   = min(r, rem) * (base + 1) + max(0, r - rem) * base + 1
    hi   = lo + (r < rem ? base : base - 1)
    return lo, hi
end

# True if sub-domain (rx,ry,rz) touches face fid. Mirrors the skip-checks in
# copy_ghost_face! (structured_mpi.jl). Faces 1/2 are ξ± (x), 3/4 are η± (y),
# 5/6 are ζ± (z).
@inline function _ms_subdomain_touches_face(fid, rx, ry, rz, px, py, pz)
    if fid == 1; return rx == 0; end
    if fid == 2; return rx == px - 1; end
    if fid == 3; return ry == 0; end
    if fid == 4; return ry == py - 1; end
    if fid == 5; return rz == 0; end
    if fid == 6; return rz == pz - 1; end
    return false
end

# Global (u,v) face extent for sub-domain (rx,ry,rz). u is the first in-plane
# axis, v the second. Returns (u_lo,u_hi,v_lo,v_hi,V_tot) where V_tot is the
# full v-length of the face (used for signed tangent mapping). Mirrors
# _get_face_uv_extents in structured_face_exchange.jl but also returns the u-total where needed.
@inline function _ms_face_uv_extent(fid, rx, ry, rz, px, py, pz, Nx_g, Ny_g, Nz_g)
    x_lo, x_hi = _ms_nonuniform_extent(rx, px, Nx_g)
    y_lo, y_hi = _ms_nonuniform_extent(ry, py, Ny_g)
    z_lo, z_hi = _ms_nonuniform_extent(rz, pz, Nz_g)
    if fid == 3 || fid == 4   # η face: u=x, v=z
        return x_lo, x_hi, z_lo, z_hi, Nz_g
    elseif fid == 5 || fid == 6  # ζ face: u=x, v=y
        return x_lo, x_hi, y_lo, y_hi, Ny_g
    else  # ξ face (1/2): u=y, v=z — interblock ξ connections are not used by
          # the butterfly topology, but handle them for completeness.
        return y_lo, y_hi, z_lo, z_hi, Nz_g
    end
end

function _structured_metric_block_layout(
    Nblocks_total, Block_Nprocs, rank_offsets,
)
    layout = Dict{Int,Tuple{Int,Int,Int}}()
    for bid in 0:Nblocks_total-1
        if Block_Nprocs !== nothing && bid + 1 <= length(Block_Nprocs)
            value = Block_Nprocs[bid + 1]
            layout[bid] = (Int(value[1]), Int(value[2]), Int(value[3]))
        elseif bid + 2 <= length(rank_offsets)
            layout[bid] = (rank_offsets[bid + 2] - rank_offsets[bid + 1], 1, 1)
        else
            layout[bid] = (1, 1, 1)
        end
    end
    return layout
end

function _structured_metric_edge_payload_source_shape(ex)
    destination = structured_face_frame(ex.fid)
    source = structured_face_frame(ex.nb_fid)
    transform = _structured_metric_connection_transform(ex.fid, ex.conn)
    u_length = ex.u_e - ex.u_s + 1
    v_length = ex.v_e - ex.v_s + 1
    mapped_u = abs(transform.source_for_destination[destination.u_axis])
    return mapped_u == source.u_axis ?
        (u_length, v_length) : (v_length, u_length)
end

function sync_all_interface_metric_edges!(
    local_blocks, metric_auxiliary, face_bc, connectivity,
    rank_offsets, Block_Nprocs, Nx_b, Ny_b, Nz_b, NG,
)
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:interface_metric_edges)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    Nblocks_total = length(Nx_b)
    length(Ny_b) == Nblocks_total && length(Nz_b) == Nblocks_total ||
        throw(DimensionMismatch("inconsistent block dimensions in SCMM edge sync"))
    block_layout = _structured_metric_block_layout(
        Nblocks_total, Block_Nprocs, rank_offsets,
    )
    exchanges = NamedTuple[]

    for bid in sort(collect(local_blocks))
        haskey(metric_auxiliary, bid) || continue
        px, py, pz = block_layout[bid]
        local_rank = world_rank - rank_offsets[bid + 1]
        0 <= local_rank < px * py * pz || continue
        rx = local_rank ÷ (py * pz)
        ry = (local_rank ÷ pz) % py
        rz = local_rank % pz
        nx_global, ny_global, nz_global =
            Nx_b[bid + 1], Ny_b[bid + 1], Nz_b[bid + 1]
        nx_local = nx_global ÷ px + (rx < nx_global % px ? 1 : 0)
        ny_local = ny_global ÷ py + (ry < ny_global % py ? 1 : 0)
        nz_local = nz_global ÷ pz + (rz < nz_global % pz ? 1 : 0)

        for fid in 1:6
            get(face_bc, (bid, fid), 1) == 0 || continue
            haskey(connectivity, (bid, fid)) || throw(ArgumentError(
                "missing connectivity for SCMM edge endpoint ($bid,$fid)",
            ))
            _ms_subdomain_touches_face(fid, rx, ry, rz, px, py, pz) || continue
            conn = connectivity[(bid, fid)]
            nb_bid, nb_fid = conn.src_b, conn.src_f
            u_d_s, u_d_e, v_d_s, v_d_e, _ = _ms_face_uv_extent(
                fid, rx, ry, rz, px, py, pz,
                nx_global, ny_global, nz_global,
            )
            npx, npy, npz = block_layout[nb_bid]
            for neighbor_local_rank in 0:npx*npy*npz-1
                sx = neighbor_local_rank ÷ (npy * npz)
                sy = (neighbor_local_rank ÷ npz) % npy
                sz = neighbor_local_rank % npz
                _ms_subdomain_touches_face(
                    nb_fid, sx, sy, sz, npx, npy, npz,
                ) || continue
                u_s_s, u_s_e, v_s_s, v_s_e, v_total_source =
                    _ms_face_uv_extent(
                        nb_fid, sx, sy, sz, npx, npy, npz,
                        Nx_b[nb_bid + 1], Ny_b[nb_bid + 1], Nz_b[nb_bid + 1],
                    )
                mapped_u_s, mapped_u_e, mapped_v_s, mapped_v_e =
                    begin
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
                u_start, u_end = max(u_d_s, mapped_u_s), min(u_d_e, mapped_u_e)
                v_start, v_end = max(v_d_s, mapped_v_s), min(v_d_e, mapped_v_e)
                u_start <= u_end && v_start <= v_end || continue
                push!(exchanges, (
                    bid=bid, fid=fid, conn=conn,
                    nb_bid=nb_bid, nb_fid=nb_fid,
                    nb_rank=rank_offsets[nb_bid + 1] + neighbor_local_rank,
                    u_s=u_start-u_d_s+1, u_e=u_end-u_d_s+1,
                    v_s=v_start-v_d_s+1, v_e=v_end-v_d_s+1,
                    nx=nx_local, ny=ny_local, nz=nz_local,
                ))
            end
        end
    end
    sort!(exchanges, by=ex ->
        (ex.nb_rank, ex.bid, ex.fid, ex.nb_bid, ex.nb_fid,
         ex.u_s, ex.v_s))

    send_buffers = Vector{Any}(undef, length(exchanges))
    recv_buffers = Vector{Any}(undef, length(exchanges))
    tags = Vector{Int}(undef, length(exchanges))
    local_peer = zeros(Int, length(exchanges))
    interface_tags = _structured_metric_interface_tags(connectivity, 9000)
    for (index, ex) in enumerate(exchanges)
        auxiliary = metric_auxiliary[ex.bid]
        coordinates, workspace = auxiliary[1], auxiliary[2]
        payload = pack_scmm_face_edge_payload(
            workspace, coordinates, ex.fid, ex.nx, ex.ny, ex.nz, NG;
            u_s=ex.u_s, u_e=ex.u_e, v_s=ex.v_s, v_e=ex.v_e,
        )
        send_buffers[index] = scmm_face_edge_payload_vector(payload)
        recv_buffers[index] = similar(send_buffers[index])
        endpoint = ex.bid * 6 + ex.fid - 1
        neighbor_endpoint = ex.nb_bid * 6 + ex.nb_fid - 1
        tags[index] = interface_tags[(
            min(endpoint, neighbor_endpoint),
            max(endpoint, neighbor_endpoint),
        )]
    end
    for (index, ex) in enumerate(exchanges)
        ex.nb_rank == world_rank || continue
        peer = findfirst(eachindex(exchanges)) do candidate
            other = exchanges[candidate]
            other.bid == ex.nb_bid && other.fid == ex.nb_fid &&
                other.nb_bid == ex.bid && other.nb_fid == ex.fid &&
                other.nb_rank == world_rank &&
                length(send_buffers[candidate]) == length(recv_buffers[index])
        end
        peer === nothing && error(
            "missing local SCMM edge peer for block=$(ex.bid) face=$(ex.fid)",
        )
        local_peer[index] = peer
    end

    requests = MPI.Request[]
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:interface_metric_edges)
    try
    for (index, ex) in enumerate(exchanges)
        ex.nb_rank == world_rank && continue
        push!(requests, MPI.Irecv!(
            recv_buffers[index], MPI.COMM_WORLD;
            source=ex.nb_rank, tag=tags[index],
        ))
    end
    for (index, ex) in enumerate(exchanges)
        ex.nb_rank == world_rank && continue
        push!(requests, MPI.Isend(
            send_buffers[index], MPI.COMM_WORLD;
            dest=ex.nb_rank, tag=tags[index],
        ))
    end
    isempty(requests) || MPI.Waitall(requests)
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
            (send_buffers,recv_buffers),error;context=:interface_metric_edges)
        rethrow()
    end

    unpack_error = nothing
    try
        for (index, ex) in enumerate(exchanges)
            source_key = (ex.nb_bid, ex.nb_fid)
            destination_key = (ex.bid, ex.fid)
            isless(source_key, destination_key) || continue
            values = ex.nb_rank == world_rank ?
                send_buffers[local_peer[index]] : recv_buffers[index]
            source_u, source_v = _structured_metric_edge_payload_source_shape(ex)
            payload = scmm_face_edge_payload_from_vector(
                values, source_u, source_v,
            )
            coordinates, workspace = metric_auxiliary[ex.bid][1:2]
            unpack_canonical_scmm_face_edges!(
                workspace, coordinates, payload, ex.fid, ex.conn,
                ex.nx, ex.ny, ex.nz, NG;
                u_s=ex.u_s, u_e=ex.u_e, v_s=ex.v_s, v_e=ex.v_e,
            )
        end
    catch error
        unpack_error = error
    end
    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        if MPI.Allreduce(unpack_error === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
            unpack_error !== nothing && throw(unpack_error)
            error("canonical SCMM interface-edge synchronization failed on another MPI rank")
        end
    elseif unpack_error !== nothing
        throw(unpack_error)
    end
    MPI.Barrier(MPI.COMM_WORLD)
    world_rank == 0 && println(
        "Rank 0: Canonical SCMM interface-edge synchronization complete.",
    )
    return nothing
end

@inline function _structured_metric_face_arrays(values)
    offset = if length(values) == 14
        1
    elseif length(values) == 12
        0
    else
        throw(DimensionMismatch(
            "expected 12 metric arrays, optionally preceded by cache path and " *
            "followed by volume; got tuple length $(length(values))",
        ))
    end
    return ntuple(index -> values[offset + index], 12)
end

function _structured_metric_buffer_residual(
    local_buffer, source_buffer, fid::Int, neighbor_fid::Int;
    transform::StructuredFaceTransform,
)
    local_u, local_v = size(local_buffer, 1), size(local_buffer, 2)
    destination = structured_face_frame(fid)
    source = structured_face_frame(neighbor_fid)
    flip_normal = -structured_face_side_sign(fid) *
        structured_face_side_sign(neighbor_fid)
    max_absolute = 0.0
    max_relative = 0.0

    for local_v_index in 1:local_v, local_u_index in 1:local_u
        source_u, source_v = begin
            map_u = transform.source_for_destination[destination.u_axis]
            map_v = transform.source_for_destination[destination.v_axis]
            source_coordinates = zeros(Int, 3)
            source_dimensions = zeros(Int, 3)
            source_dimensions[source.u_axis] = size(source_buffer, 1)
            source_dimensions[source.v_axis] = size(source_buffer, 2)
            source_coordinates[abs(map_u)] = map_u < 0 ?
                source_dimensions[abs(map_u)] + 1 - local_u_index :
                local_u_index
            source_coordinates[abs(map_v)] = map_v < 0 ?
                source_dimensions[abs(map_v)] + 1 - local_v_index :
                local_v_index
            (
                source_coordinates[source.u_axis],
                source_coordinates[source.v_axis],
            )
        end
        1 <= source_u <= size(source_buffer, 1) &&
            1 <= source_v <= size(source_buffer, 2) ||
            throw(BoundsError(
                source_buffer,
                (source_u, source_v, 1),
            ))

        local_area = local_buffer[local_u_index, local_v_index, 1]
        source_area = source_buffer[source_u, source_v, 1]
        local_vector = ntuple(
            component -> local_area *
                local_buffer[local_u_index, local_v_index, component + 1],
            3,
        )
        source_vector = ntuple(
            component -> flip_normal * source_area *
                source_buffer[source_u, source_v, component + 1],
            3,
        )
        absolute = sqrt(sum(
            (local_vector[component] - source_vector[component])^2
            for component in 1:3
        ))
        local_norm = sqrt(sum(value^2 for value in local_vector))
        source_norm = sqrt(sum(value^2 for value in source_vector))
        scale = max(local_norm, source_norm, eps(Float64))
        max_absolute = max(max_absolute, absolute)
        max_relative = max(max_relative, absolute / scale)
    end
    return max_absolute, max_relative
end

function structured_interblock_metric_residuals(
    temp_metrics_h, blocks, face_bc, connectivity,
    rank_offsets, Block_Nprocs, Nx_b, Ny_b, Nz_b, NG,
)
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:interblock_metric_residuals)
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    Nblocks_total = length(Nx_b)
    length(Ny_b) == Nblocks_total && length(Nz_b) == Nblocks_total ||
        throw(DimensionMismatch(
            "inconsistent block dimensions in shared-face metric gate",
        ))
    block_layout = _structured_metric_block_layout(
        Nblocks_total, Block_Nprocs, rank_offsets,
    )
    exchanges = NamedTuple[]

    for bid in sort(collect(keys(temp_metrics_h)))
        haskey(blocks, bid) || continue
        px, py, pz = block_layout[bid]
        local_rank = world_rank - rank_offsets[bid + 1]
        0 <= local_rank < px * py * pz || continue
        rx = local_rank ÷ (py * pz)
        ry = (local_rank ÷ pz) % py
        rz = local_rank % pz
        nx_global, ny_global, nz_global =
            Nx_b[bid + 1], Ny_b[bid + 1], Nz_b[bid + 1]
        nx_local = nx_global ÷ px + (rx < nx_global % px ? 1 : 0)
        ny_local = ny_global ÷ py + (ry < ny_global % py ? 1 : 0)
        nz_local = nz_global ÷ pz + (rz < nz_global % pz ? 1 : 0)

        for fid in 1:6
            get(face_bc, (bid, fid), nothing) == BC_INTERBLOCK ||
                continue
            _ms_subdomain_touches_face(fid, rx, ry, rz, px, py, pz) ||
                continue
            haskey(connectivity, (bid, fid)) || throw(ArgumentError(
                "missing connectivity for shared-face metric endpoint ($bid,$fid)",
            ))
            conn = connectivity[(bid, fid)]
            neighbor_bid, neighbor_fid = conn.src_b, conn.src_f
            u_d_s, u_d_e, v_d_s, v_d_e, _ = _ms_face_uv_extent(
                fid, rx, ry, rz, px, py, pz,
                nx_global, ny_global, nz_global,
            )
            npx, npy, npz = block_layout[neighbor_bid]
            for neighbor_local_rank in 0:npx*npy*npz-1
                sx = neighbor_local_rank ÷ (npy * npz)
                sy = (neighbor_local_rank ÷ npz) % npy
                sz = neighbor_local_rank % npz
                _ms_subdomain_touches_face(
                    neighbor_fid, sx, sy, sz, npx, npy, npz,
                ) || continue
                u_s_s, u_s_e, v_s_s, v_s_e, v_total_source =
                    _ms_face_uv_extent(
                        neighbor_fid, sx, sy, sz, npx, npy, npz,
                        Nx_b[neighbor_bid + 1], Ny_b[neighbor_bid + 1],
                        Nz_b[neighbor_bid + 1],
                    )
                mapped_u_s, mapped_u_e, mapped_v_s, mapped_v_e =
                    begin
                        source_ranges = (
                            _ms_nonuniform_extent(
                                sx, npx, Nx_b[neighbor_bid + 1],
                            ),
                            _ms_nonuniform_extent(
                                sy, npy, Ny_b[neighbor_bid + 1],
                            ),
                            _ms_nonuniform_extent(
                                sz, npz, Nz_b[neighbor_bid + 1],
                            ),
                        )
                        mapped = structured_map_face_extent(
                            structured_inverse_face_transform(conn.transform),
                            source_ranges,
                            (
                                Nx_b[neighbor_bid + 1],
                                Ny_b[neighbor_bid + 1],
                                Nz_b[neighbor_bid + 1],
                            ),
                        )
                        (
                            mapped[1][1], mapped[1][2],
                            mapped[2][1], mapped[2][2],
                        )
                    end
                u_start, u_end = max(u_d_s, mapped_u_s), min(u_d_e, mapped_u_e)
                v_start, v_end = max(v_d_s, mapped_v_s), min(v_d_e, mapped_v_e)
                u_start <= u_end && v_start <= v_end || continue
                push!(exchanges, (
                    bid=bid, fid=fid, conn=conn,
                    neighbor_bid=neighbor_bid, neighbor_fid=neighbor_fid,
                    neighbor_rank=rank_offsets[neighbor_bid + 1] +
                        neighbor_local_rank,
                    u_s=u_start-u_d_s+1, u_e=u_end-u_d_s+1,
                    v_s=v_start-v_d_s+1, v_e=v_end-v_d_s+1,
                    nx=nx_local, ny=ny_local, nz=nz_local,
                ))
            end
        end
    end
    sort!(exchanges, by=exchange -> (
        exchange.neighbor_rank, exchange.bid, exchange.fid,
        exchange.neighbor_bid, exchange.neighbor_fid,
        exchange.u_s, exchange.v_s,
    ))

    send_buffers = Vector{Any}(undef, length(exchanges))
    recv_buffers = Vector{Any}(undef, length(exchanges))
    tags = Vector{Int}(undef, length(exchanges))
    local_peer = zeros(Int, length(exchanges))
    interface_tags = _structured_metric_interface_tags(connectivity, 10000)
    for (index, exchange) in enumerate(exchanges)
        arrays = _structured_metric_face_arrays(temp_metrics_h[exchange.bid])
        send_buffers[index] = pack_face_metrics!(
            exchange.fid, arrays...,
            exchange.nx, exchange.ny, exchange.nz, NG;
            u_s=exchange.u_s, u_e=exchange.u_e,
            v_s=exchange.v_s, v_e=exchange.v_e,
        )
        recv_buffers[index] = similar(send_buffers[index])
        endpoint = exchange.bid * 6 + exchange.fid - 1
        neighbor_endpoint =
            exchange.neighbor_bid * 6 + exchange.neighbor_fid - 1
        tags[index] = interface_tags[(
            min(endpoint, neighbor_endpoint),
            max(endpoint, neighbor_endpoint),
        )]
    end
    for (index, exchange) in enumerate(exchanges)
        exchange.neighbor_rank == world_rank || continue
        peer = findfirst(eachindex(exchanges)) do candidate
            other = exchanges[candidate]
            other.bid == exchange.neighbor_bid &&
                other.fid == exchange.neighbor_fid &&
                other.neighbor_bid == exchange.bid &&
                other.neighbor_fid == exchange.fid &&
                other.neighbor_rank == world_rank &&
                length(send_buffers[candidate]) == length(recv_buffers[index])
        end
        peer === nothing && error(
            "missing local shared-face metric peer for " *
            "block=$(exchange.bid) face=$(exchange.fid)",
        )
        local_peer[index] = peer
    end

    requests = MPI.Request[]
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;context=:interblock_metric_residuals)
    try
    for (index, exchange) in enumerate(exchanges)
        exchange.neighbor_rank == world_rank && continue
        push!(requests, MPI.Irecv!(
            recv_buffers[index], MPI.COMM_WORLD;
            source=exchange.neighbor_rank, tag=tags[index],
        ))
    end
    for (index, exchange) in enumerate(exchanges)
        exchange.neighbor_rank == world_rank && continue
        push!(requests, MPI.Isend(
            send_buffers[index], MPI.COMM_WORLD;
            dest=exchange.neighbor_rank, tag=tags[index],
        ))
    end
    isempty(requests) || MPI.Waitall(requests)
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
            (send_buffers,recv_buffers),error;context=:interblock_metric_residuals)
        rethrow()
    end

    max_absolute = 0.0
    max_relative = 0.0
    for (index, exchange) in enumerate(exchanges)
        source = exchange.neighbor_rank == world_rank ?
            send_buffers[local_peer[index]] : recv_buffers[index]
        transform = structured_inverse_face_transform(exchange.conn.transform)
        if (structured_face_transform_code(transform) & 1) != 0 &&
           exchange.neighbor_rank != world_rank
            source = reshape(
                vec(source), size(source, 2), size(source, 1), size(source, 3),
            )
        end
        absolute, relative = _structured_metric_buffer_residual(
            send_buffers[index], source,
            exchange.fid, exchange.neighbor_fid;
            transform=transform,
        )
        max_absolute = max(max_absolute, absolute)
        max_relative = max(max_relative, relative)
    end
    return max_absolute, max_relative
end

function structured_rank_metric_residuals(
    temp_metrics_h, blocks, block_comms, Block_Nprocs, NG; face_bc=nothing,
)
    max_absolute = 0.0
    max_relative = 0.0
    for bid in sort(collect(keys(temp_metrics_h)))
        block = blocks[bid]
        layout = Block_Nprocs[bid + 1]
        all(layout .== 1) && continue
        communicator = block_comms[bid]
        Simflow.assert_transport_communicator_reusable!(communicator;context=:rank_metric_residuals)
        arrays = _structured_metric_face_arrays(temp_metrics_h[bid])
        periodic_faces = _structured_block_periodic_faces(face_bc, bid)
        for direction in 1:3
            layout[direction] <= 1 && continue
            low_face = 2direction - 1
            high_face = 2direction
            low_buffer = pack_face_metrics!(
                low_face, arrays..., block.Nx, block.Ny, block.Nz, NG,
            )
            high_buffer = pack_face_metrics!(
                high_face, arrays..., block.Nx, block.Ny, block.Nz, NG,
            )
            source_rank, destination_rank =
                _structured_masked_cart_shift(communicator, direction - 1, 1, periodic_faces)
            reverse_source, reverse_destination =
                _structured_masked_cart_shift(communicator, direction - 1, -1, periodic_faces)
            from_low = similar(high_buffer)
            from_high = similar(low_buffer)
            try
            MPI.Sendrecv!(
                high_buffer, from_low, communicator;
                dest=destination_rank, source=source_rank,
            )
            MPI.Sendrecv!(
                low_buffer, from_high, communicator;
                dest=reverse_destination, source=reverse_source,
            )
            catch error
                Simflow.retain_failed_transport!(communicator,nothing,
                    (low_buffer,high_buffer,from_low,from_high),error;
                    context=:rank_metric_residuals)
                rethrow()
            end
            if source_rank != MPI.PROC_NULL
                absolute, relative = _structured_metric_buffer_residual(
                    low_buffer, from_low, low_face, high_face;
                    transform=structured_face_transform(high_face, low_face),
                )
                max_absolute = max(max_absolute, absolute)
                max_relative = max(max_relative, relative)
            end
            if reverse_source != MPI.PROC_NULL
                absolute, relative = _structured_metric_buffer_residual(
                    high_buffer, from_high, high_face, low_face;
                    transform=structured_face_transform(low_face, high_face),
                )
                max_absolute = max(max_absolute, absolute)
                max_relative = max(max_relative, relative)
            end
        end
    end
    return max_absolute, max_relative
end

function structured_shared_face_metric_residuals(
    temp_metrics_h, blocks, block_comms, face_bc, connectivity,
    rank_offsets, Block_Nprocs, Nx_b, Ny_b, Nz_b, NG,
)
    interblock_absolute, interblock_relative =
        structured_interblock_metric_residuals(
            temp_metrics_h, blocks, face_bc, connectivity,
            rank_offsets, Block_Nprocs, Nx_b, Ny_b, Nz_b, NG,
        )
    rank_absolute, rank_relative = structured_rank_metric_residuals(
        temp_metrics_h, blocks, block_comms, Block_Nprocs, NG; face_bc,
    )
    local_absolute = max(interblock_absolute, rank_absolute)
    local_relative = max(interblock_relative, rank_relative)
    return (
        MPI.Allreduce(local_absolute, MPI.MAX, MPI.COMM_WORLD),
        MPI.Allreduce(local_relative, MPI.MAX, MPI.COMM_WORLD),
    )
end

# =============================================================================
# END FOLDED METRICS SYNC
# =============================================================================
