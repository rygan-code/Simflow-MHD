# Observe existing face-halo transport; never create completion with a new wait.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

# Exchange staggered magnetic face halos across ranks and blocks.

@inline function ct_interface_halo_buffer_length(u_len::Integer, v_len::Integer)
    nuface = (u_len + 1)*NG*v_len
    nvface = u_len*NG*(v_len + 1)
    # The first six component families are tangential face-B ghost slabs.
    # Normal face-B has one additional staggered scalar family: its normal
    # face range contains the shared interface sheet plus one extra active
    # face, so it cannot use either cell-like family above.
    nnormal = u_len*NG*v_len
    return 3 * (nuface + nvface) + nnormal
end

@inline function _ct_interface_source_layers(fid, ncell)
    return isodd(fid) ? (NG+1:2NG) : (ncell+1:ncell+NG)
end

@inline function _ct_interface_source_normal_face_layers(fid, ncell)
    # Normal face fields contain the canonical interface sheet at the first
    # active index.  Ghost layers therefore start one face later than the
    # cell-like/tangential source slabs.
    return isodd(fid) ? (NG+2:2NG+1) : (ncell+1:ncell+NG)
end

@inline function _ct_interface_destination_normal_face_layers(fid, ncell)
    return isodd(fid) ? (1:NG) : (ncell+NG+2:ncell+2NG+1)
end

function _ct_pack_interface_normal_face!(b, ex, normal_layers)
    if ex.fid == 1 || ex.fid == 2
        raw = Array(@view b.Bx_face[
            normal_layers, ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG,
        ])
        return permutedims(raw, (2, 1, 3))
    elseif ex.fid == 3 || ex.fid == 4
        return Array(@view b.By_face[
            ex.u_s+NG:ex.u_e+NG, normal_layers, ex.v_s+NG:ex.v_e+NG,
        ])
    else
        raw = Array(@view b.Bz_face[
            ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG, normal_layers,
        ])
        return permutedims(raw, (1, 3, 2))
    end
end

function _ct_constrain_interface_face_components(
    components, face_flux, area, normal_x, normal_y, normal_z,
)
    corrected = ct_constrain_face_flux.(
        components[1], components[2], components[3],
        area, normal_x, normal_y, normal_z, face_flux,
    )
    return ntuple(3) do component
        getindex.(corrected, component)
    end
end

const _CT_FACE_HALO_METRIC_CACHE = Dict{UInt, Tuple{WeakRef, Dict{Any, Any}}}()

function _ct_face_halo_metric_bucket(owner)
    oid = objectid(owner)
    entry = get(_CT_FACE_HALO_METRIC_CACHE, oid, nothing)
    if entry !== nothing && entry[1].value === owner
        return entry[2]
    end
    if length(_CT_FACE_HALO_METRIC_CACHE) > 64
        filter!(kv -> kv.second[1].value !== nothing, _CT_FACE_HALO_METRIC_CACHE)
    end
    bucket = Dict{Any, Any}()
    _CT_FACE_HALO_METRIC_CACHE[oid] = (WeakRef(owner), bucket)
    return bucket
end

function _ct_cached_cell_b_metrics(b, i_lo, i_hi, j_lo, j_hi, k_lo, k_hi)
    build() = (
        Array(@view b.Areai[i_lo:i_hi+1, j_lo:j_hi, k_lo:k_hi]),
        Array(@view b.nxi[i_lo:i_hi+1, j_lo:j_hi, k_lo:k_hi]),
        Array(@view b.nyi[i_lo:i_hi+1, j_lo:j_hi, k_lo:k_hi]),
        Array(@view b.nzi[i_lo:i_hi+1, j_lo:j_hi, k_lo:k_hi]),
        Array(@view b.Areaj[i_lo:i_hi, j_lo:j_hi+1, k_lo:k_hi]),
        Array(@view b.nxj[i_lo:i_hi, j_lo:j_hi+1, k_lo:k_hi]),
        Array(@view b.nyj[i_lo:i_hi, j_lo:j_hi+1, k_lo:k_hi]),
        Array(@view b.nzj[i_lo:i_hi, j_lo:j_hi+1, k_lo:k_hi]),
        Array(@view b.Areak[i_lo:i_hi, j_lo:j_hi, k_lo:k_hi+1]),
        Array(@view b.nxk[i_lo:i_hi, j_lo:j_hi, k_lo:k_hi+1]),
        Array(@view b.nyk[i_lo:i_hi, j_lo:j_hi, k_lo:k_hi+1]),
        Array(@view b.nzk[i_lo:i_hi, j_lo:j_hi, k_lo:k_hi+1]),
    )
    (b.Areai isa Array || !ismutable(b.Areai)) && return build()
    bucket = _ct_face_halo_metric_bucket(b.Areai)
    return get!(bucket, (:cell_b_metrics, i_lo, i_hi, j_lo, j_hi, k_lo, k_hi)) do
        build()
    end
end

function _ct_cached_constrain_metrics(owner, key, a_v, nx_v, ny_v, nz_v, perm=nothing)
    build() = perm === nothing ?
        (Array(a_v), Array(nx_v), Array(ny_v), Array(nz_v)) :
        (permutedims(Array(a_v), perm), permutedims(Array(nx_v), perm),
         permutedims(Array(ny_v), perm), permutedims(Array(nz_v), perm))
    (owner isa Array || !ismutable(owner)) && return build()
    bucket = _ct_face_halo_metric_bucket(owner)
    return get!(bucket, key) do
        build()
    end
end

function _ct_interface_perturbation_cell_b(b, i_range, j_range, k_range)
    i_lo, i_hi = first(i_range), last(i_range)
    j_lo, j_hi = first(j_range), last(j_range)
    k_lo, k_hi = first(k_range), last(k_range)
    bx_face = Array(@view b.Bx_face[i_lo:i_hi+1, j_lo:j_hi, k_lo:k_hi])
    by_face = Array(@view b.By_face[i_lo:i_hi, j_lo:j_hi+1, k_lo:k_hi])
    bz_face = Array(@view b.Bz_face[i_lo:i_hi, j_lo:j_hi, k_lo:k_hi+1])
    ai, nxi, nyi, nzi, aj, nxj, nyj, nzj, ak, nxk, nyk, nzk =
        _ct_cached_cell_b_metrics(b, i_lo, i_hi, j_lo, j_hi, k_lo, k_hi)
    ni, nj, nk = length(i_range), length(j_range), length(k_range)
    bx = Array{FT}(undef, ni, nj, nk)
    by = Array{FT}(undef, ni, nj, nk)
    bz = Array{FT}(undef, ni, nj, nk)
    @inbounds for k in 1:nk, j in 1:nj, i in 1:ni
        field = ct_recover_cell_b_lsq2_at(
            bx_face, by_face, bz_face,
            ai, nxi, nyi, nzi,
            aj, nxj, nyj, nzj,
            ak, nxk, nyk, nzk,
            i, j, k,
        )
        bx[i, j, k] = field[1]
        by[i, j, k] = field[2]
        bz[i, j, k] = field[3]
    end
    return (bx, by, bz)
end

function ct_pack_interface_halo!(buffer, b, ex::CTInterfaceExchange)
    normal_layers = ex.fid <= 2 ?
        _ct_interface_source_layers(ex.fid, b.Nx) :
        ex.fid <= 4 ? _ct_interface_source_layers(ex.fid, b.Ny) :
        _ct_interface_source_layers(ex.fid, b.Nz)
    if ex.fid == 1 || ex.fid == 2
        i_face = normal_layers
        j_face = ex.u_s+NG:ex.u_e+NG+1
        k_face = ex.v_s+NG:ex.v_e+NG+1
        cell_b = _ct_interface_perturbation_cell_b(
            b, i_face, (first(j_face)-1):last(j_face), (first(k_face)-1):last(k_face),
        )
        u_components = ntuple(3) do component
            field = cell_b[component]
            raw = FT(0.5) .* (
                @view(field[:, 1:end-1, 2:end-1]) .+
                @view(field[:, 2:end, 2:end-1])
            )
            permutedims(raw, (2, 1, 3))
        end
        v_components = ntuple(3) do component
            field = cell_b[component]
            raw = FT(0.5) .* (
                @view(field[:, 2:end-1, 1:end-1]) .+
                @view(field[:, 2:end-1, 2:end])
            )
            permutedims(raw, (2, 1, 3))
        end
        u_area, u_nx, u_ny, u_nz = _ct_cached_constrain_metrics(
            b.Areai, (:pack_u12, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(i_face), last(i_face)),
            @view(b.Areaj[i_face, j_face, first(k_face):last(k_face)-1]),
            @view(b.nxj[i_face, j_face, first(k_face):last(k_face)-1]),
            @view(b.nyj[i_face, j_face, first(k_face):last(k_face)-1]),
            @view(b.nzj[i_face, j_face, first(k_face):last(k_face)-1]),
            (2, 1, 3),
        )
        u_components = _ct_constrain_interface_face_components(
            u_components,
            permutedims(Array(@view b.By_face[
                i_face, j_face, first(k_face):last(k_face)-1,
            ]), (2, 1, 3)),
            u_area, u_nx, u_ny, u_nz,
        )
        v_area, v_nx, v_ny, v_nz = _ct_cached_constrain_metrics(
            b.Areai, (:pack_v12, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(i_face), last(i_face)),
            @view(b.Areak[i_face, first(j_face):last(j_face)-1, k_face]),
            @view(b.nxk[i_face, first(j_face):last(j_face)-1, k_face]),
            @view(b.nyk[i_face, first(j_face):last(j_face)-1, k_face]),
            @view(b.nzk[i_face, first(j_face):last(j_face)-1, k_face]),
            (2, 1, 3),
        )
        v_components = _ct_constrain_interface_face_components(
            v_components,
            permutedims(Array(@view b.Bz_face[
                i_face, first(j_face):last(j_face)-1, k_face,
            ]), (2, 1, 3)),
            v_area, v_nx, v_ny, v_nz,
        )
    elseif ex.fid == 3 || ex.fid == 4
        i_face = ex.u_s+NG:ex.u_e+NG+1
        k_face = ex.v_s+NG:ex.v_e+NG+1
        cell_b = _ct_interface_perturbation_cell_b(
            b, (first(i_face)-1):last(i_face), normal_layers, (first(k_face)-1):last(k_face),
        )
        u_components = ntuple(3) do component
            field = cell_b[component]
            FT(0.5) .* (
                @view(field[1:end-1, :, 2:end-1]) .+
                @view(field[2:end, :, 2:end-1])
            )
        end
        v_components = ntuple(3) do component
            field = cell_b[component]
            FT(0.5) .* (
                @view(field[2:end-1, :, 1:end-1]) .+
                @view(field[2:end-1, :, 2:end])
            )
        end
        u_area, u_nx, u_ny, u_nz = _ct_cached_constrain_metrics(
            b.Areai, (:pack_u34, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(normal_layers), last(normal_layers)),
            @view(b.Areai[i_face, normal_layers, first(k_face):last(k_face)-1]),
            @view(b.nxi[i_face, normal_layers, first(k_face):last(k_face)-1]),
            @view(b.nyi[i_face, normal_layers, first(k_face):last(k_face)-1]),
            @view(b.nzi[i_face, normal_layers, first(k_face):last(k_face)-1]),
        )
        u_components = _ct_constrain_interface_face_components(
            u_components,
            Array(@view b.Bx_face[
                i_face, normal_layers, first(k_face):last(k_face)-1,
            ]),
            u_area, u_nx, u_ny, u_nz,
        )
        v_area, v_nx, v_ny, v_nz = _ct_cached_constrain_metrics(
            b.Areai, (:pack_v34, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(normal_layers), last(normal_layers)),
            @view(b.Areak[first(i_face):last(i_face)-1, normal_layers, k_face]),
            @view(b.nxk[first(i_face):last(i_face)-1, normal_layers, k_face]),
            @view(b.nyk[first(i_face):last(i_face)-1, normal_layers, k_face]),
            @view(b.nzk[first(i_face):last(i_face)-1, normal_layers, k_face]),
        )
        v_components = _ct_constrain_interface_face_components(
            v_components,
            Array(@view b.Bz_face[
                first(i_face):last(i_face)-1, normal_layers, k_face,
            ]),
            v_area, v_nx, v_ny, v_nz,
        )
    else
        i_face = ex.u_s+NG:ex.u_e+NG+1
        j_face = ex.v_s+NG:ex.v_e+NG+1
        cell_b = _ct_interface_perturbation_cell_b(
            b, (first(i_face)-1):last(i_face), (first(j_face)-1):last(j_face), normal_layers,
        )
        u_components = ntuple(3) do component
            field = cell_b[component]
            raw = FT(0.5) .* (
                @view(field[1:end-1, 2:end-1, :]) .+
                @view(field[2:end, 2:end-1, :])
            )
            permutedims(raw, (1, 3, 2))
        end
        v_components = ntuple(3) do component
            field = cell_b[component]
            raw = FT(0.5) .* (
                @view(field[2:end-1, 1:end-1, :]) .+
                @view(field[2:end-1, 2:end, :])
            )
            permutedims(raw, (1, 3, 2))
        end
        u_area, u_nx, u_ny, u_nz = _ct_cached_constrain_metrics(
            b.Areai, (:pack_u56, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(normal_layers), last(normal_layers)),
            @view(b.Areai[i_face, first(j_face):last(j_face)-1, normal_layers]),
            @view(b.nxi[i_face, first(j_face):last(j_face)-1, normal_layers]),
            @view(b.nyi[i_face, first(j_face):last(j_face)-1, normal_layers]),
            @view(b.nzi[i_face, first(j_face):last(j_face)-1, normal_layers]),
            (1, 3, 2),
        )
        u_components = _ct_constrain_interface_face_components(
            u_components,
            permutedims(Array(@view b.Bx_face[
                i_face, first(j_face):last(j_face)-1, normal_layers,
            ]), (1, 3, 2)),
            u_area, u_nx, u_ny, u_nz,
        )
        v_area, v_nx, v_ny, v_nz = _ct_cached_constrain_metrics(
            b.Areai, (:pack_v56, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(normal_layers), last(normal_layers)),
            @view(b.Areaj[first(i_face):last(i_face)-1, j_face, normal_layers]),
            @view(b.nxj[first(i_face):last(i_face)-1, j_face, normal_layers]),
            @view(b.nyj[first(i_face):last(i_face)-1, j_face, normal_layers]),
            @view(b.nzj[first(i_face):last(i_face)-1, j_face, normal_layers]),
            (1, 3, 2),
        )
        v_components = _ct_constrain_interface_face_components(
            v_components,
            permutedims(Array(@view b.By_face[
                first(i_face):last(i_face)-1, j_face, normal_layers,
            ]), (1, 3, 2)),
            v_area, v_nx, v_ny, v_nz,
        )
    end

    offset = 0
    for values in (u_components..., v_components...)
        copyto!(buffer, offset + 1, vec(values), 1, length(values))
        offset += length(values)
    end
    normal_ncell = ex.fid <= 2 ? b.Nx : ex.fid <= 4 ? b.Ny : b.Nz
    normal_layers = _ct_interface_source_normal_face_layers(ex.fid, normal_ncell)
    normal_values = _ct_pack_interface_normal_face!(b, ex, normal_layers)
    copyto!(buffer, offset + 1, vec(normal_values), 1, length(normal_values))
    return buffer
end

@inline function _ct_interface_destination_layers(fid, ncell)
    return isodd(fid) ? (1:NG) : (ncell+NG+1:ncell+2NG)
end

function ct_unpack_interface_halo!(b, ex::CTInterfaceExchange, buffer)
    u_len = ex.u_e - ex.u_s + 1
    v_len = ex.v_e - ex.v_s + 1
    source_u_len, source_v_len = if (structured_face_transform_code(structured_inverse_face_transform(ex.transform)) & 1) != 0
        (v_len, u_len)
    else
        (u_len, v_len)
    end
    nuface = (source_u_len + 1)*NG*source_v_len
    nvface = source_u_len*NG*(source_v_len + 1)
    u_sources = ntuple(3) do component
        offset = (component - 1) * nuface
        reshape(
            @view(buffer[offset+1:offset+nuface]), source_u_len + 1, NG, source_v_len,
        )
    end
    v_base = 3nuface
    v_sources = ntuple(3) do component
        offset = v_base + (component - 1) * nvface
        reshape(
            @view(buffer[offset+1:offset+nvface]), source_u_len, NG, source_v_len + 1,
        )
    end
    normal_base = 3*nuface + 3*nvface
    normal_nface = source_u_len*NG*source_v_len
    normal_source = reshape(
        @view(buffer[normal_base+1:normal_base+normal_nface]),
        source_u_len, NG, source_v_len,
    )
    same_side = isodd(ex.fid) == isodd(ex.nb_fid)
    normal_order = same_side ? (NG:-1:1) : (1:NG)
    u_components = ntuple(component -> Array(u_sources[component][:, normal_order, :]), 3)
    v_components = ntuple(component -> Array(v_sources[component][:, normal_order, :]), 3)
    normal_values = Array(normal_source[:, normal_order, :])
    begin
        receive_transform = structured_inverse_face_transform(ex.transform)
        destination = structured_face_frame(receive_transform.destination_face)
        source = structured_face_frame(receive_transform.source_face)
        map_u = receive_transform.source_for_destination[destination.u_axis]
        map_v = receive_transform.source_for_destination[destination.v_axis]
        reoriented_u = ntuple(component -> begin
            src_u = u_components[component]
            src_v = v_components[component]
            values = Array{eltype(src_u)}(undef, u_len + 1, NG, v_len)
            su_nodes = abs(map_u) == source.u_axis ? size(src_u, 1) : size(src_v, 1)
            sv_nodes = abs(map_u) == source.u_axis ? size(src_u, 3) : size(src_v, 3)
            for layer in 1:NG, j in 1:v_len, i in 1:(u_len + 1)
                if abs(map_u) == source.u_axis
                    si = _ct_reverse_index(i, su_nodes, map_u < 0)
                    sj = _ct_reverse_index(j, sv_nodes, map_v < 0)
                    values[i, layer, j] = src_u[si, layer, sj]
                else
                    si = _ct_reverse_index(j, size(src_v, 1), map_v < 0)
                    sj = _ct_reverse_index(i, size(src_v, 3), map_u < 0)
                    values[i, layer, j] = src_v[si, layer, sj]
                end
            end
            values
        end, 3)
        reoriented_v = ntuple(component -> begin
            src_u = u_components[component]
            src_v = v_components[component]
            values = Array{eltype(src_v)}(undef, u_len, NG, v_len + 1)
            for layer in 1:NG, j in 1:(v_len + 1), i in 1:u_len
                if abs(map_v) == source.u_axis
                    si = _ct_reverse_index(j, size(src_u, 1), map_v < 0)
                    sj = _ct_reverse_index(i, size(src_u, 3), map_u < 0)
                    values[i, layer, j] = src_u[si, layer, sj]
                else
                    si = _ct_reverse_index(i, size(src_v, 1), map_u < 0)
                    sj = _ct_reverse_index(j, size(src_v, 3), map_v < 0)
                    values[i, layer, j] = src_v[si, layer, sj]
                end
            end
            values
        end, 3)
        u_components, v_components = reoriented_u, reoriented_v
        receive_transform = structured_inverse_face_transform(ex.transform)
        destination = structured_face_frame(receive_transform.destination_face)
        source = structured_face_frame(receive_transform.source_face)
        map_u = receive_transform.source_for_destination[destination.u_axis]
        map_v = receive_transform.source_for_destination[destination.v_axis]
        reoriented_normal = Array{eltype(normal_values)}(undef, u_len, NG, v_len)
        for layer in 1:NG, j in 1:v_len, i in 1:u_len
            if abs(map_u) == source.u_axis
                si = _ct_reverse_index(i, size(normal_values, 1), map_u < 0)
                sj = _ct_reverse_index(j, size(normal_values, 3), map_v < 0)
            else
                si = _ct_reverse_index(j, size(normal_values, 1), map_v < 0)
                sj = _ct_reverse_index(i, size(normal_values, 3), map_u < 0)
            end
            reoriented_normal[i, layer, j] = normal_values[si, layer, sj]
        end
        normal_values = reoriented_normal
    end
    normal_values .*= FT(ct_interface_face_flux_sign(ex.fid, ex.nb_fid, ex.transform))

    destination_layers = ex.fid <= 2 ?
        _ct_interface_destination_layers(ex.fid, b.Nx) :
        ex.fid <= 4 ? _ct_interface_destination_layers(ex.fid, b.Ny) :
        _ct_interface_destination_layers(ex.fid, b.Nz)
    if ex.fid == 1 || ex.fid == 2
        u_components = ntuple(component ->
            permutedims(u_components[component], (2, 1, 3)), 3,
        )
        v_components = ntuple(component ->
            permutedims(v_components[component], (2, 1, 3)), 3,
        )
        u_destination = @view b.By_face[
            destination_layers,
            ex.u_s+NG:ex.u_e+NG+1,
            ex.v_s+NG:ex.v_e+NG,
        ]
        v_destination = @view b.Bz_face[
            destination_layers,
            ex.u_s+NG:ex.u_e+NG,
            ex.v_s+NG:ex.v_e+NG+1,
        ]
        u_area, u_normal_x, u_normal_y, u_normal_z = _ct_cached_constrain_metrics(
            b.Areai, (:unpack_u12, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(destination_layers), last(destination_layers)),
            @view(b.Areaj[destination_layers, ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG]),
            @view(b.nxj[destination_layers, ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG]),
            @view(b.nyj[destination_layers, ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG]),
            @view(b.nzj[destination_layers, ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG]),
        )
        v_area, v_normal_x, v_normal_y, v_normal_z = _ct_cached_constrain_metrics(
            b.Areai, (:unpack_v12, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(destination_layers), last(destination_layers)),
            @view(b.Areak[destination_layers, ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1]),
            @view(b.nxk[destination_layers, ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1]),
            @view(b.nyk[destination_layers, ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1]),
            @view(b.nzk[destination_layers, ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1]),
        )
        u_values = u_area .* (
            u_components[1] .* u_normal_x .+
            u_components[2] .* u_normal_y .+
            u_components[3] .* u_normal_z
        )
        v_values = v_area .* (
            v_components[1] .* v_normal_x .+
            v_components[2] .* v_normal_y .+
            v_components[3] .* v_normal_z
        )
        _ct_copy_host_sheet_to_device!(u_destination, u_values)
        _ct_copy_host_sheet_to_device!(v_destination, v_values)
    elseif ex.fid == 3 || ex.fid == 4
        u_destination = @view b.Bx_face[
            ex.u_s+NG:ex.u_e+NG+1,
            destination_layers,
            ex.v_s+NG:ex.v_e+NG,
        ]
        v_destination = @view b.Bz_face[
            ex.u_s+NG:ex.u_e+NG,
            destination_layers,
            ex.v_s+NG:ex.v_e+NG+1,
        ]
        u_area, u_normal_x, u_normal_y, u_normal_z = _ct_cached_constrain_metrics(
            b.Areai, (:unpack_u34, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(destination_layers), last(destination_layers)),
            @view(b.Areai[ex.u_s+NG:ex.u_e+NG+1, destination_layers, ex.v_s+NG:ex.v_e+NG]),
            @view(b.nxi[ex.u_s+NG:ex.u_e+NG+1, destination_layers, ex.v_s+NG:ex.v_e+NG]),
            @view(b.nyi[ex.u_s+NG:ex.u_e+NG+1, destination_layers, ex.v_s+NG:ex.v_e+NG]),
            @view(b.nzi[ex.u_s+NG:ex.u_e+NG+1, destination_layers, ex.v_s+NG:ex.v_e+NG]),
        )
        v_area, v_normal_x, v_normal_y, v_normal_z = _ct_cached_constrain_metrics(
            b.Areai, (:unpack_v34, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(destination_layers), last(destination_layers)),
            @view(b.Areak[ex.u_s+NG:ex.u_e+NG, destination_layers, ex.v_s+NG:ex.v_e+NG+1]),
            @view(b.nxk[ex.u_s+NG:ex.u_e+NG, destination_layers, ex.v_s+NG:ex.v_e+NG+1]),
            @view(b.nyk[ex.u_s+NG:ex.u_e+NG, destination_layers, ex.v_s+NG:ex.v_e+NG+1]),
            @view(b.nzk[ex.u_s+NG:ex.u_e+NG, destination_layers, ex.v_s+NG:ex.v_e+NG+1]),
        )
        u_values = u_area .* (
            u_components[1] .* u_normal_x .+
            u_components[2] .* u_normal_y .+
            u_components[3] .* u_normal_z
        )
        v_values = v_area .* (
            v_components[1] .* v_normal_x .+
            v_components[2] .* v_normal_y .+
            v_components[3] .* v_normal_z
        )
        _ct_copy_host_sheet_to_device!(u_destination, u_values)
        _ct_copy_host_sheet_to_device!(v_destination, v_values)
    else
        u_destination = @view b.Bx_face[
            ex.u_s+NG:ex.u_e+NG+1,
            ex.v_s+NG:ex.v_e+NG,
            destination_layers,
        ]
        v_destination = @view b.By_face[
            ex.u_s+NG:ex.u_e+NG,
            ex.v_s+NG:ex.v_e+NG+1,
            destination_layers,
        ]
        u_cartesian = ntuple(component ->
            permutedims(u_components[component], (1, 3, 2)), 3,
        )
        v_cartesian = ntuple(component ->
            permutedims(v_components[component], (1, 3, 2)), 3,
        )
        u_area, u_normal_x, u_normal_y, u_normal_z = _ct_cached_constrain_metrics(
            b.Areai, (:unpack_u56, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(destination_layers), last(destination_layers)),
            @view(b.Areai[ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG, destination_layers]),
            @view(b.nxi[ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG, destination_layers]),
            @view(b.nyi[ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG, destination_layers]),
            @view(b.nzi[ex.u_s+NG:ex.u_e+NG+1, ex.v_s+NG:ex.v_e+NG, destination_layers]),
        )
        v_area, v_normal_x, v_normal_y, v_normal_z = _ct_cached_constrain_metrics(
            b.Areai, (:unpack_v56, ex.fid, ex.u_s, ex.u_e, ex.v_s, ex.v_e, first(destination_layers), last(destination_layers)),
            @view(b.Areaj[ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1, destination_layers]),
            @view(b.nxj[ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1, destination_layers]),
            @view(b.nyj[ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1, destination_layers]),
            @view(b.nzj[ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG+1, destination_layers]),
        )
        u_values = u_area .* (
            u_cartesian[1] .* u_normal_x .+
            u_cartesian[2] .* u_normal_y .+
            u_cartesian[3] .* u_normal_z
        )
        v_values = v_area .* (
            v_cartesian[1] .* v_normal_x .+
            v_cartesian[2] .* v_normal_y .+
            v_cartesian[3] .* v_normal_z
        )
        _ct_copy_host_sheet_to_device!(
            u_destination, u_values,
        )
        _ct_copy_host_sheet_to_device!(
            v_destination, v_values,
        )
    end
    normal_ncell = ex.fid <= 2 ? b.Nx : ex.fid <= 4 ? b.Ny : b.Nz
    normal_destination_layers = _ct_interface_destination_normal_face_layers(
        ex.fid, normal_ncell,
    )
    if ex.fid == 1 || ex.fid == 2
        normal_destination = @view b.Bx_face[
            normal_destination_layers,
            ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG,
        ]
        normal_values = permutedims(normal_values, (2, 1, 3))
    elseif ex.fid == 3 || ex.fid == 4
        normal_destination = @view b.By_face[
            ex.u_s+NG:ex.u_e+NG, normal_destination_layers,
            ex.v_s+NG:ex.v_e+NG,
        ]
    else
        normal_destination = @view b.Bz_face[
            ex.u_s+NG:ex.u_e+NG, ex.v_s+NG:ex.v_e+NG,
            normal_destination_layers,
        ]
        normal_values = permutedims(normal_values, (1, 3, 2))
    end
    _ct_copy_host_sheet_to_device!(normal_destination, normal_values)
    return nothing
end

const _CT_FACE_HALO_DEV_BUF_CACHE = Dict{UInt, Tuple{WeakRef, Any}}()

function _ct_cached_face_halo_dev_buffer(host_buf)
    oid = objectid(host_buf)
    entry = get(_CT_FACE_HALO_DEV_BUF_CACHE, oid, nothing)
    if entry !== nothing && entry[1].value === host_buf && length(entry[2]) == length(host_buf)
        return entry[2]
    end
    if length(_CT_FACE_HALO_DEV_BUF_CACHE) > 256
        filter!(kv -> kv.second[1].value !== nothing, _CT_FACE_HALO_DEV_BUF_CACHE)
    end
    dev_buf = GPUArray{eltype(host_buf)}(undef, length(host_buf))
    fill!(dev_buf, zero(eltype(host_buf)))
    _CT_FACE_HALO_DEV_BUF_CACHE[oid] = (WeakRef(host_buf), dev_buf)
    return dev_buf
end

if isdefined(@__MODULE__, Symbol("@gpu_launch"))
    Base.eval(@__MODULE__, quote
        function ct_pack_interface_halo_kernel!(
            buf, Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            fid::Int32, n0::Int32, n0_norm::Int32,
            u_s::Int32, v_s::Int32, u_len::Int32, v_len::Int32,
        )
            iu = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            layer = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
            iv = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
            ng = Int32(NG)
            if layer > ng || iu > u_len + Int32(1) || iv > v_len + Int32(1)
                return
            end
            nuface = (u_len + Int32(1)) * ng * v_len
            nvface = u_len * ng * (v_len + Int32(1))
            @inbounds begin
                if iu <= u_len + Int32(1) && iv <= v_len
                    if fid == Int32(1) || fid == Int32(2)
                        ii = n0 + layer - Int32(1); jj = u_s + ng + iu - Int32(1); kk = v_s + ng + iv - Int32(1)
                        bA = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj - Int32(1), kk)
                        bB = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk)
                        bx, by, bz = FT(0.5) * (bA + bB)
                        bx, by, bz = ct_constrain_face_flux(bx, by, bz, Areaj[ii, jj, kk], nxj[ii, jj, kk], nyj[ii, jj, kk], nzj[ii, jj, kk], By_face[ii, jj, kk])
                    elseif fid == Int32(3) || fid == Int32(4)
                        ii = u_s + ng + iu - Int32(1); jj = n0 + layer - Int32(1); kk = v_s + ng + iv - Int32(1)
                        bA = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii - Int32(1), jj, kk)
                        bB = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk)
                        bx, by, bz = FT(0.5) * (bA + bB)
                        bx, by, bz = ct_constrain_face_flux(bx, by, bz, Areai[ii, jj, kk], nxi[ii, jj, kk], nyi[ii, jj, kk], nzi[ii, jj, kk], Bx_face[ii, jj, kk])
                    else
                        ii = u_s + ng + iu - Int32(1); jj = v_s + ng + iv - Int32(1); kk = n0 + layer - Int32(1)
                        bA = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii - Int32(1), jj, kk)
                        bB = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk)
                        bx, by, bz = FT(0.5) * (bA + bB)
                        bx, by, bz = ct_constrain_face_flux(bx, by, bz, Areai[ii, jj, kk], nxi[ii, jj, kk], nyi[ii, jj, kk], nzi[ii, jj, kk], Bx_face[ii, jj, kk])
                    end
                    idx_u = ((iv - Int32(1)) * ng + (layer - Int32(1))) * (u_len + Int32(1)) + iu
                    buf[idx_u] = bx
                    buf[nuface + idx_u] = by
                    buf[Int32(2) * nuface + idx_u] = bz
                end
                if iu <= u_len && iv <= v_len + Int32(1)
                    if fid == Int32(1) || fid == Int32(2)
                        ii = n0 + layer - Int32(1); jj = u_s + ng + iu - Int32(1); kk = v_s + ng + iv - Int32(1)
                        bA = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk - Int32(1))
                        bB = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk)
                        bx, by, bz = FT(0.5) * (bA + bB)
                        bx, by, bz = ct_constrain_face_flux(bx, by, bz, Areak[ii, jj, kk], nxk[ii, jj, kk], nyk[ii, jj, kk], nzk[ii, jj, kk], Bz_face[ii, jj, kk])
                    elseif fid == Int32(3) || fid == Int32(4)
                        ii = u_s + ng + iu - Int32(1); jj = n0 + layer - Int32(1); kk = v_s + ng + iv - Int32(1)
                        bA = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk - Int32(1))
                        bB = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk)
                        bx, by, bz = FT(0.5) * (bA + bB)
                        bx, by, bz = ct_constrain_face_flux(bx, by, bz, Areak[ii, jj, kk], nxk[ii, jj, kk], nyk[ii, jj, kk], nzk[ii, jj, kk], Bz_face[ii, jj, kk])
                    else
                        ii = u_s + ng + iu - Int32(1); jj = v_s + ng + iv - Int32(1); kk = n0 + layer - Int32(1)
                        bA = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj - Int32(1), kk)
                        bB = ct_recover_cell_b_lsq2_at(Bx_face, By_face, Bz_face, Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, ii, jj, kk)
                        bx, by, bz = FT(0.5) * (bA + bB)
                        bx, by, bz = ct_constrain_face_flux(bx, by, bz, Areaj[ii, jj, kk], nxj[ii, jj, kk], nyj[ii, jj, kk], nzj[ii, jj, kk], By_face[ii, jj, kk])
                    end
                    idx_v = Int32(3) * nuface + ((iv - Int32(1)) * ng + (layer - Int32(1))) * u_len + iu
                    buf[idx_v] = bx
                    buf[nvface + idx_v] = by
                    buf[Int32(2) * nvface + idx_v] = bz
                end
                if iu <= u_len && iv <= v_len
                    nval = if fid == Int32(1) || fid == Int32(2)
                        Bx_face[n0_norm + layer - Int32(1), u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1)]
                    elseif fid == Int32(3) || fid == Int32(4)
                        By_face[u_s + ng + iu - Int32(1), n0_norm + layer - Int32(1), v_s + ng + iv - Int32(1)]
                    else
                        Bz_face[u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1), n0_norm + layer - Int32(1)]
                    end
                    buf[Int32(3) * (nuface + nvface) + ((iv - Int32(1)) * ng + (layer - Int32(1))) * u_len + iu] = nval
                end
            end
            return
        end

        function ct_unpack_interface_halo_kernel!(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            src_buf, fid::Int32, dst_n0::Int32, dst_n0_norm::Int32,
            u_s::Int32, v_s::Int32, u_len::Int32, v_len::Int32,
            src_u_len::Int32, src_v_len::Int32,
            u_from_src_u::Bool, rev_u::Bool, rev_v::Bool,
            same_side::Bool, flux_sign::FT,
        )
            iu = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            layer = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
            iv = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
            ng = Int32(NG)
            if layer > ng || iu > u_len + Int32(1) || iv > v_len + Int32(1)
                return
            end
            src_layer = same_side ? (ng + Int32(1) - layer) : layer
            src_nuface = (src_u_len + Int32(1)) * ng * src_v_len
            src_nvface = src_u_len * ng * (src_v_len + Int32(1))
            src_u_stride = src_u_len + Int32(1)
            src_v_base = Int32(3) * src_nuface
            src_norm_base = Int32(3) * (src_nuface + src_nvface)
            @inbounds begin
                if iu <= u_len + Int32(1) && iv <= v_len
                    if u_from_src_u
                        si = _ct_reverse_index(iu, src_u_len + Int32(1), rev_u)
                        sj = _ct_reverse_index(iv, src_v_len, rev_v)
                        sidx = ((sj - Int32(1)) * ng + (src_layer - Int32(1))) * src_u_stride + si
                        bx = src_buf[sidx]
                        by = src_buf[src_nuface + sidx]
                        bz = src_buf[Int32(2) * src_nuface + sidx]
                    else
                        si = _ct_reverse_index(iv, src_u_len, rev_v)
                        sj = _ct_reverse_index(iu, src_v_len + Int32(1), rev_u)
                        sidx = src_v_base + ((sj - Int32(1)) * ng + (src_layer - Int32(1))) * src_u_len + si
                        bx = src_buf[sidx]
                        by = src_buf[src_nvface + sidx]
                        bz = src_buf[Int32(2) * src_nvface + sidx]
                    end
                    if fid == Int32(1) || fid == Int32(2)
                        ii = dst_n0 + layer - Int32(1); jj = u_s + ng + iu - Int32(1); kk = v_s + ng + iv - Int32(1)
                        By_face[ii, jj, kk] = Areaj[ii, jj, kk] * (bx * nxj[ii, jj, kk] + by * nyj[ii, jj, kk] + bz * nzj[ii, jj, kk])
                    elseif fid == Int32(3) || fid == Int32(4)
                        ii = u_s + ng + iu - Int32(1); jj = dst_n0 + layer - Int32(1); kk = v_s + ng + iv - Int32(1)
                        Bx_face[ii, jj, kk] = Areai[ii, jj, kk] * (bx * nxi[ii, jj, kk] + by * nyi[ii, jj, kk] + bz * nzi[ii, jj, kk])
                    else
                        ii = u_s + ng + iu - Int32(1); jj = v_s + ng + iv - Int32(1); kk = dst_n0 + layer - Int32(1)
                        Bx_face[ii, jj, kk] = Areai[ii, jj, kk] * (bx * nxi[ii, jj, kk] + by * nyi[ii, jj, kk] + bz * nzi[ii, jj, kk])
                    end
                end
                if iu <= u_len && iv <= v_len + Int32(1)
                    if !u_from_src_u
                        si = _ct_reverse_index(iv, src_u_len + Int32(1), rev_v)
                        sj = _ct_reverse_index(iu, src_v_len, rev_u)
                        sidx = ((sj - Int32(1)) * ng + (src_layer - Int32(1))) * src_u_stride + si
                        bx = src_buf[sidx]
                        by = src_buf[src_nuface + sidx]
                        bz = src_buf[Int32(2) * src_nuface + sidx]
                    else
                        si = _ct_reverse_index(iu, src_u_len, rev_u)
                        sj = _ct_reverse_index(iv, src_v_len + Int32(1), rev_v)
                        sidx = src_v_base + ((sj - Int32(1)) * ng + (src_layer - Int32(1))) * src_u_len + si
                        bx = src_buf[sidx]
                        by = src_buf[src_nvface + sidx]
                        bz = src_buf[Int32(2) * src_nvface + sidx]
                    end
                    if fid == Int32(1) || fid == Int32(2)
                        ii = dst_n0 + layer - Int32(1); jj = u_s + ng + iu - Int32(1); kk = v_s + ng + iv - Int32(1)
                        Bz_face[ii, jj, kk] = Areak[ii, jj, kk] * (bx * nxk[ii, jj, kk] + by * nyk[ii, jj, kk] + bz * nzk[ii, jj, kk])
                    elseif fid == Int32(3) || fid == Int32(4)
                        ii = u_s + ng + iu - Int32(1); jj = dst_n0 + layer - Int32(1); kk = v_s + ng + iv - Int32(1)
                        Bz_face[ii, jj, kk] = Areak[ii, jj, kk] * (bx * nxk[ii, jj, kk] + by * nyk[ii, jj, kk] + bz * nzk[ii, jj, kk])
                    else
                        ii = u_s + ng + iu - Int32(1); jj = v_s + ng + iv - Int32(1); kk = dst_n0 + layer - Int32(1)
                        By_face[ii, jj, kk] = Areaj[ii, jj, kk] * (bx * nxj[ii, jj, kk] + by * nyj[ii, jj, kk] + bz * nzj[ii, jj, kk])
                    end
                end
                if iu <= u_len && iv <= v_len
                    si = u_from_src_u ? _ct_reverse_index(iu, src_u_len, rev_u) : _ct_reverse_index(iv, src_u_len, rev_v)
                    sj = u_from_src_u ? _ct_reverse_index(iv, src_v_len, rev_v) : _ct_reverse_index(iu, src_v_len, rev_u)
                    nval = src_buf[src_norm_base + ((sj - Int32(1)) * ng + (src_layer - Int32(1))) * src_u_len + si] * flux_sign
                    if fid == Int32(1) || fid == Int32(2)
                        Bx_face[dst_n0_norm + layer - Int32(1), u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1)] = nval
                    elseif fid == Int32(3) || fid == Int32(4)
                        By_face[u_s + ng + iu - Int32(1), dst_n0_norm + layer - Int32(1), v_s + ng + iv - Int32(1)] = nval
                    else
                        Bz_face[u_s + ng + iu - Int32(1), v_s + ng + iv - Int32(1), dst_n0_norm + layer - Int32(1)] = nval
                    end
                end
            end
            return
        end

        function _ct_sync_local_interface_face_halos_gpu!(blocks, plan::CTSyncPlan)
            dev_bufs = Any[_ct_cached_face_halo_dev_buffer(plan.halo_send_buffers[index]) for index in eachindex(plan.exchanges)]
            ng32 = Int32(NG)
            for (index, ex) in enumerate(plan.exchanges)
                b = blocks[ex.bid]
                ncell = ex.fid <= 2 ? b.Nx : ex.fid <= 4 ? b.Ny : b.Nz
                n0 = Int32(first(_ct_interface_source_layers(ex.fid, ncell)))
                n0_norm = Int32(first(_ct_interface_source_normal_face_layers(ex.fid, ncell)))
                u_len = Int32(ex.u_e - ex.u_s + 1)
                v_len = Int32(ex.v_e - ex.v_s + 1)
                n1, n2, n3 = u_len + Int32(1), ng32, v_len + Int32(1)
                th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
                    _ct_coalesced_3d_threads(n1, n2, n3) : nthreads
                nb = (cld(n1, th[1]), cld(n2, th[2]), cld(n3, th[3]))
                @gpu_launch threads=th blocks=nb ct_pack_interface_halo_kernel!(
                    dev_bufs[index], b.Bx_face, b.By_face, b.Bz_face,
                    b.Areai, b.nxi, b.nyi, b.nzi,
                    b.Areaj, b.nxj, b.nyj, b.nzj,
                    b.Areak, b.nxk, b.nyk, b.nzk,
                    Int32(ex.fid), n0, n0_norm,
                    Int32(ex.u_s), Int32(ex.v_s), u_len, v_len,
                )
            end
            for (index, ex) in enumerate(plan.exchanges)
                b = blocks[ex.bid]
                ncell = ex.fid <= 2 ? b.Nx : ex.fid <= 4 ? b.Ny : b.Nz
                dst_n0 = Int32(first(_ct_interface_destination_layers(ex.fid, ncell)))
                dst_n0_norm = Int32(first(_ct_interface_destination_normal_face_layers(ex.fid, ncell)))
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
                same_side = isodd(ex.fid) == isodd(ex.nb_fid)
                flux_sign = FT(ct_interface_face_flux_sign(ex.fid, ex.nb_fid, ex.transform))
                n1, n2, n3 = u_len + Int32(1), ng32, v_len + Int32(1)
                th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
                    _ct_coalesced_3d_threads(n1, n2, n3) : nthreads
                nb = (cld(n1, th[1]), cld(n2, th[2]), cld(n3, th[3]))
                @gpu_launch threads=th blocks=nb ct_unpack_interface_halo_kernel!(
                    b.Bx_face, b.By_face, b.Bz_face,
                    b.Areai, b.nxi, b.nyi, b.nzi,
                    b.Areaj, b.nxj, b.nyj, b.nzj,
                    b.Areak, b.nxk, b.nyk, b.nzk,
                    dev_bufs[plan.local_peer[index]],
                    Int32(ex.fid), dst_n0, dst_n0_norm,
                    Int32(ex.u_s), Int32(ex.v_s), u_len, v_len,
                    src_u_len, src_v_len,
                    u_from_src_u, rev_u, rev_v, same_side, flux_sign,
                )
            end
            return nothing
        end
    end)
end

function _ct_can_use_local_gpu_face_halo(blocks, plan::CTSyncPlan, world_rank::Integer)
    GPUArray === Array && return false
    for ex in plan.exchanges
        ex.nb_rank == world_rank || return false
        b = get(blocks, ex.bid, nothing)
        (b !== nothing && hasproperty(b, :Bx_face) && !(b.Bx_face isa Array)) || return false
    end
    return true
end

function ct_sync_interface_face_halos!(blocks, plan::CTSyncPlan)
    if isempty(plan.exchanges)
        return nothing
    end
    Simflow.assert_transport_communicator_reusable!(MPI.COMM_WORLD;
        context=(operation=:ct_interface_face_halo,))
    world_rank = MPI.Comm_rank(MPI.COMM_WORLD)
    if isdefined(@__MODULE__, :_ct_sync_local_interface_face_halos_gpu!) &&
       isdefined(@__MODULE__, :_ct_can_use_local_gpu_face_halo) &&
       _ct_can_use_local_gpu_face_halo(blocks, plan, world_rank)
        _ct_sync_local_interface_face_halos_gpu!(blocks, plan)
        return nothing
    end
    Simflow.assert_transport_reusable!((plan.halo_send_buffers,plan.halo_recv_buffers);
        access=:host,context=(operation=:ct_interface_face_halo,))
    requests = MPI.Request[]
    transport = Simflow.begin_transport!(MPI.COMM_WORLD;requests=requests,
        buffer_refs=(blocks,plan,plan.halo_send_buffers,plan.halo_recv_buffers),mode=:host_staged_ct_interface_halo,
        device_required=true,context=(operation=:ct_interface_face_halo,))
    Simflow.set_transport_reuse_resources!(transport;
        mpi_refs=(plan.halo_send_buffers,plan.halo_recv_buffers))
    try
    for (index, ex) in enumerate(plan.exchanges)
        ct_pack_interface_halo!(plan.halo_send_buffers[index], blocks[ex.bid], ex)
    end

    for (index, ex) in enumerate(plan.exchanges)
        if ex.nb_rank != world_rank
            push!(requests, MPI.Irecv!(
                plan.halo_recv_buffers[index], MPI.COMM_WORLD;
                source=ex.nb_rank, tag=ex.tag,
            ))
        end
    end
    for (index, ex) in enumerate(plan.exchanges)
        if ex.nb_rank != world_rank
            push!(requests, MPI.Isend(
                plan.halo_send_buffers[index], MPI.COMM_WORLD;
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
            plan.halo_send_buffers[plan.local_peer[index]] :
            plan.halo_recv_buffers[index]
        ct_unpack_interface_halo!(blocks[ex.bid], ex, source)
    end
    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    catch error
        Simflow.retain_failed_transport!(MPI.COMM_WORLD,requests,
            (blocks,plan,plan.halo_send_buffers,plan.halo_recv_buffers),error;
            context=(operation=:ct_interface_face_halo,))
        rethrow()
    end
    return nothing
end

function _ct_sync_rank_face_halo_field!(
    array, direction, ncell, comm; normal_face::Bool=false,
    periodic_faces=ntuple(_ -> true, 6), rounds=nothing,
)
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:ct_rank_face_halo_rounds,axis=direction))
    passes = rounds === nothing ? only(_structured_rank_halo_rounds(comm, (ncell,))) : rounds
    for pass in 1:passes
        _ct_sync_rank_face_halo_field_pass!(
            array, direction, ncell, comm; normal_face, periodic_faces,
        )
    end
    return nothing
end

function _ct_sync_rank_face_halo_field_pass!(
    array, direction, ncell, comm; normal_face::Bool=false,
    periodic_faces=ntuple(_ -> true, 6),
)
    Simflow.assert_transport_communicator_reusable!(comm;
        context=(operation=:ct_rank_face_halo,axis=direction,normal_face=normal_face))
    Simflow.assert_transport_reusable!(array;access=:ordered,
        context=(operation=:ct_rank_face_halo,axis=direction,normal_face=normal_face))
    active_high = ncell + NG + (normal_face ? 1 : 0)
    high_send_end = active_high - (normal_face ? 1 : 0)
    active_high_send = high_send_end - NG + 1
    high_ghost_start = active_high + 1
    high_ghost_end = high_ghost_start + NG - 1
    src, dst = _structured_masked_cart_shift(comm, direction - 1, 1, periodic_faces)
    if src != MPI.PROC_NULL || dst != MPI.PROC_NULL
        send_high = Array(selectdim(
            array, direction, active_high_send:high_send_end,
        ))
        recv_low = similar(send_high)
        transport = Simflow.begin_transport!(comm;buffer_refs=(array,send_high,recv_low),
            mode=:blocking_host_staged_ct_face,device_required=true,
            context=(operation=:ct_rank_face_halo,axis=direction,side=-1,normal_face=normal_face))
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=(send_high,recv_low),ordered_refs=(array,))
        try
        MPI.Sendrecv!(send_high, recv_low, comm; dest=dst, source=src)
        Simflow.mark_transport_posted!(transport)
        Simflow.mark_transport_mpi_complete!(transport)
        if src != MPI.PROC_NULL
            _ct_copy_host_sheet_to_device!(
                selectdim(array, direction, 1:NG), recv_low,
            )
        end
        Simflow.mark_transport_device_enqueued!(transport;stream=:default)
        catch error
            Simflow.retain_failed_transport!(comm,nothing,(array,send_high,recv_low),error;
                context=(operation=:ct_rank_face_halo,axis=direction,side=-1,normal_face=normal_face))
            rethrow()
        end
    end

    src, dst = _structured_masked_cart_shift(comm, direction - 1, -1, periodic_faces)
    if src != MPI.PROC_NULL || dst != MPI.PROC_NULL
        low_send_start = NG + 1 + (normal_face ? 1 : 0)
        send_low = Array(selectdim(array, direction, low_send_start:low_send_start+NG-1))
        recv_high = similar(send_low)
        transport = Simflow.begin_transport!(comm;buffer_refs=(array,send_low,recv_high),
            mode=:blocking_host_staged_ct_face,device_required=true,
            context=(operation=:ct_rank_face_halo,axis=direction,side=1,normal_face=normal_face))
        Simflow.set_transport_reuse_resources!(transport;
            mpi_refs=(send_low,recv_high),ordered_refs=(array,))
        try
        MPI.Sendrecv!(send_low, recv_high, comm; dest=dst, source=src)
        Simflow.mark_transport_posted!(transport)
        Simflow.mark_transport_mpi_complete!(transport)
        if src != MPI.PROC_NULL
            _ct_copy_host_sheet_to_device!(
                selectdim(array, direction, high_ghost_start:high_ghost_end),
                recv_high,
            )
        end
        Simflow.mark_transport_device_enqueued!(transport;stream=:default)
        catch error
            Simflow.retain_failed_transport!(comm,nothing,(array,send_low,recv_high),error;
                context=(operation=:ct_rank_face_halo,axis=direction,side=1,normal_face=normal_face))
            rethrow()
        end
    end
    return nothing
end

function ct_sync_rank_face_halos!(blocks, block_comms, Block_Nprocs; face_bc=nothing)
    for bid in sort(collect(keys(blocks)))
        b = blocks[bid]
        comm = block_comms[bid]
        Simflow.assert_transport_communicator_reusable!(comm;
            context=(operation=:ct_rank_face_halos,block=bid))
        layout = Block_Nprocs[bid + 1]
        cell_counts = (b.Nx, b.Ny, b.Nz)
        rounds = _structured_rank_halo_rounds(comm, cell_counts)
        periodic_faces = _structured_block_periodic_faces(face_bc, bid)
        face_fields = (b.Bx_face, b.By_face, b.Bz_face)
        for direction in 1:3
            if layout[direction] <= 1
                continue
            end
            for component in 1:3
                _ct_sync_rank_face_halo_field!(
                    face_fields[component], direction,
                    cell_counts[direction], comm;
                    normal_face=component == direction,
                    periodic_faces, rounds=rounds[direction],
                )
            end
        end
    end
    gpu_sync()
    Simflow.mark_transport_synchronized!(;stream=:default)
    return nothing
end
