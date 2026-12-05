@inline function _set_scmm_low_order_edge!(
    edge_yz, edge_zx, edge_xy, x, y, z, axis, i, j, k,
)
    potential = structured_coordinate_edge_potential((x, y, z), axis, (i, j, k), Val(2))
    edge_yz[i,j,k], edge_zx[i,j,k], edge_xy[i,j,k] = potential
    return nothing
end

@inline function _structured_junction_patch_cell_range(
    ncell::Int, ng::Int, high::Int, width::Int,
)
    patch_width = min(width, ncell)
    return high == 0 ?
        ((ng + 1):(ng + patch_width)) :
        ((ng + ncell - patch_width + 1):(ng + ncell))
end

function _foreach_scmm_junction_patch_edge(
    callback, Nx, Ny, Nz, NG, singularity_edges;
    width::Int=STRUCTURED_SCMM_JUNCTION_WIDTH,
)
    singularity_edges === nothing && return nothing
    any(singularity_edges) || return nothing
    width > 0 || throw(ArgumentError("SCMM junction patch width must be positive"))
    dims = (Nx, Ny, Nz)
    all_cells = ntuple(axis -> (NG + 1):(NG + dims[axis]), 3)
    all_nodes = ntuple(axis -> (NG + 1):(NG + dims[axis] + 1), 3)

    for edge in eachindex(STRUCTURED_BLOCK_EDGE_FACE_PAIRS)
        edge <= length(singularity_edges) || break
        singularity_edges[edge] || continue
        free_axis = STRUCTURED_BLOCK_EDGE_AXES[edge]
        axis_a, high_a, axis_b, high_b = STRUCTURED_BLOCK_EDGE_PINS[edge]
        cells_a = _structured_junction_patch_cell_range(
            dims[axis_a], NG, high_a, width,
        )
        cells_b = _structured_junction_patch_cell_range(
            dims[axis_b], NG, high_b, width,
        )
        nodes_a = first(cells_a):(last(cells_a) + 1)
        nodes_b = first(cells_b):(last(cells_b) + 1)

        for edge_axis in (axis_a, axis_b, free_axis)
            ranges = ntuple(3) do axis
                if axis == edge_axis
                    axis == free_axis ? all_cells[axis] :
                        (axis == axis_a ? cells_a : cells_b)
                else
                    axis == free_axis ? all_nodes[axis] :
                        (axis == axis_a ? nodes_a : nodes_b)
                end
            end
            for k in ranges[3], j in ranges[2], i in ranges[1]
                callback(edge_axis, i, j, k)
            end
        end
    end
    return nothing
end

function _apply_scmm_junction_edge_fallback!(
    edge_groups, x, y, z, Nx, Ny, Nz, NG, singularity_edges;
    width::Int=STRUCTURED_SCMM_JUNCTION_WIDTH,
)
    # A physical face must not mix CMD6 edge products with endpoint products.
    # Replace all twelve oriented edges of every cell whose centered metric
    # stencil reaches the multi-member junction. The face vectors are still a
    # discrete curl, so GCL closure is retained while the patch represents the
    # actual node-defined polyhedra exactly. This is intentionally a localized
    # piecewise-linear fallback; expanding it would lower geometric order over
    # a larger part of an otherwise smooth block.
    _foreach_scmm_junction_patch_edge(
        Nx, Ny, Nz, NG, singularity_edges; width=width,
    ) do edge_axis, i, j, k
        edge_yz, edge_zx, edge_xy = edge_groups[edge_axis]
        zero_val = zero(eltype(edge_yz))
        @inbounds begin
            edge_yz[i,j,k] = zero_val
            edge_zx[i,j,k] = zero_val
            edge_xy[i,j,k] = zero_val
        end
    end
    return nothing
end


@inline function _periodic_metric_source_index(
    index, ncell, ng, periodic, is_normal,
)
    periodic || return index
    high_ghost_start = ncell + ng + (is_normal ? 2 : 1)
    if index <= ng || index >= high_ghost_start
        return ng + 1 + mod(index - (ng + 1), ncell)
    end
    return index
end

function _fill_periodic_metric_ghosts!(
    metric, Nx, Ny, Nz, NG, periodic, normal_dir,
)
    for k in axes(metric, 3), j in axes(metric, 2), i in axes(metric, 1)
        source_i = _periodic_metric_source_index(
            i, Nx, NG, periodic[1], normal_dir == 1,
        )
        source_j = _periodic_metric_source_index(
            j, Ny, NG, periodic[2], normal_dir == 2,
        )
        source_k = _periodic_metric_source_index(
            k, Nz, NG, periodic[3], normal_dir == 3,
        )
        if source_i != i || source_j != j || source_k != k
            metric[i,j,k] = metric[source_i,source_j,source_k]
        end
    end
    return metric
end

function _enforce_periodic_metric_ghosts!(
    Ai, nxi, nyi, nzi,
    Aj, nxj, nyj, nzj,
    Ak, nxk, nyk, nzk, V,
    Nx, Ny, Nz, NG, periodic,
)
    for metric in (Ai, nxi, nyi, nzi)
        _fill_periodic_metric_ghosts!(
            metric, Nx, Ny, Nz, NG, periodic, 1,
        )
    end
    for metric in (Aj, nxj, nyj, nzj)
        _fill_periodic_metric_ghosts!(
            metric, Nx, Ny, Nz, NG, periodic, 2,
        )
    end
    for metric in (Ak, nxk, nyk, nzk)
        _fill_periodic_metric_ghosts!(
            metric, Nx, Ny, Nz, NG, periodic, 3,
        )
    end
    _fill_periodic_metric_ghosts!(
        V, Nx, Ny, Nz, NG, periodic, 0,
    )
    return
end

# Point derivatives/interpolation remain available for face-point geometry.
# Integrated SCMM edge potentials and CT vector potentials use the exact
# interpolant integrals in structured_edge_integrals.jl, not these midpoints.
@inline function structured_scmm_deriv_i(arr, i, j, k, N)
    T = eltype(arr)
    if i <= 2 || i >= N - 1
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        return arr[ip1, j, k] - arr[i0, j, k]
    elseif i <= 4 || i >= N - 3
        im1 = clamp(i - 1, 1, N)
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        ip2 = clamp(i + 2, 1, N)
        return (T(9) * (arr[ip1, j, k] - arr[i0, j, k]) / T(8)) -
               (arr[ip2, j, k] - arr[im1, j, k]) / T(24)
    else
        im2 = clamp(i - 2, 1, N)
        im1 = clamp(i - 1, 1, N)
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        ip2 = clamp(i + 2, 1, N)
        ip3 = clamp(i + 3, 1, N)
        return (T(75) * (arr[ip1, j, k] - arr[i0, j, k]) / T(64)) -
               (T(25) * (arr[ip2, j, k] - arr[im1, j, k]) / T(384)) +
               (T(3) * (arr[ip3, j, k] - arr[im2, j, k]) / T(640))
    end
end

@inline function structured_scmm_deriv_j(arr, i, j, k, N)
    T = eltype(arr)
    if j <= 2 || j >= N - 1
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        return arr[i, jp1, k] - arr[i, j0, k]
    elseif j <= 4 || j >= N - 3
        jm1 = clamp(j - 1, 1, N)
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        jp2 = clamp(j + 2, 1, N)
        return (T(9) * (arr[i, jp1, k] - arr[i, j0, k]) / T(8)) -
               (arr[i, jp2, k] - arr[i, jm1, k]) / T(24)
    else
        jm2 = clamp(j - 2, 1, N)
        jm1 = clamp(j - 1, 1, N)
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        jp2 = clamp(j + 2, 1, N)
        jp3 = clamp(j + 3, 1, N)
        return (T(75) * (arr[i, jp1, k] - arr[i, j0, k]) / T(64)) -
               (T(25) * (arr[i, jp2, k] - arr[i, jm1, k]) / T(384)) +
               (T(3) * (arr[i, jp3, k] - arr[i, jm2, k]) / T(640))
    end
end

@inline function structured_scmm_deriv_k(arr, i, j, k, N)
    T = eltype(arr)
    if k <= 2 || k >= N - 1
        k0 = clamp(k, 1, N)
        kp1 = clamp(k + 1, 1, N)
        return arr[i, j, kp1] - arr[i, j, k0]
    elseif k <= 4 || k >= N - 3
        km1 = clamp(k - 1, 1, N)
        k0 = clamp(k, 1, N)
        kp1 = clamp(k + 1, 1, N)
        kp2 = clamp(k + 2, 1, N)
        return (T(9) * (arr[i, j, kp1] - arr[i, j, k0]) / T(8)) -
               (arr[i, j, kp2] - arr[i, j, km1]) / T(24)
    else
        km2 = clamp(k - 2, 1, N)
        km1 = clamp(k - 1, 1, N)
        k0 = clamp(k, 1, N)
        kp1 = clamp(k + 1, 1, N)
        kp2 = clamp(k + 2, 1, N)
        kp3 = clamp(k + 3, 1, N)
        return (T(75) * (arr[i, j, kp1] - arr[i, j, k0]) / T(64)) -
               (T(25) * (arr[i, j, kp2] - arr[i, j, km1]) / T(384)) +
               (T(3) * (arr[i, j, kp3] - arr[i, j, km2]) / T(640))
    end
end

@inline function structured_scmm_interp_i(arr, i, j, k, N)
    T = eltype(arr)
    if i <= 2 || i >= N - 1
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        return (arr[ip1, j, k] + arr[i0, j, k]) / T(2)
    elseif i <= 4 || i >= N - 3
        im1 = clamp(i - 1, 1, N)
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        ip2 = clamp(i + 2, 1, N)
        return (T(9) * (arr[ip1, j, k] + arr[i0, j, k]) / T(16)) -
               (arr[ip2, j, k] + arr[im1, j, k]) / T(16)
    else
        im2 = clamp(i - 2, 1, N)
        im1 = clamp(i - 1, 1, N)
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        ip2 = clamp(i + 2, 1, N)
        ip3 = clamp(i + 3, 1, N)
        return (T(75) * (arr[ip1, j, k] + arr[i0, j, k]) / T(128)) -
               (T(25) * (arr[ip2, j, k] + arr[im1, j, k]) / T(256)) +
               (T(3) * (arr[ip3, j, k] + arr[im2, j, k]) / T(256))
    end
end

@inline function structured_scmm_interp_j(arr, i, j, k, N)
    T = eltype(arr)
    if j <= 2 || j >= N - 1
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        return (arr[i, jp1, k] + arr[i, j0, k]) / T(2)
    elseif j <= 4 || j >= N - 3
        jm1 = clamp(j - 1, 1, N)
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        jp2 = clamp(j + 2, 1, N)
        return (T(9) * (arr[i, jp1, k] + arr[i, j0, k]) / T(16)) -
               (arr[i, jp2, k] + arr[i, jm1, k]) / T(16)
    else
        jm2 = clamp(j - 2, 1, N)
        jm1 = clamp(j - 1, 1, N)
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        jp2 = clamp(j + 2, 1, N)
        jp3 = clamp(j + 3, 1, N)
        return (T(75) * (arr[i, jp1, k] + arr[i, j0, k]) / T(128)) -
               (T(25) * (arr[i, jp2, k] + arr[i, jm1, k]) / T(256)) +
               (T(3) * (arr[i, jp3, k] + arr[i, jm2, k]) / T(256))
    end
end

@inline function _structured_scmm_interp_i_rel(arr, i, j, k, N, origin)
    T = eltype(arr)
    o = T(origin)
    if i <= 2 || i >= N - 1
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        return ((arr[ip1, j, k] - o) + (arr[i0, j, k] - o)) / T(2)
    elseif i <= 4 || i >= N - 3
        im1 = clamp(i - 1, 1, N)
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        ip2 = clamp(i + 2, 1, N)
        return (T(9) * ((arr[ip1, j, k] - o) + (arr[i0, j, k] - o)) / T(16)) -
               ((arr[ip2, j, k] - o) + (arr[im1, j, k] - o)) / T(16)
    else
        im2 = clamp(i - 2, 1, N)
        im1 = clamp(i - 1, 1, N)
        i0 = clamp(i, 1, N)
        ip1 = clamp(i + 1, 1, N)
        ip2 = clamp(i + 2, 1, N)
        ip3 = clamp(i + 3, 1, N)
        return (T(75) * ((arr[ip1, j, k] - o) + (arr[i0, j, k] - o)) / T(128)) -
               (T(25) * ((arr[ip2, j, k] - o) + (arr[im1, j, k] - o)) / T(256)) +
               (T(3) * ((arr[ip3, j, k] - o) + (arr[im2, j, k] - o)) / T(256))
    end
end

@inline function _structured_scmm_interp_j_rel(arr, i, j, k, N, origin)
    T = eltype(arr)
    o = T(origin)
    if j <= 2 || j >= N - 1
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        return ((arr[i, jp1, k] - o) + (arr[i, j0, k] - o)) / T(2)
    elseif j <= 4 || j >= N - 3
        jm1 = clamp(j - 1, 1, N)
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        jp2 = clamp(j + 2, 1, N)
        return (T(9) * ((arr[i, jp1, k] - o) + (arr[i, j0, k] - o)) / T(16)) -
               ((arr[i, jp2, k] - o) + (arr[i, jm1, k] - o)) / T(16)
    else
        jm2 = clamp(j - 2, 1, N)
        jm1 = clamp(j - 1, 1, N)
        j0 = clamp(j, 1, N)
        jp1 = clamp(j + 1, 1, N)
        jp2 = clamp(j + 2, 1, N)
        jp3 = clamp(j + 3, 1, N)
        return (T(75) * ((arr[i, jp1, k] - o) + (arr[i, j0, k] - o)) / T(128)) -
               (T(25) * ((arr[i, jp2, k] - o) + (arr[i, jm1, k] - o)) / T(256)) +
               (T(3) * ((arr[i, jp3, k] - o) + (arr[i, jm2, k] - o)) / T(256))
    end
end

@inline function structured_scmm_interp_k(arr, i, j, k, N)
    T = eltype(arr)
    if k <= 2 || k >= N - 1
        k0 = clamp(k, 1, N)
        kp1 = clamp(k + 1, 1, N)
        return (arr[i, j, kp1] + arr[i, j, k0]) / T(2)
    elseif k <= 4 || k >= N - 3
        km1 = clamp(k - 1, 1, N)
        k0 = clamp(k, 1, N)
        kp1 = clamp(k + 1, 1, N)
        kp2 = clamp(k + 2, 1, N)
        return (T(9) * (arr[i, j, kp1] + arr[i, j, k0]) / T(16)) -
               (arr[i, j, kp2] + arr[i, j, km1]) / T(16)
    else
        km2 = clamp(k - 2, 1, N)
        km1 = clamp(k - 1, 1, N)
        k0 = clamp(k, 1, N)
        kp1 = clamp(k + 1, 1, N)
        kp2 = clamp(k + 2, 1, N)
        kp3 = clamp(k + 3, 1, N)
        return (T(75) * (arr[i, j, kp1] + arr[i, j, k0]) / T(128)) -
               (T(25) * (arr[i, j, kp2] + arr[i, j, km1]) / T(256)) +
               (T(3) * (arr[i, j, kp3] + arr[i, j, km2]) / T(256))
    end
end

@inline function _set_scmm_low_order_line_integral!(
    edge, ax, ay, az, x, y, z, axis, i, j, k,
)
    ip = i + (axis == 1)
    jp = j + (axis == 2)
    kp = k + (axis == 3)
    half = eltype(edge)(0.5)
    edge[i,j,k] = half * (
        (ax[i,j,k] + ax[ip,jp,kp]) * (x[ip,jp,kp] - x[i,j,k]) +
        (ay[i,j,k] + ay[ip,jp,kp]) * (y[ip,jp,kp] - y[i,j,k]) +
        (az[i,j,k] + az[ip,jp,kp]) * (z[ip,jp,kp] - z[i,j,k])
    )
    return nothing
end

function structured_scmm_edge_line_integrals(
    vector_potential, x, y, z;
    time=zero(eltype(x)), singularity_edges=nothing,
    physical_dims=nothing, ng::Int=0,
    junction_width::Int=STRUCTURED_SCMM_JUNCTION_WIDTH,
)
    size(x) == size(y) == size(z) || throw(DimensionMismatch(
        "SCMM edge geometry arrays must have identical sizes",
    ))
    ni, nj, nk = size(x)
    T = promote_type(eltype(x), typeof(time))
    ax = Array{T}(undef, ni, nj, nk)
    ay = similar(ax)
    az = similar(ax)
    @inbounds for k in 1:nk, j in 1:nj, i in 1:ni
        value = vector_potential(x[i,j,k], y[i,j,k], z[i,j,k], time)
        ax[i,j,k] = T(value[1])
        ay[i,j,k] = T(value[2])
        az[i,j,k] = T(value[3])
    end

    edge_x = Array{T,3}(undef, ni - 1, nj, nk)
    edge_y = Array{T,3}(undef, ni, nj - 1, nk)
    edge_z = Array{T,3}(undef, ni, nj, nk - 1)
    arrays = (x,y,z)
    values = (ax,ay,az)
    for (axis,edge) in enumerate((edge_x,edge_y,edge_z))
        @inbounds for k in axes(edge,3),j in axes(edge,2),i in axes(edge,1)
            index = (i,j,k)
            stencil = structured_edge_stencil(index[axis],size(x,axis))
            edge[i,j,k] = structured_coordinate_vector_integral(
                values,arrays,axis,index,stencil,
            )
        end
    end

    if singularity_edges !== nothing && any(singularity_edges)
        physical_dims === nothing && throw(ArgumentError(
            "junction-aware SCMM edge integrals require physical_dims",
        ))
        dims = Tuple(Int.(physical_dims))
        length(dims) == 3 || throw(DimensionMismatch(
            "physical_dims must contain three cell counts",
        ))
        expected_nodes = ntuple(axis -> dims[axis] + 2ng + 1, 3)
        size(x) == expected_nodes || throw(DimensionMismatch(
            "junction-aware SCMM coordinates have size $(size(x)); " *
            "expected $expected_nodes for physical_dims=$dims and ng=$ng",
        ))
        edges = (edge_x, edge_y, edge_z)
        _foreach_scmm_junction_patch_edge(
            dims..., ng, singularity_edges; width=junction_width,
        ) do edge_axis, i, j, k
            _set_scmm_low_order_line_integral!(
                edges[edge_axis], ax, ay, az, x, y, z,
                edge_axis, i, j, k,
            )
        end
    end
    return edge_x, edge_y, edge_z
end


struct SCMMEdgeWorkspace{A}
    edge_i::NTuple{3,A}
    edge_j::NTuple{3,A}
    edge_k::NTuple{3,A}
    nodes::NTuple{3,A}
end

struct SCMMFaceEdgePayload{A}
    edge_u::A
    delta_u::A
    edge_v::A
    delta_v::A
    nodes::A
end

@inline Base.getindex(workspace::SCMMEdgeWorkspace, axis::Integer) =
    axis == 1 ? workspace.edge_i :
    axis == 2 ? workspace.edge_j :
    axis == 3 ? workspace.edge_k :
    throw(BoundsError(workspace, axis))

@inline function _structured_scmm_face_edge_index(
    normal_axis::Integer, normal_node::Int,
    edge_axis::Integer, edge_cell::Int,
    other_axis::Integer, other_node::Int,
)
    return ntuple(3) do axis
        axis == normal_axis ? normal_node :
        axis == edge_axis ? edge_cell :
        axis == other_axis ? other_node :
        throw(ArgumentError("invalid SCMM face edge axes"))
    end
end

function pack_scmm_face_edge_payload(
    workspace::SCMMEdgeWorkspace, coordinates::MetricCoordinates,
    fid::Int, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1,
)
    frame = structured_face_frame(fid)
    local_dims = (Nx, Ny, Nz)
    u_count = local_dims[frame.u_axis]
    v_count = local_dims[frame.v_axis]
    u_e = u_e < 1 ? u_count : u_e
    v_e = v_e < 1 ? v_count : v_e
    1 <= u_s <= u_e <= u_count || throw(BoundsError(1:u_count, u_s:u_e))
    1 <= v_s <= v_e <= v_count || throw(BoundsError(1:v_count, v_s:v_e))
    u_length = u_e - u_s + 1
    v_length = v_e - v_s + 1
    normal_node = isodd(fid) ? NG + 1 :
        local_dims[frame.normal_axis] + NG + 1
    T = eltype(coordinates.x)
    edge_u = zeros(T, u_length, v_length + 1, 3)
    delta_u = similar(edge_u)
    edge_v = zeros(T, u_length + 1, v_length, 3)
    delta_v = similar(edge_v)
    nodes = zeros(T, u_length + 1, v_length + 1, 3)
    coordinate_arrays = (coordinates.x, coordinates.y, coordinates.z)

    for v_node in 1:v_length+1, u_node in 1:u_length+1
        index = ntuple(3) do axis
            axis == frame.normal_axis ? normal_node :
            axis == frame.u_axis ? NG + u_s + u_node - 1 :
            axis == frame.v_axis ? NG + v_s + v_node - 1 :
            throw(ArgumentError("invalid SCMM face-node axis"))
        end
        for component in 1:3
            nodes[u_node,v_node,component] =
                coordinate_arrays[component][index...]
        end
    end

    for v_node in 1:v_length+1, u_cell in 1:u_length
        index = _structured_scmm_face_edge_index(
            frame.normal_axis, normal_node,
            frame.u_axis, NG + u_s + u_cell - 1,
            frame.v_axis, NG + v_s + v_node - 1,
        )
        for component in 1:3
            edge_u[u_cell,v_node,component] =
                workspace[frame.u_axis][component][index...]
            delta_u[u_cell,v_node,component] =
                structured_coordinate_edge_displacement(
                    coordinate_arrays[component], frame.u_axis,
                    index,
                )
        end
    end
    for v_cell in 1:v_length, u_node in 1:u_length+1
        index = _structured_scmm_face_edge_index(
            frame.normal_axis, normal_node,
            frame.v_axis, NG + v_s + v_cell - 1,
            frame.u_axis, NG + u_s + u_node - 1,
        )
        for component in 1:3
            edge_v[u_node,v_cell,component] =
                workspace[frame.v_axis][component][index...]
            delta_v[u_node,v_cell,component] =
                structured_coordinate_edge_displacement(
                    coordinate_arrays[component], frame.v_axis,
                    index,
                )
        end
    end
    return SCMMFaceEdgePayload(edge_u, delta_u, edge_v, delta_v, nodes)
end

function scmm_face_edge_payload_vector(payload::SCMMFaceEdgePayload)
    arrays = (
        payload.edge_u, payload.delta_u, payload.edge_v, payload.delta_v,
        payload.nodes,
    )
    result = Vector{eltype(payload.edge_u)}(undef, sum(length, arrays))
    offset = 0
    for array in arrays
        copyto!(result, offset + 1, vec(array), 1, length(array))
        offset += length(array)
    end
    return result
end

function scmm_face_edge_payload_from_vector(
    values::AbstractVector{T}, u_count::Int, v_count::Int,
) where {T<:AbstractFloat}
    shapes = (
        (u_count, v_count + 1, 3),
        (u_count, v_count + 1, 3),
        (u_count + 1, v_count, 3),
        (u_count + 1, v_count, 3),
        (u_count + 1, v_count + 1, 3),
    )
    expected = sum(prod, shapes)
    length(values) == expected || throw(DimensionMismatch(
        "SCMM face-edge payload has $(length(values)) values; expected $expected",
    ))
    arrays = Vector{Array{T,3}}(undef, 5)
    offset = 0
    for index in eachindex(shapes)
        count = prod(shapes[index])
        arrays[index] = reshape(copy(view(values, offset+1:offset+count)), shapes[index])
        offset += count
    end
    return SCMMFaceEdgePayload(arrays...)
end

@inline function _mapped_scmm_payload_node(
    payload::SCMMFaceEdgePayload,
    destination_u_node::Int, destination_v_node::Int,
    destination_frame::StructuredFaceFrame,
    source_frame::StructuredFaceFrame,
    transform::StructuredFaceTransform,
)
    source_counts = zeros(Int, 3)
    source_counts[source_frame.u_axis] = size(payload.nodes, 1) - 1
    source_counts[source_frame.v_axis] = size(payload.nodes, 2) - 1
    source_nodes = zeros(Int, 3)
    for (destination_axis, destination_node) in (
        (destination_frame.u_axis, destination_u_node),
        (destination_frame.v_axis, destination_v_node),
    )
        mapped_axis = transform.source_for_destination[destination_axis]
        source_axis = abs(mapped_axis)
        source_nodes[source_axis] = mapped_axis < 0 ?
            source_counts[source_axis] + 2 - destination_node :
            destination_node
    end
    return ntuple(
        component -> payload.nodes[
            source_nodes[source_frame.u_axis],
            source_nodes[source_frame.v_axis], component,
        ],
        3,
    )
end

function validate_canonical_scmm_face_nodes!(
    coordinates::MetricCoordinates, payload::SCMMFaceEdgePayload,
    fid::Int, conn, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1,
)
    destination = structured_face_frame(fid)
    source = structured_face_frame(conn.src_f)
    transform = _structured_metric_connection_transform(fid, conn)
    local_dims = (Nx, Ny, Nz)
    u_count = local_dims[destination.u_axis]
    v_count = local_dims[destination.v_axis]
    u_e = u_e < 1 ? u_count : u_e
    v_e = v_e < 1 ? v_count : v_e
    u_length = u_e - u_s + 1
    v_length = v_e - v_s + 1
    normal_node = isodd(fid) ? NG + 1 :
        local_dims[destination.normal_axis] + NG + 1
    translation = conn.image_translation
    coordinate_arrays = (coordinates.x, coordinates.y, coordinates.z)
    T = eltype(coordinates.x)

    for v_node in 1:v_length+1, u_node in 1:u_length+1
        index = ntuple(3) do axis
            axis == destination.normal_axis ? normal_node :
            axis == destination.u_axis ? NG + u_s + u_node - 1 :
            axis == destination.v_axis ? NG + v_s + v_node - 1 :
            throw(ArgumentError("invalid SCMM interface-node axis"))
        end
        local_node = ntuple(
            component -> coordinate_arrays[component][index...], 3,
        )
        source_node = _mapped_scmm_payload_node(
            payload, u_node, v_node, destination, source, transform,
        )
        mapped_node = ntuple(
            component -> source_node[component] + T(translation[component]), 3,
        )
        scale = max(
            one(T), maximum(abs, local_node), maximum(abs, mapped_node),
        )
        tolerance = T(512) * eps(T) * scale
        mismatch = maximum(abs(local_node[c] - mapped_node[c]) for c in 1:3)
        mismatch <= tolerance || throw(ArgumentError(
            "nonconformal structured interface at block face $fid node " *
            "($u_node,$v_node): mapped coordinate mismatch=$mismatch " *
            "exceeds tolerance=$tolerance",
        ))
    end
    return nothing
end

@inline function _structured_metric_connection_transform(fid, conn)
    return structured_inverse_face_transform(conn.transform)
end

@inline function _mapped_scmm_payload_edge(
    payload::SCMMFaceEdgePayload,
    destination_axis::Integer, destination_cell::Int,
    destination_other_axis::Integer, destination_other_node::Int,
    destination_frame::StructuredFaceFrame,
    source_frame::StructuredFaceFrame,
    transform::StructuredFaceTransform,
)
    source_u_count = size(payload.edge_u, 1)
    source_v_count = size(payload.edge_v, 2)
    source_cells = zeros(Int, 3)
    source_cells[source_frame.u_axis] = source_u_count
    source_cells[source_frame.v_axis] = source_v_count
    mapped_axis = transform.source_for_destination[destination_axis]
    mapped_other_axis = transform.source_for_destination[destination_other_axis]
    source_axis = abs(mapped_axis)
    source_other_axis = abs(mapped_other_axis)
    source_cell = mapped_axis < 0 ?
        source_cells[source_axis] - destination_cell + 1 : destination_cell
    source_other_node = mapped_other_axis < 0 ?
        source_cells[source_other_axis] + 2 - destination_other_node :
        destination_other_node
    orientation = mapped_axis < 0 ? -1 : 1
    if source_axis == source_frame.u_axis
        return (
            ntuple(component -> orientation *
                payload.edge_u[source_cell,source_other_node,component], 3),
            ntuple(component -> orientation *
                payload.delta_u[source_cell,source_other_node,component], 3),
        )
    elseif source_axis == source_frame.v_axis
        return (
            ntuple(component -> orientation *
                payload.edge_v[source_other_node,source_cell,component], 3),
            ntuple(component -> orientation *
                payload.delta_v[source_other_node,source_cell,component], 3),
        )
    end
    throw(ArgumentError(
        "interface transform maps destination edge outside source face",
    ))
end

@inline function _translated_scmm_edge(edge, delta, translation, ::Type{T}) where {T}
    # Curvature edges only use displacement differences relative to each edge
    # anchor and are strictly translation-invariant across periodic/interface shifts.
    return NTuple{3,T}(edge)
end

function unpack_canonical_scmm_face_edges!(
    workspace::SCMMEdgeWorkspace, coordinates::MetricCoordinates,
    payload::SCMMFaceEdgePayload,
    fid::Int, conn, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    u_s::Int=1, u_e::Int=-1, v_s::Int=1, v_e::Int=-1,
)
    destination = structured_face_frame(fid)
    source = structured_face_frame(conn.src_f)
    transform = _structured_metric_connection_transform(fid, conn)
    local_dims = (Nx, Ny, Nz)
    u_count = local_dims[destination.u_axis]
    v_count = local_dims[destination.v_axis]
    u_e = u_e < 1 ? u_count : u_e
    v_e = v_e < 1 ? v_count : v_e
    u_length = u_e - u_s + 1
    v_length = v_e - v_s + 1
    normal_node = isodd(fid) ? NG + 1 :
        local_dims[destination.normal_axis] + NG + 1
    translation = conn.image_translation
    T = eltype(payload.edge_u)

    validate_canonical_scmm_face_nodes!(
        coordinates, payload, fid, conn, Nx, Ny, Nz, NG;
        u_s=u_s, u_e=u_e, v_s=v_s, v_e=v_e,
    )

    for v_node in 1:v_length+1, u_cell in 1:u_length
        edge, delta = _mapped_scmm_payload_edge(
            payload, destination.u_axis, u_cell,
            destination.v_axis, v_node,
            destination, source, transform,
        )
        canonical = _translated_scmm_edge(edge, delta, translation, T)
        index = _structured_scmm_face_edge_index(
            destination.normal_axis, normal_node,
            destination.u_axis, NG + u_s + u_cell - 1,
            destination.v_axis, NG + v_s + v_node - 1,
        )
        for component in 1:3
            workspace[destination.u_axis][component][index...] = canonical[component]
        end
    end
    for v_cell in 1:v_length, u_node in 1:u_length+1
        edge, delta = _mapped_scmm_payload_edge(
            payload, destination.v_axis, v_cell,
            destination.u_axis, u_node,
            destination, source, transform,
        )
        canonical = _translated_scmm_edge(edge, delta, translation, T)
        index = _structured_scmm_face_edge_index(
            destination.normal_axis, normal_node,
            destination.v_axis, NG + v_s + v_cell - 1,
            destination.u_axis, NG + u_s + u_node - 1,
        )
        for component in 1:3
            workspace[destination.v_axis][component][index...] = canonical[component]
        end
    end
    return workspace
end

struct StructuredMetrics{A}
    Ai::A
    nxi::A
    nyi::A
    nzi::A
    Aj::A
    nxj::A
    nyj::A
    nzj::A
    Ak::A
    nxk::A
    nyk::A
    nzk::A
    V::A
end

@inline structured_metrics_tuple(metrics::StructuredMetrics) = (
    metrics.Ai, metrics.nxi, metrics.nyi, metrics.nzi,
    metrics.Aj, metrics.nxj, metrics.nyj, metrics.nzj,
    metrics.Ak, metrics.nxk, metrics.nyk, metrics.nzk, metrics.V,
)

function allocate_scmm_edge_workspace(
    ::Type{T}, Nx::Int, Ny::Int, Nz::Int, NG::Int,
) where {T<:AbstractFloat}
    node_dims = (Nx + 2NG + 1, Ny + 2NG + 1, Nz + 2NG + 1)
    cell_dims = (Nx + 2NG, Ny + 2NG, Nz + 2NG)
    edge_i_shape = (cell_dims[1], node_dims[2], node_dims[3])
    edge_j_shape = (node_dims[1], cell_dims[2], node_dims[3])
    edge_k_shape = (node_dims[1], node_dims[2], cell_dims[3])
    return SCMMEdgeWorkspace(
        ntuple(_ -> zeros(T, edge_i_shape), 3),
        ntuple(_ -> zeros(T, edge_j_shape), 3),
        ntuple(_ -> zeros(T, edge_k_shape), 3),
        ntuple(_ -> zeros(T, node_dims), 3),
    )
end

function allocate_structured_metrics(
    ::Type{T}, Nx::Int, Ny::Int, Nz::Int, NG::Int,
) where {T<:AbstractFloat}
    node_dims = (Nx + 2NG + 1, Ny + 2NG + 1, Nz + 2NG + 1)
    cell_dims = (Nx + 2NG, Ny + 2NG, Nz + 2NG)
    i_shape = (node_dims[1], cell_dims[2], cell_dims[3])
    j_shape = (cell_dims[1], node_dims[2], cell_dims[3])
    k_shape = (cell_dims[1], cell_dims[2], node_dims[3])
    return StructuredMetrics(
        zeros(T, i_shape), zeros(T, i_shape), zeros(T, i_shape), zeros(T, i_shape),
        zeros(T, j_shape), zeros(T, j_shape), zeros(T, j_shape), zeros(T, j_shape),
        zeros(T, k_shape), zeros(T, k_shape), zeros(T, k_shape), zeros(T, k_shape),
        zeros(T, cell_dims),
    )
end

function compute_scmm_edge_potentials!(
    workspace::SCMMEdgeWorkspace, x, y, z,
    Nx::Int, Ny::Int, Nz::Int, NG::Int;
    singularity_edges=nothing,
)
    copyto!(workspace.nodes[1], x)
    copyto!(workspace.nodes[2], y)
    copyto!(workspace.nodes[3], z)
    arrays = (x,y,z)
    for axis in 1:3
        edge = workspace[axis]
        @inbounds for k in axes(edge[1],3),j in axes(edge[1],2),i in axes(edge[1],1)
            index = (i,j,k)
            stencil = structured_edge_stencil(index[axis],size(x,axis))
            potential = structured_coordinate_edge_curvature(arrays,axis,index,stencil)
            for component in 1:3
                edge[component][i,j,k] = potential[component]
            end
        end
    end
    _apply_scmm_junction_edge_fallback!(
        (workspace.edge_i, workspace.edge_j, workspace.edge_k),
        x, y, z, Nx, Ny, Nz, NG, singularity_edges,
    )
    return workspace
end

function compute_scmm_edge_potentials(
    x, y, z, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    singularity_edges=nothing,
)
    workspace = allocate_scmm_edge_workspace(eltype(x), Nx, Ny, Nz, NG)
    return compute_scmm_edge_potentials!(
        workspace, x, y, z, Nx, Ny, Nz, NG;
        singularity_edges=singularity_edges,
    )
end

@inline function _validated_structured_face_metric(
    area, sx, sy, sz, direction, i, j, k, active,
)
    if !isfinite(area) || area <= zero(area)
        active && throw(DomainError(
            area,
            "degenerate $(direction)-face at metric index ($i, $j, $k): " *
            "face area must be finite and strictly positive",
        ))
        return zero(area), zero(area), zero(area), zero(area)
    end
    return area, sx / area, sy / area, sz / area
end

@inline function _scmm_quad_area(x, y, z, a, b, c, d)
    @inbounds begin
        d1x = x[b...] - x[d...]; d1y = y[b...] - y[d...]; d1z = z[b...] - z[d...]
        d2x = x[c...] - x[a...]; d2y = y[c...] - y[a...]; d2z = z[c...] - z[a...]
    end
    T = typeof(d1x)
    half = inv(T(2))
    return (
        half * (d1y * d2z - d1z * d2y),
        half * (d1z * d2x - d1x * d2z),
        half * (d1x * d2y - d1y * d2x),
    )
end

function finalize_scmm_face_metrics!(
    metrics::StructuredMetrics, workspace::SCMMEdgeWorkspace,
    Nx::Int, Ny::Int, Nz::Int, NG::Int,
)
    node_dims = (Nx + 2NG + 1, Ny + 2NG + 1, Nz + 2NG + 1)
    cell_dims = (Nx + 2NG, Ny + 2NG, Nz + 2NG)
    y_dz_i, z_dx_i, x_dy_i = workspace.edge_i
    y_dz_j, z_dx_j, x_dy_j = workspace.edge_j
    y_dz_k, z_dx_k, x_dy_k = workspace.edge_k
    x, y, z = workspace.nodes

    for k in 1:cell_dims[3], j in 1:cell_dims[2], i in 1:node_dims[1]
        qx, qy, qz = _scmm_quad_area(
            x, y, z, (i, j, k), (i, j+1, k), (i, j+1, k+1), (i, j, k+1),
        )
        @inbounds begin
            sx = qx + (y_dz_k[i,j+1,k] - y_dz_k[i,j,k]) -
                      (y_dz_j[i,j,k+1] - y_dz_j[i,j,k])
            sy = qy + (z_dx_k[i,j+1,k] - z_dx_k[i,j,k]) -
                      (z_dx_j[i,j,k+1] - z_dx_j[i,j,k])
            sz = qz + (x_dy_k[i,j+1,k] - x_dy_k[i,j,k]) -
                      (x_dy_j[i,j,k+1] - x_dy_j[i,j,k])
        end
        metrics.Ai[i,j,k], metrics.nxi[i,j,k], metrics.nyi[i,j,k],
            metrics.nzi[i,j,k] = _validated_structured_face_metric(
                sqrt(sx^2 + sy^2 + sz^2), sx, sy, sz, "i", i, j, k,
                NG+1 <= i <= Nx+NG+1 && NG+1 <= j <= Ny+NG &&
                    NG+1 <= k <= Nz+NG,
            )
    end

    for k in 1:cell_dims[3], j in 1:node_dims[2], i in 1:cell_dims[1]
        qx, qy, qz = _scmm_quad_area(
            x, y, z, (i, j, k), (i, j, k+1), (i+1, j, k+1), (i+1, j, k),
        )
        @inbounds begin
            sx = qx + (y_dz_i[i,j,k+1] - y_dz_i[i,j,k]) -
                      (y_dz_k[i+1,j,k] - y_dz_k[i,j,k])
            sy = qy + (z_dx_i[i,j,k+1] - z_dx_i[i,j,k]) -
                      (z_dx_k[i+1,j,k] - z_dx_k[i,j,k])
            sz = qz + (x_dy_i[i,j,k+1] - x_dy_i[i,j,k]) -
                      (x_dy_k[i+1,j,k] - x_dy_k[i,j,k])
        end
        metrics.Aj[i,j,k], metrics.nxj[i,j,k], metrics.nyj[i,j,k],
            metrics.nzj[i,j,k] = _validated_structured_face_metric(
                sqrt(sx^2 + sy^2 + sz^2), sx, sy, sz, "j", i, j, k,
                NG+1 <= i <= Nx+NG && NG+1 <= j <= Ny+NG+1 &&
                    NG+1 <= k <= Nz+NG,
            )
    end

    for k in 1:node_dims[3], j in 1:cell_dims[2], i in 1:cell_dims[1]
        qx, qy, qz = _scmm_quad_area(
            x, y, z, (i, j, k), (i+1, j, k), (i+1, j+1, k), (i, j+1, k),
        )
        @inbounds begin
            sx = qx + (y_dz_j[i+1,j,k] - y_dz_j[i,j,k]) -
                      (y_dz_i[i,j+1,k] - y_dz_i[i,j,k])
            sy = qy + (z_dx_j[i+1,j,k] - z_dx_j[i,j,k]) -
                      (z_dx_i[i,j+1,k] - z_dx_i[i,j,k])
            sz = qz + (x_dy_j[i+1,j,k] - x_dy_j[i,j,k]) -
                      (x_dy_i[i,j+1,k] - x_dy_i[i,j,k])
        end
        metrics.Ak[i,j,k], metrics.nxk[i,j,k], metrics.nyk[i,j,k],
            metrics.nzk[i,j,k] = _validated_structured_face_metric(
                sqrt(sx^2 + sy^2 + sz^2), sx, sy, sz, "k", i, j, k,
                NG+1 <= i <= Nx+NG && NG+1 <= j <= Ny+NG &&
                    NG+1 <= k <= Nz+NG+1,
            )
    end
    return metrics
end

@inline function _structured_cmd6_midpoint(values::NTuple{6,T}) where {T}
    return T(75) * (values[4] + values[3]) / T(128) -
           T(25) * (values[5] + values[2]) / T(256) +
           T(3) * (values[6] + values[1]) / T(256)
end

@inline function _structured_scmm_midpoint_from_line(sample_fn, idx::Int, n::Int)
    if 3 <= idx <= n - 3
        return _structured_cmd6_midpoint((
            sample_fn(idx - 2), sample_fn(idx - 1), sample_fn(idx),
            sample_fn(idx + 1), sample_fn(idx + 2), sample_fn(idx + 3),
        ))
    elseif 2 <= idx <= n - 2
        v1 = sample_fn(idx - 1)
        v2 = sample_fn(idx)
        v3 = sample_fn(idx + 1)
        v4 = sample_fn(idx + 2)
        T = typeof(v2)
        return (T(9) * (v2 + v3) - (v1 + v4)) / T(16)
    else
        v1 = sample_fn(clamp(idx, 1, n))
        v2 = sample_fn(clamp(idx + 1, 1, n))
        T = typeof(v1)
        return T(0.5) * (v1 + v2)
    end
end

@inline function _structured_scmm_face_point_i(array, i, j, k)
    nj, nk = size(array, 2), size(array, 3)
    return _structured_scmm_midpoint_from_line(
        kk -> structured_scmm_interp_j(array, i, j, kk, nj), k, nk,
    )
end

@inline function _structured_scmm_face_point_j(array, i, j, k)
    ni, nk = size(array, 1), size(array, 3)
    return _structured_scmm_midpoint_from_line(
        kk -> structured_scmm_interp_i(array, i, j, kk, ni), k, nk,
    )
end

@inline function _structured_scmm_face_point_k(array, i, j, k)
    ni, nj = size(array, 1), size(array, 2)
    return _structured_scmm_midpoint_from_line(
        jj -> structured_scmm_interp_i(array, i, jj, k, ni), j, nj,
    )
end

@inline function _structured_scmm_face_offset_i(array, i, j, k, origin)
    nj, nk = size(array, 2), size(array, 3)
    return _structured_scmm_midpoint_from_line(
        kk -> _structured_scmm_interp_j_rel(array, i, j, kk, nj, origin), k, nk,
    )
end

@inline function _structured_scmm_face_offset_j(array, i, j, k, origin)
    ni, nk = size(array, 1), size(array, 3)
    return _structured_scmm_midpoint_from_line(
        kk -> _structured_scmm_interp_i_rel(array, i, j, kk, ni, origin), k, nk,
    )
end

@inline function _structured_scmm_face_offset_k(array, i, j, k, origin)
    ni, nj = size(array, 1), size(array, 2)
    return _structured_scmm_midpoint_from_line(
        jj -> _structured_scmm_interp_i_rel(array, i, jj, k, ni, origin), j, nj,
    )
end

function finalize_scmm_volumes!(
    metrics::StructuredMetrics, x, y, z,
    Nx::Int, Ny::Int, Nz::Int, NG::Int,
)
    cell_dims = (Nx + 2NG, Ny + 2NG, Nz + 2NG)
    for k in 1:cell_dims[3], j in 1:cell_dims[2], i in 1:cell_dims[1]
        @inbounds x0, y0, z0 = x[i,j,k], y[i,j,k], z[i,j,k]
        area_i_lo = metrics.Ai[i,j,k]
        dot_i_lo = _structured_scmm_face_offset_i(x, i, j, k, x0) *
                       (area_i_lo * metrics.nxi[i,j,k]) +
                   _structured_scmm_face_offset_i(y, i, j, k, y0) *
                       (area_i_lo * metrics.nyi[i,j,k]) +
                   _structured_scmm_face_offset_i(z, i, j, k, z0) *
                       (area_i_lo * metrics.nzi[i,j,k])
        area_i_hi = metrics.Ai[i+1,j,k]
        dot_i_hi = _structured_scmm_face_offset_i(x, i+1, j, k, x0) *
                       (area_i_hi * metrics.nxi[i+1,j,k]) +
                   _structured_scmm_face_offset_i(y, i+1, j, k, y0) *
                       (area_i_hi * metrics.nyi[i+1,j,k]) +
                   _structured_scmm_face_offset_i(z, i+1, j, k, z0) *
                       (area_i_hi * metrics.nzi[i+1,j,k])
        area_j_lo = metrics.Aj[i,j,k]
        dot_j_lo = _structured_scmm_face_offset_j(x, i, j, k, x0) *
                       (area_j_lo * metrics.nxj[i,j,k]) +
                   _structured_scmm_face_offset_j(y, i, j, k, y0) *
                       (area_j_lo * metrics.nyj[i,j,k]) +
                   _structured_scmm_face_offset_j(z, i, j, k, z0) *
                       (area_j_lo * metrics.nzj[i,j,k])
        area_j_hi = metrics.Aj[i,j+1,k]
        dot_j_hi = _structured_scmm_face_offset_j(x, i, j+1, k, x0) *
                       (area_j_hi * metrics.nxj[i,j+1,k]) +
                   _structured_scmm_face_offset_j(y, i, j+1, k, y0) *
                       (area_j_hi * metrics.nyj[i,j+1,k]) +
                   _structured_scmm_face_offset_j(z, i, j+1, k, z0) *
                       (area_j_hi * metrics.nzj[i,j+1,k])
        area_k_lo = metrics.Ak[i,j,k]
        dot_k_lo = _structured_scmm_face_offset_k(x, i, j, k, x0) *
                       (area_k_lo * metrics.nxk[i,j,k]) +
                   _structured_scmm_face_offset_k(y, i, j, k, y0) *
                       (area_k_lo * metrics.nyk[i,j,k]) +
                   _structured_scmm_face_offset_k(z, i, j, k, z0) *
                       (area_k_lo * metrics.nzk[i,j,k])
        area_k_hi = metrics.Ak[i,j,k+1]
        dot_k_hi = _structured_scmm_face_offset_k(x, i, j, k+1, x0) *
                       (area_k_hi * metrics.nxk[i,j,k+1]) +
                   _structured_scmm_face_offset_k(y, i, j, k+1, y0) *
                       (area_k_hi * metrics.nyk[i,j,k+1]) +
                   _structured_scmm_face_offset_k(z, i, j, k+1, z0) *
                       (area_k_hi * metrics.nzk[i,j,k+1])
        volume = (dot_i_hi - dot_i_lo + dot_j_hi - dot_j_lo +
                  dot_k_hi - dot_k_lo) / eltype(x)(3)
        active = NG+1 <= i <= Nx+NG && NG+1 <= j <= Ny+NG &&
                 NG+1 <= k <= Nz+NG
        active && (!isfinite(volume) || volume <= zero(volume)) &&
            throw(DomainError(
                volume,
                "inverted or degenerate cell at metric index ($i, $j, $k): " *
                "signed volume must be finite and strictly positive",
            ))
        # `volume` carries physical units, so comparing it with the
        # dimensionless machine epsilon is invalid.  In SI microscale meshes a
        # perfectly regular cell can have |V| < eps(Float64); zeroing those
        # ghost inverse volumes makes the Jacobian-weighted POINT6 stencil form
        # 1/0 and then NaN.  Ghost orientation is intentionally discarded, but
        # every finite, nonzero geometric volume remains a valid metric value.
        metrics.V[i,j,k] = active ? inv(volume) :
            (isfinite(volume) && !iszero(volume) ?
                inv(abs(volume)) : zero(eltype(x)))
    end
    return metrics
end

function compute_structured_metric_pipeline(
    x, y, z, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    periodic=(false, false, false),
    singularity_edges=nothing,
)
    workspace = compute_scmm_edge_potentials(
        x, y, z, Nx, Ny, Nz, NG;
        singularity_edges=singularity_edges,
    )
    metrics = allocate_structured_metrics(eltype(x), Nx, Ny, Nz, NG)
    finalize_scmm_face_metrics!(metrics, workspace, Nx, Ny, Nz, NG)
    finalize_scmm_volumes!(metrics, x, y, z, Nx, Ny, Nz, NG)
    _enforce_periodic_metric_ghosts!(
        structured_metrics_tuple(metrics)..., Nx, Ny, Nz, NG, periodic,
    )
    return workspace, metrics
end

function compute_fvm_metrics_runtime(
    x, y, z, Nx::Int, Ny::Int, Nz::Int, NG::Int;
    periodic=(false, false, false),
    singularity_edges=nothing,
)
    _, metrics = compute_structured_metric_pipeline(
        x, y, z, Nx, Ny, Nz, NG;
        periodic=periodic,
        singularity_edges=singularity_edges,
    )
    return structured_metrics_tuple(metrics)
end

# =============================================================================
# Metrics caching: save/load from HDF5
# Cache filename includes block ID AND rank indices to avoid race conditions
# =============================================================================
if !isdefined(@__MODULE__, :STRUCTURED_METRIC_ALGORITHM_VERSION)
    const STRUCTURED_METRIC_ALGORITHM_VERSION = 10
end

function _structured_metric_fingerprint(arrays...)
    io = IOBuffer()
    for array in arrays
        values = Array(array)
        write(io, string(eltype(values), ":", join(size(values), ","), ";"))
        write(io, reinterpret(UInt8, vec(values)))
    end
    return bytes2hex(sha1(take!(io)))[1:16]
end

function structured_connectivity_fingerprint(connectivity)
    io = IOBuffer()
    for endpoint in sort(collect(keys(connectivity)))
        conn = connectivity[endpoint]
        write(io, string(endpoint, "->", conn.src_b, ":", conn.src_f, ";",
                         conn.transform.source_for_destination, conn.image_translation))
    end
    return bytes2hex(sha1(take!(io)))[1:16]
end

function save_metrics_to_h5(path, Ai, nxi, nyi, nzi, Aj, nxj, nyj, nzj, Ak, nxk, nyk, nzk, V)
    h5open(path, "w") do f
        f["Areai"] = Ai; f["nxi"] = nxi; f["nyi"] = nyi; f["nzi"] = nzi
        f["Areaj"] = Aj; f["nxj"] = nxj; f["nyj"] = nyj; f["nzj"] = nzj
        f["Areak"] = Ak; f["nxk"] = nxk; f["nyk"] = nyk; f["nzk"] = nzk
        f["Vol"] = V
    end
end

function load_metrics_from_h5(path, ::Type{T}=FT) where {T<:AbstractFloat}
    return h5open(path, "r") do file
        names = (
            "Areai", "nxi", "nyi", "nzi",
            "Areaj", "nxj", "nyj", "nzj",
            "Areak", "nxk", "nyk", "nzk", "Vol",
        )
        return map(name -> T.(read(file[name])), names)
    end
end

function read_structured_mesh_file(path)
    return h5open(path, "r") do file
        dimensions = (
            Int(read(file["Nx"])),
            Int(read(file["Ny"])),
            Int(read(file["Nz"])),
        )
        return dimensions..., read(file["coords"])
    end
end

function _metrics_cache_filename(
    bid, rx, ry, rz, Nx, Ny, Nz, NG, ::Type{T}, periodic,
    ; mesh_fingerprint::AbstractString="none",
      topology_fingerprint::AbstractString="none",
      metric_mode::Symbol=STRUCTURED_METRIC_TOPOLOGY_GHOST,
      metric_order::Int=STRUCTURED_METRIC_LOCAL_CHART_POINTS,
      block_dims::NTuple{3,Int}=(Nx, Ny, Nz),
) where {T<:AbstractFloat}
    periodic_key = join(Int(flag) for flag in periodic)
    mode_key = replace(String(metric_mode), r"[^A-Za-z0-9]" => "")
    return "metrics_cache_b$(bid)_r$(rx)_$(ry)_$(rz)_" *
           "dims$(Nx)x$(Ny)x$(Nz)_ng$(NG)_ft$(nameof(T))_" *
           "bdims$(block_dims[1])x$(block_dims[2])x$(block_dims[3])_" *
           "mode$(mode_key)_order$(metric_order)_" *
           "p$(periodic_key)_mesh$(mesh_fingerprint)_topo$(topology_fingerprint)_" *
           "alg$(STRUCTURED_METRIC_ALGORITHM_VERSION).h5"
end

"""
Load metrics from cache if valid, otherwise compute and cache.
Cache filename includes block AND rank position AND local grid size to prevent race conditions or bounds errors upon re-partitioning.
"""
function load_or_compute_metrics(bid::Int, rx::Int, ry::Int, rz::Int,
                                  x, y, z, Nx::Int, Ny::Int, Nz::Int, NG::Int;
                                  cache_metrics::Bool=true,
                                  periodic=(false, false, false),
                                  topology_fingerprint::AbstractString="none",
                                  singularity_edges=nothing,
                                  metric_mode::Symbol=structured_metric_mode_setting(),
                                  cell_offsets::NTuple{3,Int}=(0, 0, 0),
                                  block_dims::NTuple{3,Int}=(Nx, Ny, Nz),
                                  metric_auxiliary=nothing)
    _mesh_base_mc = isdefined((@__MODULE__), :mesh_dir) ? getfield((@__MODULE__), :mesh_dir) : "MESH"
    mesh_fingerprint = _structured_metric_fingerprint(x, y, z)
    cache_path = joinpath(
        _mesh_base_mc,
        _metrics_cache_filename(
            bid, rx, ry, rz, Nx, Ny, Nz, NG, FT, periodic,
            mesh_fingerprint=mesh_fingerprint,
            topology_fingerprint=topology_fingerprint,
            metric_mode=metric_mode,
            block_dims=block_dims,
        ),
    )
    mesh_path  = joinpath(_mesh_base_mc, "mesh_b$bid.h5")
    metric_sources = (
        joinpath(@__DIR__, "structured_ghost_coordinates.jl"),
        joinpath(@__DIR__, "structured_ghost_expansion.jl"),
        @__FILE__,
        joinpath(@__DIR__, "structured_edge_integrals.jl"),
        joinpath(@__DIR__, "..", "..", "parallel", "halo", "structured_mpi.jl"),
        joinpath(@__DIR__, "..", "..", "parallel", "halo", "structured_mpi_metric_sync.jl"),
        joinpath(@__DIR__, "..", "..", "parallel", "synchronization", "ct_sync.jl"),
        joinpath(@__DIR__, "..", "..", "parallel", "synchronization", "structured_metric_sync.jl"),
    )
    
    # Check if valid cache exists
    cache_newer_than_inputs = isfile(cache_path) &&
        mtime(cache_path) > mtime(mesh_path) &&
        all(source -> isfile(source) && mtime(cache_path) > mtime(source),
            metric_sources)
    metric_coordinates = build_metric_coordinates(
        x, y, z, Nx, Ny, Nz, NG;
        mode=metric_mode,
        cell_offsets=cell_offsets,
        block_dims=block_dims,
    )
    if cache_metrics && cache_newer_than_inputs
        println("    Loading cached metrics from $cache_path")
        metrics = load_metrics_from_h5(cache_path, FT)
        _enforce_periodic_metric_ghosts!(
            metrics..., Nx, Ny, Nz, NG, periodic,
        )
        metric_auxiliary !== nothing &&
            (metric_auxiliary[bid] = (
                metric_coordinates, nothing, StructuredMetrics(metrics...),
            ))
        return cache_path, false, metrics...
    end
    
    # Compute at runtime
    println(
        "    Computing metrics at runtime for block $bid rank ($rx,$ry,$rz) " *
        "with mode=$metric_mode...",
    )
    workspace, metrics = compute_structured_metric_pipeline(
        metric_coordinates.x, metric_coordinates.y, metric_coordinates.z,
        Nx, Ny, Nz, NG;
        periodic=periodic,
        singularity_edges=(metric_mode == STRUCTURED_METRIC_LOCAL_CHART ?
            nothing : singularity_edges),
    )
    metric_auxiliary !== nothing &&
        (metric_auxiliary[bid] = (metric_coordinates, workspace, metrics))
    
    return cache_path, true, structured_metrics_tuple(metrics)...
end
