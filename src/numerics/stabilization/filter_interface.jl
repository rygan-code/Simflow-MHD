export interface_filter_kernel!

# =============================================================================
#  8th-order explicit interface filter with ADAPTIVE σ
#
#  Rationale (revised 2026-06):
#    The earlier rule σ ∝ (1 - lin_phi) GATED the filter OFF wherever the
#    reconstruction was already upwind-biased. That sounds reasonable, but at
#    the butterfly 3-block singularity apply_geometric_smoothness_protection
#    boosts the first 4 layers' phi to [1.0, 1.0, 0.8, 0.6] -> the filter
#    became sigma=0 there, even though those are exactly the cells most prone
#    to 2D odd-even (checkerboard) modes.
#
#    Upwind-bias dampens long-wave error but does NOT dampen 2D high-frequency
#    odd-even modes coming from cross-type metric mismatch / multi-block
#    junctions. The 8th-order filter is the only mechanism that targets that
#    spectrum, so we MUST keep it active there.
#
#    New rule: σ_local = σ_max × (σ_floor + (1 - σ_floor) × phi_local)
#       phi=0 (pure central, smooth interior)  -> σ = σ_floor × σ_max
#       phi=1 (heavily upwind, junction)        -> σ = σ_max
#    σ_floor = 0.5 keeps a baseline filter even in nicely-smooth regions and
#    pushes the strongest filter exactly into the singularity layers.
#
#  Stencil: U_new = U[i] - (σ_local/256) × Δ⁸U[i]
#  Δ⁸U = [1, -8, 28, -56, 70, -56, 28, -8, 1] (binomial coefficients)
#  Requires NG >= 4.  Width: 9 points (-4 to +4).
# =============================================================================

# Returns a multiplier in [0.0, 1.0]:
#   - 0.0 for phi_local <= 0.5 (smooth & Tier-1 C1 interfaces: filter strictly silent)
#   - ramps smoothly (0.0 -> 1.0) over (0.5, 1.0] for Tier-2 severe C0 kinks and
#     multi-block topological singularities.
@inline function _intf_filter_weight(phi_local::T) where T
    return clamp((phi_local - T(0.5)) / T(0.5), zero(T), one(T))
end

@inline function _intf_layer_taper(layer::Int, ::Type{T}) where T
    if layer <= 1
        return one(T)
    elseif layer == 2
        return T(0.75)
    elseif layer == 3
        return T(0.45)
    else
        return T(0.20)
    end
end

@inline function _intf_phi_at(lin_phi, ci::Int, cj::Int, ck::Int, ::Val{1})
    if ndims(lin_phi) == 1
        @inbounds return lin_phi[ci]
    elseif ndims(lin_phi) == 2
        @inbounds return lin_phi[cj, ck]
    else
        @inbounds return lin_phi[ci, cj, ck]
    end
end

@inline function _intf_phi_at(lin_phi, ci::Int, cj::Int, ck::Int, ::Val{D}) where {D}
    if ndims(lin_phi) == 2
        @inbounds return lin_phi[cj, ck]
    else
        @inbounds return lin_phi[ci, cj, ck]
    end
end

@inline function _interface_filter_layer_range(normal_extent, storage_extent, face, num_layers)
    maximum_layer = min(num_layers, 4, normal_extent)
    if isodd(face)
        return max(1, 5 - NG):min(maximum_layer, storage_extent - NG - 4)
    end
    minimum_layer = max(1, NG + normal_extent + 5 - storage_extent)
    return minimum_layer:min(maximum_layer, NG + normal_extent - 4)
end

@inline function _interface_filter_line!(
    U, normal_count::Int, storage_count::Int,
    fid::Int, num_layers::Int, sigma_max,
    lin_phi, i_base::Int, j_base::Int, k_base::Int,
    direction::Val{D},
) where {D}
    layers = _interface_filter_layer_range(
        normal_count, storage_count, fid, num_layers,
    )
    isempty(layers) && return nothing
    endpoint = isodd(fid) ? NG + 1 : normal_count + NG
    step = isodd(fid) ? 1 : -1
    sigma_ft = FT(sigma_max)
    inv256 = FT(1.0) / FT(256.0)
    layer_data = ntuple(Val(4)) do layer
        active = layer in layers
        pos = active ? (endpoint + (layer - 1) * step) : (NG + 1)
        ci = D == 1 ? pos : i_base
        cj = D == 2 ? pos : j_base
        ck = D == 3 ? pos : k_base
        s256 = if !active
            zero(FT)
        else
            phi_val = FT(_intf_phi_at(lin_phi, ci, cj, ck, direction))
            sigma_ft * _intf_filter_weight(phi_val) * _intf_layer_taper(layer, FT) * inv256
        end
        (active=active, i=ci, j=cj, k=ck, s256=s256)
    end
    for m in 1:Ncell_cons
        deltas = ntuple(Val(4)) do idx
            ld = layer_data[idx]
            (ld.active && ld.s256 > zero(FT)) ? ld.s256 * _ct_interface_filter_d8(
                U, ld.i, ld.j, ld.k, m, direction,
            ) : zero(FT)
        end
        for idx in 1:4
            ld = layer_data[idx]
            if ld.active && ld.s256 > zero(FT)
                @inbounds U[ld.i, ld.j, ld.k, m] -= deltas[idx]
            end
        end
    end
    return nothing
end

function interface_filter_kernel!(U, Nx::Int, Ny::Int, Nz::Int, fid::Int, num_layers::Int,
                                   sigma_max, lin_phi)
    i = Int((blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x)
    k_or_j = Int((blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y)

    if fid == 1 || fid == 2
        j_idx = i + NG
        k_idx = k_or_j + NG
        if j_idx <= Ny + NG && k_idx <= Nz + NG
            _interface_filter_line!(
                U, Nx, size(U, 1), fid, num_layers, sigma_max,
                lin_phi, NG + 1, j_idx, k_idx, Val(1),
            )
        end
    elseif fid == 3 || fid == 4
        i_idx = i + NG
        k_idx = k_or_j + NG
        if i_idx <= Nx + NG && k_idx <= Nz + NG
            _interface_filter_line!(
                U, Ny, size(U, 2), fid, num_layers, sigma_max,
                lin_phi, i_idx, NG + 1, k_idx, Val(2),
            )
        end
    elseif fid == 5 || fid == 6
        i_idx = i + NG
        j_idx = k_or_j + NG
        if i_idx <= Nx + NG && j_idx <= Ny + NG
            _interface_filter_line!(
                U, Nz, size(U, 3), fid, num_layers, sigma_max,
                lin_phi, i_idx, j_idx, NG + 1, Val(3),
            )
        end
    end

    return nothing
end

const _FILTER_DELTA_WORKSPACE = Dict{Any, Any}()

function _structured_filter_delta_buffers(template, max_face_blocks::Int, component_count::Int, nvariables::Int)
    root = template
    while root isa Union{SubArray, Base.ReshapedArray}
        root = parent(root)
    end
    key = Base.typename(typeof(root))
    entry = get(_FILTER_DELTA_WORKSPACE, key, nothing)
    if entry !== nothing &&
       size(entry.partials, 1) >= max_face_blocks &&
       size(entry.partials, 2) >= nvariables &&
       size(entry.comp_deltas, 1) >= component_count &&
       size(entry.comp_deltas, 2) >= nvariables
        return entry.partials, entry.comp_deltas
    end
    new_fb = entry === nothing ? max_face_blocks : max(max_face_blocks, size(entry.partials, 1))
    new_cc = entry === nothing ? component_count : max(component_count, size(entry.comp_deltas, 1))
    new_nv = entry === nothing ? nvariables : max(nvariables, size(entry.partials, 2))
    partials = similar(template, Float64, new_fb, new_nv)
    comp_deltas = similar(template, Float64, new_cc, new_nv)
    _FILTER_DELTA_WORKSPACE[key] = (; partials, comp_deltas)
    return partials, comp_deltas
end

function _structured_interface_filter_component_volumes(
    blocks, component_by_block, component_count::Int, comm_world,
)::Vector{Float64}
    totals = structured_interface_filter_conserved_totals(
        blocks, component_by_block, component_count, 1, comm_world,
    )
    vols = Vector{Float64}(undef, component_count)
    for c in 1:component_count
        v = totals[c, 2]
        (isfinite(v) && v > 0.0) || error("invalid physical volume for interface-filter component $c: $v")
        vols[c] = v
    end
    return vols
end

@inline function _intf_delta_layer_s256(
    in_bounds::Bool, l_lo::Int, l_hi::Int, layer::Int,
    endpoint::Int, step::Int, i_base::Int, j_base::Int, k_base::Int,
    sigma_max::FT, inv256::FT, lin_phi, ::Val{D},
)::FT where {D}
    (in_bounds && l_lo <= layer <= l_hi) || return zero(FT)
    pos = endpoint + (layer - 1) * step
    ci = D == 1 ? pos : i_base
    cj = D == 2 ? pos : j_base
    ck = D == 3 ? pos : k_base
    phi_val = FT(_intf_phi_at(lin_phi, ci, cj, ck, Val(D)))
    return sigma_max * _intf_filter_weight(phi_val) * _intf_layer_taper(layer, FT) * inv256
end

function interface_filter_delta_kernel!(
    U, Vol, block_partials,
    Nx::Int32, Ny::Int32, Nz::Int32, fid::Int32, num_layers::Int32,
    sigma_max::FT, lin_phi, nvars::Int32, ::Val{D},
) where {D}
    t1 = Int((blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x)
    t2 = Int((blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y)
    tid = (threadIdx().y - Int32(1)) * blockDim().x + threadIdx().x
    b_lin = (blockIdx().y - Int32(1)) * gridDim().x + blockIdx().x
    shmem = @gpu_static_shmem(Float64, (256,))

    ng = Int(NG)
    if D == 1
        i_base = ng + 1; j_base = t1 + ng; k_base = t2 + ng
        in_bounds = (j_base <= Int(Ny) + ng) && (k_base <= Int(Nz) + ng)
        normal_count = Int(Nx); storage_count = size(U, 1)
    elseif D == 2
        i_base = t1 + ng; j_base = ng + 1; k_base = t2 + ng
        in_bounds = (i_base <= Int(Nx) + ng) && (k_base <= Int(Nz) + ng)
        normal_count = Int(Ny); storage_count = size(U, 2)
    else
        i_base = t1 + ng; j_base = t2 + ng; k_base = ng + 1
        in_bounds = (i_base <= Int(Nx) + ng) && (j_base <= Int(Ny) + ng)
        normal_count = Int(Nz); storage_count = size(U, 3)
    end

    layers = _interface_filter_layer_range(normal_count, storage_count, Int(fid), Int(num_layers))
    l_lo = first(layers)
    l_hi = last(layers)
    endpoint = isodd(fid) ? ng + 1 : normal_count + ng
    step = isodd(fid) ? 1 : -1
    inv256 = FT(1.0) / FT(256.0)
    s1 = _intf_delta_layer_s256(in_bounds, l_lo, l_hi, 1, endpoint, step, i_base, j_base, k_base, sigma_max, inv256, lin_phi, Val(D))
    s2 = _intf_delta_layer_s256(in_bounds, l_lo, l_hi, 2, endpoint, step, i_base, j_base, k_base, sigma_max, inv256, lin_phi, Val(D))
    s3 = _intf_delta_layer_s256(in_bounds, l_lo, l_hi, 3, endpoint, step, i_base, j_base, k_base, sigma_max, inv256, lin_phi, Val(D))
    s4 = _intf_delta_layer_s256(in_bounds, l_lo, l_hi, 4, endpoint, step, i_base, j_base, k_base, sigma_max, inv256, lin_phi, Val(D))
    any_active = (s1 > zero(FT)) || (s2 > zero(FT)) || (s3 > zero(FT)) || (s4 > zero(FT))

    for m in Int32(1):nvars
        t_sum = 0.0
        if any_active
            p1 = endpoint
            p2 = endpoint + step
            p3 = endpoint + 2 * step
            p4 = endpoint + 3 * step
            d1 = s1 > zero(FT) ? s1 * _ct_interface_filter_d8(U, D == 1 ? p1 : i_base, D == 2 ? p1 : j_base, D == 3 ? p1 : k_base, m, Val(D)) : zero(FT)
            d2 = s2 > zero(FT) ? s2 * _ct_interface_filter_d8(U, D == 1 ? p2 : i_base, D == 2 ? p2 : j_base, D == 3 ? p2 : k_base, m, Val(D)) : zero(FT)
            d3 = s3 > zero(FT) ? s3 * _ct_interface_filter_d8(U, D == 1 ? p3 : i_base, D == 2 ? p3 : j_base, D == 3 ? p3 : k_base, m, Val(D)) : zero(FT)
            d4 = s4 > zero(FT) ? s4 * _ct_interface_filter_d8(U, D == 1 ? p4 : i_base, D == 2 ? p4 : j_base, D == 3 ? p4 : k_base, m, Val(D)) : zero(FT)
            if s1 > zero(FT)
                ci = D == 1 ? p1 : i_base; cj = D == 2 ? p1 : j_base; ck = D == 3 ? p1 : k_base
                @inbounds begin
                    U[ci, cj, ck, m] -= d1
                    t_sum += Float64(d1) / Float64(Vol[ci, cj, ck])
                end
            end
            if s2 > zero(FT)
                ci = D == 1 ? p2 : i_base; cj = D == 2 ? p2 : j_base; ck = D == 3 ? p2 : k_base
                @inbounds begin
                    U[ci, cj, ck, m] -= d2
                    t_sum += Float64(d2) / Float64(Vol[ci, cj, ck])
                end
            end
            if s3 > zero(FT)
                ci = D == 1 ? p3 : i_base; cj = D == 2 ? p3 : j_base; ck = D == 3 ? p3 : k_base
                @inbounds begin
                    U[ci, cj, ck, m] -= d3
                    t_sum += Float64(d3) / Float64(Vol[ci, cj, ck])
                end
            end
            if s4 > zero(FT)
                ci = D == 1 ? p4 : i_base; cj = D == 2 ? p4 : j_base; ck = D == 3 ? p4 : k_base
                @inbounds begin
                    U[ci, cj, ck, m] -= d4
                    t_sum += Float64(d4) / Float64(Vol[ci, cj, ck])
                end
            end
        end
        @inbounds shmem[tid] = t_sum
        gpu_sync_threads()
        s = Int32(128)
        while s > Int32(0)
            if tid <= s
                @inbounds shmem[tid] += shmem[tid + s]
            end
            gpu_sync_threads()
            s >>= Int32(1)
        end
        if tid == Int32(1)
            @inbounds block_partials[b_lin, m] = shmem[1]
        end
        gpu_sync_threads()
    end
    return nothing
end

function _structured_filter_delta_accum_kernel!(
    comp_deltas, block_partials, n_face_blocks::Int32, component::Int32, nvars::Int32,
)
    v = threadIdx().x
    v > nvars && return
    acc = 0.0
    @inbounds for b in Int32(1):n_face_blocks
        acc += block_partials[b, v]
    end
    @inbounds comp_deltas[component, v] += acc
    return nothing
end

function _structured_interface_filter_direct_delta_step!(
    blocks, sorted_bids, connectivity, Block_Nprocs,
    component_by_block, component_count::Int, nvariables::Int,
    smax::FT, comm_world, threads,
    cached_comp_vols::Union{Nothing, Vector{Float64}}=nothing,
)
    comp_vols = cached_comp_vols !== nothing ? cached_comp_vols :
        _structured_interface_filter_component_volumes(
            blocks, component_by_block, component_count, comm_world,
        )
    host_deltas = zeros(Float64, component_count, nvariables)
    any_launched = false
    if !isempty(sorted_bids)
        first_b = blocks[first(sorted_bids)]
        max_fb = 1
        for bid in sorted_bids
            b = blocks[bid]
            max_fb = max(
                max_fb,
                cld(Int(b.Ny), 16) * cld(Int(b.Nz), 16),
                cld(Int(b.Nx), 16) * cld(Int(b.Nz), 16),
                cld(Int(b.Nx), 16) * cld(Int(b.Ny), 16),
            )
        end
        partials_d, comp_deltas_d = _structured_filter_delta_buffers(
            first_b.Vol, max_fb, component_count, nvariables,
        )
        fill!(comp_deltas_d, 0.0)
        for bid in sorted_bids
            b = blocks[bid]
            comp = Int32(component_by_block[bid + 1])
            for fid in 1:6
                haskey(connectivity, (b.id, fid)) || continue
                _ms_subdomain_touches_face(fid, b.rx, b.ry, b.rz, Block_Nprocs[b.id + 1]...) || continue
                any_launched = true
                if fid == 1 || fid == 2
                    nbx = cld(Int(b.Ny), 16); nby = cld(Int(b.Nz), 16)
                    @gpu_launch threads=(16, 16) blocks=(nbx, nby) interface_filter_delta_kernel!(
                        b.U, b.Vol, partials_d,
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), Int32(fid), Int32(4),
                        smax, b.intf_filter_i, Int32(nvariables), Val(1),
                    )
                    @gpu_launch threads=(min(nvariables, 32), 1, 1) blocks=(1, 1, 1) _structured_filter_delta_accum_kernel!(
                        comp_deltas_d, partials_d, Int32(nbx * nby), comp, Int32(nvariables),
                    )
                elseif fid == 3 || fid == 4
                    nbx = cld(Int(b.Nx), 16); nby = cld(Int(b.Nz), 16)
                    @gpu_launch threads=(16, 16) blocks=(nbx, nby) interface_filter_delta_kernel!(
                        b.U, b.Vol, partials_d,
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), Int32(fid), Int32(4),
                        smax, b.intf_filter_j, Int32(nvariables), Val(2),
                    )
                    @gpu_launch threads=(min(nvariables, 32), 1, 1) blocks=(1, 1, 1) _structured_filter_delta_accum_kernel!(
                        comp_deltas_d, partials_d, Int32(nbx * nby), comp, Int32(nvariables),
                    )
                else
                    nbx = cld(Int(b.Nx), 16); nby = cld(Int(b.Ny), 16)
                    @gpu_launch threads=(16, 16) blocks=(nbx, nby) interface_filter_delta_kernel!(
                        b.U, b.Vol, partials_d,
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), Int32(fid), Int32(4),
                        smax, b.intf_filter_k, Int32(nvariables), Val(3),
                    )
                    @gpu_launch threads=(min(nvariables, 32), 1, 1) blocks=(1, 1, 1) _structured_filter_delta_accum_kernel!(
                        comp_deltas_d, partials_d, Int32(nbx * nby), comp, Int32(nvariables),
                    )
                end
            end
        end
        if any_launched
            host_view = Array(comp_deltas_d)
            @inbounds for v in 1:nvariables, c in 1:component_count
                host_deltas[c, v] = host_view[c, v]
            end
        end
    end
    any_launched || gpu_sync()
    isdefined(@__MODULE__, :Simflow) && Simflow.mark_transport_synchronized!(; stream=:default)
    global_deltas = MPI.Allreduce(host_deltas, MPI.SUM, comm_world)
    corrections = zeros(FT, component_count, nvariables)
    any_nonzero = false
    for c in 1:component_count
        vol_c = comp_vols[c]
        for v in 1:nvariables
            corr = global_deltas[c, v] / vol_c
            isfinite(corr) || error("non-finite interface-filter correction for component $c variable $v")
            c_ft = FT(corr)
            corrections[c, v] = c_ft
            c_ft != zero(FT) && (any_nonzero = true)
        end
    end
    if any_nonzero
        eff_threads = (Int32(64), Int32(4), Int32(1))
        for block_id in sorted_bids
            block = blocks[block_id]
            component = component_by_block[block_id + 1]
            all(v -> corrections[component, v] == zero(FT), 1:nvariables) && continue
            launch_blocks = (
                cld(block.Nx, eff_threads[1]),
                cld(block.Ny, eff_threads[2]),
                cld(block.Nz, eff_threads[3]),
            )
            if nvariables <= 9
                corr_tup = ntuple(
                    v -> v <= nvariables ? corrections[component, v] : zero(FT),
                    Val(9),
                )
                @gpu_launch threads=eff_threads blocks=launch_blocks structured_interface_filter_conservation_kernel!(
                    block.U, corr_tup, block.Nx, block.Ny, block.Nz, nvariables,
                )
            else
                correction = similar(block.Vol, FT, nvariables)
                copyto!(correction, vec(corrections[component, :]))
                @gpu_launch threads=eff_threads blocks=launch_blocks structured_interface_filter_conservation_kernel!(
                    block.U, correction, block.Nx, block.Ny, block.Nz, nvariables,
                )
            end
        end
        gpu_sync()
    end
    return corrections
end

# CT keeps face-B authoritative. The interface filter therefore limits only
# the conservative correction while holding the LSQ2 cell magnetic field
# fixed. LSQ2 is the same low-order anchor used by FOFC and ghost derivation,
# so a post-FOFC filter pass cannot drive E_tot below K+M unnoticed.
@inline function _ct_interface_filter_theta(
    old_hydro::SVector{6,T}, candidate_hydro::SVector{6,T},
    magnetic::SVector{3,T}, gamma::T,
    minimum_density::T, minimum_pressure::T,
) where {T}
    ct_point6_state_is_admissible(
        candidate_hydro, magnetic, gamma, minimum_density, minimum_pressure,
    ) && return one(T)

    _, _, theta, recoverable = ct_point6_convex_limit(
        candidate_hydro, magnetic, old_hydro, magnetic,
        gamma, minimum_density, minimum_pressure,
    )
    recoverable || return zero(T)
    return clamp(T(0.99) * theta, zero(T), one(T))
end

@inline function _ct_interface_filter_d8(U, i, j, k, m, ::Val{1})
    @inbounds return U[i-4,j,k,m] - FT(8.0)*U[i-3,j,k,m] +
        FT(28.0)*U[i-2,j,k,m] - FT(56.0)*U[i-1,j,k,m] +
        FT(70.0)*U[i,j,k,m] - FT(56.0)*U[i+1,j,k,m] +
        FT(28.0)*U[i+2,j,k,m] - FT(8.0)*U[i+3,j,k,m] +
        U[i+4,j,k,m]
end

@inline function _ct_interface_filter_d8(U, i, j, k, m, ::Val{2})
    @inbounds return U[i,j-4,k,m] - FT(8.0)*U[i,j-3,k,m] +
        FT(28.0)*U[i,j-2,k,m] - FT(56.0)*U[i,j-1,k,m] +
        FT(70.0)*U[i,j,k,m] - FT(56.0)*U[i,j+1,k,m] +
        FT(28.0)*U[i,j+2,k,m] - FT(8.0)*U[i,j+3,k,m] +
        U[i,j+4,k,m]
end


@inline function _ct_interface_filter_d8(U, i, j, k, m, ::Val{3})
    @inbounds return U[i,j,k-4,m] - FT(8.0)*U[i,j,k-3,m] +
        FT(28.0)*U[i,j,k-2,m] - FT(56.0)*U[i,j,k-1,m] +
        FT(70.0)*U[i,j,k,m] - FT(56.0)*U[i,j,k+1,m] +
        FT(28.0)*U[i,j,k+2,m] - FT(8.0)*U[i,j,k+3,m] +
        U[i,j,k+4,m]
end

@inline function _ct_interface_filter_d8_3d(A, i, j, k, ::Val{1})
    @inbounds return A[i-4,j,k] - FT(8.0)*A[i-3,j,k] +
        FT(28.0)*A[i-2,j,k] - FT(56.0)*A[i-1,j,k] +
        FT(70.0)*A[i,j,k] - FT(56.0)*A[i+1,j,k] +
        FT(28.0)*A[i+2,j,k] - FT(8.0)*A[i+3,j,k] +
        A[i+4,j,k]
end

@inline function _ct_interface_filter_d8_3d(A, i, j, k, ::Val{2})
    @inbounds return A[i,j-4,k] - FT(8.0)*A[i,j-3,k] +
        FT(28.0)*A[i,j-2,k] - FT(56.0)*A[i,j-1,k] +
        FT(70.0)*A[i,j,k] - FT(56.0)*A[i,j+1,k] +
        FT(28.0)*A[i,j+2,k] - FT(8.0)*A[i,j+3,k] +
        A[i,j+4,k]
end

@inline function _ct_interface_filter_d8_3d(A, i, j, k, ::Val{3})
    @inbounds return A[i,j,k-4] - FT(8.0)*A[i,j,k-3] +
        FT(28.0)*A[i,j,k-2] - FT(56.0)*A[i,j,k-1] +
        FT(70.0)*A[i,j,k] - FT(56.0)*A[i,j,k+1] +
        FT(28.0)*A[i,j,k+2] - FT(8.0)*A[i,j,k+3] +
        A[i,j,k+4]
end

@inline function _ct_interface_filter_magnetic(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k, B0x_face, B0y_face, B0z_face,
)
    @static if @isdefined(ct_canonical_recover_cell_b)
        # CANONICAL_RECOVERY canonical: R_p(Phi_total, mode) with the SAME mode the Q[B]
        # cache uses; B0 faces folded.
        return ct_canonical_recover_cell_b(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            ct_cell_b_recovery, i, j, k;
            B0x_face=B0x_face, B0y_face=B0y_face, B0z_face=B0z_face,
        )
    else
        return _ct_recover_cell_b_from_face_fluxes(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            CT_CELL_B_LSQ2, i, j, k,
            B0x_face, B0y_face, B0z_face,
        )
    end
end

@inline function _ct_interface_filter_energy_at(
    U, B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k,
)
    # _ct_interface_filter_energy_b0_d8 evaluates offsets -4:+4 reaching deep
    # ghost cells (outside POINT6's interior reach when NG < 6); keep LSQ2 here.
    b0 = @static if @isdefined(ct_canonical_recover_cell_b_lsq2)
        ct_canonical_recover_cell_b_lsq2(
            B0x_face, B0y_face, B0z_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, j, k,
        )
    else
        _ct_recover_cell_b_from_face_fluxes(
            B0x_face, B0y_face, B0z_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            CT_CELL_B_LSQ2, i, j, k, nothing, nothing, nothing,
        )
    end
    @inbounds return U[i, j, k, 5] - FT(0.5) * INV_MU0_SI * (
        b0[1]^2 + b0[2]^2 + b0[3]^2
    )
end

@inline function _ct_interface_filter_energy_b0_d8(
    U, B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k, ::Val{D},
) where {D}
    e_at(offset) = _ct_interface_filter_energy_at(
        U, B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        D == 1 ? i + offset : i,
        D == 2 ? j + offset : j,
        D == 3 ? k + offset : k,
    )
    return e_at(-4) - FT(8.0) * e_at(-3) + FT(28.0) * e_at(-2) -
           FT(56.0) * e_at(-1) + FT(70.0) * e_at(0) - FT(56.0) * e_at(1) +
           FT(28.0) * e_at(2) - FT(8.0) * e_at(3) + e_at(4)
end

@inline function _ct_interface_filter_energy_d8(
    U, E_pert, B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k, direction::Val{D},
) where {D}
    if B0x_face !== nothing && E_pert !== nothing
        # Low-beta conditioning keeps E_pert = U5 - M(B0): filter E_pert
        # directly so spatially varying frozen M(B0) never injects delta^8 M(B0).
        return _ct_interface_filter_d8_3d(E_pert, i, j, k, direction)
    elseif B0x_face !== nothing
        return _ct_interface_filter_energy_b0_d8(
            U, B0x_face, B0y_face, B0z_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, j, k, direction,
        )
    end
    return _ct_interface_filter_d8(U, i, j, k, 5, direction)
end

@inline function _ct_interface_filter_split_mag_energy(
    magnetic::SVector{3,T}, b0::SVector{3,T},
) where {T}
    bx = magnetic[1] - b0[1]
    by = magnetic[2] - b0[2]
    bz = magnetic[3] - b0[3]
    return (b0[1] * bx + b0[2] * by + b0[3] * bz +
            T(0.5) * (bx * bx + by * by + bz * bz)) * T(INV_MU0_SI)
end

@inline function _ct_interface_filter_line!(
    U, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    normal_count::Int, storage_count::Int,
    fid::Int, num_layers::Int, sigma_max, lin_phi,
    gamma, minimum_density, minimum_pressure,
    B0x_face, B0y_face, B0z_face, E_pert,
    i_base::Int, j_base::Int, k_base::Int,
    direction::Val{D},
) where {D}
    layers = _interface_filter_layer_range(
        normal_count, storage_count, fid, num_layers,
    )
    isempty(layers) && return nothing
    endpoint = isodd(fid) ? NG + 1 : normal_count + NG
    step = isodd(fid) ? 1 : -1
    sigma_ft = FT(sigma_max)
    inv256 = FT(1.0) / FT(256.0)
    dummy_hydro = zero(SVector{6,FT})

    # Pass 1 (out-of-place across layers): read unmodified U / E_pert.
    updates = ntuple(Val(4)) do layer
        if layer in layers
            pos = endpoint + (layer - 1) * step
            ci = D == 1 ? pos : i_base
            cj = D == 2 ? pos : j_base
            ck = D == 3 ? pos : k_base
            s256 = begin
                phi_val = FT(_intf_phi_at(lin_phi, ci, cj, ck, direction))
                sigma_ft * _intf_filter_weight(phi_val) * _intf_layer_taper(layer, FT) * inv256
            end
            magnetic = _ct_interface_filter_magnetic(
                Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi,
                Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                ci, cj, ck, B0x_face, B0y_face, B0z_face,
            )
            @inbounds old_hydro = SVector{6,FT}(
                U[ci, cj, ck, 1], U[ci, cj, ck, 2], U[ci, cj, ck, 3],
                U[ci, cj, ck, 4], U[ci, cj, ck, 5], zero(FT),
            )
            d8_e = _ct_interface_filter_energy_d8(
                U, E_pert, B0x_face, B0y_face, B0z_face,
                Areai, nxi, nyi, nzi,
                Areaj, nxj, nyj, nzj,
                Areak, nxk, nyk, nzk,
                ci, cj, ck, direction,
            )
            delta_e = FT(-s256 * d8_e)
            candidate_hydro = SVector{6,FT}(
                old_hydro[1] - s256 * _ct_interface_filter_d8(U, ci, cj, ck, 1, direction),
                old_hydro[2] - s256 * _ct_interface_filter_d8(U, ci, cj, ck, 2, direction),
                old_hydro[3] - s256 * _ct_interface_filter_d8(U, ci, cj, ck, 3, direction),
                old_hydro[4] - s256 * _ct_interface_filter_d8(U, ci, cj, ck, 4, direction),
                old_hydro[5] + delta_e,
                zero(FT),
            )
            use_lowbeta = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
                true
            else
                false
            end
            theta = if use_lowbeta &&
                       E_pert !== nothing && B0x_face !== nothing &&
                       B0y_face !== nothing && B0z_face !== nothing
                b0 = _ct_interface_filter_magnetic(
                    B0x_face, B0y_face, B0z_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    ci, cj, ck, nothing, nothing, nothing,
                )
                delta_m = _ct_interface_filter_split_mag_energy(magnetic, b0)
                @inbounds epert_old = E_pert[ci, cj, ck]
                theta_old_hydro = setindex(old_hydro, epert_old - delta_m, 5)
                theta_cand_hydro = setindex(candidate_hydro, epert_old + delta_e - delta_m, 5)
                FT(_ct_interface_filter_theta(
                    theta_old_hydro, theta_cand_hydro, zero(magnetic),
                    gamma, minimum_density, minimum_pressure,
                ))
            else
                FT(_ct_interface_filter_theta(
                    old_hydro, candidate_hydro, magnetic,
                    gamma, minimum_density, minimum_pressure,
                ))
            end
            (active=true, ci=ci, cj=cj, ck=ck, s256=s256, theta=theta,
             old_hydro=old_hydro, candidate_hydro=candidate_hydro, delta_e=delta_e)
        else
            (active=false, ci=1, cj=1, ck=1, s256=zero(FT), theta=zero(FT),
             old_hydro=dummy_hydro, candidate_hydro=dummy_hydro, delta_e=zero(FT))
        end
    end

    # Pass 2: write U[1:5] and E_pert without cancellation.
    for idx in 1:4
        u = updates[idx]
        if u.active && u.theta != zero(FT)
            if u.theta == one(FT)
                @inbounds for variable in 1:4
                    U[u.ci, u.cj, u.ck, variable] = u.candidate_hydro[variable]
                end
            else
                @inbounds for variable in 1:4
                    U[u.ci, u.cj, u.ck, variable] = u.old_hydro[variable] +
                        u.theta * (u.candidate_hydro[variable] - u.old_hydro[variable])
                end
            end
            @inbounds U[u.ci, u.cj, u.ck, 5] = u.old_hydro[5] + u.theta * u.delta_e
            if E_pert !== nothing
                @inbounds E_pert[u.ci, u.cj, u.ck] += u.theta * u.delta_e
            end
        end
    end

    # Pass 3: out-of-place across layers for extra scalar/GLM components 6:Ncell_cons.
    for variable in 6:Ncell_cons
        deltas = ntuple(Val(4)) do idx
            u = updates[idx]
            (u.active && u.theta != zero(FT)) ?
                _ct_interface_filter_d8(U, u.ci, u.cj, u.ck, variable, direction) :
                zero(FT)
        end
        @inbounds for idx in 1:4
            u = updates[idx]
            if u.active && u.theta != zero(FT)
                old_value = U[u.ci, u.cj, u.ck, variable]
                candidate_value = old_value - u.s256 * deltas[idx]
                U[u.ci, u.cj, u.ck, variable] = u.theta == one(FT) ? candidate_value :
                    old_value + u.theta * (candidate_value - old_value)
            end
        end
    end
    return nothing
end

function ct_interface_filter_kernel!(
    U, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Nx::Int, Ny::Int, Nz::Int, fid::Int, num_layers::Int,
    sigma_max, lin_phi, gamma, minimum_density, minimum_pressure,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
    E_pert=nothing,
)
    i = Int((blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x)
    k_or_j = Int((blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y)

    if fid == 1 || fid == 2
        j_idx = i + NG
        k_idx = k_or_j + NG
        if j_idx <= Ny + NG && k_idx <= Nz + NG
            _ct_interface_filter_line!(
                U, Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
                Nx, size(U, 1), fid, num_layers, sigma_max, lin_phi,
                gamma, minimum_density, minimum_pressure,
                B0x_face, B0y_face, B0z_face, E_pert,
                NG + 1, j_idx, k_idx, Val(1),
            )
        end
    elseif fid == 3 || fid == 4
        i_idx = i + NG
        k_idx = k_or_j + NG
        if i_idx <= Nx + NG && k_idx <= Nz + NG
            _ct_interface_filter_line!(
                U, Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
                Ny, size(U, 2), fid, num_layers, sigma_max, lin_phi,
                gamma, minimum_density, minimum_pressure,
                B0x_face, B0y_face, B0z_face, E_pert,
                i_idx, NG + 1, k_idx, Val(2),
            )
        end
    elseif fid == 5 || fid == 6
        i_idx = i + NG
        j_idx = k_or_j + NG
        if i_idx <= Nx + NG && j_idx <= Ny + NG
            _ct_interface_filter_line!(
                U, Bx_face, By_face, Bz_face,
                Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
                Nz, size(U, 3), fid, num_layers, sigma_max, lin_phi,
                gamma, minimum_density, minimum_pressure,
                B0x_face, B0y_face, B0z_face, E_pert,
                i_idx, j_idx, NG + 1, Val(3),
            )
        end
    end
    return nothing
end

# =============================================================================
# Conservative projection for the interface-only filter
# =============================================================================

"""Return the connected-block component containing each block id.

The interface filter is local to a block side, but conservation is a property
of the complete connected physical domain.  A correction must therefore be
shared by every partition/block in the same connectivity component.
"""
function structured_interface_filter_components(nblocks::Integer, connectivity)
    count = Int(nblocks)
    count > 0 || error("structured interface filtering requires at least one block")
    parent = collect(1:count)

    function find_root(index)
        while parent[index] != index
            parent[index] = parent[parent[index]]
            index = parent[index]
        end
        return index
    end

    function union_blocks!(left, right)
        left_root = find_root(left)
        right_root = find_root(right)
        left_root == right_root && return nothing
        parent[right_root] = left_root
        return nothing
    end

    for ((destination_block, _), connection) in connectivity
        source_block = connection.src_b
        if 0 <= destination_block < count && 0 <= source_block < count
            union_blocks!(destination_block + 1, source_block + 1)
        end
    end

    root_to_component = Dict{Int,Int}()
    component_by_block = Vector{Int}(undef, count)
    for block_index in 1:count
        root = find_root(block_index)
        component_by_block[block_index] = get!(
            root_to_component, root, length(root_to_component) + 1,
        )
    end
    return component_by_block, length(root_to_component)
end

"""Select the same filter/halo graph on every rank, once topology is known."""
function structured_interface_filter_active(enabled::Bool, connectivity, comm_world)
    enabled || return false
    return MPI.Allreduce(Int32(!isempty(connectivity)),MPI.MAX,comm_world) != 0
end

const _FILTER_REDUCE_WORKSPACE = Dict{Any, Any}()

function _filter_reduce_root_array(a)
    root = a
    while root isa Union{SubArray, Base.ReshapedArray}
        root = parent(root)
    end
    return root
end

function _structured_filter_reduce_buffers(
    template, nworkers::Int, mid_len::Int, nslots::Int, nblocks::Int,
)
    key = Base.typename(typeof(_filter_reduce_root_array(template)))
    entry = get(_FILTER_REDUCE_WORKSPACE, key, nothing)
    if entry !== nothing &&
       size(entry.partial, 1) >= nworkers &&
       size(entry.partial, 2) >= nslots &&
       size(entry.partial, 3) >= nblocks &&
       size(entry.mid, 1) >= mid_len &&
       size(entry.mid, 2) >= nslots &&
       size(entry.mid, 3) >= nblocks
        return entry.partial, entry.mid, entry.totals
    end
    new_workers = entry === nothing ? nworkers : max(nworkers, size(entry.partial, 1))
    new_mid = entry === nothing ? mid_len : max(mid_len, size(entry.mid, 1))
    new_slots = entry === nothing ? nslots : max(nslots, size(entry.partial, 2))
    new_blocks = entry === nothing ? nblocks : max(nblocks, size(entry.partial, 3))
    partial = similar(template, Float64, new_workers, new_slots, new_blocks)
    mid = similar(template, Float64, new_mid, new_slots, new_blocks)
    totals = similar(template, Float64, new_slots, new_blocks)
    _FILTER_REDUCE_WORKSPACE[key] = (; partial, mid, totals)
    return partial, mid, totals
end

function _structured_filter_conserved_partial_kernel!(
    partial, U, E_pert, Vol, nxp::Int32, nyp::Int32, nzp::Int32,
    ::Val{5}, nblocks_x::Int32, block_slot::Int32,
)
    tid = threadIdx().x
    bx = blockIdx().x
    bdim = blockDim().x
    worker = (bx - Int32(1)) * bdim + tid
    n_jk = nyp * nzp
    ng = Int32(NG)
    vol_sum = 0.0
    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0
    jk = bx - Int32(1)
    @inbounds while jk < n_jk
        u_jk = jk % UInt32
        u_ny = nyp % UInt32
        k0 = Base.udiv_int(u_jk, u_ny)
        j = ((u_jk - k0 * u_ny) % Int32) + Int32(1)
        k = (k0 % Int32) + Int32(1)
        jj = j + ng
        kk = k + ng
        i = tid
        while i <= nxp
            ii = i + ng
            cell_vol = 1.0 / Float64(Vol[ii, jj, kk])
            vol_sum += cell_vol
            s1 += Float64(U[ii, jj, kk, 1]) * cell_vol
            s2 += Float64(U[ii, jj, kk, 2]) * cell_vol
            s3 += Float64(U[ii, jj, kk, 3]) * cell_vol
            s4 += Float64(U[ii, jj, kk, 4]) * cell_vol
            e_val = (E_pert !== nothing) ? Float64(E_pert[ii, jj, kk]) : Float64(U[ii, jj, kk, 5])
            s5 += e_val * cell_vol
            i += bdim
        end
        jk += nblocks_x
    end
    @inbounds begin
        partial[worker, 1, block_slot] = s1
        partial[worker, 2, block_slot] = s2
        partial[worker, 3, block_slot] = s3
        partial[worker, 4, block_slot] = s4
        partial[worker, 5, block_slot] = s5
        partial[worker, 6, block_slot] = vol_sum
    end
    return
end

function _structured_filter_conserved_partial_kernel!(
    partial, U, E_pert, Vol, nxp::Int32, nyp::Int32, nzp::Int32,
    nvariables::Int32, nblocks_x::Int32, block_slot::Int32,
)
    tid = threadIdx().x
    bx = blockIdx().x
    bdim = blockDim().x
    worker = (bx - Int32(1)) * bdim + tid
    n_jk = nyp * nzp
    ng = Int32(NG)
    vol_sum = 0.0
    if nvariables <= Int32(9)
        s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0
        s6 = 0.0; s7 = 0.0; s8 = 0.0; s9 = 0.0
        jk = bx - Int32(1)
        @inbounds while jk < n_jk
            u_jk = jk % UInt32
            u_ny = nyp % UInt32
            k0 = Base.udiv_int(u_jk, u_ny)
            j = ((u_jk - k0 * u_ny) % Int32) + Int32(1)
            k = (k0 % Int32) + Int32(1)
            jj = j + ng
            kk = k + ng
            i = tid
            while i <= nxp
                ii = i + ng
                cell_vol = 1.0 / Float64(Vol[ii, jj, kk])
                vol_sum += cell_vol
                nvariables >= Int32(1) && (s1 += Float64(U[ii, jj, kk, 1]) * cell_vol)
                nvariables >= Int32(2) && (s2 += Float64(U[ii, jj, kk, 2]) * cell_vol)
                nvariables >= Int32(3) && (s3 += Float64(U[ii, jj, kk, 3]) * cell_vol)
                nvariables >= Int32(4) && (s4 += Float64(U[ii, jj, kk, 4]) * cell_vol)
                if nvariables >= Int32(5)
                    e_val = (E_pert !== nothing) ? Float64(E_pert[ii, jj, kk]) : Float64(U[ii, jj, kk, 5])
                    s5 += e_val * cell_vol
                end
                nvariables >= Int32(6) && (s6 += Float64(U[ii, jj, kk, 6]) * cell_vol)
                nvariables >= Int32(7) && (s7 += Float64(U[ii, jj, kk, 7]) * cell_vol)
                nvariables >= Int32(8) && (s8 += Float64(U[ii, jj, kk, 8]) * cell_vol)
                nvariables >= Int32(9) && (s9 += Float64(U[ii, jj, kk, 9]) * cell_vol)
                i += bdim
            end
            jk += nblocks_x
        end
        @inbounds begin
            nvariables >= Int32(1) && (partial[worker, 1, block_slot] = s1)
            nvariables >= Int32(2) && (partial[worker, 2, block_slot] = s2)
            nvariables >= Int32(3) && (partial[worker, 3, block_slot] = s3)
            nvariables >= Int32(4) && (partial[worker, 4, block_slot] = s4)
            nvariables >= Int32(5) && (partial[worker, 5, block_slot] = s5)
            nvariables >= Int32(6) && (partial[worker, 6, block_slot] = s6)
            nvariables >= Int32(7) && (partial[worker, 7, block_slot] = s7)
            nvariables >= Int32(8) && (partial[worker, 8, block_slot] = s8)
            nvariables >= Int32(9) && (partial[worker, 9, block_slot] = s9)
            partial[worker, nvariables + Int32(1), block_slot] = vol_sum
        end
    else
        @inbounds for v in Int32(1):nvariables
            partial[worker, v, block_slot] = 0.0
        end
        jk = bx - Int32(1)
        @inbounds while jk < n_jk
            u_jk = jk % UInt32
            u_ny = nyp % UInt32
            k0 = Base.udiv_int(u_jk, u_ny)
            j = ((u_jk - k0 * u_ny) % Int32) + Int32(1)
            k = (k0 % Int32) + Int32(1)
            jj = j + ng
            kk = k + ng
            i = tid
            while i <= nxp
                ii = i + ng
                cell_vol = 1.0 / Float64(Vol[ii, jj, kk])
                vol_sum += cell_vol
                for v in Int32(1):nvariables
                    val = (v == Int32(5) && E_pert !== nothing) ? Float64(E_pert[ii, jj, kk]) : Float64(U[ii, jj, kk, v])
                    partial[worker, v, block_slot] += val * cell_vol
                end
                i += bdim
            end
            jk += nblocks_x
        end
        @inbounds partial[worker, nvariables + Int32(1), block_slot] = vol_sum
    end
    return
end

function _structured_filter_collapse_mid_kernel!(
    mid, partial, nworkers::Int32, mid_len::Int32, nslots::Int32, nblocks::Int32,
)
    tid = threadIdx().x
    slot = blockIdx().x
    bidx = blockIdx().y
    (tid > mid_len || slot > nslots || bidx > nblocks) && return
    acc = 0.0
    worker = tid
    @inbounds while worker <= nworkers
        acc += partial[worker, slot, bidx]
        worker += mid_len
    end
    @inbounds mid[tid, slot, bidx] = acc
    return
end

function _structured_filter_collapse_kernel!(
    totals, mid, mid_len::Int32, nslots::Int32, nblocks::Int32,
)
    slot = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    bidx = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    (slot > nslots || bidx > nblocks) && return
    acc = 0.0
    @inbounds for worker in Int32(1):mid_len
        acc += mid[worker, slot, bidx]
    end
    @inbounds totals[slot, bidx] = acc
    return
end

"""Volume-integrated conservative state and physical volume per component."""
function structured_interface_filter_conserved_totals(
    blocks, component_by_block, component_count, nvariables, comm_world,
)
    local_totals = zeros(Float64, component_count, nvariables + 1)
    block_ids = sort!(collect(keys(blocks)))
    if isempty(block_ids)
        return MPI.Allreduce(local_totals, MPI.SUM, comm_world)
    end
    first_block = blocks[first(block_ids)]
    max_nx = 0
    max_n_jk = 0
    max_ncells = 0
    for bid in block_ids
        b = blocks[bid]
        nx_b = max(Int(b.Nx), 0)
        n_jk_b = max(Int(b.Ny), 0) * max(Int(b.Nz), 0)
        nc = nx_b * n_jk_b
        nx_b > max_nx && (max_nx = nx_b)
        n_jk_b > max_n_jk && (max_n_jk = n_jk_b)
        nc > max_ncells && (max_ncells = nc)
    end
    if max_ncells == 0
        return MPI.Allreduce(local_totals, MPI.SUM, comm_world)
    end
    nblocks = length(block_ids)
    tpb = min(64, max(max_nx, 1))
    nblocks_x = min(max(max_n_jk, 1), 256)
    nworkers = tpb * nblocks_x
    mid_len = min(nworkers, 64)
    nslots = nvariables + 1
    partial_d, mid_d, totals_d = _structured_filter_reduce_buffers(
        first_block.Vol, nworkers, mid_len, nslots, nblocks,
    )
    part_threads = (Int32(tpb), Int32(1), Int32(1))
    part_blocks = (Int32(nblocks_x), Int32(1), Int32(1))
    nvar_arg = nvariables == 5 ? Val(5) : Int32(nvariables)
    for (slot_idx, block_id) in enumerate(block_ids)
        block = blocks[block_id]
        use_epert = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
            hasproperty(block, :E_pert) && block.E_pert !== nothing
        else
            false
        end
        epert_arg = use_epert ? block.E_pert : nothing
        @gpu_launch threads=part_threads blocks=part_blocks _structured_filter_conserved_partial_kernel!(
            partial_d, block.U, epert_arg, block.Vol,
            Int32(block.Nx), Int32(block.Ny), Int32(block.Nz),
            nvar_arg, Int32(nblocks_x), Int32(slot_idx),
        )
    end
    @gpu_launch threads=(Int32(mid_len), Int32(1), Int32(1)) blocks=(Int32(nslots), Int32(nblocks), Int32(1)) _structured_filter_collapse_mid_kernel!(
        mid_d, partial_d, Int32(nworkers), Int32(mid_len), Int32(nslots), Int32(nblocks),
    )
    col_tpb = min(nslots, 64)
    col_threads = (Int32(col_tpb), Int32(1), Int32(1))
    col_blocks = (Int32(cld(nslots, col_tpb)), Int32(nblocks), Int32(1))
    @gpu_launch threads=col_threads blocks=col_blocks _structured_filter_collapse_kernel!(
        totals_d, mid_d, Int32(mid_len), Int32(nslots), Int32(nblocks),
    )
    host_totals = Array(totals_d)
    for (slot_idx, block_id) in enumerate(block_ids)
        component = component_by_block[block_id + 1]
        for s in 1:nslots
            local_totals[component, s] += host_totals[s, slot_idx]
        end
    end
    return MPI.Allreduce(local_totals, MPI.SUM, comm_world)
end

"""Uniform density corrections that restore every component integral."""
function structured_interface_filter_conservation_corrections(
    target_totals, current_totals,
)
    size(target_totals) == size(current_totals) || error(
        "interface-filter conservation totals have inconsistent shapes",
    )
    component_count = size(target_totals, 1)
    nvariables = size(target_totals, 2) - 1
    corrections = zeros(FT, component_count, nvariables)
    for component in 1:component_count
        physical_volume = target_totals[component, nvariables + 1]
        isfinite(physical_volume) && physical_volume > 0 || error(
            "invalid physical volume for interface-filter component $component: " *
            "$physical_volume",
        )
        for variable in 1:nvariables
            correction = (
                target_totals[component, variable] -
                current_totals[component, variable]
            ) / physical_volume
            isfinite(correction) || error(
                "non-finite interface-filter correction for component " *
                "$component variable $variable",
            )
            corrections[component, variable] = FT(correction)
        end
    end
    return corrections
end

function structured_interface_filter_conservation_kernel!(
    U, correction::NTuple{9, FT}, nxp, nyp, nzp, nvariables,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii = i + NG
    jj = j + NG
    kk = k + NG
    @inbounds begin
        nvariables >= 1 && (U[ii, jj, kk, 1] += correction[1])
        nvariables >= 2 && (U[ii, jj, kk, 2] += correction[2])
        nvariables >= 3 && (U[ii, jj, kk, 3] += correction[3])
        nvariables >= 4 && (U[ii, jj, kk, 4] += correction[4])
        nvariables >= 5 && (U[ii, jj, kk, 5] += correction[5])
        nvariables >= 6 && (U[ii, jj, kk, 6] += correction[6])
        nvariables >= 7 && (U[ii, jj, kk, 7] += correction[7])
        nvariables >= 8 && (U[ii, jj, kk, 8] += correction[8])
        nvariables >= 9 && (U[ii, jj, kk, 9] += correction[9])
    end
    return
end

function structured_interface_filter_conservation_kernel!(
    U, correction, nxp, nyp, nzp, nvariables,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii = i + NG
    jj = j + NG
    kk = k + NG
    for variable in 1:nvariables
        @inbounds U[ii, jj, kk, variable] += correction[variable]
    end
    return
end

function structured_interface_filter_epert_correction_kernel!(
    E_pert, energy_correction, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    @inbounds E_pert[i + NG, j + NG, k + NG] += energy_correction
    return
end

"""Project an already-filtered state back onto its pre-filter invariants."""
function enforce_structured_interface_filter_conservation!(
    blocks, component_by_block, component_count, nvariables,
    target_totals, comm_world, threads,
)
    current_totals = structured_interface_filter_conserved_totals(
        blocks, component_by_block, component_count, nvariables, comm_world,
    )
    corrections = structured_interface_filter_conservation_corrections(
        target_totals, current_totals,
    )
    eff_threads = (@isdefined(USE_CPU) && USE_CPU) ?
        threads : (Int32(64), Int32(4), Int32(1))
    for block_id in sort!(collect(keys(blocks)))
        block = blocks[block_id]
        component = component_by_block[block_id + 1]
        all(v -> corrections[component, v] == zero(FT), 1:nvariables) && continue
        launch_blocks = (
            cld(block.Nx, eff_threads[1]),
            cld(block.Ny, eff_threads[2]),
            cld(block.Nz, eff_threads[3]),
        )
        if nvariables <= 9
            corr_tup = ntuple(
                v -> v <= nvariables ? corrections[component, v] : zero(FT),
                Val(9),
            )
            @gpu_launch threads=eff_threads blocks=launch_blocks structured_interface_filter_conservation_kernel!(
                block.U, corr_tup, block.Nx, block.Ny, block.Nz, nvariables,
            )
        else
            correction = similar(block.Vol, FT, nvariables)
            copyto!(correction, vec(corrections[component, :]))
            @gpu_launch threads=eff_threads blocks=launch_blocks structured_interface_filter_conservation_kernel!(
                block.U, correction, block.Nx, block.Ny, block.Nz, nvariables,
            )
        end
        if hasproperty(block, :E_pert) && block.E_pert !== nothing &&
           nvariables >= 5
            @gpu_launch threads=eff_threads blocks=launch_blocks structured_interface_filter_epert_correction_kernel!(
                block.E_pert, corrections[component, 5],
                block.Nx, block.Ny, block.Nz,
            )
        end
    end
    gpu_sync()
    return corrections
end

# The uniform conservation projection above is not positivity preserving:
# an energy decrement that is harmless in a dense cell can exhaust the thermal
# energy of a distant low-pressure cell. Keep a pre-filter anchor and limit the
# COMPLETE projected increment with one coefficient per connected component.
# Both endpoints have the same integrals, so their convex combination does too.
function snapshot_structured_interface_filter!(workspaces, blocks)
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        workspace = get!(workspaces, bid) do
            epert = hasproperty(b, :E_pert) ? b.E_pert : nothing
            (U=similar(b.U),
             E_pert=epert === nothing ? nothing : similar(epert),
             theta=similar(b.U, FT, (b.Nx, b.Ny, b.Nz)))
        end
        copyto!(workspace.U, b.U)
        workspace.E_pert === nothing || copyto!(workspace.E_pert, b.E_pert)
    end
    return nothing
end

function structured_interface_filter_projection_theta_kernel!(
    theta, U, anchor, Q, nxp, nyp, nzp, gamma,
    minimum_density, minimum_pressure,
    internal=nothing,
    E_pert=nothing,
    anchor_epert=nothing,
    B0_cell=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i + NG, j + NG, k + NG
    @inbounds begin
        low = SVector{6,FT}(anchor[ii,jj,kk,1], anchor[ii,jj,kk,2],
            anchor[ii,jj,kk,3], anchor[ii,jj,kk,4], anchor[ii,jj,kk,5], zero(FT))
        high = SVector{6,FT}(U[ii,jj,kk,1], U[ii,jj,kk,2],
            U[ii,jj,kk,3], U[ii,jj,kk,4], U[ii,jj,kk,5], zero(FT))
        # The filter changes only cell carriers; authoritative face fluxes and
        # the synchronized pre-filter magnetic cache stay fixed throughout it.
        magnetic = SVector{3,FT}(Q[ii,jj,kk,QBX], Q[ii,jj,kk,QBY], Q[ii,jj,kk,QBZ])
        theta_low = low
        theta_high = high
        theta_mag = magnetic
        used_lowbeta_theta = false
        @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
            if E_pert !== nothing && anchor_epert !== nothing && B0_cell !== nothing
                used_lowbeta_theta = true
                b0 = SVector{3,FT}(B0_cell[ii,jj,kk,1], B0_cell[ii,jj,kk,2], B0_cell[ii,jj,kk,3])
                delta_m = _ct_interface_filter_split_mag_energy(magnetic, b0)
                low_K = low[1] > zero(FT) ? (low[2]^2 + low[3]^2 + low[4]^2) / (FT(2) * low[1]) : zero(FT)
                high_K = high[1] > zero(FT) ? (high[2]^2 + high[3]^2 + high[4]^2) / (FT(2) * high[1]) : zero(FT)
                low_int = anchor_epert[ii,jj,kk] - low_K - delta_m
                high_int = E_pert[ii,jj,kk] - high_K - delta_m
                theta_low = setindex(low, low_K + low_int, 5)
                theta_high = setindex(high, high_K + high_int, 5)
                theta_mag = zero(magnetic)
                if internal !== nothing && low[1] > zero(FT)
                    magnetic_energy = FT(0.5) * INV_MU0_SI * sum(abs2, magnetic)
                    carrier_usable = @static if @isdefined(ct_carrier_usable)
                        ct_carrier_usable(internal[ii,jj,kk])
                    else
                        isfinite(internal[ii,jj,kk]) && internal[ii,jj,kk] > zero(FT)
                    end
                    if low_int < CT_DUAL_E_CONDITION_ENTER * max(low_K + magnetic_energy, eps(FT)) && carrier_usable
                        e_cand = @static if @isdefined(ct_carrier_pressure_candidate)
                            ct_carrier_pressure_candidate(internal[ii,jj,kk], low[1], gamma, low_int)
                        else
                            internal[ii,jj,kk]
                        end
                        thermal_carrier = low_K + e_cand
                        delta_energy = E_pert[ii,jj,kk] - anchor_epert[ii,jj,kk]
                        theta_low = setindex(low, thermal_carrier, 5)
                        theta_high = setindex(high, thermal_carrier + delta_energy, 5)
                    end
                end
            end
        end
        if !used_lowbeta_theta && internal !== nothing && low[1] > zero(FT)
            kinetic = (low[2]^2 + low[3]^2 + low[4]^2) / (FT(2) * low[1])
            magnetic_energy = FT(0.5) * INV_MU0_SI * sum(abs2, magnetic)
            low_int = low[5] - kinetic - magnetic_energy
            carrier_usable = @static if @isdefined(ct_carrier_usable)
                ct_carrier_usable(internal[ii,jj,kk])
            else
                isfinite(internal[ii,jj,kk]) && internal[ii,jj,kk] > zero(FT)
            end
            if low_int < CT_DUAL_E_CONDITION_ENTER * max(kinetic + magnetic_energy, eps(FT)) && carrier_usable
                e_cand = @static if @isdefined(ct_carrier_pressure_candidate)
                    ct_carrier_pressure_candidate(internal[ii,jj,kk], low[1], gamma, low_int)
                else
                    internal[ii,jj,kk]
                end
                thermal_carrier = kinetic + e_cand
                use_lowbeta = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
                    true
                else
                    false
                end
                delta_energy = (use_lowbeta && E_pert !== nothing && anchor_epert !== nothing) ?
                    (E_pert[ii,jj,kk] - anchor_epert[ii,jj,kk]) :
                    (high[5] - low[5])
                theta_high = setindex(high, thermal_carrier + delta_energy, 5)
                theta_low = setindex(low, thermal_carrier, 5)
                theta_mag = zero(magnetic)
            end
        end
        theta[i,j,k] = _ct_interface_filter_theta(
            theta_low, theta_high, theta_mag, gamma, minimum_density, minimum_pressure,
        )
    end
    return
end

function structured_interface_filter_blend_kernel!(
    U, anchor, E_pert, anchor_epert, theta, nxp, nyp, nzp, nvariables,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii, jj, kk = i + NG, j + NG, k + NG
    @inbounds for variable in 1:nvariables
        old = anchor[ii,jj,kk,variable]
        U[ii,jj,kk,variable] = iszero(theta) ? old :
            old + theta * (U[ii,jj,kk,variable] - old)
    end
    if E_pert !== nothing
        @inbounds begin
            old = anchor_epert[ii,jj,kk]
            E_pert[ii,jj,kk] = iszero(theta) ? old :
                old + theta * (E_pert[ii,jj,kk] - old)
        end
    end
    return
end

function structured_interface_filter_internal_commit_kernel!(
    internal, U, anchor, nxp, nyp, nzp,
    E_pert=nothing, anchor_epert=nothing, gamma=nothing,
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return
    ii,jj,kk = i+NG,j+NG,k+NG
    @inbounds begin
        rho_old = anchor[ii,jj,kk,1]
        rho_new = U[ii,jj,kk,1]
        (isfinite(rho_old) && rho_old > zero(FT) &&
         isfinite(rho_new) && rho_new > zero(FT)) || return
        old_kinetic = (anchor[ii,jj,kk,2]^2+anchor[ii,jj,kk,3]^2+anchor[ii,jj,kk,4]^2)/(FT(2)*rho_old)
        new_kinetic = (U[ii,jj,kk,2]^2+U[ii,jj,kk,3]^2+U[ii,jj,kk,4]^2)/(FT(2)*rho_new)
        use_lowbeta = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
            true
        else
            false
        end
        delta_energy = (use_lowbeta && E_pert !== nothing && anchor_epert !== nothing) ?
            (E_pert[ii,jj,kk] - anchor_epert[ii,jj,kk]) :
            (U[ii,jj,kk,5] - anchor[ii,jj,kk,5])
        delta_internal = delta_energy - (new_kinetic - old_kinetic)
        q_old = internal[ii,jj,kk]
        @static if @isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY) && CT_DUAL_ENERGY_CARRIER_ENTROPY
            g = gamma === nothing ? FT(γ) : FT(gamma)
            e_old = ct_carrier_internal_energy(q_old, rho_old, g)
            e_new = e_old + delta_internal
            q_new = ct_carrier_from_internal(e_new, rho_new, g)
            if isfinite(e_old) && e_old > zero(FT) &&
               isfinite(e_new) && e_new > zero(FT) &&
               isfinite(q_new) && q_new > zero(FT)
                internal[ii,jj,kk] = q_new
            end
        else
            e_new = q_old + delta_internal
            if isfinite(q_old) && q_old > zero(FT) &&
               isfinite(e_new) && e_new > zero(FT)
                internal[ii,jj,kk] = e_new
            end
        end
    end
    return
end

"""Keep the projected CT filter increment admissible and component-conservative."""
function limit_structured_interface_filter_projection!(
    blocks, workspaces, component_by_block, component_count, nvariables,
    comm_world, threads, gamma, minimum_density, minimum_pressure,
)
    local_theta = ones(FT, component_count)
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        workspace = workspaces[bid]
        launch_blocks = (cld(b.Nx, threads[1]), cld(b.Ny, threads[2]), cld(b.Nz, threads[3]))
        @gpu_launch threads=threads blocks=launch_blocks structured_interface_filter_projection_theta_kernel!(
            workspace.theta, b.U, workspace.U, b.Q, b.Nx, b.Ny, b.Nz,
            gamma, minimum_density, minimum_pressure,
            hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing,
            hasproperty(b,:E_pert) ? b.E_pert : nothing,
            workspace.E_pert,
            hasproperty(b,:B0_cell) ? b.B0_cell : nothing,
        )
        gpu_sync()
        component = component_by_block[bid + 1]
        local_theta[component] = min(local_theta[component], minimum(workspace.theta))
    end
    component_theta = MPI.Allreduce(local_theta, MPI.MIN, comm_world)
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        theta = component_theta[component_by_block[bid + 1]]
        theta == one(FT) && continue
        workspace = workspaces[bid]
        epert = workspace.E_pert === nothing ? nothing : b.E_pert
        launch_blocks = (cld(b.Nx, threads[1]), cld(b.Ny, threads[2]), cld(b.Nz, threads[3]))
        @gpu_launch threads=threads blocks=launch_blocks structured_interface_filter_blend_kernel!(
            b.U, workspace.U, epert, workspace.E_pert, theta,
            b.Nx, b.Ny, b.Nz, nvariables,
        )
    end
    # Apply the complete accepted filter increment once, including its global
    # conservation projection. Magnetic faces are fixed throughout the filter.
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        internal = hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing
        internal === nothing && continue
        launch_blocks = (cld(b.Nx,threads[1]),cld(b.Ny,threads[2]),cld(b.Nz,threads[3]))
        @gpu_launch threads=threads blocks=launch_blocks structured_interface_filter_internal_commit_kernel!(
            internal,b.U,workspaces[bid].U,b.Nx,b.Ny,b.Nz,
            hasproperty(b,:E_pert) ? b.E_pert : nothing,
            workspaces[bid].E_pert,
            FT(gamma),
        )
    end
    gpu_sync()
    return component_theta
end
