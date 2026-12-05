if !isdefined(@__MODULE__, :StructuredFaceFrame)
    include(joinpath(@__DIR__, "..", "..", "..", "mesh", "topology", "structured_interface_transform.jl"))
end
if !isdefined(@__MODULE__, Symbol("@_rocm_nounroll"))
    macro _rocm_nounroll(ex)
        if isdefined(__module__, :USE_ROCM) && getfield(__module__, :USE_ROCM) === true
            if Meta.isexpr(ex, (:for, :while)) && Meta.isexpr(ex.args[2], :block)
                body = Expr(:block, ex.args[2].args..., Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"),)))
                return esc(Expr(ex.head, ex.args[1], body))
            end
        end
        return esc(ex)
    end
end

@inline function ct_face_tangential_electric(
    magnetic_flux::SVector{3,T}, normal::SVector{3,T},
) where {T}
    return cross(magnetic_flux, normal)
end

# First non-finite WENO7 sample metadata schema:
# [claimed, site, direction, i, j, k, channel, schema_version].
const CT_WENO7_FAIL_META_LEN = 8
const CT_WENO7_FAIL_SCHEMA_VERSION = Int32(1)
const CT_WENO7_FAIL_CLAIMED = 1
const CT_WENO7_FAIL_SITE = 2
const CT_WENO7_FAIL_DIRECTION = 3
const CT_WENO7_FAIL_I = 4
const CT_WENO7_FAIL_J = 5
const CT_WENO7_FAIL_K = 6
const CT_WENO7_FAIL_CHANNEL = 7
const CT_WENO7_FAIL_VERSION = 8

@inline function _ct_weno7_try_claim!(fail_meta)
    @static if @isdefined(gpu_atomic_cas!)
        return gpu_atomic_cas!(
            fail_meta, CT_WENO7_FAIL_CLAIMED, Int32(0), Int32(1),
        ) == Int32(0)
    elseif @isdefined(USE_CUDA) && USE_CUDA
        return CUDA.atomic_cas!(
            pointer(fail_meta), Int32(0), Int32(1),
        ) == Int32(0)
    else
        return Core.Intrinsics.atomic_pointerreplace(
            pointer(fail_meta), Int32(0), Int32(1),
            :acquire_release, :acquire,
        ).success
    end
end

@inline function ct_weno7_record_nonfinite_if_needed!(
    fail_meta, fail_value, value,
    site::Int32, direction::Int32,
    i::Int32, j::Int32, k::Int32, channel::Int32,
)
    if !isfinite(value) && _ct_weno7_try_claim!(fail_meta)
        @inbounds begin
            fail_meta[CT_WENO7_FAIL_SITE] = site
            fail_meta[CT_WENO7_FAIL_DIRECTION] = direction
            fail_meta[CT_WENO7_FAIL_I] = i
            fail_meta[CT_WENO7_FAIL_J] = j
            fail_meta[CT_WENO7_FAIL_K] = k
            fail_meta[CT_WENO7_FAIL_CHANNEL] = channel
            fail_meta[CT_WENO7_FAIL_VERSION] = CT_WENO7_FAIL_SCHEMA_VERSION
            fail_value[1] = value
        end
    end
    return nothing
end

function ct_weno7_validate_finite_kernel!(
    fail_meta, fail_value, array, site::Int32, direction::Int32,
    n1::Int32, n2::Int32, n3::Int32, nchannels::Int32,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > n1 || j > n2 || k > n3
        return
    end
    @inbounds for channel in Int32(1):nchannels
        ct_weno7_record_nonfinite_if_needed!(
            fail_meta, fail_value, array[i, j, k, channel], site, direction,
            Int32(i), Int32(j), Int32(k), Int32(channel),
        )
    end
    return
end

function ct_weno7_reset_failure!(fail_meta, fail_value)
    fill!(fail_meta, Int32(0))
    fill!(fail_value, zero(eltype(fail_value)))
    return nothing
end

function ct_weno7_check_failure!(
    fail_meta, fail_value; rank::Int, block::Int, rk_stage::Int,
)::Nothing
    meta = Array(fail_meta)
    meta[CT_WENO7_FAIL_CLAIMED] == Int32(0) && return nothing
    msg = if length(meta) != CT_WENO7_FAIL_META_LEN
        "Invalid WENO7 failure metadata length=$(length(meta)); " *
        "expected=$CT_WENO7_FAIL_META_LEN"
    else
        raw_value = Array(fail_value)[1]
        "Non-finite WENO7 CT sample: rank=$rank block=$block " *
        "rk_stage=$rk_stage site=$(meta[CT_WENO7_FAIL_SITE]) " *
        "direction=$(meta[CT_WENO7_FAIL_DIRECTION]) " *
        "i=$(meta[CT_WENO7_FAIL_I]) j=$(meta[CT_WENO7_FAIL_J]) " *
        "k=$(meta[CT_WENO7_FAIL_K]) " *
        "channel=$(meta[CT_WENO7_FAIL_CHANNEL]) " *
        "version=$(meta[CT_WENO7_FAIL_VERSION]) value=$raw_value"
    end
    if @isdefined(MPI) && MPI.Initialized() && MPI.Comm_size(MPI.COMM_WORLD) > 1
        println(stderr, msg)
        flush(stderr)
        MPI.Abort(MPI.COMM_WORLD, 1)
    end
    error(msg)
end

@inline function ct_weno7_upwind_pair(
    left::T, right::T, weight::T,
) where {T}
    bounded = min(one(T), max(zero(T), weight))
    return bounded*left + (one(T)-bounded)*right
end

@inline function ct_cmd6_edge_vector(pm2, pm1, p0, p1, p2, p3)
    T = eltype(p0)
    return T(75)/T(64)*(p1-p0) - T(25)/T(384)*(p2-pm1) +
           T(3)/T(640)*(p3-pm2)
end

@inline function ct_weno7_midpoint_integrand(
    b_left::SVector{7,T}, b_right::SVector{7,T},
    c_left::SVector{7,T}, c_right::SVector{7,T},
    wc_left::SVector{7,T}, wc_right::SVector{7,T},
    wb_left::SVector{7,T}, wb_right::SVector{7,T},
    ss_b::T, ss_c::T,
) where {T}
    eb_l = weno7_point_face_left(b_left, ss_b)
    eb_r = weno7_point_face_right(b_right, ss_b)
    ec_l = weno7_point_face_left(c_left, ss_c)
    ec_r = weno7_point_face_right(c_right, ss_c)
    # Axis-C weight upwinds cache_b along axis C; axis-B weight upwinds cache_c along axis B.
    wc = (weno7_point_face_left(wc_left, ss_c) +
          weno7_point_face_right(wc_right, ss_c))/T(2)
    wb = (weno7_point_face_left(wb_left, ss_b) +
          weno7_point_face_right(wb_right, ss_b))/T(2)
    edge_b = ct_weno7_upwind_pair(eb_l, eb_r, wc)
    edge_c = ct_weno7_upwind_pair(ec_l, ec_r, wb)
    return (edge_b+edge_c)/T(2)
end

@inline ct_weno7_midpoint_integrand(
    b_left::SVector{7,T}, b_right::SVector{7,T},
    c_left::SVector{7,T}, c_right::SVector{7,T},
    weight_for_b::SVector{7,T}, weight_for_c::SVector{7,T},
    ss_b::T, ss_c::T,
) where {T} = ct_weno7_midpoint_integrand(
    b_left, b_right, c_left, c_right,
    weight_for_b, weight_for_b, weight_for_c, weight_for_c,
    ss_b, ss_c,
)

@inline function ct_weno7_manufactured_electric(
    point::SVector{3,T},
) where {T}
    k1 = SVector{3,T}(one(T), T(2), -one(T))
    k2 = SVector{3,T}(-T(2), one(T), one(T))
    k3 = SVector{3,T}(one(T), -one(T), T(2))
    return SVector{3,T}(
        sin(dot(k1, point)),
        cos(dot(k2, point)),
        sin(dot(k3, point)),
    )
end

@inline function ct_weno7_symmetric_sinc(delta::T) where {T}
    if abs(delta) <= sqrt(eps(T))
        return one(T) - delta*delta/T(24)
    end
    return T(2)*sin(delta/T(2))/delta
end

@inline function ct_weno7_exact_segment_integral(
    p0::SVector{3,T}, p1::SVector{3,T},
) where {T}
    k1 = SVector{3,T}(one(T), T(2), -one(T))
    k2 = SVector{3,T}(-T(2), one(T), one(T))
    k3 = SVector{3,T}(one(T), -one(T), T(2))
    d = p1-p0
    midpoint = (p0+p1)/T(2)
    average_e = SVector{3,T}(
        sin(dot(k1, midpoint))*ct_weno7_symmetric_sinc(dot(k1, d)),
        cos(dot(k2, midpoint))*ct_weno7_symmetric_sinc(dot(k2, d)),
        sin(dot(k3, midpoint))*ct_weno7_symmetric_sinc(dot(k3, d)),
    )
    return dot(d, average_e)
end

@inline function _ct_weno7_edge_point(
    x, y, z, direction::Int32,
    si::Int32, sj::Int32, sk::Int32, offset::Int32,
)
    ii = direction == Int32(1) ? si+offset : si
    jj = direction == Int32(2) ? sj+offset : sj
    kk = direction == Int32(3) ? sk+offset : sk
    T = eltype(x)
    @inbounds return SVector{3,T}(x[ii,jj,kk], y[ii,jj,kk], z[ii,jj,kk])
end

@inline function _ct_weno7_runtime_edge_vector(
    x, y, z, direction::Int32,
    si::Int32, sj::Int32, sk::Int32,
    nxp::Int32, nyp::Int32, nzp::Int32,
)
    tangent_extent = direction == Int32(1) ? nxp+Int32(2NG) :
                     (direction == Int32(2) ? nyp+Int32(2NG) :
                                              nzp+Int32(2NG))
    tangent_index = direction == Int32(1) ? si :
                    (direction == Int32(2) ? sj : sk)
    # The outer two physical-boundary halo segments cannot support centered
    # CMD6. They are outside the formal core, so extend its nearest value.
    centered_index = min(max(tangent_index, Int32(3)), tangent_extent-Int32(2))
    ci = direction == Int32(1) ? centered_index : si
    cj = direction == Int32(2) ? centered_index : sj
    ck = direction == Int32(3) ? centered_index : sk
    return ct_cmd6_edge_vector(
        _ct_weno7_edge_point(x, y, z, direction, ci, cj, ck, Int32(-2)),
        _ct_weno7_edge_point(x, y, z, direction, ci, cj, ck, Int32(-1)),
        _ct_weno7_edge_point(x, y, z, direction, ci, cj, ck, Int32(0)),
        _ct_weno7_edge_point(x, y, z, direction, ci, cj, ck, Int32(1)),
        _ct_weno7_edge_point(x, y, z, direction, ci, cj, ck, Int32(2)),
        _ct_weno7_edge_point(x, y, z, direction, ci, cj, ck, Int32(3)),
    )
end

@inline function _ct_weno7_cache_component(
    cache, ::Val{1}, si::Int32, sj::Int32, sk::Int32, component::Int,
)
    ci = si-Int32(NG)
    @inbounds return cache[ci,sj,sk,component]
end

@inline function _ct_weno7_cache_component(
    cache, ::Val{2}, si::Int32, sj::Int32, sk::Int32, component::Int,
)
    cj = sj-Int32(NG)
    @inbounds return cache[si,cj,sk,component]
end

@inline function _ct_weno7_cache_component(
    cache, ::Val{3}, si::Int32, sj::Int32, sk::Int32, component::Int,
)
    ck = sk-Int32(NG)
    @inbounds return cache[si,sj,ck,component]
end

@inline _ct_weno7_cache_weight(cache, ::Val{1}, si::Int32, sj::Int32, sk::Int32) =
    (@inbounds cache[si-Int32(NG),sj,sk,4])
@inline _ct_weno7_cache_weight(cache, ::Val{2}, si::Int32, sj::Int32, sk::Int32) =
    (@inbounds cache[si,sj-Int32(NG),sk,4])
@inline _ct_weno7_cache_weight(cache, ::Val{3}, si::Int32, sj::Int32, sk::Int32) =
    (@inbounds cache[si,sj,sk-Int32(NG),4])

@inline function _ct_weno7_shift_index(
    si::Int32, sj::Int32, sk::Int32, direction::Int, offset::Int32,
)
    return (
        direction == 1 ? si+offset : si,
        direction == 2 ? sj+offset : sj,
        direction == 3 ? sk+offset : sk,
    )
end

@inline function _ct_weno7_eval_point_left_or_right(v::SVector{7,T}, ::Val{SIDE}) where {T,SIDE}
    @static if @isdefined(_weno7_point_face_left_device)
        if SIDE == 1
            return _weno7_point_face_left_device(v[1], v[2], v[3], v[4], v[5], v[6], v[7])
        else
            return _weno7_point_face_left_device(v[7], v[6], v[5], v[4], v[3], v[2], v[1])
        end
    elseif @isdefined(_weno7_point_face_left_noinline)
        if SIDE == 1
            return _weno7_point_face_left_noinline(v[1], v[2], v[3], v[4], v[5], v[6], v[7])
        else
            return _weno7_point_face_left_noinline(v[7], v[6], v[5], v[4], v[3], v[2], v[1])
        end
    else
        return SIDE == 1 ? weno7_point_face_left(v, one(T)) : weno7_point_face_right(v, one(T))
    end
end

@inline function _ct_weno7_eval_cache_pair(
    cache, ::Val{CACHE_DIR}, ::Val{SHIFT_AXIS},
    si::Int32, sj::Int32, sk::Int32, component::Int, ::Type{T},
) where {CACHE_DIR,SHIFT_AXIS,T}
    val_l = zero(T)
    val_r = zero(T)
    @_rocm_nounroll for side in Int32(0):Int32(1)
        base = side == Int32(0) ? Int32(-5) : Int32(-4)
        s1 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(1))
        s2 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(2))
        s3 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(3))
        s4 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(4))
        s5 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(5))
        s6 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(6))
        s7 = _ct_weno7_shift_index(si, sj, sk, SHIFT_AXIS, base + Int32(7))
        v1 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s1[1], s1[2], s1[3], component)
        v2 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s2[1], s2[2], s2[3], component)
        v3 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s3[1], s3[2], s3[3], component)
        v4 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s4[1], s4[2], s4[3], component)
        v5 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s5[1], s5[2], s5[3], component)
        v6 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s6[1], s6[2], s6[3], component)
        v7 = _ct_weno7_cache_component(cache, Val(CACHE_DIR), s7[1], s7[2], s7[3], component)
        a1 = side == Int32(0) ? v1 : v7
        a2 = side == Int32(0) ? v2 : v6
        a3 = side == Int32(0) ? v3 : v5
        a4 = v4
        a5 = side == Int32(0) ? v5 : v3
        a6 = side == Int32(0) ? v6 : v2
        a7 = side == Int32(0) ? v7 : v1
        res = @static if @isdefined(_weno7_point_face_left_device)
            _weno7_point_face_left_device(a1, a2, a3, a4, a5, a6, a7)
        elseif @isdefined(_weno7_point_face_left_noinline)
            _weno7_point_face_left_noinline(a1, a2, a3, a4, a5, a6, a7)
        else
            weno7_point_face_left(SVector{7,T}(a1, a2, a3, a4, a5, a6, a7), one(T))
        end
        if side == Int32(0)
            val_l = res
        else
            val_r = res
        end
    end
    return val_l, val_r
end

@inline function _ct_weno7_midpoint_direction(
    cache_b, cache_c, ::Val{B}, ::Val{C},
    si::Int32, sj::Int32, sk::Int32, edge_vector,
    skip_zero_components::Bool=false,
) where {B,C}
    T = eltype(edge_vector)
    wc_l, wc_r = _ct_weno7_eval_cache_pair(cache_c, Val(C), Val(B), si, sj, sk, 4, T)
    wb_l, wb_r = _ct_weno7_eval_cache_pair(cache_b, Val(B), Val(C), si, sj, sk, 4, T)
    wc = (wc_l + wc_r) / T(2)
    wb = (wb_l + wb_r) / T(2)
    acc = zero(T)
    @_rocm_nounroll for component in 1:3
        ev_c = edge_vector[component]
        if !(skip_zero_components && iszero(ev_c))
            eb_l, eb_r = _ct_weno7_eval_cache_pair(cache_b, Val(B), Val(C), si, sj, sk, component, T)
            ec_l, ec_r = _ct_weno7_eval_cache_pair(cache_c, Val(C), Val(B), si, sj, sk, component, T)
            edge_b = ct_weno7_upwind_pair(eb_l, eb_r, wc)
            edge_c = ct_weno7_upwind_pair(ec_l, ec_r, wb)
            acc += ev_c * ((edge_b + edge_c) / T(2))
        end
    end
    return acc
end

@inline function _ct_weno7_edge_midpoint_impl!(
    scratch, ::Val{D}, cache_i, cache_j, cache_k, x, y, z,
    fail_meta, fail_value, rk_stage, nxp, nyp, nzp,
    periodic_axis::Bool,
) where {D}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    lo_t = max(Int32(1), ng - Int32(2))
    if D == 1
        if periodic_axis
            if i > nxp || j > nyp + Int32(1) || k > nzp + Int32(1); return; end
            si, sj, sk = Int32(i) + ng, Int32(j) + ng, Int32(k) + ng
        else
            hi_t = min(nxp + Int32(2) * ng, nxp + ng + Int32(3))
            if i < lo_t || i > hi_t || j > nyp + Int32(1) || k > nzp + Int32(1); return; end
            si, sj, sk = Int32(i), Int32(j) + ng, Int32(k) + ng
        end
        edge_vector = _ct_weno7_runtime_edge_vector(x, y, z, Int32(1), si, sj, sk, nxp, nyp, nzp)
        value = _ct_weno7_midpoint_direction(cache_j, cache_k, Val(2), Val(3), si, sj, sk, edge_vector, true)
    elseif D == 2
        if periodic_axis
            if i > nxp + Int32(1) || j > nyp || k > nzp + Int32(1); return; end
            si, sj, sk = Int32(i) + ng, Int32(j) + ng, Int32(k) + ng
        else
            hi_t = min(nyp + Int32(2) * ng, nyp + ng + Int32(3))
            if i > nxp + Int32(1) || j < lo_t || j > hi_t || k > nzp + Int32(1); return; end
            si, sj, sk = Int32(i) + ng, Int32(j), Int32(k) + ng
        end
        edge_vector = _ct_weno7_runtime_edge_vector(x, y, z, Int32(2), si, sj, sk, nxp, nyp, nzp)
        value = _ct_weno7_midpoint_direction(cache_i, cache_k, Val(1), Val(3), si, sj, sk, edge_vector, true)
    else
        if periodic_axis
            if i > nxp + Int32(1) || j > nyp + Int32(1) || k > nzp; return; end
            si, sj, sk = Int32(i) + ng, Int32(j) + ng, Int32(k) + ng
        else
            hi_t = min(nzp + Int32(2) * ng, nzp + ng + Int32(3))
            if i > nxp + Int32(1) || j > nyp + Int32(1) || k < lo_t || k > hi_t; return; end
            si, sj, sk = Int32(i) + ng, Int32(j) + ng, Int32(k)
        end
        edge_vector = _ct_weno7_runtime_edge_vector(x, y, z, Int32(3), si, sj, sk, nxp, nyp, nzp)
        value = _ct_weno7_midpoint_direction(cache_i, cache_j, Val(1), Val(2), si, sj, sk, edge_vector, true)
    end
    @inbounds scratch[si, sj, sk] = value
    ct_weno7_record_nonfinite_if_needed!(
        fail_meta, fail_value, value, Int32(2), Int32(D),
        Int32(si), Int32(sj), Int32(sk), Int32(1),
    )
    return
end

function ct_weno7_edge_midpoint_kernel!(
    scratch, direction::Int32, cache_i, cache_j, cache_k, x, y, z,
    fail_meta, fail_value, rk_stage, nxp, nyp, nzp,
)
    if direction == Int32(1)
        _ct_weno7_edge_midpoint_impl!(
            scratch, Val(1), cache_i, cache_j, cache_k, x, y, z,
            fail_meta, fail_value, rk_stage, nxp, nyp, nzp, false,
        )
    elseif direction == Int32(2)
        _ct_weno7_edge_midpoint_impl!(
            scratch, Val(2), cache_i, cache_j, cache_k, x, y, z,
            fail_meta, fail_value, rk_stage, nxp, nyp, nzp, false,
        )
    else
        _ct_weno7_edge_midpoint_impl!(
            scratch, Val(3), cache_i, cache_j, cache_k, x, y, z,
            fail_meta, fail_value, rk_stage, nxp, nyp, nzp, false,
        )
    end
    return
end

function ct_weno7_edge_midpoint_kernel!(
    scratch, ::Val{D}, cache_i, cache_j, cache_k, x, y, z,
    fail_meta, fail_value, rk_stage, nxp, nyp, nzp,
    periodic_axis::Bool=false,
) where {D}
    _ct_weno7_edge_midpoint_impl!(
        scratch, Val(D), cache_i, cache_j, cache_k, x, y, z,
        fail_meta, fail_value, rk_stage, nxp, nyp, nzp, periodic_axis,
    )
    return
end

function ct_weno7_periodic_cache_axis_kernel!(
    cache, ::Val{DIR}, ::Val{AXIS},
    nxp::Int32, nyp::Int32, nzp::Int32,
) where {DIR,AXIS}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    n1 = DIR == 1 ? nxp + Int32(1) : nxp + Int32(2) * ng
    n2 = DIR == 2 ? nyp + Int32(1) : nyp + Int32(2) * ng
    n3 = DIR == 3 ? nzp + Int32(1) : nzp + Int32(2) * ng
    if AXIS == 1
        if i > ng || j > n2 || k > n3; return; end
        src_lo = ng + (mod1(Int(nxp) + 1 - Int(i), Int(nxp)) % Int32)
        src_hi = ng + (mod1(Int(i), Int(nxp)) % Int32)
        @inbounds for c in 1:4
            cache[ng + Int32(1) - i, j, k, c] = cache[src_lo, j, k, c]
            cache[ng + nxp + i, j, k, c] = cache[src_hi, j, k, c]
        end
    elseif AXIS == 2
        if i > n1 || j > ng || k > n3; return; end
        src_lo = ng + (mod1(Int(nyp) + 1 - Int(j), Int(nyp)) % Int32)
        src_hi = ng + (mod1(Int(j), Int(nyp)) % Int32)
        @inbounds for c in 1:4
            cache[i, ng + Int32(1) - j, k, c] = cache[i, src_lo, k, c]
            cache[i, ng + nyp + j, k, c] = cache[i, src_hi, k, c]
        end
    else
        if i > n1 || j > n2 || k > ng; return; end
        src_lo = ng + (mod1(Int(nzp) + 1 - Int(k), Int(nzp)) % Int32)
        src_hi = ng + (mod1(Int(k), Int(nzp)) % Int32)
        @inbounds for c in 1:4
            cache[i, j, ng + Int32(1) - k, c] = cache[i, j, src_lo, c]
            cache[i, j, ng + nzp + k, c] = cache[i, j, src_hi, c]
        end
    end
    return
end

function ct_weno7_periodic_point_halo_kernel!(
    scratch, direction, periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    ng = Int32(NG)
    if direction == Int32(1) && periodic_x
        if i > ng || j > nyp+Int32(1) || k > nzp+Int32(1); return; end
        sj, sk = Int32(j)+ng, Int32(k)+ng
        src_lo = ng + (mod1(Int(nxp) + 1 - Int(i), Int(nxp)) % Int32)
        src_hi = ng + (mod1(Int(i), Int(nxp)) % Int32)
        @inbounds begin
            scratch[ng+Int32(1)-i,sj,sk] = scratch[src_lo,sj,sk]
            scratch[ng+nxp+i,sj,sk] = scratch[src_hi,sj,sk]
        end
    elseif direction == Int32(2) && periodic_y
        if i > nxp+Int32(1) || j > ng || k > nzp+Int32(1); return; end
        si, sk = Int32(i)+ng, Int32(k)+ng
        src_lo = ng + (mod1(Int(nyp) + 1 - Int(j), Int(nyp)) % Int32)
        src_hi = ng + (mod1(Int(j), Int(nyp)) % Int32)
        @inbounds begin
            scratch[si,ng+Int32(1)-j,sk] = scratch[si,src_lo,sk]
            scratch[si,ng+nyp+j,sk] = scratch[si,src_hi,sk]
        end
    elseif direction == Int32(3) && periodic_z
        if i > nxp+Int32(1) || j > nyp+Int32(1) || k > ng; return; end
        si, sj = Int32(i)+ng, Int32(j)+ng
        src_lo = ng + (mod1(Int(nzp) + 1 - Int(k), Int(nzp)) % Int32)
        src_hi = ng + (mod1(Int(k), Int(nzp)) % Int32)
        @inbounds begin
            scratch[si,sj,ng+Int32(1)-k] = scratch[si,sj,src_lo]
            scratch[si,sj,ng+nzp+k] = scratch[si,sj,src_hi]
        end
    end
    return
end

function ct_weno7_edge_line_kernel!(
    Eedge, scratch, direction, fail_meta, fail_value,
    rk_stage, nxp, nyp, nzp,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    ng = Int32(NG)
    if direction == Int32(1)
        if i > nxp || j > nyp+Int32(1) || k > nzp+Int32(1); return; end
    elseif direction == Int32(2)
        if i > nxp+Int32(1) || j > nyp || k > nzp+Int32(1); return; end
    else
        if i > nxp+Int32(1) || j > nyp+Int32(1) || k > nzp; return; end
    end
    si, sj, sk = Int32(i)+ng, Int32(j)+ng, Int32(k)+ng
    T = eltype(scratch)
    values = SVector{7,T}(ntuple(Val(7)) do sample
        offset = Int32(sample-4)
        ii = direction == Int32(1) ? si+offset : si
        jj = direction == Int32(2) ? sj+offset : sj
        kk = direction == Int32(3) ? sk+offset : sk
        @inbounds scratch[ii,jj,kk]
    end)
    value = weno7_gauss4_integral(values)
    @inbounds Eedge[i,j,k] = value
    if !isfinite(value)
        gauss_values = SVector{4,T}(
            weno7_gauss_value(values, Val(1)),
            weno7_gauss_value(values, Val(2)),
            weno7_gauss_value(values, Val(3)),
            weno7_gauss_value(values, Val(4)),
        )
        for quadrature_node in Int32(1):Int32(4)
            ct_weno7_record_nonfinite_if_needed!(
                fail_meta, fail_value, gauss_values[quadrature_node],
                Int32(3), Int32(direction),
                Int32(i), Int32(j), Int32(k), quadrature_node,
            )
        end
        ct_weno7_record_nonfinite_if_needed!(
            fail_meta, fail_value, value, Int32(4), Int32(direction),
            Int32(i), Int32(j), Int32(k), Int32(1),
        )
    end
    return
end

function _ct_weno7_validate_interface(interface)
    interface isa Pair || throw(ArgumentError("CT interfaces must be canonical connectivity pairs"))
    block, local_face = first(interface)
    connection = last(interface)
    transform = connection.transform
    structured_validate_face_transform(transform)
    transform.source_face == local_face && transform.destination_face == connection.src_f ||
        throw(ArgumentError("CT interface transform faces do not match endpoints"))
    return nothing
end

@inline function _ct_weno7_supported_physical_bc(bc_id::Integer)
    return bc_id == Int(BC_PERIODIC) ||
           bc_id == Int(BC_ZERO_GRADIENT) ||
           bc_id == Int(BC_SYMMETRY) ||
           bc_id == Int(BC_MHD_OUTFLOW_EXTERNAL_FIELD) ||
           bc_id == Int(BC_MHD_AXIS_INLET_DIELECTRIC)
end

function _ct_weno7_validate_physical_bc(bc, context::AbstractString)
    bc_id = Int(bc)
    if !_ct_weno7_supported_physical_bc(bc_id)
        error(
            "Unsupported WENO7 CT physical boundary: $context" *
            "bc_id=$bc_id; supported ids are " *
            "BC_PERIODIC=$(Int(BC_PERIODIC)), " *
            "BC_ZERO_GRADIENT=$(Int(BC_ZERO_GRADIENT)), " *
            "BC_SYMMETRY=$(Int(BC_SYMMETRY)), " *
            "BC_MHD_OUTFLOW_EXTERNAL_FIELD=$(Int(BC_MHD_OUTFLOW_EXTERNAL_FIELD)), " *
            "and BC_MHD_AXIS_INLET_DIELECTRIC=$(Int(BC_MHD_AXIS_INLET_DIELECTRIC))",
        )
    end
    return nothing
end

"""
    ct_validate_weno7_configuration(ng, interfaces, physical_bcs)::Nothing

Validate the startup-static topology supported by the first WENO7 CT delivery.
`interfaces` may be the solver connectivity dictionary or five-field tuples;
`physical_bcs` may be the solver face-BC dictionary or a collection of BC ids.
"""
function ct_validate_weno7_configuration(
    ng::Integer, interfaces, physical_bcs,
)::Nothing
    ng >= 6 || error("WENO7 CT requires NG>=6, got NG=$ng")

    for interface in interfaces
        _ct_weno7_validate_interface(interface)
    end

    if physical_bcs isa AbstractDict
        for (key, bc) in physical_bcs
            if !(key isa Tuple && length(key) == 2)
                error("Malformed WENO7 CT physical boundary entry: $key => $bc")
            end
            block, local_face = Int(key[1]), Int(key[2])
            if Int(bc) == 0
                if !haskey(interfaces, key)
                    error(
                        "Missing WENO7 CT connectivity: block=$block " *
                        "local_face=$local_face has interblock bc_id=0",
                    )
                end
                continue
            end
            _ct_weno7_validate_physical_bc(
                bc, "block=$block face=$local_face ",
            )
        end
    else
        for bc in physical_bcs
            _ct_weno7_validate_physical_bc(bc, "")
        end
    end
    return nothing
end

@inline function _ct_write_hlld_weno7_cache!(
    cache, Vol, i, j, k, di, dj, dk, ci, cj, ck,
    nx, ny, nz, area, bx_flux, by_flux, bz_flux, rho_flux, density_sum, dt_stage,
)
    T = typeof(bx_flux)
    etan = ct_face_tangential_electric(
        SVector{3,T}(bx_flux, by_flux, bz_flux),
        SVector{3,T}(nx, ny, nz),
    )
    @inbounds spacing = ct_face_normal_spacing(
        Vol[i, j, k], Vol[i + di, j + dj, k + dk], area,
    )
    weight = ct_emf_weight_from_density_sum(
        rho_flux, density_sum, spacing, dt_stage,
    )
    @inbounds begin
        cache[ci, cj, ck, 1] = etan[1]
        cache[ci, cj, ck, 2] = etan[2]
        cache[ci, cj, ck, 3] = etan[3]
        cache[ci, cj, ck, 4] = weight
    end
    return nothing
end
