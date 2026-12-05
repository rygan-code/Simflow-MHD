# EM final-write validation: does the value the divergence ACTUALLY writes
# equal the captured applied flux decomposition?
#
# The production divergence (div_rk_clip_prim / _structured_flux_rk_update!)
# consumes shared_Fx/Fy/Fz[..,5] to update U[..,5].  This module runs at the
# same final-write site and verifies, per physical face:
#
#   G-A  written_total5  == captured_producer_flux_total5      (bitwise)
#        Fx/Fy/Fz[fi,fj,fk,5] is byte-identical to the captured applied total
#        decomposition (PRODUCER_FLUX producer capture) that rode the same p2a / FOFC
#        replace / transport-scale chain.
#
#   G-B  em_final_total  ≈  producer_flux_em_central5 + producer_flux_em_diss5   (roundoff)
#        the EM scalar EM snapshot equals the EM part of the captured applied
#        decomposition (same (ec+ed)*area, different rounding after scale).
#
#   G-C  every written total and captured scalar is finite.
#
# Purely observational: no correction, no U5 injection, no task-graph change.
# The kernel is launched only under the compile-time CT_EM_FLUX_CAPTURE gate
# (defined by structured_reconstruction.jl before this module is consumed);
# the default path allocates nothing and launches nothing.

# Relative tolerance for the G-B EM-scalar-vs-decomposition check.  Both sides
# carry the same (energy_central + energy_diss) but apply the transport scale
# to a pre-summed vs post-summed expression, so the agreement is roundoff-level
# (a couple of ulps), never exact.
@inline _ct_em_final_write_rtol(::Type{T}) where {T} = T(32) * eps(T)

@inline function _ct_em_final_write_validate_face!(
    written5, captured_total5,
    em_final_total, producer_flux_em_central5, producer_flux_em_diss5,
    ::Type{T}, ledger,
) where {T}
    # G-A: the flux actually written at this face must equal the captured
    # applied total decomposition (bitwise — same arithmetic, same chain).
    written5 == captured_total5 || gpu_atomic_add!(ledger.count_total5_mismatch, 1, Int32(1))
    total5_abs_err = abs(written5 - captured_total5)
    total5_scale = max(abs(written5), abs(captured_total5), T(1))
    gpu_atomic_max!(ledger.max_total5_abs_err, 1, total5_abs_err)
    gpu_atomic_max!(ledger.max_total5_rel_err, 1, total5_abs_err / total5_scale)
    # G-C: finiteness of the written flux and the capture.
    (isfinite(written5) && isfinite(captured_total5) &&
     isfinite(em_final_total) && isfinite(producer_flux_em_central5) &&
     isfinite(producer_flux_em_diss5)) || gpu_atomic_add!(ledger.count_nonfinite, 1, Int32(1))
    # G-B: EM EM scalar vs the EM part of the captured decomposition.
    em_recomposed = producer_flux_em_central5 + producer_flux_em_diss5
    scale = max(abs(em_final_total), abs(em_recomposed), T(1))
    abs(em_final_total - em_recomposed) <= _ct_em_final_write_rtol(T) * scale ||
        gpu_atomic_add!(ledger.count_em_mismatch, 1, Int32(1))
    err = abs(em_final_total - em_recomposed) / scale
    gpu_atomic_max!(ledger.max_em_rel_err, 1, err)
    return nothing
end

@inline function ct_em_final_write_validate_kernel!(
    Fx, em_capture_x, producer_flux_capture_x,
    nxp, nyp, nzp, tangent::Int32,
    count_total5_mismatch, count_em_mismatch, count_nonfinite, max_em_rel_err,
    max_total5_abs_err, max_total5_rel_err,
)
    # Physical x-faces consumed by the divergence: (fi, j+h, k+h), fi in
    # 1..nxp+1, j in 1..nyp, k in 1..nzp.  Each thread owns one (fi, j, k).
    fi = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (fi > nxp + Int32(1) || j > nyp || k > nzp) && return
    fj = j + tangent; fk = k + tangent
    T = eltype(Fx)
    written5 = Fx[fi, fj, fk, 5]
    captured_total5 = producer_flux_capture_x[1][fi, fj, fk, 5]
    em_final_total = ct_capture_total(em_capture_x)[fi, fj, fk]
    em_central5 = producer_flux_capture_x[3][fi, fj, fk, 5]
    em_diss5 = producer_flux_capture_x[4][fi, fj, fk, 5]
    _ct_em_final_write_validate_face!(
        written5, captured_total5,
        em_final_total, em_central5, em_diss5, T,
        (count_total5_mismatch=count_total5_mismatch,
         count_em_mismatch=count_em_mismatch,
         count_nonfinite=count_nonfinite,
         max_em_rel_err=max_em_rel_err,
         max_total5_abs_err=max_total5_abs_err,
         max_total5_rel_err=max_total5_rel_err),
    )
    return
end

@inline function ct_em_final_write_validate_kernel!(
    Fy, em_capture_y, producer_flux_capture_y,
    nxp, nyp, nzp, tangent::Int32, ::Val{2},
    count_total5_mismatch, count_em_mismatch, count_nonfinite, max_em_rel_err,
    max_total5_abs_err, max_total5_rel_err,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    fj = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || fj > nyp + Int32(1) || k > nzp) && return
    fi = i + tangent; fk = k + tangent
    T = eltype(Fy)
    written5 = Fy[fi, fj, fk, 5]
    captured_total5 = producer_flux_capture_y[1][fi, fj, fk, 5]
    em_final_total = ct_capture_total(em_capture_y)[fi, fj, fk]
    em_central5 = producer_flux_capture_y[3][fi, fj, fk, 5]
    em_diss5 = producer_flux_capture_y[4][fi, fj, fk, 5]
    _ct_em_final_write_validate_face!(
        written5, captured_total5,
        em_final_total, em_central5, em_diss5, T,
        (count_total5_mismatch=count_total5_mismatch,
         count_em_mismatch=count_em_mismatch,
         count_nonfinite=count_nonfinite,
         max_em_rel_err=max_em_rel_err,
         max_total5_abs_err=max_total5_abs_err,
         max_total5_rel_err=max_total5_rel_err),
    )
    return
end

@inline function ct_em_final_write_validate_kernel!(
    Fz, em_capture_z, producer_flux_capture_z,
    nxp, nyp, nzp, tangent::Int32, ::Val{3},
    count_total5_mismatch, count_em_mismatch, count_nonfinite, max_em_rel_err,
    max_total5_abs_err, max_total5_rel_err,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    fk = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp || j > nyp || fk > nzp + Int32(1)) && return
    fi = i + tangent; fj = j + tangent
    T = eltype(Fz)
    written5 = Fz[fi, fj, fk, 5]
    captured_total5 = producer_flux_capture_z[1][fi, fj, fk, 5]
    em_final_total = ct_capture_total(em_capture_z)[fi, fj, fk]
    em_central5 = producer_flux_capture_z[3][fi, fj, fk, 5]
    em_diss5 = producer_flux_capture_z[4][fi, fj, fk, 5]
    _ct_em_final_write_validate_face!(
        written5, captured_total5,
        em_final_total, em_central5, em_diss5, T,
        (count_total5_mismatch=count_total5_mismatch,
         count_em_mismatch=count_em_mismatch,
         count_nonfinite=count_nonfinite,
         max_em_rel_err=max_em_rel_err,
         max_total5_abs_err=max_total5_abs_err,
         max_total5_rel_err=max_total5_rel_err),
    )
    return
end

"""Validate, at the final-write site, that the flux the divergence writes
(shared_Fx/Fy/Fz[..,5]) exactly matches the captured applied decomposition.

`em_capture_x/y/z` are the EM three-snapshot capture tuples (element [1] is the
final applied scalar EM total); `producer_flux_capture_x/y/z` are the PRODUCER_FLUX full
decomposition tuples ([1]=total, [2]=hydro, [3]=em_central, [4]=em_diss).
Returns a NamedTuple of the ledger scalars after a `gpu_sync`.
"""
function ct_em_validate_final_writes!(
    Fx, Fy, Fz,
    em_capture_x, em_capture_y, em_capture_z,
    producer_flux_capture_x, producer_flux_capture_y, producer_flux_capture_z,
    nxp, nyp, nzp; nthreads=(Int32(16), Int32(16), Int32(1)),
)
    # The bitwise total[5] comparison needs the full-size PRODUCER_FLUX decomposition;
    # refuse the capture-off 1x1x1 fallback instead of a confusing BoundsError.
    size(producer_flux_capture_x[1], 1) > 1 || throw(ArgumentError(
        "EM final-write validation requires the PRODUCER_FLUX producer decomposition " *
        "capture (CT_PRODUCER_FLUX_CAPTURE=true); the 1x1x1 fallback is inert",
    ))
    T = FT
    count_total5_mismatch_x = gpu_zeros(Int32, 1)
    count_total5_mismatch_y = gpu_zeros(Int32, 1)
    count_total5_mismatch_z = gpu_zeros(Int32, 1)
    count_em_mismatch = gpu_zeros(Int32, 1)
    count_nonfinite = gpu_zeros(Int32, 1)
    max_em_rel_err = gpu_zeros(T, 1)
    max_total5_abs_err = gpu_zeros(T, 1)
    max_total5_rel_err = gpu_zeros(T, 1)
    h = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    gpu_sync()
    bx = (Int32(cld(nxp + Int32(1), nthreads[1])), Int32(cld(nyp, nthreads[2])), Int32(cld(nzp, nthreads[3])))
    by = (Int32(cld(nxp, nthreads[1])), Int32(cld(nyp + Int32(1), nthreads[2])), Int32(cld(nzp, nthreads[3])))
    bz = (Int32(cld(nxp, nthreads[1])), Int32(cld(nyp, nthreads[2])), Int32(cld(nzp + Int32(1), nthreads[3])))
    @gpu_launch threads=nthreads blocks=bx ct_em_final_write_validate_kernel!(
        Fx, em_capture_x, producer_flux_capture_x,
        nxp, nyp, nzp, h,
        count_total5_mismatch_x, count_em_mismatch, count_nonfinite, max_em_rel_err,
        max_total5_abs_err, max_total5_rel_err,
    )
    @gpu_launch threads=nthreads blocks=by ct_em_final_write_validate_kernel!(
        Fy, em_capture_y, producer_flux_capture_y,
        nxp, nyp, nzp, h, Val(2),
        count_total5_mismatch_y, count_em_mismatch, count_nonfinite, max_em_rel_err,
        max_total5_abs_err, max_total5_rel_err,
    )
    @gpu_launch threads=nthreads blocks=bz ct_em_final_write_validate_kernel!(
        Fz, em_capture_z, producer_flux_capture_z,
        nxp, nyp, nzp, h, Val(3),
        count_total5_mismatch_z, count_em_mismatch, count_nonfinite, max_em_rel_err,
        max_total5_abs_err, max_total5_rel_err,
    )
    gpu_sync()
    host = to_host
    mismatch_x = Int(to_host(count_total5_mismatch_x)[1])
    mismatch_y = Int(to_host(count_total5_mismatch_y)[1])
    mismatch_z = Int(to_host(count_total5_mismatch_z)[1])
    return (
        count_total5_mismatch=mismatch_x + mismatch_y + mismatch_z,
        count_total5_mismatch_x=mismatch_x,
        count_total5_mismatch_y=mismatch_y,
        count_total5_mismatch_z=mismatch_z,
        count_em_mismatch=Int(to_host(count_em_mismatch)[1]),
        count_nonfinite=Int(to_host(count_nonfinite)[1]),
        max_em_rel_err=Float64(to_host(max_em_rel_err)[1]),
        max_total5_abs_err=Float64(to_host(max_total5_abs_err)[1]),
        max_total5_rel_err=Float64(to_host(max_total5_rel_err)[1]),
    )
end
