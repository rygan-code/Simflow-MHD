# Global min(q) reduction and single-cell context capture for the entropy
# carrier. Default OFF, compile-time gated.
#
# Purpose: find the FIRST domain cell whose carrier goes non-positive, and say
# what produced it. The rejected per-cell hot-path probe could not: it froze the
# first RK stage in three jobs because every cell paid for the instrumentation.
#
# Cost model, which is why this is acceptable where that one was not:
#   * a WHOLE-ARRAY reduction, one read pass, at a few selected points per step,
#     writing nothing to solver state;
#   * context capture touches exactly ONE cell, once, for a caller-supplied index.
# The Moll domain is 768x128x128 (~12.6M cells, ~100 MB Float64 at one row per
# thread), so one pass is ~100 MB against a ~3 s step: about 0.01% overhead.
# (An earlier revision of this note said 768x64x64 / ~25 MB; the case document
# run/options.toml says cells = [768,128,128], so the cost was understated 4x.)
#
# Concurrency: each worker owns one output row, so there is no read-modify-write
# and NO ATOMIC. Same gfx906-safe shape as ct_energy_budget.jl (per-worker
# partial rows collapsed on the host). This codebase has no shared-memory
# reduction anywhere, so that proven pattern is followed rather than adding an
# unvalidated ROCm construct.

const CT_CARRIER_CTX_SLOTS = 32

function ct_carrier_min_probe_alloc(nworkers::Integer, threads_per_cuda_block::Integer)
    CT_CARRIER_MIN_PROBE || return nothing
    nper = max(threads_per_cuda_block, 1)
    nblocks = max(cld(nworkers, nper), 1)
    partial = gpu_zeros(FT, nworkers)
    partial_idx = gpu_zeros(Int64, nworkers)
    blockmin = gpu_zeros(FT, nblocks)
    blockmin_idx = gpu_zeros(Int64, nblocks)
    fill!(partial, FT(Inf))
    fill!(partial_idx, Int64(-1))
    fill!(blockmin, FT(Inf))
    fill!(blockmin_idx, Int64(-1))
    return (
        partial=partial,
        partial_idx=partial_idx,
        blockmin=blockmin,
        blockmin_idx=blockmin_idx,
        ctx=gpu_zeros(FT, CT_CARRIER_CTX_SLOTS),
        nworkers=Int(nworkers),
        nper=Int(nper),
    )
end

@inline function _ct_carrier_min_worker_id(nbx, nby)
    cb0 = (Int(blockIdx().x) - 1) +
          Int(nbx) * ((Int(blockIdx().y) - 1) +
          Int(nby) * (Int(blockIdx().z) - 1))
    t0 = (Int(threadIdx().x) - 1) * Int(blockDim().y) * Int(blockDim().z) +
         (Int(threadIdx().y) - 1) * Int(blockDim().z) +
         (Int(threadIdx().z) - 1)
    return cb0 * Int(blockDim().x) * Int(blockDim().y) * Int(blockDim().z) + t0 + 1
end

# Physical-cell-only min reduction. Ghosts are excluded: they are halo copies
# owned by a neighbour, so including them would report a cell no rank owns.
function ct_carrier_min_kernel!(partial, partial_idx, field, nxp, nyp, nzp, nbx, nby)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z
    # A thread outside the physical box MUST still write its own slot. Returning
    # early leaves that slot holding whatever it held before -- a previous
    # stage's value, or the zeros from allocation -- and
    # ct_carrier_min_blockreduce_kernel! then reduces over it as if it were a
    # measured cell, reporting a stale or bogus argmin.
    w = _ct_carrier_min_worker_id(nbx, nby)
    (w < 1 || w > length(partial)) && return nothing
    if i > nxp || j > nyp || k > nzp
        @inbounds begin
            partial[w] = FT(Inf)
            partial_idx[w] = Int64(-1)
        end
        return nothing
    end
    ii, jj, kk = i + NG, j + NG, k + NG
    @inbounds begin
        partial[w] = field[ii, jj, kk]
        partial_idx[w] = Int64(i - 1) + Int64(nxp) * (Int64(j - 1) + Int64(nyp) * Int64(k - 1))
    end
    return nothing
end

# Second GPU stage: ONE thread per CUDA block reduces that block's worker slots
# into (blockmin, blockmin_idx).
function ct_carrier_min_blockreduce_kernel!(blockmin, blockmin_idx, partial, partial_idx, rows_per_cuda_block, nbx, nby)
    cb = Int(blockIdx().x) + (Int(blockIdx().y) - 1) * Int(nbx) +
         (Int(blockIdx().z) - 1) * Int(nbx) * Int(nby)
    (threadIdx().x > 1 || threadIdx().y > 1 || threadIdx().z > 1) && return nothing
    (cb < 1 || cb > length(blockmin)) && return nothing
    w0 = (Int(cb) - 1) * Int(rows_per_cuda_block)
    hi_w = min(w0 + Int(rows_per_cuda_block), length(partial))
    best = FT(Inf); bw = 0
    @inbounds for w in (w0 + 1):hi_w
        v = partial[w]
        if isfinite(v) && v < best && partial_idx[w] >= Int64(0)
            best = v; bw = w
        end
    end
    @inbounds begin
        blockmin[cb] = best
        blockmin_idx[cb] = bw == 0 ? Int64(-1) : partial_idx[bw]
    end
    return nothing
end

# GPU-only launch. Deliberately does NOT sync and does NOT touch the host: this
# runs once per BLOCK per stage, and a host round trip here is exactly the
# pattern that froze the earlier per-block probe (nblocks * nstages syncs per
# step). The host reads the partials once per stage instead, from
# :rk_stage_sync.
function ct_carrier_min_launch!(probe, field, nxp, nyp, nzp, threads)
    (probe === nothing) && return false
    nb = (cld(nxp, threads[1]), cld(nyp, threads[2]), cld(nzp, threads[3]))
    nbx, nby = Int32(nb[1]), Int32(nb[2])
    @gpu_launch threads=threads blocks=nb ct_carrier_min_kernel!(
        probe.partial, probe.partial_idx, field, Int32(nxp), Int32(nyp), Int32(nzp), nbx, nby)
    one1 = (Int32(1), Int32(1), Int32(1))
    @gpu_launch threads=one1 blocks=nb ct_carrier_min_blockreduce_kernel!(
        probe.blockmin, probe.blockmin_idx, probe.partial, probe.partial_idx, Int32(probe.nper), nbx, nby)
    return true
end

# Host collapse of one block's partials. Call once per stage, not per block.
# Returns (min, flat_index); min = +Inf when off or no physical cell was seen.
function ct_carrier_min_collapse(probe)
    (probe === nothing) && return (FT(Inf), -1)
    gpu_sync()
    return ct_carrier_min_collapse_nosync(probe)
end

# Same, but assumes the caller already synced once for the whole stage. Reading
# the small blockmin array is a short D2H that does not drain a deep queue the
# way an extra explicit sync does.
function ct_carrier_min_collapse_nosync(probe)
    (probe === nothing) && return (FT(Inf), -1)
    h = Array(probe.blockmin)
    h_idx = Array(probe.blockmin_idx)
    best = FT(Inf); bi = -1
    @inbounds for w in eachindex(h)
        v = h[w]
        idx = h_idx[w]
        if isfinite(v) && v < best && idx >= Int64(0)
            best = v; bi = Int(idx)
        end
    end
    return (best, bi)
end

# Convenience wrapper for callers that are NOT on the per-block path (tests,
# and any single-shot host use). Does sync.
function ct_carrier_min_reduce!(probe, field, nxp, nyp, nzp, threads)
    ct_carrier_min_launch!(probe, field, nxp, nyp, nzp, threads) || return (FT(Inf), -1)
    return ct_carrier_min_collapse(probe)
end

# Decode a flat physical index back to (i, j, k), 1-based and ghost-free.
@inline function ct_carrier_min_unflatten(flat, nxp, nyp)
    nx64 = Int64(nxp)
    plane = nx64 * Int64(nyp)
    f64 = Int64(flat)
    k = Int((f64 ÷ plane) + 1)
    r = f64 % plane
    j = Int((r ÷ nx64) + 1)
    i = Int((r % nx64) + 1)
    return (i, j, k)
end

# One thread per CUDA block. It reduces that block's own worker rows to find the
# block argmin and, only if that argmin is non-positive, reads the advection
# context for that ONE cell: the six applied face mass fluxes, the upwind q and
# rho production actually used on each face, the outflow sum
# dt*sum|F_out|/(Vol*rho_i), and Q1/U1.
function ct_carrier_context_kernel!(
    ctx, blockmin, blockmin_idx, q, q_stage, Q, Fx, Fy, Fz, inverse_volume, U,
    n_blocks, nxp, nyp, dt, rk_a, gamma,
)
    tid = (blockIdx().x - Int32(1)) + (blockIdx().y - Int32(1)) + (blockIdx().z - Int32(1)) +
          (threadIdx().x - Int32(1)) + (threadIdx().y - Int32(1)) + (threadIdx().z - Int32(1))
    tid == Int32(0) || return nothing
    best = FT(Inf); bw = 0; best_flat = Int64(-1)
    hi_b = min(Int(n_blocks), length(blockmin))
    @inbounds for r in 1:hi_b
        v = blockmin[r]
        f = blockmin_idx[r]
        if isfinite(v) && v < best && f >= Int64(0)
            best = v; bw = r; best_flat = f
        end
    end
    (bw == 0 || best > zero(FT) || best_flat < Int64(0)) && return nothing
    flat = best_flat
    nxp64 = Int64(nxp)
    nyp64 = Int64(nyp)
    i = Int((flat % nxp64) + 1)
    j = Int(((flat ÷ nxp64) % nyp64) + 1)
    k = Int((flat ÷ (nxp64 * nyp64)) + 1)
    o = STRUCTURED_FLUX_TANGENTIAL_HALO
    ii, jj, kk = i + NG, j + NG, k + NG
    md = (Fx[i, j + o, k + o, 1], Fx[i + 1, j + o, k + o, 1],
          Fy[i + o, j, k + o, 1], Fy[i + o, j + 1, k + o, 1],
          Fz[i + o, j + o, k, 1], Fz[i + o, j + o, k + 1, 1])
    sgn = (FT(1), FT(-1), FT(1), FT(-1), FT(1), FT(-1))
    lo = ((ii - 1, jj, kk), (ii, jj, kk), (ii, jj - 1, kk), (ii, jj, kk),
          (ii, jj, kk - 1), (ii, jj, kk))
    hi = ((ii, jj, kk), (ii + 1, jj, kk), (ii, jj, kk), (ii, jj + 1, kk),
          (ii, jj, kk), (ii, jj, kk + 1))
    sum_out = FT(0)
    @inbounds begin
        ctx[1] = q[ii, jj, kk]
        ctx[2] = q_stage === nothing ? FT(NaN) : q_stage[ii, jj, kk]
        ctx[3] = dt
        ctx[4] = rk_a
        ctx[5] = Q[ii, jj, kk, 1]
        ctx[6] = inv(inverse_volume[ii, jj, kk])
        ctx[7] = U === nothing ? FT(NaN) : U[ii, jj, kk, 1]
        ctx[8] = FT(i); ctx[9] = FT(j); ctx[10] = FT(k)
        for f in 1:6
            cell = md[f] >= zero(FT) ? lo[f] : hi[f]
            ctx[10+f] = md[f]
            ctx[16+f] = q_stage === nothing ? q[cell...] : q_stage[cell...]
            ctx[22+f] = Q[cell..., 1]
            (sgn[f] * md[f] < zero(FT)) && (sum_out += abs(md[f]))
        end
        ctx[29] = dt * sum_out / (ctx[6] * ctx[5])
        ctx[30] = gamma
    end
    return nothing
end

# Per-block path: GPU LAUNCH ONLY. No fill!, no host scalar writes, no Array().
function ct_carrier_context_capture!(
    probe, q, q_stage, Q, Fx, Fy, Fz, inverse_volume, U,
    nxp, nyp, nzp, threads, dt, rk_a, gamma,
)
    (probe === nothing) && return nothing
    one1 = (Int32(1), Int32(1), Int32(1))
    n_blocks = Int32(length(probe.blockmin))
    @gpu_launch threads=one1 blocks=one1 ct_carrier_context_kernel!(
        probe.ctx, probe.blockmin, probe.blockmin_idx, q, q_stage, Q, Fx, Fy, Fz, inverse_volume, U,
        n_blocks, Int32(nxp), Int32(nyp), FT(dt), FT(rk_a), FT(gamma))
    return nothing
end

# Human-readable dump. Field order matches ct_carrier_context_kernel!.
function ct_carrier_context_line(io, ctx, step, stage, rank, bid, origin, sel)
    (ctx === nothing) && return nothing
    @printf(io, "CT_CARRIER_MIN_CTX step=%d rk=%d rank=%d block=%d origin=(%d,%d,%d) cell=(%d,%d,%d)\n",
            step, stage, rank, bid, origin[1], origin[2], origin[3], sel[1], sel[2], sel[3])
    @printf(io, "  q_n=%+.17e q_stage=%+.17e dt=%.17e rk_a=%.17e Q1=%.17e Vol=%.17e U1=%.17e\n",
            ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], ctx[6], ctx[7])
    @printf(io, "  mdot=[%.17e,%.17e,%.17e,%.17e,%.17e,%.17e]\n",
            ctx[11], ctx[12], ctx[13], ctx[14], ctx[15], ctx[16])
    @printf(io, "  upwind_q=[%.17e,%.17e,%.17e,%.17e,%.17e,%.17e]\n",
            ctx[17], ctx[18], ctx[19], ctx[20], ctx[21], ctx[22])
    @printf(io, "  upwind_rho=[%.17e,%.17e,%.17e,%.17e,%.17e,%.17e]\n",
            ctx[23], ctx[24], ctx[25], ctx[26], ctx[27], ctx[28])
    @printf(io, "  dt*sum|F_out|/(Vol*rho_i)=%.17e gamma=%.17e\n", ctx[29], ctx[30])
    flush(io)
    return nothing
end
