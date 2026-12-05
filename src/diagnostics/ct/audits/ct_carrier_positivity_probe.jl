# Read-only carrier positivity probe (default OFF, compile-time gated).
#
# Records the inputs and output of the entropy-carrier update for cells whose
# q_new is non-positive or near zero, so the "pure advection ... no path to a
# negative carrier" comment in ct_internal_energy_rk_value can be checked
# against the fluxes the solver actually used.
#
# Constraints this file is built to satisfy:
#   * read-only: never writes q, F, Q, U, flags, or the task graph;
#   * no printf in the kernel: the kernel only writes a preallocated buffer, the
#     host reduces and prints after a sync;
#   * NO 64-bit atomics. gfx906 has none (Float64 gpu_atomic_add! faults the
#     kernel), so the per-block slot counter is Int32 and the payload uses
#     plain stores.

const CT_CARRIER_PROBE_SLOTS = 52
const CT_CARRIER_PROBE_WORKERS = 512

const CT_CARRIER_PROBE_QNEW = 1
const CT_CARRIER_PROBE_QN = 2
const CT_CARRIER_PROBE_QSTAGE = 3
const CT_CARRIER_PROBE_SOURCE = 4
const CT_CARRIER_PROBE_DT = 5
const CT_CARRIER_PROBE_RKA = 6
const CT_CARRIER_PROBE_RHS = 7
const CT_CARRIER_PROBE_MDOT = 8
const CT_CARRIER_PROBE_UPWIND_Q = 14
const CT_CARRIER_PROBE_UPWIND_RHO = 20
const CT_CARRIER_PROBE_UPWIND_SRC = 26   # 26..43, three offsets per face
const CT_CARRIER_PROBE_MAXOUT = 44
const CT_CARRIER_PROBE_SUMOUT = 45
const CT_CARRIER_PROBE_Q1 = 46
const CT_CARRIER_PROBE_U1 = 47
const CT_CARRIER_PROBE_BLOCK = 48
const CT_CARRIER_PROBE_GI = 49
const CT_CARRIER_PROBE_CLASS = 52

# How a recorded cell qualified. These are kept apart on purpose: the strict
# site=11 abort at step 297159 showed carrier values of EXACTLY 0.0, while the
# earlier stage-1 site=10 candidates had q_new < 0. Those are different
# phenomena and must not be merged.
const CT_CARRIER_CLASS_NEGATIVE = FT(-1)   # q_new < 0
const CT_CARRIER_CLASS_ZERO = FT(0)        # q_new == 0 exactly
const CT_CARRIER_CLASS_TINY_POS = FT(1)   # 0 < q_new <= near-zero window

"""
Linear thread id inside one block, used to give every thread its own record
slot. Must stay below CT_CARRIER_PROBE_WORKERS.
"""
@inline function ct_carrier_probe_worker_id()
    x = Int32(threadIdx().x) - Int32(1)
    y = Int32(threadIdx().y) - Int32(1)
    z = Int32(threadIdx().z) - Int32(1)
    dx = Int32(blockDim().x)
    dy = Int32(blockDim().y)
    return Int32(x + dx * (y + dy * z))
end

"""
Select the upwind cell for one face and return q, rho and the source offsets
FROM THE SAME CHOICE.

ct_carrier_upwind_specific picks the lo neighbour when mdot >= 0 and the hi
neighbour otherwise. Recording q from that branch but rho from a fixed side
would mix two different cells, so both come from here.
`axis` is 1/2/3 and `sgn` is -1 for a lo face, +1 for a hi face.
"""
@inline function ct_carrier_probe_upwind(q, Q, mdot, ii, jj, kk, axis, sgn)
    di = axis == 1 ? sgn : Int32(0)
    dj = axis == 2 ? sgn : Int32(0)
    dk = axis == 3 ? sgn : Int32(0)
    # ct_carrier_upwind_specific is called with (lo = neighbour, hi = cell) for a
    # lo face and (lo = cell, hi = neighbour) for a hi face, and takes the `lo`
    # argument when mdot >= 0. So mdot >= 0 selects the NEIGHBOUR on a lo face
    # and the CELL on a hi face -- not uniformly one or the other.
    pick_offset = (mdot >= zero(mdot)) == (sgn < 0)
    a = pick_offset ? (ii + di, jj + dj, kk + dk) : (ii, jj, kk)
    # q is 3-D and Q carries its component in the 4th slot, exactly as
    # ct_carrier_upwind_specific indexes them. A single tuple index would be
    # read as a LINEAR index in Julia.
    return (q[a[1], a[2], a[3]], Q[a[1], a[2], a[3], 1],
            pick_offset ? FT(di) : zero(FT),
            pick_offset ? FT(dj) : zero(FT),
            pick_offset ? FT(dk) : zero(FT))
end
"""
Allocate the probe buffer; returns `nothing` when the probe is disabled.

ONE record slot per (block, thread), so a slot has exactly one writer and there
is no read-modify-write anywhere.

Two earlier revisions were rejected. One used `gpu_atomic_add!` on a few Int32
counters per block to hand out several slots; with a near-zero trigger that
admitted every legitimately tiny positive q in the low-density outer region,
millions of cells contended on those counters and the first RK stage effectively
stalled on ROCm (job 123188476 frozen at step=0 with CPU time climbing). The
replacement used one slot per block with a plain `seen` read-modify-write, which
is ALSO wrong: two threads of the same block can both observe `seen == 0` and
interleave their field writes, tearing the record.

Per-thread slots remove the problem by construction rather than by locking:
no two threads ever target the same row, so there is nothing to serialise and
nothing to tear. gfx906 also cannot express the alternative (a 64-bit atomic min
for the reduction) and a spinlock risks warp divergence, so contention-free
slot ownership is the robust option.
"""
function ct_carrier_positivity_probe_alloc(nblocks)
    CT_CARRIER_POSITIVITY_PROBE || return nothing
    return (
        payload=gpu_zeros(FT, nblocks, CT_CARRIER_PROBE_WORKERS,
                          CT_CARRIER_PROBE_SLOTS),
        seen=gpu_zeros(Int32, nblocks, CT_CARRIER_PROBE_WORKERS),
        workers=CT_CARRIER_PROBE_WORKERS,
    )
end

"""
Record one cell if it qualifies and this thread's slot is still free.
Qualifies when q_new is non-positive, or below 1e-8 * max(|q_n|, |q_stage|).
Returns true when a record was written, false otherwise.
"""
@inline function ct_carrier_probe_maybe_record!(
    probe, bid::Integer, worker::Integer, origin, ii, jj, kk,
    q_new, q_n, q_stage, source, dt, rk_a, rhs,
    mdots, upwind_q, upwind_rho, upwind_src, max_out_ratio, sum_out_ratio, q1, u1,
)
    # Trigger. q_new <= 0 is the mandatory case. The near-zero window is scaled
    # by the cell's OWN magnitudes only: an absolute floor of 1 would admit every
    # legitimately tiny positive q in the low-density outer region (q ~ 1e-9
    # there), which is what stalled the first stage of job 123188476.
    near = FT(1e-8) * max(abs(q_n), abs(q_stage), eps(FT))
    (q_new <= zero(FT) || q_new <= near) || return false
    cls = q_new < zero(FT) ? CT_CARRIER_CLASS_NEGATIVE :
        (q_new == zero(FT) ? CT_CARRIER_CLASS_ZERO : CT_CARRIER_CLASS_TINY_POS)
    row = Int(bid) + 1
    col = Int(worker) + 1
    (row < 1 || row > size(probe.seen, 1) || col < 1 || col > size(probe.seen, 2)) &&
        return false
    @inbounds begin
        probe.seen[row, col] != Int32(0) && return false
        lin_idx = row + (col - 1) * size(probe.seen, 1)
        gpu_atomic_cas!(probe.seen, lin_idx, Int32(0), Int32(1)) == Int32(0) ||
            return false
        probe.payload[row, col, CT_CARRIER_PROBE_QNEW] = q_new
        probe.payload[row, col, CT_CARRIER_PROBE_QN] = q_n
        probe.payload[row, col, CT_CARRIER_PROBE_QSTAGE] = q_stage
        probe.payload[row, col, CT_CARRIER_PROBE_SOURCE] = source
        probe.payload[row, col, CT_CARRIER_PROBE_DT] = dt
        probe.payload[row, col, CT_CARRIER_PROBE_RKA] = rk_a
        probe.payload[row, col, CT_CARRIER_PROBE_RHS] = rhs
        for f in 1:6
            probe.payload[row, col, CT_CARRIER_PROBE_MDOT-1+f] = mdots[f]
            probe.payload[row, col, CT_CARRIER_PROBE_UPWIND_Q-1+f] = upwind_q[f]
            probe.payload[row, col, CT_CARRIER_PROBE_UPWIND_RHO-1+f] = upwind_rho[f]
            for c in 1:3
                probe.payload[row, col,
                    CT_CARRIER_PROBE_UPWIND_SRC-1+(f-1)*3+c] = upwind_src[(f-1)*3+c]
            end
        end
        probe.payload[row, col, CT_CARRIER_PROBE_MAXOUT] = max_out_ratio
        probe.payload[row, col, CT_CARRIER_PROBE_SUMOUT] = sum_out_ratio
        probe.payload[row, col, CT_CARRIER_PROBE_Q1] = q1
        probe.payload[row, col, CT_CARRIER_PROBE_U1] = u1
        probe.payload[row, col, CT_CARRIER_PROBE_BLOCK] = FT(bid)
        probe.payload[row, col, CT_CARRIER_PROBE_GI] = FT(origin[1]) + FT(ii - NG)
        probe.payload[row, col, CT_CARRIER_PROBE_GI+1] = FT(origin[2]) + FT(jj - NG)
        probe.payload[row, col, CT_CARRIER_PROBE_GI+2] = FT(origin[3]) + FT(kk - NG)
        probe.payload[row, col, CT_CARRIER_PROBE_CLASS] = cls
    end
    return true
end

"""
Host reduction over every recorded slot. Prints the single most negative q_new
across all blocks with its same-source context, then clears every reported slot
so the owning threads can record again. Returns the number of records found.

Clearing ALL of them (not just the printed one) matters now that the writer
early-returns on `seen != 0`: a slot left set would block its thread forever, so
the probe would go blind after the first stage that had any qualifying cell.
"""
function ct_carrier_positivity_probe_report(probe, io, step, rk_stage)
    (probe === nothing) && return 0
    gpu_sync()
    # Read the tiny per-block flag array first and bail out before copying the
    # payload, so a stage with no qualifying cell costs almost nothing.
    seen = Array(probe.seen)
    any(!iszero, seen) || return 0
    # Copy only the q_new PLANE (nblocks*WORKERS floats) to pick the winner,
    # then copy that single slot. Copying the whole (nblocks, WORKERS, SLOTS)
    # payload here moved tens of MB per stage once anything qualified, which is
    # the transfer the stage-hoisted call still has to pay.
    qnew = Array(view(probe.payload, :, :, CT_CARRIER_PROBE_QNEW))
    best = FT(0); bi = 0; bj = 0; total = 0
    for row in axes(qnew, 1), col in axes(qnew, 2)
        seen[row, col] == Int32(0) && continue
        v = qnew[row, col]
        if bi == 0 || v < best
            best = v; bi = row; bj = col
        end
        total += 1
    end
    total == 0 && return 0
    p = Array(view(probe.payload, bi, bj, :))
    # Release every reported slot, not just the printed one, so no thread is
    # permanently locked out by the writer-side early return.
    fill!(probe.seen, Int32(0))
    println(io, "CT_CARRIER_PROBE step=$step rk=$rk_stage block=$(Int(p[CT_CARRIER_PROBE_BLOCK])) worker=$bj")
    println(io, "  worst q_new=", p[CT_CARRIER_PROBE_QNEW],
        " q_n=", p[CT_CARRIER_PROBE_QN],
        " q_stage=", p[CT_CARRIER_PROBE_QSTAGE],
        " source=", p[CT_CARRIER_PROBE_SOURCE],
        " dt=", p[CT_CARRIER_PROBE_DT],
        " rk_a=", p[CT_CARRIER_PROBE_RKA])
    cls = Int(p[CT_CARRIER_PROBE_CLASS])
    clsname = cls == -1 ? "NEGATIVE" : (cls == 0 ? "ZERO_EXACT" : "TINY_POS")
    println(io, "  class=$clsname  rhs=", p[CT_CARRIER_PROBE_RHS])
    println(io, "  carrier q_n(=rho_e_aux_n)=", p[CT_CARRIER_PROBE_QN],
        " q_stage(=rho_e_aux)=", p[CT_CARRIER_PROBE_QSTAGE])
    println(io, "  mdot=[",
        join((p[CT_CARRIER_PROBE_MDOT-1+f] for f in 1:6), ","), "]")
    println(io, "  upwind_q=[",
        join((p[CT_CARRIER_PROBE_UPWIND_Q-1+f] for f in 1:6), ","), "]")
    println(io, "  upwind_rho=[",
        join((p[CT_CARRIER_PROBE_UPWIND_RHO-1+f] for f in 1:6), ","), "]")
    println(io, "  upwind_src_offset=[",
        join((Int(p[CT_CARRIER_PROBE_UPWIND_SRC-1+(f-1)*3+c])
              for f in 1:6 for c in 1:3), ";"), "]")
    println(io, "  max dt|F_out|/(Vol*rho_i)=", p[CT_CARRIER_PROBE_MAXOUT],
        " sum_out dt*SUM|F_out|/(Vol*rho_i)=", p[CT_CARRIER_PROBE_SUMOUT])
    println(io, "  Q1=", p[CT_CARRIER_PROBE_Q1], " U1=", p[CT_CARRIER_PROBE_U1],
        " block=", Int(p[CT_CARRIER_PROBE_BLOCK]),
        " global=(",
        Int(p[CT_CARRIER_PROBE_GI]), ",",
        Int(p[CT_CARRIER_PROBE_GI+1]), ",",
        Int(p[CT_CARRIER_PROBE_GI+2]), ")")
    flush(io)
    return total
end
