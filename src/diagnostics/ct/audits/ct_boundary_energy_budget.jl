# Read-only boundary decomposition, default OFF.
#
# The volume divergence already telescopes ALL physical cells and includes
# normal faces 1 and N+1. This sampler is not a missing-boundary correction;
# adding these values again to total_flux_delta would double count.
#
# Inputs here are the actual area-integrated F arrays only, not F-Fv. Outputs
# are signed inviscid rates, without dt/RK weight. Full physical diffusion
# belongs to its actual same-window Fv contribution in the complete ledger.
#
# Periodic planes are skipped. The legacy interblock slot keeps high planes
# only. For ordinary low/high connections this is one-sided transfer data;
# it is not a general unique-owner/net-flux theorem for arbitrary signed or
# cross-type topology. A complete global interface ledger pairs both signed
# endpoint contributions from the real numerical consumer.
#
# The existing atomic-free worker reduction and all numerical classifications
# are retained. This file does not modify U, Q, Phi or any face flux.

const CT_BOUNDARY_ENERGY_BUDGET_SLOTS = 2
const CT_BOUNDARY_SLOT_PHYSICAL = 1
const CT_BOUNDARY_SLOT_INTERBLOCK = 2

"""
One boundary plane of one block: sum `F[.., 5]` with the interior-stencil sign.

`direction` 1/2/3 selects Fx/Fy/Fz.  `side` 1 = low plane (sign +1), `side` 2 =
high plane (sign -1).  The plane is enumerated over the two tangential cell
indices.

Face-array indexing: the normal-direction array has N+1 entries and the interior
stencil reads entry i and i+1 for cell i, so there is NO index 0.  The block's
low boundary plane is entry 1 (cell 1's low face) and its high boundary plane is
entry N+1.  The two planes of a block are therefore distinct entries of the same
array, which is exactly why an interface face appears in both neighbouring
blocks.
"""
function ct_boundary_energy_budget_plane_kernel!(
    partial, Fx, Fy, Fz, direction::Int32, side::Int32,
    nnormal, nspan, ntangent, offset, nworkers::Int32, row::Int32,
)
    worker = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if worker > nworkers
        return
    end
    sign = side == Int32(1) ? FT(1) : FT(-1)
    nplane = Int(nspan) * Int(ntangent)
    total = FT(0)
    @inbounds for lin in (Int(worker) - 1):Int(nworkers):(nplane - 1)
        a = lin % Int(nspan) + 1
        b = lin ÷ Int(nspan) + 1
        if direction == Int32(1)
            fi = side == Int32(1) ? Int32(1) : Int32(nnormal + 1)
            fval = Fx[fi, a + offset, b + offset, 5]
        elseif direction == Int32(2)
            fj = side == Int32(1) ? Int32(1) : Int32(nnormal + 1)
            fval = Fy[a + offset, fj, b + offset, 5]
        else
            fk = side == Int32(1) ? Int32(1) : Int32(nnormal + 1)
            fval = Fz[a + offset, b + offset, fk, 5]
        end
        total += sign * fval
    end
    @inbounds partial[row, worker] = total
    return
end

function _ct_boundary_budget_grid(nworkers)
    per_block = Int32(64)
    nblocks = Int32(cld(Int(nworkers), Int(per_block)))
    return (per_block, Int32(1), Int32(1)), (nblocks, Int32(1), Int32(1))
end

@inline function _ct_boundary_budget_workers(nplane)
    return max(Int32(1), Int32(min(Int(nplane), CT_ENERGY_BUDGET_WORKERS)))
end

"""
The six boundary planes of one block as
`(direction, side, normal extent, first tangential extent, second tangential)`,
in the 1:6 order the kernels enumerate (+x low, +x high, +y low, +y high,
+z low, +z high).

Shared by the partial-buffer sizing at init and by the per-stage reduction so
the two can never disagree about how many workers a plane needs.
"""
@inline function ct_boundary_budget_planes(nxpi, nypi, nzpi)
    return (
        (Int32(1), Int32(1), nxpi, nypi, nzpi),
        (Int32(1), Int32(2), nxpi, nypi, nzpi),
        (Int32(2), Int32(1), nypi, nxpi, nzpi),
        (Int32(2), Int32(2), nypi, nxpi, nzpi),
        (Int32(3), Int32(1), nzpi, nxpi, nypi),
        (Int32(3), Int32(2), nzpi, nxpi, nypi),
    )
end

"""
Widest worker count over the six planes, i.e. the partial row length to
allocate once per block at init.
"""
function ct_boundary_budget_partial_workers(nxp, nyp, nzp)
    widest = 1
    for (_, _, _, nspan, ntangent) in
        ct_boundary_budget_planes(Int(nxp), Int(nyp), Int(nzp))
        widest = max(widest, Int(_ct_boundary_budget_workers(nspan * ntangent)))
    end
    return widest
end

"""
Per-block `face_bc` lookup in the same 1:6 order.

Returns a tuple, not a Dict.  This is evaluated once per block at init and
cached on the scratch, which removes a Dict construction from the per-block
per-stage divergence callback.
"""
const _CT_BOUNDARY_BUDGET_SKIP_BC = Int32(-2)

function ct_boundary_face_bc_tuple(
    face_bc, bid, rank_coords=nothing, block_nprocs=nothing,
)
    return ntuple(6) do p
        bc = haskey(face_bc, (bid, p)) ? Int32(face_bc[(bid, p)]) : Int32(-1)
        if rank_coords !== nothing && block_nprocs !== nothing
            axis = fld(p + 1, 2)
            owns_outer = isodd(p) ?
                (Int(rank_coords[axis]) == 0) :
                (Int(rank_coords[axis]) == Int(block_nprocs[axis]) - 1)
            owns_outer || return _CT_BOUNDARY_BUDGET_SKIP_BC
        end
        bc
    end
end

"""
`(keep, is_interblock)` for one plane.

A periodic plane is skipped. The legacy interblock slot keeps high planes
only; it is one-sided diagnostic transfer data, not a general net-flux or
unique-owner result for arbitrary oriented connectivity.
"""
@inline function _ct_boundary_plane_class(face_bc, p, side)
    bc = Int(face_bc[p])
    bc == Int(_CT_BOUNDARY_BUDGET_SKIP_BC) && return (false, false)
    bc == Int(BC_PERIODIC) && return (false, false)
    interblock = bc == Int(BC_INTERBLOCK)
    (interblock && side == Int32(1)) && return (false, false)
    return (true, interblock)
end

"""
Write the two host-side totals into the device accumulator.

The totals are produced on the host (each plane reduces through its own partial
buffer), so the final store has to cross the host/device boundary.  Passing them
as SCALAR kernel arguments and storing from a single thread avoids both a
host-to-device array copy and host-side scalar indexing of `acc`, which is
illegal on the ROCm backend when `allowscalar(false)` and deadlocks the task
graph when it faults.
"""
function ct_boundary_energy_budget_store_kernel!(
    acc, physical::FT, interblock::FT,
)
    @inbounds begin
        acc[1] = physical
        acc[2] = interblock
    end
    return
end

"""
Sum the block-boundary energy flux of one block into `acc` (length 2, device).

`face_bc` entries decide the physical / interblock split. Only high interblock
planes are added to the legacy diagnostic slot; a complete global ledger must
pair actual signed endpoint fluxes rather than add this slot as another source.

`partial` is a `(6, nworkers)` DEVICE buffer owned by the caller and sized by
`ct_boundary_budget_partial_workers`.  Hoisting it out of this function is the
point of the signature: allocating it here meant one `gpu_zeros` per block per
RK stage, alongside a fresh host `Vector` for the kept-plane list.  Both
allocations are gone; the two passes below re-derive the plane classes from the
cached `face_bc` tuple instead of recording them.
"""
function ct_boundary_energy_budget_block!(
    acc, partial, Fx, Fy, Fz, face_bc, nxp, nyp, nzp, offset,
)
    planes = ct_boundary_budget_planes(Int(nxp), Int(nyp), Int(nzp))
    # Pass 1: launch the kept planes.  One partial buffer for all six planes (one
    # row each) and ONE gpu_sync for the whole block.  Syncing per plane would
    # mean 6 * nblocks * nstages global synchronisations per RK step, which is
    # unusable with debug_sync on.
    for (p, plane) in enumerate(planes)
        direction, side, nnormal, nspan, ntangent = plane
        keep, _ = _ct_boundary_plane_class(face_bc, p, side)
        keep || continue
        nworkers = _ct_boundary_budget_workers(nspan * ntangent)
        launch_threads, launch_blocks = _ct_boundary_budget_grid(nworkers)
        @gpu_launch threads=launch_threads blocks=launch_blocks ct_boundary_energy_budget_plane_kernel!(
            partial, Fx, Fy, Fz, direction, side,
            Int32(nnormal), Int32(nspan), Int32(ntangent), offset, nworkers,
            Int32(p),
        )
    end
    # `Array(partial)` below is itself a blocking device->host copy on the same
    # stream, so this sync is belt-and-braces rather than load bearing.  It is
    # kept because removing it is not verifiable from the CPU side.
    gpu_sync()
    hostpartial = Array(partial)
    # Pass 2: reduce on the host.  Plane classes are re-derived rather than
    # recorded, which is what lets the per-call Vector go away.
    physical = FT(0)
    interblock = FT(0)
    for (p, plane) in enumerate(planes)
        _, side, _, nspan, ntangent = plane
        keep, is_interblock = _ct_boundary_plane_class(face_bc, p, side)
        keep || continue
        nworkers = Int(_ct_boundary_budget_workers(nspan * ntangent))
        # The kernel already carries the low-plane-plus / high-plane-minus sign;
        # do not apply it a second time here.
        subtotal = FT(sum(view(hostpartial, p, 1:nworkers)))
        if is_interblock
            interblock += subtotal
        else
            physical += subtotal
        end
    end
    @gpu_launch threads=(Int32(1), Int32(1), Int32(1)) blocks=(Int32(1), Int32(1), Int32(1)) ct_boundary_energy_budget_store_kernel!(
        acc, physical, interblock,
    )
    gpu_sync()
    return nothing
end
