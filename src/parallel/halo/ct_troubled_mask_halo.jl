# Synchronize categorical CT troubled-cell masks.

@inline function _ct_troubled_periodic_face_mask(face_bc, bid)
    return ntuple(Val(6)) do face_id
        direction = (face_id + 1) ÷ 2
        base_periodic = Bool(Iperiodic[direction])
        bc_id = get(face_bc, (bid, face_id), BC_INTERBLOCK)
        base_periodic && Int32(bc_id) == Int32(BC_PERIODIC)
    end
end

Base.@noinline function _sync_ct_troubled_mask!(
    blocks, connectivity, Block_Nprocs, rank_offsets,
    Nx_b, Ny_b, Nz_b, ghost_pool, block_comms, face_bc,
)
    gpu_sync()
    mask_arrays = Dict(
        bid => reshape(b.ϕ, size(b.ϕ, 1), size(b.ϕ, 2), size(b.ϕ, 3), 1)
        for (bid, b) in blocks
    )
    copy_ghost_face!(
        blocks, connectivity, Block_Nprocs, rank_offsets,
        Nx_b, Ny_b, Nz_b, :ϕ, 1, ghost_pool;
        full_range=false, target_arrays=mask_arrays,
    )
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        exchange_ghost(
            mask_arrays[bid], 1, block_comms[bid], b.Nx, b.Ny, b.Nz,
            b.sbuf_hx, b.sbuf_dx, b.rbuf_hx, b.rbuf_dx,
            b.sbuf_hy, b.sbuf_dy, b.rbuf_hy, b.rbuf_dy,
            b.sbuf_hz, b.sbuf_dz, b.rbuf_hz, b.rbuf_dz;
            sbuf_hx2=b.sbuf_hx2, sbuf_dx2=b.sbuf_dx2,
            rbuf_hx2=b.rbuf_hx2, rbuf_dx2=b.rbuf_dx2,
            sbuf_hy2=b.sbuf_hy2, sbuf_dy2=b.sbuf_dy2,
            rbuf_hy2=b.rbuf_hy2, rbuf_dy2=b.rbuf_dy2,
            sbuf_hz2=b.sbuf_hz2, sbuf_dz2=b.sbuf_dz2,
            rbuf_hz2=b.rbuf_hz2, rbuf_dz2=b.rbuf_dz2,
            periodic_faces=_ct_troubled_periodic_face_mask(face_bc, bid),
            rank_coords=(b.rx, b.ry, b.rz),
            rank_dims=Tuple(Block_Nprocs[bid + 1]),
        )
    end
    copy_ghost_face!(
        blocks, connectivity, Block_Nprocs, rank_offsets,
        Nx_b, Ny_b, Nz_b, :ϕ, 1, ghost_pool;
        full_range=true, delta_mode=true, target_arrays=mask_arrays,
    )
    gpu_sync()
    return nothing
end

struct CTTroubledMaskTaskContext
    blocks::Any
    connectivity::Any
    block_nprocs::Any
    rank_offsets::Any
    nx_b::Any
    ny_b::Any
    nz_b::Any
    ghost_pool::Any
    block_comms::Any
    face_bc::Any
end

Base.@noinline function _ct_troubled_mask_halo_task!(
    task_context::CTTroubledMaskTaskContext,
)
    _sync_ct_troubled_mask!(
        task_context.blocks, task_context.connectivity,
        task_context.block_nprocs, task_context.rank_offsets,
        task_context.nx_b, task_context.ny_b, task_context.nz_b,
        task_context.ghost_pool, task_context.block_comms,
        task_context.face_bc,
    )
    return StructuredTaskDone
end
