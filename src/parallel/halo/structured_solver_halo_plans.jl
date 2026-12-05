function initialize_structured_halo_plans!(run_state::StructuredSolverState)
    # Pre-calculate rank offsets for each block once (needed by ghost_pool and warmup)
    # (In multi-block mode, rank_offsets was already set to Block_to_rank values above)
    if !run_state.multi_block_mode
        run_state.rank_offsets = zeros(Int, length(run_state.Block_Nprocs) + 1)
        for i in 1:length(run_state.Block_Nprocs)
            run_state.rank_offsets[i+1] = run_state.rank_offsets[i] + prod(run_state.Block_Nprocs[i])
        end
        if isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
            n_main = Int(run_state.Nblocks)
            # Remap precursor block offsets (Blocks n_main..2*n_main-1) to match main blocks (0..n_main-1)
            run_state.end_bound = run_state.rank_offsets[n_main + 1]
            for i in n_main:(2 * n_main - 1)
                run_state.rank_offsets[i + 1] = run_state.rank_offsets[i - n_main + 1]
            end
            run_state.rank_offsets[2 * n_main + 1] = run_state.end_bound
        end
    end

    # Pre-allocate inter-block ghost exchange buffers
    # (Moved before warmup so copy_ghost_face! can be used for coordinate exchange)
    run_state.ghost_pool = init_ghost_buffer_pool(run_state.blocks, run_state.connectivity, run_state.Block_Nprocs, run_state.rank_offsets, run_state.Nx_b, run_state.Ny_b, run_state.Nz_b, Nprim)
    run_state.ct_sync_plan = ct_mode ? build_ct_sync_plan(
        run_state.blocks, run_state.face_bc, run_state.connectivity, run_state.Block_Nprocs, run_state.rank_offsets,
        run_state.Nx_b, run_state.Ny_b, run_state.Nz_b,
    ) : nothing
    run_state.ct_junction_plan = ct_mode ? build_ct_junction_plan(
        run_state.blocks, run_state.connectivity, run_state.Block_Nprocs, run_state.rank_offsets, run_state.Nx_b, run_state.Ny_b, run_state.Nz_b,
    ) : nothing
    run_state.ct_derivation_halo_plan = nothing
    run_state.resistive_hodge_halo_plan = nothing
    @static if equation_type == :MHD && ct_mode
        maximum(keys(run_state.blocks)) + 1 <= minimum((
            length(run_state.Nx_b), length(run_state.Ny_b), length(run_state.Nz_b), length(run_state.Block_Nprocs),
        )) || throw(DimensionMismatch(
            "missing global block dimensions for CT derivation halo",
        ))
        ct_block_dimensions = [
            (Int(run_state.Nx_b[index]), Int(run_state.Ny_b[index]), Int(run_state.Nz_b[index]))
            for index in eachindex(run_state.Block_Nprocs)
        ]
        run_state.ct_derivation_halo_plan = build_ct_derivation_halo_plan(
            run_state.blocks, ct_block_dimensions, run_state.face_bc, run_state.connectivity,
            run_state.Block_Nprocs, run_state.rank_offsets;
            world_rank=run_state.world_rank, ng=NG, communicator=_structured_case_communicator(run_state),
            conservative_components=5,
            cell_reach=ct_primitive_recovery == CT_PRIMITIVE_POINT6 ?
                (2,2,2) : (0,0,0),
            face_reach=ct_primitive_recovery == CT_PRIMITIVE_POINT6 ?
                (2,2,2) : (0,0,0),
        )
        refresh_ct_derivation_static!(run_state.ct_derivation_halo_plan, run_state.blocks)
        if ct_primitive_recovery == CT_PRIMITIVE_POINT6
            ct_physical_faces = Dict{Int,NTuple{6,Bool}}()
            for (bid, block) in run_state.blocks
                rank_coordinates = (Int(block.rx), Int(block.ry), Int(block.rz))
                rank_dimensions = Tuple(Int.(run_state.Block_Nprocs[bid + 1]))
                ct_physical_faces[bid] = ntuple(Val(6)) do face_id
                    direction = fld(face_id + 1, 2)
                    owns_face = isodd(face_id) ?
                        rank_coordinates[direction] == 0 :
                        rank_coordinates[direction] == rank_dimensions[direction] - 1
                    boundary_type = Int32(get(
                        run_state.face_bc, (bid, face_id), BC_INTERBLOCK,
                    ))
                    owns_face && _ct_is_physical_boundary_type(boundary_type)
                end
            end
            materialize_ct_derivation_static_ghosts!(
                run_state.ct_derivation_halo_plan, run_state.blocks, ct_physical_faces,
            )
        end
        ct_derivation_bytes = MPI.Allreduce(
            run_state.ct_derivation_halo_plan.persistent_bytes, MPI.SUM,
            MPI.COMM_WORLD,
        )
        @static if @isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) && CT_RESISTIVE_HODGE_COMPATIBLE
            run_state.resistive_hodge_halo_plan = build_ct_resistive_hodge_halo_plan(
                run_state.blocks, ct_block_dimensions,
                run_state.face_bc, run_state.connectivity,
                run_state.Block_Nprocs, run_state.rank_offsets;
                world_rank=run_state.world_rank,
                communicator=_structured_case_communicator(run_state),
            )
        end
        run_state.world_rank == 0 && println(
            ">>> CT derivation storage ($(ct_primitive_recovery == CT_PRIMITIVE_POINT6 ? "POINT6" : "DIRECT")): " *
            "$(round(ct_derivation_bytes/1024^2; digits=2)) MiB total " *
            "(packed shells + communication staging)",
        )
    end
    return nothing
end
