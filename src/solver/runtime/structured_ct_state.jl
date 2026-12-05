function _ct_needs_followup_rank_face_sync(
    run_state::StructuredSolverState;
    include_face_b_after::Bool=false,
)
    any(p -> prod(p) > 1, run_state.Block_Nprocs) || return false
    isempty(run_state.connectivity) || return true
    if include_face_b_after && run_state.boundary_provider.face_b_after !== nothing
        return true
    end
    nb_dims = min(
        length(run_state.Block_Nprocs),
        length(run_state.Nx_b),
        length(run_state.Ny_b),
        length(run_state.Nz_b),
    )
    for idx in 1:nb_dims
        p = run_state.Block_Nprocs[idx]
        dims = (run_state.Nx_b[idx], run_state.Ny_b[idx], run_state.Nz_b[idx])
        for axis in 1:3
            if p[axis] > 1 && fld(Int(dims[axis]), Int(p[axis])) < NG
                return true
            end
        end
    end
    return false
end

function initialize_structured_ct_state_operations!(run_state::StructuredSolverState)
    function _reapply_local_periodic_face_b!(; metadata=nothing)
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            local_periodic = ct_local_periodic_directions(
                bid, run_state.face_bc, run_state.Block_Nprocs, BC_PERIODIC,
            )
            any(local_periodic) || continue
            boundary = metadata === nothing ?
                structured_run_boundary_context(run_state, b, :face_b) :
                structured_run_boundary_context(run_state, b, :face_b; metadata)
            apply_structured_face_boundary!(
                run_state.boundary_provider, boundary, :periodic; local_periodic,
            )
        end
        return nothing
    end
    function ensure_ct_point6_temporal_anchor!(bid, b)
        @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
            if !haskey(run_state.ct_point6_temporal_anchors,bid)
                anchor = similar(b.Q)
                copyto!(anchor,b.Q)
                run_state.ct_point6_temporal_anchors[bid] = anchor
            end
            return run_state.ct_point6_temporal_anchors[bid]
        else
            return nothing
        end
    end

    function commit_ct_point6_temporal_anchors!()
        @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
            for (bid,b) in run_state.blocks
                b.Q === nothing && continue
                anchor = ensure_ct_point6_temporal_anchor!(bid,b)
                copyto!(anchor,b.Q)
            end
            gpu_sync()
        end
        return nothing
    end

    function recover_ct_background_cell_cache!()
        for (bid, b) in run_state.blocks
            b.B0_cell === nothing && continue
            ct_recover_background_cell_b_production!(
                b,b.Nx,b.Ny,b.Nz; include_ghosts=true,
            )
            # Face-B keeps both physical copies of a periodic normal sheet so
            # its discrete-curl initialization remains divergence-free.  A
            # ghost cell recovered from those faces can therefore mix the
            # opposite-side interior face with the local physical copy.  Q/U
            # already use the opposite physical cell as the authoritative
            # local-periodic owner; apply the same transaction to frozen B0.
            local_periodic = ct_local_periodic_directions(
                bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC,
            )
            ct_fill_periodic_cell_state!(
                b.B0_cell, 3, b.Nx, b.Ny, b.Nz, local_periodic,
            )
        end
        gpu_sync()
        return nothing
    end

    run_state.activate_ct_background_split! = function()
        run_state.ct_background_split_enabled || return nothing
        for (_, b) in run_state.blocks
            b.B0x_face === nothing && continue
            copyto!(b.B0x_face, b.Bx_face)
            copyto!(b.B0y_face, b.By_face)
            copyto!(b.B0z_face, b.Bz_face)
            fill!(b.Bx_face, zero(FT))
            fill!(b.By_face, zero(FT))
            fill!(b.Bz_face, zero(FT))
            fill!(b.Bx_face_n, zero(FT))
            fill!(b.By_face_n, zero(FT))
            fill!(b.Bz_face_n, zero(FT))
        end
        recover_ct_background_cell_cache!()
        run_state.ct_background_ready[] = true
        return nothing
    end

    run_state.sync_ct_background_face_halos! = function()
        run_state.ct_background_split_enabled || return nothing
        saved = Dict{Int,Tuple{Any,Any,Any}}()
        saved_b0 = Dict{Int,Tuple{Any,Any,Any}}()
        try
            for (bid, b) in run_state.blocks
                b.B0x_face === nothing && continue
                saved[bid] = (b.Bx_face, b.By_face, b.Bz_face)
                saved_b0[bid] = (b.B0x_face, b.B0y_face, b.B0z_face)
                b.Bx_face = b.B0x_face
                b.By_face = b.B0y_face
                b.Bz_face = b.B0z_face
                b.B0x_face = nothing
                b.B0y_face = nothing
                b.B0z_face = nothing
                boundary = structured_run_boundary_context(run_state, b, :face_b)
                apply_structured_face_boundary!(run_state.boundary_provider, boundary, :zerograd)
                local_periodic = ct_local_periodic_directions(
                    bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC,
                )
                apply_structured_face_boundary!(
                    run_state.boundary_provider, boundary, :periodic; local_periodic,
                )
            end
            ct_sync_rank_face_halos!(
                run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                face_bc=run_state.face_bc,
            )
            ct_sync_interface_face_halos!(run_state.blocks, run_state.ct_sync_plan)
            apply_reflecting_ct_face_b_boundaries!(; include_normal_face=false)
            run_state.apply_insulating_ct_face_b_boundaries!(; include_normal_face=false)
            # A checkpoint stores only physical-domain B0 faces. Reconstruct the
            # analytic physical-boundary halo while the active face pointers refer
            # to B0, but preserve the checkpointed physical normal face itself.
            run_state.apply_external_ct_face_b_boundaries!(;
                include_normal_face=false,
                background_splitting=false,
            )
            if _ct_needs_followup_rank_face_sync(run_state)
                ct_sync_rank_face_halos!(
                    run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                    face_bc=run_state.face_bc,
                )
                ct_sync_interface_face_halos!(run_state.blocks, run_state.ct_sync_plan)
            end
            _reapply_local_periodic_face_b!()
        finally
            for (bid, b) in run_state.blocks
                haskey(saved, bid) || continue
                b.Bx_face, b.By_face, b.Bz_face = saved[bid]
                b.B0x_face, b.B0y_face, b.B0z_face = saved_b0[bid]
            end
        end
        recover_ct_background_cell_cache!()
        return nothing
    end

    ct_energy_carriers = (
        (:E_pert, ct_energy_carrier_arrays(run_state.blocks,:E_pert)),
        (:rho_e_aux, ct_energy_carrier_arrays(run_state.blocks,:rho_e_aux)),
    )
    run_state.fill_ct_energy_physical_halos! = function()
        run_state.ct_face_state_ready[] || return nothing
        all(isempty(last(item)) for item in ct_energy_carriers) && return nothing
        for (bid,b) in run_state.blocks
            physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                bid, b, run_state.Block_Nprocs, run_state.face_bc,
            )
            fill_ct_physical_energy_ghosts!(b, physical_faces, comm_faces)
        end
        gpu_sync()
        return nothing
    end
    sorted_ct_bids = Int[]
    _sorted_ct_bids!() = _cached_sorted_block_ids!(sorted_ct_bids, run_state.blocks)

    run_state.sync_ct_energy_carriers! = function()
        run_state.ct_face_state_ready[] || return nothing
        all(isempty(last(item)) for item in ct_energy_carriers) && return nothing
        run_state.fill_ct_energy_physical_halos!()
        for (field,arrays) in ct_energy_carriers
            isempty(arrays) && continue
            # All connected blocks share this compile-time carrier contract.
            length(arrays) == length(run_state.blocks) || error(
                "CT energy carrier $field is missing on a local block")
            copy_ghost_face!(run_state.blocks,run_state.connectivity,run_state.Block_Nprocs,run_state.rank_offsets,
                run_state.Nx_b,run_state.Ny_b,run_state.Nz_b,field,1,run_state.ghost_pool; target_arrays=arrays)
            for bid in _sorted_ct_bids!()
                b = run_state.blocks[bid]
                exchange_ghost(arrays[bid],1,run_state.block_comms[bid],b.Nx,b.Ny,b.Nz,
                    b.sbuf_hx,b.sbuf_dx,b.rbuf_hx,b.rbuf_dx,
                    b.sbuf_hy,b.sbuf_dy,b.rbuf_hy,b.rbuf_dy,
                    b.sbuf_hz,b.sbuf_dz,b.rbuf_hz,b.rbuf_dz;
                    sbuf_hx2=b.sbuf_hx2,sbuf_dx2=b.sbuf_dx2,
                    rbuf_hx2=b.rbuf_hx2,rbuf_dx2=b.rbuf_dx2,
                    sbuf_hy2=b.sbuf_hy2,sbuf_dy2=b.sbuf_dy2,
                    rbuf_hy2=b.rbuf_hy2,rbuf_dy2=b.rbuf_dy2,
                    sbuf_hz2=b.sbuf_hz2,sbuf_dz2=b.sbuf_dz2,
                    rbuf_hz2=b.rbuf_hz2,rbuf_dz2=b.rbuf_dz2,
                    periodic_faces=run_state._structured_periodic_face_mask(bid),
                    rank_coords=(b.rx,b.ry,b.rz),rank_dims=Tuple(run_state.Block_Nprocs[bid+1]))
            end
            gpu_sync()
            copy_ghost_face!(run_state.blocks,run_state.connectivity,run_state.Block_Nprocs,run_state.rank_offsets,
                run_state.Nx_b,run_state.Ny_b,run_state.Nz_b,field,1,run_state.ghost_pool;
                target_arrays=arrays,full_range=true,delta_mode=true)
            if !isempty(run_state.connectivity)
                copy_ghost_face!(run_state.blocks,run_state.connectivity,run_state.Block_Nprocs,run_state.rank_offsets,
                    run_state.Nx_b,run_state.Ny_b,run_state.Nz_b,field,1,run_state.ghost_pool;
                    target_arrays=arrays,full_range=true,delta_mode=true)
            end
            for bid in _sorted_ct_bids!()
                b = run_state.blocks[bid]
                local_periodic = ct_local_periodic_directions(
                    bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC)
                ct_fill_periodic_cell_scalar!(getproperty(b,field),
                    b.Nx,b.Ny,b.Nz,local_periodic)
            end
            gpu_sync()
        end
        return nothing
    end

    function sync_ct_q_components!(nvariables::Integer)
        gpu_sync()
        # The original default-stream wait also completes earlier batches of
        # this run (including the bootstrap U graph's shared staging borrow).
        Simflow.mark_transport_synchronized!(;stream=:default)
        copy_ghost_face!(
            run_state.blocks, run_state.connectivity, run_state.Block_Nprocs, run_state.rank_offsets,
            run_state.Nx_b, run_state.Ny_b, run_state.Nz_b, :Q, nvariables, run_state.ghost_pool;
            full_range=false,
        )
        for bid in _sorted_ct_bids!()
            b = run_state.blocks[bid]
            exchange_ghost(
                b.Q, nvariables, run_state.block_comms[bid], b.Nx, b.Ny, b.Nz,
                b.sbuf_hx, b.sbuf_dx, b.rbuf_hx, b.rbuf_dx,
                b.sbuf_hy, b.sbuf_dy, b.rbuf_hy, b.rbuf_dy,
                b.sbuf_hz, b.sbuf_dz, b.rbuf_hz, b.rbuf_dz;
                sbuf_hx2=b.sbuf_hx2, sbuf_dx2=b.sbuf_dx2,
                rbuf_hx2=b.rbuf_hx2, rbuf_dx2=b.rbuf_dx2,
                sbuf_hy2=b.sbuf_hy2, sbuf_dy2=b.sbuf_dy2,
                rbuf_hy2=b.rbuf_hy2, rbuf_dy2=b.rbuf_dy2,
                sbuf_hz2=b.sbuf_hz2, sbuf_dz2=b.sbuf_dz2,
                rbuf_hz2=b.rbuf_hz2, rbuf_dz2=b.rbuf_dz2,
                periodic_faces=run_state._structured_periodic_face_mask(bid),
                rank_coords=(b.rx, b.ry, b.rz),
                rank_dims=Tuple(run_state.Block_Nprocs[bid + 1]),
            )
        end
        copy_ghost_face!(
            run_state.blocks, run_state.connectivity, run_state.Block_Nprocs, run_state.rank_offsets,
            run_state.Nx_b, run_state.Ny_b, run_state.Nz_b, :Q, nvariables, run_state.ghost_pool;
            full_range=true, delta_mode=true,
        )
        # Local authoritative periodic(thickness) ghost rule for the
        # cell-centered primitive state.
        for bid in _sorted_ct_bids!()
            b = run_state.blocks[bid]
            b.Q === nothing && continue
            # Local periodic(thickness) cell-state backfill is valid ONLY for
            # axes that this rank fully owns (Block_Nprocs[bid+1][d]==1) AND
            # that are genuinely locally periodic. When an axis is MPI-divided
            # (rank_dims>1) its ghost is owned by the MPI periodic exchange;
            # a local opposite-side interior backfill would overwrite that MPI
            # ghost with a wrong value, so it is suppressed there.
            local_periodic = ct_local_periodic_directions(
                bid, run_state.face_bc, run_state.Block_Nprocs, BC_PERIODIC,
            )
            ct_fill_periodic_cell_state!(
                b.Q, nvariables, b.Nx, b.Ny, b.Nz, local_periodic,
            )
        end
        gpu_sync()
        Simflow.mark_transport_synchronized!(;stream=:default)
        return nothing
    end

    function _exchange_fofc_flag_channels!(nvars::Int)
        gpu_sync()
        copy_ghost_face!(
            run_state.blocks,run_state.connectivity,run_state.Block_Nprocs,run_state.rank_offsets,
            run_state.Nx_b,run_state.Ny_b,run_state.Nz_b,:fofc_flag,nvars,run_state.ghost_pool;
            full_range=false,
        )
        for bid in _sorted_ct_bids!()
            b = run_state.blocks[bid]
            b.fofc_flag === nothing && continue
            exchange_ghost(
                b.fofc_flag,nvars,run_state.block_comms[bid],b.Nx,b.Ny,b.Nz,
                b.sbuf_hx,b.sbuf_dx,b.rbuf_hx,b.rbuf_dx,
                b.sbuf_hy,b.sbuf_dy,b.rbuf_hy,b.rbuf_dy,
                b.sbuf_hz,b.sbuf_dz,b.rbuf_hz,b.rbuf_dz;
                sbuf_hx2=b.sbuf_hx2,sbuf_dx2=b.sbuf_dx2,
                rbuf_hx2=b.rbuf_hx2,rbuf_dx2=b.rbuf_dx2,
                sbuf_hy2=b.sbuf_hy2,sbuf_dy2=b.sbuf_dy2,
                rbuf_hy2=b.rbuf_hy2,rbuf_dy2=b.rbuf_dy2,
                sbuf_hz2=b.sbuf_hz2,sbuf_dz2=b.sbuf_dz2,
                rbuf_hz2=b.rbuf_hz2,rbuf_dz2=b.rbuf_dz2,
                periodic_faces=run_state._structured_periodic_face_mask(bid),
                rank_coords=(b.rx,b.ry,b.rz),
                rank_dims=Tuple(run_state.Block_Nprocs[bid+1]),
            )
        end
        copy_ghost_face!(
            run_state.blocks,run_state.connectivity,run_state.Block_Nprocs,run_state.rank_offsets,
            run_state.Nx_b,run_state.Ny_b,run_state.Nz_b,:fofc_flag,nvars,run_state.ghost_pool;
            full_range=true,delta_mode=true,
        )
        gpu_sync()
        return nothing
    end

    run_state.sync_ct_fofc_flags! = function()
        @static if !(equation_type == :MHD && ct_mode &&
                     ct_first_order_flux_correction)
            return nothing
        end
        local_bad = Int32(run_state.shared_ct_pos_meta !== nothing &&
            ct_fofc_iteration_counts(run_state.shared_ct_pos_meta).bad_cells > 0 ? 1 : 0)
        any_bad = MPI.Allreduce(local_bad, MPI.MAX, MPI.COMM_WORLD) > Int32(0)
        if !any_bad
            _exchange_fofc_flag_channels!(1)
            return nothing
        end
        # Sync both COMMITTED (ch 1) and PROPOSAL (ch 2) so boundary cells see
        # neighboring blocks'/ranks'/periodic proposals before cross-seam dilation.
        _exchange_fofc_flag_channels!(2)
        for bid in _sorted_ct_bids!()
            b = run_state.blocks[bid]
            b.fofc_flag === nothing && continue
            commit_structured_ct_fofc_candidate!(
                b, run_state.shared_ct_pos_meta; force_commit=true,
            )
        end
        _exchange_fofc_flag_channels!(1)
        return nothing
    end

    # Bootstrap only: a fresh cell-centered initial condition is still allowed
    # to seed the first face-B construction. Restarted face-B never uses this.
    run_state.sync_ct_initial_q_ghosts! = function()
        owner = run_state.execution_owner
        owner === nothing && return sync_ct_q_components!(Nprim)
        scope = Simflow.current_transport_scope()
        # Graph callbacks retain their node epoch. The fresh lifecycle call is
        # outside the graph and must still borrow this run's transport owner.
        epoch = scope !== nothing && scope.ledger.owner === owner ? scope.epoch :
            (step=Int(run_state.tt), stage=0, substage=0,
             operation=:ct_initial_q_ghosts, parameter_stage=0,
             block=nothing, iteration=0)
        return Simflow.with_transport_scope!(owner;epoch,consumer_stream=:default) do
            sync_ct_q_components!(Nprim)
        end
    end

    # Physical boundary kernels need a primitive state before U halo exchange.
    # This is deliberately a local/direct recovery: POINT6 is reserved for the
    # final pass after all U and face-B halos are complete.
    run_state.finalize_ct_provisional_state! = function(;
        step::Integer=0, rk_stage::Integer=0,
        filtered_pass::Bool=false,
    )
        reset_positivity_diagnostics!(run_state.shared_positivity_count)
        ran_device = false
        ran_positivity = false
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            anchor_missing = !haskey(run_state.ct_point6_temporal_anchors, bid)
            point_anchor = ensure_ct_point6_temporal_anchor!(bid,b)
            physical_faces, _, _ = _structured_face_ownership_masks(
                bid, b, run_state.Block_Nprocs, run_state.face_bc,
            )
            needs_provisional_q =
                any(physical_faces) ||
                run_state.boundary_provider.fluid_after !== nothing ||
                (isdefined(@__MODULE__, :cebl_forcing) && Bool(getfield(@__MODULE__, :cebl_forcing))) ||
                run_state.ct_point6_rkl2_energy_closure_pending[] ||
                run_state.ct_point6_initial_energy_closure_pending[] ||
                isothermal_mhd ||
                (ct_primitive_recovery != CT_PRIMITIVE_POINT6) ||
                anchor_missing ||
                (run_state.structured_task_sync_state[] === nothing)
            if !needs_provisional_q
                if !filtered_pass && run_state.interface_filter_active
                    ct_recover_cell_b_production!(b, b.Nx, b.Ny, b.Nz)
                    ran_device = true
                end
                continue
            end
            ran_device = true
            ct_recover_cell_b_production!(b, b.Nx, b.Ny, b.Nz)
            @static if isothermal_mhd
                ct_rebuild_isothermal_carrier!(b, b.Nx, b.Ny, b.Nz)
            end
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                if run_state.ct_point6_initial_energy_closure_pending[] ||
                   run_state.ct_point6_rkl2_energy_closure_pending[]
                    # The carrier is deliberately transitional until the
                    # corresponding full-halo POINT6 closure below.  Build the
                    # direct transitional Q[1:6] via `finalize_structured_primitive`
                    # (honoring E_pert/B0_cell, rho_e_aux, and isothermal_mhd);
                    # using POINT6 here would interpret pre-closure U5 as an
                    # already committed cell average.  The physical fluid ghosts
                    # are refreshed once more from the finalized POINT6
                    # real-cell state in `ct_physical_state`.
                    nb = (
                        cld(b.Nx, nthreads[1]),
                        cld(b.Ny, nthreads[2]),
                        cld(b.Nz, nthreads[3]),
                    )
                    @gpu_launch threads=nthreads blocks=nb finalize_structured_primitive(
                        b.U, b.Q, run_state.shared_positivity_count,
                        Int32(b.Nx), Int32(b.Ny),
                        Int32(b.Nz), b.B0_cell,
                        (b.Bx_face, b.By_face, b.Bz_face),
                        (b.Areai, b.nxi, b.nyi, b.nzi,
                         b.Areaj, b.nxj, b.nyj, b.nzj,
                         b.Areak, b.nxk, b.nyk, b.nzk),
                        b.E_pert, b.rho_e_aux)
                    ran_positivity = true
                    run_state.ct_point6_physical_fluid_refresh_pending[] = true
                else
                    # Physical boundary kernels consume point primitives.  A
                    # committed POINT6 carrier is a cell average, so direct
                    # U-to-Q interpretation can manufacture negative pressure
                    # in low-beta cells. Recover the local real-cell point
                    # state with the same fixed sixth-order operator as the
                    # final pass; the following halo transaction then refreshes
                    # the boundary/topological shells.
                    ct_update_q_b!(
                        b,b.Nx,b.Ny,b.Nz;
                        positivity_meta=run_state.shared_ct_pos_meta,
                        point_anchor=point_anchor,
                    )
                end
            else
                nb = (
                    cld(b.Nx, nthreads[1]),
                    cld(b.Ny, nthreads[2]),
                    cld(b.Nz, nthreads[3]),
                )
                @gpu_launch threads=nthreads blocks=nb finalize_structured_primitive(
                    b.U, b.Q, run_state.shared_positivity_count,
                    Int32(b.Nx), Int32(b.Ny),
                    Int32(b.Nz), b.B0_cell,
                    (b.Bx_face, b.By_face, b.Bz_face),
                    (b.Areai, b.nxi, b.nyi, b.nzi,
                     b.Areaj, b.nxj, b.nyj, b.nzj,
                     b.Areak, b.nxk, b.nyk, b.nzk),
                    b.E_pert, b.rho_e_aux)
                ran_positivity = true
            end
        end
        if ran_device
            gpu_sync()
        end
        if ran_positivity
            positivity_report_or_throw!(
                run_state.shared_positivity_count;
                context="structured CT provisional rank=$(run_state.world_rank) " *
                        "step=$step RK=$rk_stage",
                comm=(isdefined(@__MODULE__, :MPI) ? MPI.COMM_WORLD : nothing))
        end
        return nothing
    end

    run_state.finalize_ct_interior_state! = function(;
        step::Integer=0, rk_stage::Integer=0,
    )
        run_state.ct_derivation_halo_plan === nothing && error(
            "CT derivation halo was not initialized",
        )
        refresh_ct_derivation_dynamic!(run_state.ct_derivation_halo_plan, run_state.blocks)
        reset_positivity_diagnostics!(run_state.shared_positivity_count)
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            point_anchor = ensure_ct_point6_temporal_anchor!(bid,b)
            @static if ct_primitive_recovery != CT_PRIMITIVE_POINT6 || isothermal_mhd
                ct_recover_cell_b_production!(b, b.Nx, b.Ny, b.Nz)
            end
            @static if isothermal_mhd
                # U[5] is a compatibility carrier in the isothermal closure.
                # Rebuild it only after the authoritative face-B is complete.
                ct_rebuild_isothermal_carrier!(b, b.Nx, b.Ny, b.Nz)
            end
            @static if ct_primitive_recovery != CT_PRIMITIVE_POINT6
                nb = (
                    cld(b.Nx, nthreads[1]), cld(b.Ny, nthreads[2]),
                    cld(b.Nz, nthreads[3]),
                )
                @gpu_launch threads=nthreads blocks=nb finalize_structured_primitive(
                    b.U, b.Q, run_state.shared_positivity_count,
                    Int32(b.Nx), Int32(b.Ny),
                    Int32(b.Nz), b.B0_cell,
                    (b.Bx_face, b.By_face, b.Bz_face),
                    (b.Areai, b.nxi, b.nyi, b.nzi,
                     b.Areaj, b.nxj, b.nyj, b.nzj,
                     b.Areak, b.nxk, b.nyk, b.nzk),
                    b.E_pert, b.rho_e_aux)
            end
            physical_faces, comm_faces, _ = _structured_face_ownership_masks(
                bid, b, run_state.Block_Nprocs, run_state.face_bc,
            )
            local_periodic = ct_local_periodic_directions(
                bid, run_state.face_bc, run_state.Block_Nprocs, BC_PERIODIC,
            )
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                ct_update_q_b!(
                    b,b.Nx,b.Ny,b.Nz;
                    positivity_meta=run_state.shared_ct_pos_meta,
                    point_anchor=point_anchor,
                )
                ct_derive_q_point6_topological_active!(
                    b, run_state.ct_derivation_halo_plan.halos[bid],
                    b.Nx,b.Ny,b.Nz;
                    physical_faces=physical_faces,
                    positivity_meta=run_state.shared_ct_pos_meta,
                    point_anchor=point_anchor,
                )
                ct_derive_q_point6_ghost!(
                    b, run_state.ct_derivation_halo_plan.halos[bid],
                    b.Nx,b.Ny,b.Nz;
                    physical_faces=physical_faces,
                    positivity_meta=run_state.shared_ct_pos_meta,
                    point_anchor=point_anchor,
                    comm_faces=comm_faces,
                    local_periodic=local_periodic,
                )
            else
                ct_derive_q_direct_ghost!(
                    b, run_state.ct_derivation_halo_plan.halos[bid],
                    b.Nx, b.Ny, b.Nz;
                    gamma=run_state.structured_task_gamma, gas_constant=FT(Rg),
                    physical_faces=physical_faces,
                    comm_faces=comm_faces,
                )
            end
            # The direct shell recovery is intentionally topology-agnostic.
            # Re-apply locally periodic cell wrapping afterwards so a thin
            # periodic direction (e.g. Nz=2 with NG=4) cannot leave Q[B] at a
            # periodic ghost different from the U state copied from its partner.
            ct_fill_periodic_cell_state!(
                b.Q, Nprim, b.Nx, b.Ny, b.Nz, local_periodic,
            )
            if b.B0_cell !== nothing
                # The derivation-halo ghost recovery above also refreshes the
                # background cache from face shells.  Restore the same local
                # periodic owner used by Q before either cache reaches a face
                # reconstruction kernel.
                ct_fill_periodic_cell_state!(
                    b.B0_cell, 3, b.Nx, b.Ny, b.Nz, local_periodic,
                )
            end
            # Validate the representation that was actually committed.  A
            # POINT6 finalizer stores cell averages in U/E_pert but point
            # values in Q; pairing average hydro with Q[B] manufactures a
            # non-physical mixed pressure.  Its average candidate has already
            # passed FOFC, so check the committed POINT6 primitive here.  The
            # direct/LSQ2 path retains the conservative-cell floor check.
        end
        multi_rank_ct = isdefined(@__MODULE__, :MPI) &&
            isdefined(MPI, :Initialized) &&
            isdefined(MPI, :Comm_size) &&
            MPI.Initialized() &&
            MPI.Comm_size(MPI.COMM_WORLD) > 1 &&
            @isdefined(ct_abort_collective_positivity!)
        local_violation = nothing
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            ct_reset_positivity_violation!(
                run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values)
            nb = (
                cld(b.Nx, nthreads[1]), cld(b.Ny, nthreads[2]),
                cld(b.Nz, nthreads[3]),
            )
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                @gpu_launch threads=nthreads blocks=nb ct_check_point_primitive_positivity_kernel!(
                    run_state.shared_ct_pos_meta,run_state.shared_ct_pos_values,b.Q,FT(γ),
                    CT_POS_SITE_FINALIZE_FLOOR,Int32(0),
                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                )
            else
                @gpu_launch threads=nthreads blocks=nb ct_check_cell_floor_positivity_kernel!(
                    run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
                    b.U, b.Q, b.x, b.y, b.z,
                    FT(γ), FT(density_floor), FT(pressure_floor), FT(Rg),
                    CT_POS_SITE_FINALIZE_FLOOR,
                    Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                    b.E_pert, b.B0_cell, b.rho_e_aux)
            end
            gpu_sync()
            msg = ct_check_positivity_or_abort!(
                run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values;
                rank=run_state.world_rank, block=bid, step=step,
                rk_stage=rk_stage,
                defer_throw=multi_rank_ct,
            )
            if msg isa AbstractString && local_violation === nothing
                local_violation = msg
            end
        end
        if multi_rank_ct
            ct_abort_collective_positivity!(
                local_violation;
                context="structured CT finalize_interior rank=$(run_state.world_rank) step=$step RK=$rk_stage",
                comm=MPI.COMM_WORLD,
            )
        end
        positivity_report_or_throw!(
            run_state.shared_positivity_count;
            context="structured CT rank=$(run_state.world_rank) " *
                    "step=$step RK=$rk_stage",
            comm=(isdefined(@__MODULE__, :MPI) ? MPI.COMM_WORLD : nothing),
        )
        commit_ct_point6_temporal_anchors!()
        return nothing
    end

    run_state.external_ct_boundary_active = function()
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            boundary_types, _ = _structured_face_boundary_data(
                run_state.face_bc, run_state.bc_params, bid,
            )
            nprocs = run_state.Block_Nprocs[bid + 1]
            for face_id in 1:6
                owns = if face_id == 1
                    b.rx == 0
                elseif face_id == 2
                    b.rx == nprocs[1] - 1
                elseif face_id == 3
                    b.ry == 0
                elseif face_id == 4
                    b.ry == nprocs[2] - 1
                elseif face_id == 5
                    b.rz == 0
                else
                    b.rz == nprocs[3] - 1
                end
                owns && is_prescribed_external_magnetic_field_bc(
                    boundary_types[face_id],
                ) && return true
            end
        end
        return false
    end

    run_state.apply_external_ct_face_b_boundaries! = function(;
        include_normal_face::Bool=true,
        metadata=structured_boundary_run_metadata(run_state),
        background_splitting::Bool=(
            isdefined((@__MODULE__), :external_magnetic_background_splitting) ?
            Bool((@__MODULE__).external_magnetic_background_splitting) : false
        ),
        sync_device::Bool=true,
    )
        launched = false
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            boundary = structured_run_boundary_context(run_state, b, :face_b; metadata)
            boundary_types = boundary.faces.types
            boundary_parameters = boundary.faces.parameters
            nprocs = run_state.Block_Nprocs[bid + 1]
            for face_id in 1:6
                owns = if face_id == 1
                    b.rx == 0
                elseif face_id == 2
                    b.rx == nprocs[1] - 1
                elseif face_id == 3
                    b.ry == 0
                elseif face_id == 4
                    b.ry == nprocs[2] - 1
                elseif face_id == 5
                    b.rz == 0
                else
                    b.rz == nprocs[3] - 1
                end
                if owns && is_prescribed_external_magnetic_field_bc(
                    boundary_types[face_id],
                )
                    boundary_axis = (face_id + 1) ÷ 2
                    side = isodd(face_id) ? 0 : 1
                    apply_structured_face_boundary!(
                        run_state.boundary_provider, boundary, :external; face=face_id,
                        include_normal_face, background_splitting,
                        preserve_perturbation=external_magnetic_split_preserves_perturbation(
                            boundary_types[face_id]),
                    )
                    launched = true
                end
            end
        end
        sync_device && launched && gpu_sync()
        return nothing
    end

    run_state.apply_insulating_ct_face_b_boundaries! = function(;
        include_normal_face::Bool=false,
        metadata=structured_boundary_run_metadata(run_state),
        sync_device::Bool=true,
    )
        launched = false
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            boundary = structured_run_boundary_context(run_state, b, :face_b; metadata)
            boundary_types = boundary.faces.types
            nprocs = run_state.Block_Nprocs[bid + 1]
            for face_id in 1:6
                owns = if face_id == 1
                    b.rx == 0
                elseif face_id == 2
                    b.rx == nprocs[1] - 1
                elseif face_id == 3
                    b.ry == 0
                elseif face_id == 4
                    b.ry == nprocs[2] - 1
                elseif face_id == 5
                    b.rz == 0
                else
                    b.rz == nprocs[3] - 1
                end
                if owns && boundary_types[face_id] ==
                           Int32(BC_MHD_INSULATING_WALL)
                    boundary_axis = (face_id + 1) ÷ 2
                    side = isodd(face_id) ? 0 : 1
                    apply_structured_face_boundary!(
                        run_state.boundary_provider, boundary, :insulating; face=face_id,
                        include_normal_face,
                    )
                    launched = true
                end
            end
        end
        sync_device && launched && gpu_sync()
        return nothing
    end

    function apply_reflecting_ct_face_b_boundaries!(;
        include_normal_face::Bool=false,
        metadata=structured_boundary_run_metadata(run_state),
        sync_device::Bool=true,
    )
        launched = false
        for (bid, b) in run_state.blocks
            b.Bx_face === nothing && continue
            boundary = structured_run_boundary_context(run_state, b, :face_b; metadata)
            boundary_types = boundary.faces.types
            nprocs = run_state.Block_Nprocs[bid + 1]
            for face_id in 1:6
                owns = if face_id == 1
                    b.rx == 0
                elseif face_id == 2
                    b.rx == nprocs[1] - 1
                elseif face_id == 3
                    b.ry == 0
                elseif face_id == 4
                    b.ry == nprocs[2] - 1
                elseif face_id == 5
                    b.rz == 0
                else
                    b.rz == nprocs[3] - 1
                end
                if owns && ct_is_conducting_wall_bc(boundary_types[face_id])
                    boundary_axis = (face_id + 1) ÷ 2
                    side = isodd(face_id) ? 0 : 1
                    apply_structured_face_boundary!(
                        run_state.boundary_provider, boundary, :reflecting; face=face_id,
                        include_normal_face,
                    )
                    launched = true
                end
            end
        end
        sync_device && launched && gpu_sync()
        return nothing
    end

    run_state.sync_ct_face_b_halos! = function(;
        include_normal_face::Bool=true,
        metadata=structured_boundary_run_metadata(run_state),
    )
        # Face ghost construction is a boundary preparation step only.  It
        # may read the current Q[B] to impose physical zero-gradient faces,
        # but it must not be treated as the authoritative cell-B recovery.
        for (bid, b) in run_state.blocks
            if b.Bx_face === nothing
                continue
            end
            boundary = structured_run_boundary_context(run_state, b, :face_b; metadata)
            physical_faces, _, _ = _structured_face_ownership_masks(
                bid, b, run_state.Block_Nprocs, run_state.face_bc,
            )
            local_periodic = ct_local_periodic_directions(
                bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC,
            )
            if any(physical_faces) || count(!, local_periodic) > 1
                apply_structured_face_boundary!(run_state.boundary_provider, boundary, :zerograd)
            end
            apply_structured_face_boundary!(
                run_state.boundary_provider, boundary, :periodic; local_periodic,
            )
        end
        ct_sync_rank_face_halos!(run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
            face_bc=run_state.face_bc)
        ct_sync_interface_face_halos!(run_state.blocks, run_state.ct_sync_plan)
        # Reflecting/conducting walls use the same magnetic parity as Athena++:
        # normal B is odd and tangential B is even across the physical face.
        apply_reflecting_ct_face_b_boundaries!(; metadata, sync_device=false)
        # Physical insulating walls own their ghost face fluxes. Construct
        # their odd/even magnetic extension only after every communication
        # route is complete, then derive Q[B] from this final face state.
        run_state.apply_insulating_ct_face_b_boundaries!(; metadata, sync_device=false)
        run_state.apply_external_ct_face_b_boundaries!(;
            include_normal_face=include_normal_face, metadata,
            background_splitting=run_state.ct_background_ready[],
            sync_device=false,
        )
        # Case magnetic extension follows the complete native halo chain.
        provider = run_state.boundary_provider
        if provider.face_b_after !== nothing
            for (_, b) in run_state.blocks
                b.Bx_face === nothing && continue
                apply_structured_boundary_hook!(provider,
                    structured_run_boundary_context(run_state, b, :face_b_after; metadata))
            end
        end
        if _ct_needs_followup_rank_face_sync(run_state; include_face_b_after=true)
            gpu_sync()
            ct_sync_rank_face_halos!(
                run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                face_bc=run_state.face_bc,
            )
            ct_sync_interface_face_halos!(run_state.blocks, run_state.ct_sync_plan)
        end
        _reapply_local_periodic_face_b!(; metadata)
        return nothing
    end

    run_state.check_ct_sync_transition! = function(step::Integer, rk_stage::Integer)
        @static if ct_mode
            @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6 &&
                       ct_point6_adaptive_recovery
                # The fixed POINT6 candidate is allowed to be non-admissible at
                # a physical discontinuity: the production recovery has already
                # selected its WENO-AO/convex point state in Q.  Rejecting that
                # unused linear candidate here would make the configured
                # high-order admissibility path unreachable.  The ct_positivity
                # task immediately validates the actual Q point state (including
                # all ghosts), while U remains untouched by the recovery.
                return nothing
            end
            # The check runs only after face-B recovery and branch-specific
            # energy finalization. Adiabatic U[5] is intentionally untouched.
            multi_rank_ct = isdefined(@__MODULE__, :MPI) &&
                isdefined(MPI, :Initialized) &&
                isdefined(MPI, :Comm_size) &&
                MPI.Initialized() &&
                MPI.Comm_size(MPI.COMM_WORLD) > 1 &&
                @isdefined(ct_abort_collective_positivity!)
            local_violation = nothing
            for (bid, b) in run_state.blocks
                if b.Bx_face === nothing
                    continue
                end
                ct_reset_positivity_violation!(
                    run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values)
                nb = (
                    cld(b.Nx, nthreads[1]),
                    cld(b.Ny, nthreads[2]),
                    cld(b.Nz, nthreads[3]),
                )
                @gpu_launch threads=nthreads blocks=nb ct_check_sync_transition_kernel!(
                    run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values,
                    b.U, b.Q, b.Bx_face, b.By_face, b.Bz_face,
                    b.Areai, b.nxi, b.nyi, b.nzi,
                    b.Areaj, b.nxj, b.nyj, b.nzj,
                    b.Areak, b.nxk, b.nyk, b.nzk, b.Vol, FT(γ),
                    ct_cell_b_recovery,
                    Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                    b.B0x_face, b.B0y_face, b.B0z_face, b.B0_cell,
                    b.E_pert, b.rho_e_aux)
                gpu_sync()
                msg = ct_check_positivity_or_abort!(
                    run_state.shared_ct_pos_meta, run_state.shared_ct_pos_values;
                    rank=run_state.world_rank, block=bid, step=step,
                    rk_stage=rk_stage,
                    defer_throw=multi_rank_ct,
                )
                if msg isa AbstractString && local_violation === nothing
                    local_violation = msg
                end
            end
            if multi_rank_ct
                ct_abort_collective_positivity!(
                    local_violation;
                    context="structured CT sync_transition rank=$(run_state.world_rank) step=$step RK=$rk_stage",
                    comm=MPI.COMM_WORLD,
                )
            end
        end
        return nothing
    end

    run_state.finalize_ct_face_b_stage! = function(;
        step::Integer, rk_stage::Integer,
        metadata=merge(structured_boundary_run_metadata(run_state),
            (; step=Int(step), stage=Int(rk_stage))),
    )
        run_state.sync_ct_face_b_halos!(; metadata)
        # Cell state recovery is deliberately deferred to sync_blocks!, whose
        # transaction completes it before any reconstruction or ghost packing.
        return nothing
    end
    return nothing
end
