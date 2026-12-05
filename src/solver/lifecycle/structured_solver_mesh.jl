function initialize_structured_mesh_metadata!(run_state::StructuredSolverState)
    # Dicts to temporarily hold metrics on CPU for syncing
    run_state.temp_metrics_h = Dict{Int, Any}()
    run_state.was_computed_h = Dict{Int, Bool}()
    run_state.temp_metric_auxiliary_h = Dict{Int, Any}()
    run_state.temp_metrics_pre_h = Dict{Int, Any}()
    run_state.was_computed_pre_h = Dict{Int, Bool}()
    run_state.temp_metric_auxiliary_pre_h = Dict{Int, Any}()
    run_state.metric_mode = structured_metric_mode_setting()

    # Load multi-block metadata
    if run_state.world_rank == 0
        println(">>> Loading multi-block connectivity...")
    end
    # connectivity_file is defined by the active structured run configuration.
    _mesh_base_conn = isdefined((@__MODULE__), :mesh_dir) ? mesh_dir : "MESH"
    conn_path = isdefined((@__MODULE__), :connectivity_file) ? connectivity_file : joinpath(_mesh_base_conn, "block_connectivity.h5")
    sing_ref = Ref{Any}(nothing)
    run_state.Nblocks, run_state.connectivity, run_state.face_bc, run_state.bc_params, run_state.Nx_b, run_state.Ny_b, run_state.Nz_b = load_multiblock_connectivity(conn_path; world_rank=run_state.world_rank, singularity_out=sing_ref)
    run_state.singularity_info = sing_ref[]
    
    # ─── Dynamic CEBL Connectivity and BC Extension ───
    if isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
        n_main = Int(run_state.Nblocks)
        # 1. Duplicate y/z connectivity with +n_main block offset
        conn_keys = collect(keys(run_state.connectivity))
        for (b1, f1) in conn_keys
            if b1 in 0:(n_main - 1)
                conn = run_state.connectivity[(b1, f1)]
                if conn.src_b in 0:(n_main - 1)
                    run_state.connectivity[(b1 + n_main, f1)] = Connectivity(
                        conn.src_b + n_main, conn.src_f, conn.transform, conn.image_translation,
                    )
                end
            end
        end
        # 2. Duplicate face BCs and parameters
        for bid in 0:(n_main - 1), fid_idx in 1:6
            if haskey(run_state.face_bc, (bid, fid_idx))
                run_state.face_bc[(bid + n_main, fid_idx)] = run_state.face_bc[(bid, fid_idx)]
            end
            if haskey(run_state.bc_params, (bid, fid_idx))
                run_state.bc_params[(bid + n_main, fid_idx)] = run_state.bc_params[(bid, fid_idx)]
            end
        end
        # 3. Override precursor x boundaries to periodic
        for bid in n_main:(2 * n_main - 1)
            run_state.face_bc[(bid, 1)] = BC_PERIODIC
            run_state.face_bc[(bid, 2)] = BC_PERIODIC
        end
        # 4. Override main domain inlet boundary to CEBL mapped inflow
        for bid in 0:(n_main - 1)
            run_state.face_bc[(bid, 1)] = BC_CEBL_INFLOW
        end
        # 4b. Override main domain outlet to a non-reflecting outflow when fringe is disabled.
        #     Default = ZERO_GRADIENT (robust at wall corners). Switch to NSCBC by setting
        #     (@__MODULE__).outlet_bc = :nscbc in the run script (requires careful p_target tuning).
        if !(@isdefined(_fringe_active) && _fringe_active)
            _outlet_bc_sym = isdefined((@__MODULE__), :outlet_bc) ? (@__MODULE__).outlet_bc : :zero_gradient
            _outlet_bc_id = _outlet_bc_sym == :nscbc ? BC_NSCBC_OUTFLOW :
                              (_outlet_bc_sym == :riemann ? BC_RIEMANN_OUTFLOW : BC_ZERO_GRADIENT)
            for bid in 0:(n_main - 1)
                run_state.face_bc[(bid, 2)] = _outlet_bc_id
                # Inject fixed p_back into BCP_OUTLET_PAVG (slot 15) if defined.
                # This anchors NSCBC L1 to a fixed back pressure instead of the
                # self-tracking outlet mean, preventing zero-frequency drift.
                if isdefined((@__MODULE__), :p_back) && (@__MODULE__).p_back > 0 && haskey(run_state.bc_params, (bid, 2))
                    bcp = run_state.bc_params[(bid, 2)]
                    bcp = Base.setindex(bcp, (@__MODULE__).p_back, BCP_OUTLET_PAVG)
                    run_state.bc_params[(bid, 2)] = bcp
                end
            end
        end
        # 5. Extend grid size arrays
        for b in 1:n_main
            push!(run_state.Nx_b, (@__MODULE__).cebl_Nx)
            push!(run_state.Ny_b, run_state.Ny_b[b])
            push!(run_state.Nz_b, run_state.Nz_b[b])
        end
    end
    
    # Override physical walls to slip wall for inviscid validation test cases on pipe meshes
    if (isdefined((@__MODULE__), :test_case) && ((@__MODULE__).test_case == "BrioWu" || (@__MODULE__).test_case == "OrszagTang" || (@__MODULE__).test_case == "MagneticDecay")) ||
       (isdefined((@__MODULE__), :slip_wall_override) && (@__MODULE__).slip_wall_override)
        for (k, v) in run_state.face_bc
            if v == Int32(BC_ISOTHERMAL_WALL) || v == Int32(BC_ADIABATIC_WALL)
                run_state.face_bc[k] = Int32(BC_SLIP_WALL)
            end
        end
    end

    # Override NSCBC outflow to zero-gradient outflow for inviscid validation runs to ensure stability
    if isdefined((@__MODULE__), :viscous) && !(@__MODULE__).viscous
        for (k, v) in run_state.face_bc
            if v == Int32(BC_NSCBC_OUTFLOW)
                run_state.face_bc[k] = Int32(BC_ZERO_GRADIENT)
            end
        end
    end

    # Override transition inflow to wave inflow for wave verification test cases
    if isdefined((@__MODULE__), :wave_inflow_override) && (@__MODULE__).wave_inflow_override
        for (k, v) in run_state.face_bc
            if v == Int32(BC_TRANSITION_INFLOW)
                run_state.face_bc[k] = Int32(BC_WAVE_INFLOW)
                w_amp   = isdefined((@__MODULE__), :wave_amp)   ? FT((@__MODULE__).wave_amp)   : FT(0.001)
                w_omega = isdefined((@__MODULE__), :wave_omega) ? FT((@__MODULE__).wave_omega) : FT(2.0)
                w_m     = isdefined((@__MODULE__), :wave_m)     ? FT((@__MODULE__).wave_m)     : FT(0.0)
                
                p_list = Vector{FT}(undef, N_BC_PARAMS)
                fill!(p_list, zero(FT))
                p_list[1] = w_amp     # BCP_WAVE_AMP
                p_list[2] = w_omega   # BCP_WAVE_OMEGA
                p_list[3] = w_m       # BCP_WAVE_M
                run_state.bc_params[k] = ntuple(i -> p_list[i], Val(N_BC_PARAMS))
            end
        end
    end

    canonical_external_bc_count =
        canonicalize_external_magnetic_bc_parameters!(
            (@__MODULE__), run_state.face_bc, run_state.bc_params,
        )
    if run_state.world_rank == 0 && canonical_external_bc_count > 0
        println(
            ">>> External-field BC parameters synchronized from the fixed " *
            "background model on $canonical_external_bc_count faces",
        )
    end

    # Keep the Cartesian communicator periodic for rank decomposition, but
    # suppress only the outer wrap on faces owned by another block.  Physical
    # periodic faces remain enabled, including mixed cases where only one side
    # of an axis is an inter-block interface.
    run_state._structured_periodic_face_mask = function(bid)
        ntuple(face_id -> begin
            direction = (face_id + 1) ÷ 2
            base_periodic = (direction == 1 && bid >= run_state.Nblocks) ||
                            Bool(Iperiodic[direction])
            bc_id = get(run_state.face_bc, (bid, face_id), BC_INTERBLOCK)
            base_periodic && Int32(bc_id) == Int32(BC_PERIODIC)
        end, 6)
    end

    if ct_emf_scheme == CT_EMF_WENO7_SG07
        ct_validate_weno7_configuration(NG, run_state.connectivity, run_state.face_bc)
    end

    # Print BC configuration
    if run_state.world_rank == 0
        face_names = ["ξ-", "ξ+", "η-", "η+", "ζ-", "ζ+"]
        for bid in 0:run_state.Nblocks-1
            bc_strs = String[]
            for fid in 1:6
                bc_id = get(run_state.face_bc, (bid, fid), 0)
                bc_name = get(BC_ID_TO_NAME, Int32(bc_id), "unknown")
                push!(bc_strs, "$(face_names[fid])=$(bc_name)")
            end
            println("  Block $bid: ", join(bc_strs, "  "))
        end
    end
    # ══════════════════════════════════════════════════════════════
    #  Unified block loading: supports both multi-block-per-rank
    #  (N_ranks < N_blocks) and sub-domain splitting (N_ranks >= N_blocks)
    # ══════════════════════════════════════════════════════════════
    if run_state.world_rank == 0
        println(">>> Loading block data partition for each rank...")
    end

    run_state.rank_offsets = zeros(Int, length(run_state.Block_Nprocs) + 1)
    for i in 1:length(run_state.Block_Nprocs)
        run_state.rank_offsets[i+1] = run_state.rank_offsets[i] + prod(run_state.Block_Nprocs[i])
    end
    total_ranks_needed = run_state.rank_offsets[end]
    world_size = _structured_case_domain!(run_state).size

    # Detect multi-block-per-rank mode: N_ranks < N_blocks (signaled by Block_to_rank mapping).
    # Reject excess ranks rather than indexing Block_Nprocs[0] or deadlocking Comm_split.
    world_size <= total_ranks_needed || throw(ArgumentError(
        "MPI world size ($world_size) exceeds total structured ranks required by " *
        "Block_Nprocs ($total_ranks_needed); adjust MPI rank count or Block_Nprocs",
    ))
    run_state.multi_block_mode = (world_size < total_ranks_needed)

    run_state.blocks = Dict{Int, Block}()
    run_state.block_comms = Dict{Int, MPI.Comm}()  # per-block communicator
    run_state.startup_block_geometry = Dict{Int, Any}()
    run_state.rankx = 0; run_state.ranky = 0; run_state.rankz = 0
    return nothing
end

function initialize_structured_mesh!(run_state::StructuredSolverState)
    _structured_case_local!(run_state, :structured_mesh_metadata) do
        initialize_structured_mesh_metadata!(run_state)
    end
    # Every case rank checks the initializer before entering any block subset.
    # A per-block Custom initializer may not contain a collective.
    _structured_custom_initialization_contract!(run_state)

    if run_state.multi_block_mode
        # ── Multi-block-per-rank: each block is whole (1,1,1) ──
        _structured_case_local!(run_state, :structured_multiblock_notice) do
            if run_state.world_rank == 0
                println("  > Multi-block-per-rank mode: $(length(run_state.Block_Nprocs)) blocks on $(_structured_case_domain!(run_state).size) ranks")
            end
        end
        # All ranks visit each global slot, including ranks without this block.
        # No WORLD decision is hidden in a loop over only local blocks.
        for bid in 0:(length(run_state.Block_Nprocs)-1)
            participating = _structured_case_local!(run_state,
                :structured_block_geometry; context=(block=bid,)) do
                local_member = Block_to_rank[bid + 1] == run_state.world_rank
                local_member || return false
                Nprocs_block = run_state.Block_Nprocs[bid + 1] # always (1,1,1)
                # Setup rank_offsets BEFORE load_block for metric sync
                _temp_rank_offsets = zeros(Int, length(run_state.Block_Nprocs) + 1)
                for i in 1:length(run_state.Block_Nprocs)
                    _temp_rank_offsets[i] = Block_to_rank[i]
                end
                _temp_rank_offsets[length(run_state.Block_Nprocs) + 1] = Block_to_rank[end] + 1
                
                run_state.startup_block_geometry[bid] = prepare_structured_block_geometry(
                    bid, 0, 0, 0, NG, Ncons, Nprim, Nprocs_block, run_state.world_rank,
                    run_state.face_bc, run_state.connectivity, _temp_rank_offsets, run_state.temp_metrics_h,
                    run_state.was_computed_h, run_state.temp_metric_auxiliary_h;
                    singularity_info=run_state.singularity_info,
                )
                return true
            end
            participating && abort_invalid_structured_block_geometry!(
                run_state.startup_block_geometry[bid])
            _structured_case_local!(run_state, :structured_block_construction;
                context=(block=bid,)) do
                participating || return nothing
                run_state.blocks[bid] = complete_structured_block(
                    run_state.startup_block_geometry[bid])
                delete!(run_state.startup_block_geometry, bid)
                nothing
            end
            # No sub-domain splitting: the member uses COMM_SELF. Nonmembers
            # still enter the helper's case-wide reservation/completion points.
            cart = _structured_acquire_communicator!(
                () -> MPI.Cart_create(MPI.COMM_SELF, [1,1,1]; periodic=collect(Iperiodic)),
                run_state, Symbol("block_cart_", bid);
                parent=participating ? MPI.COMM_SELF : nothing, participating)
            _structured_case_local!(run_state, :structured_block_comm_binding;
                context=(block=bid,)) do
                participating && (run_state.block_comms[bid] = cart)
                nothing
            end
        end
        # Set rank_offsets so copy_ghost_face! maps block →owning rank correctly
        _structured_case_local!(run_state, :structured_multiblock_offsets) do
            for i in 1:length(run_state.Block_Nprocs)
                run_state.rank_offsets[i] = Block_to_rank[i]
            end
            run_state.rank_offsets[length(run_state.Block_Nprocs) + 1] = Block_to_rank[end] + 1
            run_state._rank_offsets_setup = copy(run_state.rank_offsets)
        end
    else
        # ── Standard mode: each rank owns one block sub-domain ──
        my_block_id, Nprocs_my_block, local_rank = _structured_case_local!(
            run_state, :structured_block_partition) do
            local_bid = -1
            for i in 1:length(run_state.Block_Nprocs)
                if run_state.world_rank >= run_state.rank_offsets[i] && run_state.world_rank < run_state.rank_offsets[i+1]
                    local_bid = i - 1
                    break
                end
            end
            local_bid >= 0 || throw(ArgumentError(
                "rank $(run_state.world_rank) is not assigned to any structured block " *
                "(total_ranks_needed=$(run_state.rank_offsets[end]))",
            ))
            partition = run_state.Block_Nprocs[local_bid + 1]
            local_index = run_state.world_rank - run_state.rank_offsets[local_bid + 1]
            run_state.rankx = local_index ÷ (partition[2]*partition[3])
            run_state.ranky = (local_index ÷ partition[3]) % partition[2]
            run_state.rankz = local_index % partition[3]
            return local_bid, partition, local_index
        end
        _structured_case_local!(run_state, :structured_block_geometry;
            context=(block=my_block_id,)) do
            run_state.startup_block_geometry[my_block_id] = prepare_structured_block_geometry(
                my_block_id, run_state.rankx, run_state.ranky, run_state.rankz, NG, Ncons, Nprim,
                Nprocs_my_block, run_state.world_rank, run_state.face_bc, run_state.connectivity, run_state.rank_offsets,
                run_state.temp_metrics_h, run_state.was_computed_h, run_state.temp_metric_auxiliary_h;
                singularity_info=run_state.singularity_info,
            )
            nothing
        end
        abort_invalid_structured_block_geometry!(run_state.startup_block_geometry[my_block_id])
        _structured_case_local!(run_state, :structured_block_construction;
            context=(block=my_block_id,)) do
            run_state.blocks[my_block_id] = complete_structured_block(
                run_state.startup_block_geometry[my_block_id])
            delete!(run_state.startup_block_geometry, my_block_id)
            nothing
        end

        block_comm = _structured_acquire_communicator!(
            () -> MPI.Comm_split(MPI.COMM_WORLD, my_block_id, local_rank),
            run_state, Symbol("block_split_", my_block_id); parent=MPI.COMM_WORLD)
        block_cart = _structured_acquire_communicator!(
            () -> MPI.Cart_create(block_comm, collect(Nprocs_my_block); periodic=collect(Iperiodic)),
            run_state, Symbol("block_cart_", my_block_id); parent=block_comm)

        _structured_case_local!(run_state, :structured_block_offsets) do
            run_state.block_comms[my_block_id] = block_cart
            run_state._rank_offsets_setup = copy(run_state.rank_offsets)
        end
    end

    if isdefined((@__MODULE__), :_outlet_sponge_active) &&
       (@__MODULE__)._outlet_sponge_active &&
       !isdefined((@__MODULE__), :sponge_x_total) &&
       !isdefined((@__MODULE__), :L_total)
        local_max_x = -Inf
        for (_, b) in run_state.blocks
            b.sponge_sigma === nothing && continue
            x_view = Array(@view b.x[(NG+1):(NG+b.Nx+1), (NG+1):(NG+b.Ny+1), (NG+1):(NG+b.Nz+1)])
            isempty(x_view) || (local_max_x = max(local_max_x, Float64(maximum(x_view))))
        end
        global_max_x = MPI.Allreduce(local_max_x, MPI.MAX, MPI.COMM_WORLD)
        if isfinite(global_max_x)
            refresh_structured_outlet_sponge_sigma!(run_state.blocks, FT(global_max_x))
        end
    end

    # ─── Dynamically generate CEBL precursor blocks (Blocks n_main..(2*n_main-1)) ───
    if isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
        n_main = Int(run_state.Nblocks)
        _structured_case_local!(run_state, :structured_precursor_metadata) do
            # Extend partitioning arrays first
            for b in 1:n_main
                push!(run_state.Block_Nprocs, SVector{3, Int}(1, run_state.Block_Nprocs[b][2], run_state.Block_Nprocs[b][3]))
                push!(Block_to_rank, Block_to_rank[b])
            end
            if !run_state.multi_block_mode
                resize!(run_state.rank_offsets, 2 * n_main + 1)
                run_state.end_bound = run_state.rank_offsets[n_main + 1]
                for i in n_main:(2 * n_main - 1)
                    run_state.rank_offsets[i + 1] = run_state.rank_offsets[i - n_main + 1]
                end
                run_state.rank_offsets[2 * n_main + 1] = run_state.end_bound
                run_state._rank_offsets_setup = copy(run_state.rank_offsets)
            else
                resize!(run_state.rank_offsets, 2 * n_main + 1)
                for i in 1:(2 * n_main)
                    run_state.rank_offsets[i] = Block_to_rank[i]
                end
                run_state.rank_offsets[2 * n_main + 1] = Block_to_rank[2 * n_main] + 1
                run_state._rank_offsets_setup = copy(run_state.rank_offsets)
            end

            # Populate connectivity for all precursor blocks on all ranks deterministically
            for bid in 0:(n_main - 1)
                for fid in 1:6
                    if haskey(run_state.face_bc, (bid, fid))
                        if run_state.face_bc[(bid, fid)] == 0 && haskey(run_state.connectivity, (bid, fid))
                            conn = run_state.connectivity[(bid, fid)]
                            run_state.connectivity[(bid + n_main, fid)] = Connectivity(
                                conn.src_b + n_main, conn.src_f, conn.transform, conn.image_translation,
                            )
                        end
                    end
                end
            end
        end

        # ─── Pre-create all n_main precursor block communicators upfront ────
        # MPI.Comm_split is a COMM_WORLD-collective: EVERY rank must call
        # for each bid simultaneously with the same args layout. Doing this
        # OUTSIDE the per-rank work loop ensures all ranks march in lockstep
        # through the collective calls before any rank starts the heavy
        # per-block init work (whose timing varies per rank).
        for bid in 0:(n_main - 1)
            pre_bid = bid + n_main
            comm_color_pre, cart_dims_pre, cart_periodic_pre = _structured_case_local!(
                run_state, :structured_precursor_partition; context=(block=pre_bid,)) do
                is_inlet_rank = false
                if haskey(run_state.blocks, bid)
                    Nprocs_block = run_state.Block_Nprocs[bid + 1]
                    local_rank = run_state.world_rank - run_state.rank_offsets[bid + 1]
                    rx = local_rank ÷ (Nprocs_block[2] * Nprocs_block[3])
                    is_inlet_rank = (rx == 0)
                end
                color = is_inlet_rank ? pre_bid : MPI.API.MPI_UNDEFINED[]
                return Cint(color), collect(run_state.Block_Nprocs[pre_bid + 1]),
                    (true, Bool(Iperiodic[2]), Bool(Iperiodic[3]))
            end
            comm_split_pre = _structured_acquire_communicator!(
                () -> MPI.Comm_split(MPI.COMM_WORLD, Cint(comm_color_pre), Cint(run_state.world_rank)),
                run_state, Symbol("precursor_split_", pre_bid); parent=MPI.COMM_WORLD)
            participating = comm_split_pre != MPI.COMM_NULL
            cart_pre = _structured_acquire_communicator!(
                () -> MPI.Cart_create(comm_split_pre, cart_dims_pre; periodic=cart_periodic_pre),
                run_state, Symbol("precursor_cart_", pre_bid);
                parent=participating ? comm_split_pre : nothing, participating)
            _structured_case_local!(run_state, :structured_precursor_comm_binding;
                context=(block=pre_bid,)) do
                participating && (run_state.block_comms[pre_bid] = cart_pre)
                nothing
            end
        end

        for bid in 0:(n_main - 1)
            _structured_case_local!(run_state, :structured_precursor_construction;
                context=(block=bid + n_main,)) do
                initialize_structured_precursor_block!(run_state, bid)
            end
        end
    end
    return nothing
end

# This local constructor runs in a global precursor slot only after all split /
# Cartesian factories have completed and the Custom contract is known local.
function initialize_structured_precursor_block!(run_state, bid)
    if haskey(run_state.blocks, bid)
        Nprocs_main = run_state.Block_Nprocs[bid + 1]
        local_rank = run_state.world_rank - run_state.rank_offsets[bid + 1]
        rx = local_rank ÷ (Nprocs_main[2] * Nprocs_main[3])

        if rx == 0
            b = run_state.blocks[bid] # corresponding main block
            n_main = Int(run_state.Nblocks)
            pre_bid = bid + n_main
            Nprocs_block = run_state.Block_Nprocs[pre_bid + 1]

            rx_pre = 0
            ry_pre = (local_rank ÷ Nprocs_main[3]) % Nprocs_main[2]
            rz_pre = local_rank % Nprocs_main[3]

            nxp_pre = (@__MODULE__).cebl_Nx
            ox_pre = 0

            run_state.nxp, run_state.nyp, run_state.nzp = b.Nx, b.Ny, b.Nz

            x_pre_h = zeros(FT, nxp_pre + 2*NG + 1, run_state.nyp + 2*NG + 1, run_state.nzp + 2*NG + 1)
            y_pre_h = zeros(FT, nxp_pre + 2*NG + 1, run_state.nyp + 2*NG + 1, run_state.nzp + 2*NG + 1)
            z_pre_h = zeros(FT, nxp_pre + 2*NG + 1, run_state.nyp + 2*NG + 1, run_state.nzp + 2*NG + 1)

            y_inlet = Array(b.y)[NG + 1, :, :]
            z_inlet = Array(b.z)[NG + 1, :, :]
            dx_pre = (@__MODULE__).cebl_Lx / (@__MODULE__).cebl_Nx
            for i in 1:(nxp_pre + 2*NG + 1)
                x_val = -(@__MODULE__).cebl_Lx + (ox_pre + i - NG - 1) * dx_pre
                x_pre_h[i, :, :] .= FT(x_val)
                y_pre_h[i, :, :] .= y_inlet
                z_pre_h[i, :, :] .= z_inlet
            end

            precursor_periodic = ntuple(3) do direction
                low_face = 2direction - 1
                high_face = 2direction
                Nprocs_block[direction] == 1 &&
                    Int32(get(run_state.face_bc, (pre_bid, low_face), BC_INTERBLOCK)) ==
                        Int32(BC_PERIODIC) &&
                    Int32(get(run_state.face_bc, (pre_bid, high_face), BC_INTERBLOCK)) ==
                        Int32(BC_PERIODIC)
            end
            precursor_global_dims = (
                Int(run_state.Nx_b[pre_bid + 1]), Int(run_state.Ny_b[pre_bid + 1]), Int(run_state.Nz_b[pre_bid + 1]),
            )
            cache_path_pre, was_computed_pre, Areai_pre_h, nxi_pre_h, nyi_pre_h, nzi_pre_h, Areaj_pre_h, nxj_pre_h, nyj_pre_h, nzj_pre_h, Areak_pre_h, nxk_pre_h, nyk_pre_h, nzk_pre_h, Vol_pre_h = load_or_compute_metrics(
                pre_bid, rx_pre, ry_pre, rz_pre,
                x_pre_h, y_pre_h, z_pre_h, nxp_pre, run_state.nyp, run_state.nzp, NG;
                cache_metrics=false,
                periodic=precursor_periodic,
                topology_fingerprint=structured_connectivity_fingerprint(run_state.connectivity),
                singularity_edges=structured_local_metric_singularity_edges(
                    pre_bid, run_state.face_bc, run_state.connectivity,
                    (ox_pre, b.oy, b.oz), (nxp_pre, run_state.nyp, run_state.nzp),
                    precursor_global_dims,
                ),
                metric_mode=run_state.metric_mode,
                cell_offsets=(ox_pre, b.oy, b.oz),
                block_dims=precursor_global_dims,
                metric_auxiliary=run_state.temp_metric_auxiliary_pre_h,
            )

            run_state.temp_metrics_pre_h[pre_bid] = (cache_path_pre, Areai_pre_h, nxi_pre_h, nyi_pre_h, nzi_pre_h, Areaj_pre_h, nxj_pre_h, nyj_pre_h, nzj_pre_h, Areak_pre_h, nxk_pre_h, nyk_pre_h, nzk_pre_h, Vol_pre_h)
            run_state.was_computed_pre_h[pre_bid] = was_computed_pre

            Nx_tot_pre = nxp_pre + 2*NG
            Ny_tot = run_state.nyp + 2*NG
            Nz_tot = run_state.nzp + 2*NG

            Areai_pre = GPUArray(Areai_pre_h); nxi_pre = GPUArray(nxi_pre_h); nyi_pre = GPUArray(nyi_pre_h); nzi_pre = GPUArray(nzi_pre_h)
            Areaj_pre = GPUArray(Areaj_pre_h); nxj_pre = GPUArray(nxj_pre_h); nyj_pre = GPUArray(nyj_pre_h); nzj_pre = GPUArray(nzj_pre_h)
            Areak_pre = GPUArray(Areak_pre_h); nxk_pre = GPUArray(nxk_pre_h); nyk_pre = GPUArray(nyk_pre_h); nzk_pre = GPUArray(nzk_pre_h)
            Vol_pre   = GPUArray(Vol_pre_h)

            Q_pre = gpu_zeros(FT, Nx_tot_pre, Ny_tot, Nz_tot, Nprim)
            U_pre = gpu_zeros(FT, Nx_tot_pre, Ny_tot, Nz_tot, Ncell_cons)
            ϕ_pre = gpu_zeros(FT, Nx_tot_pre, Ny_tot, Nz_tot)

            x_pre = GPUArray(x_pre_h)
            y_pre = GPUArray(y_pre_h)
            z_pre = GPUArray(z_pre_h)

            if isdefined(@__MODULE__, :CASE_INITIALIZATION)
                Simflow.initialize_structured_cells!(
                    @__MODULE__, Q_pre, x_pre, y_pre, z_pre, rx_pre, ry_pre,
                    Nprocs_block, nxp_pre, run_state.nyp, run_state.nzp, pre_bid;
                    offsets=(ox_pre, b.oy, b.oz), global_dims=precursor_global_dims,
                )
            else
                init_arg_types_pre = typeof((
                    Q_pre, x_pre, y_pre, z_pre, rx_pre, ry_pre, Nprocs_block,
                    nxp_pre, run_state.nyp, run_state.nzp, pre_bid,
                ))
                accepts_offsets_pre = isdefined(@__MODULE__, :Simflow) ?
                    Simflow._structured_initialize_accepts_offsets(initialize, init_arg_types_pre) :
                    (hasmethod(Core.kwcall, Tuple{NamedTuple, typeof(initialize), init_arg_types_pre.parameters...}) &&
                     :offsets in Base.kwarg_decl(which(initialize, init_arg_types_pre)))
                if accepts_offsets_pre
                    initialize(
                        Q_pre, x_pre, y_pre, z_pre, rx_pre, ry_pre, Nprocs_block,
                        nxp_pre, run_state.nyp, run_state.nzp, pre_bid;
                        offsets=(ox_pre, b.oy, b.oz), global_dims=precursor_global_dims,
                    )
                else
                    initialize(
                        Q_pre, x_pre, y_pre, z_pre, rx_pre, ry_pre, Nprocs_block,
                        nxp_pre, run_state.nyp, run_state.nzp, pre_bid,
                    )
                end
            end

            nb_pre = (cld(Nx_tot_pre, nthreads[1]), cld(Ny_tot, nthreads[2]), cld(Nz_tot, nthreads[3]))
            @gpu_launch threads=nthreads blocks=nb_pre prim2c(U_pre, Q_pre, nxp_pre, run_state.nyp, run_state.nzp)

            LTS_dt_pre = gpu_zeros(FT, Nx_tot_pre, Ny_tot, Nz_tot)
            Un_pre = gpu_zeros(FT, Nx_tot_pre, Ny_tot, Nz_tot, Ncell_cons)

            sbuf_hx_pre = zeros(FT, NG, run_state.nyp+2*NG, run_state.nzp+2*NG, Nprim)
            rbuf_hx_pre = zeros(FT, NG, run_state.nyp+2*NG, run_state.nzp+2*NG, Nprim)
            sbuf_dx_pre = GPUArray(sbuf_hx_pre); rbuf_dx_pre = GPUArray(rbuf_hx_pre)

            sbuf_hx2_pre = zeros(FT, NG, run_state.nyp+2*NG, run_state.nzp+2*NG, Nprim)
            rbuf_hx2_pre = zeros(FT, NG, run_state.nyp+2*NG, run_state.nzp+2*NG, Nprim)
            sbuf_dx2_pre = GPUArray(sbuf_hx2_pre); rbuf_dx2_pre = GPUArray(rbuf_hx2_pre)

            sbuf_hy_pre = zeros(FT, nxp_pre+2*NG, NG, run_state.nzp+2*NG, Nprim)
            rbuf_hy_pre = zeros(FT, nxp_pre+2*NG, NG, run_state.nzp+2*NG, Nprim)
            sbuf_dy_pre = GPUArray(sbuf_hy_pre); rbuf_dy_pre = GPUArray(rbuf_hy_pre)
            sbuf_hy2_pre = zeros(FT, nxp_pre+2*NG, NG, run_state.nzp+2*NG, Nprim)
            rbuf_hy2_pre = zeros(FT, nxp_pre+2*NG, NG, run_state.nzp+2*NG, Nprim)
            sbuf_dy2_pre = GPUArray(sbuf_hy2_pre); rbuf_dy2_pre = GPUArray(rbuf_hy2_pre)

            sbuf_hz_pre = zeros(FT, nxp_pre+2*NG, run_state.nyp+2*NG, NG, Nprim)
            rbuf_hz_pre = zeros(FT, nxp_pre+2*NG, run_state.nyp+2*NG, NG, Nprim)
            sbuf_dz_pre = GPUArray(sbuf_hz_pre); rbuf_dz_pre = GPUArray(rbuf_hz_pre)
            sbuf_hz2_pre = zeros(FT, nxp_pre+2*NG, run_state.nyp+2*NG, NG, Nprim)
            rbuf_hz2_pre = zeros(FT, nxp_pre+2*NG, run_state.nyp+2*NG, NG, Nprim)
            sbuf_dz2_pre = GPUArray(sbuf_hz2_pre); rbuf_dz2_pre = GPUArray(rbuf_hz2_pre)

            _Lin_h_pre = repeat(reshape(FT.(Linear), 1, 7), Nx_tot_pre, 1)
            _ΔLin_h_pre = repeat(reshape(FT.(ΔLinear), 1, 7), Nx_tot_pre, 1)
            _phi_h_pre = fill(FT(Linear_ϕ), Nx_tot_pre)
            stencil_i_pre = GPUArray(_Lin_h_pre); Δstencil_i_pre = GPUArray(_ΔLin_h_pre); lin_phi_i_pre = GPUArray(_phi_h_pre)
            stencil_R_i_pre = GPUArray(_Lin_h_pre); Δstencil_R_i_pre = GPUArray(_ΔLin_h_pre)

            # ── η/ζ stencil with interface protection (same as main blocks) ──
            Nj_pre = run_state.nyp + 2*NG; Nk_pre = run_state.nzp + 2*NG
            _Lin_j_pre  = repeat(reshape(FT.(Linear),  1, 1, 7), Nj_pre, Nk_pre, 1)
            _ΔLin_j_pre = repeat(reshape(FT.(ΔLinear), 1, 1, 7), Nj_pre, Nk_pre, 1)
            _phi_j_pre  = fill(FT(Linear_ϕ), Nj_pre, Nk_pre)
            _Lin_k_pre  = repeat(reshape(FT.(Linear),  1, 1, 7), Nj_pre, Nk_pre, 1)
            _ΔLin_k_pre = repeat(reshape(FT.(ΔLinear), 1, 1, 7), Nj_pre, Nk_pre, 1)
            _phi_k_pre  = fill(FT(Linear_ϕ), Nj_pre, Nk_pre)
            owns_faces_pre = (
                rx_pre == 0, rx_pre == Nprocs_block[1] - 1,
                ry_pre == 0, ry_pre == Nprocs_block[2] - 1,
                rz_pre == 0, rz_pre == Nprocs_block[3] - 1,
            )
            stencil_j_pre = GPUArray(_Lin_j_pre); Δstencil_j_pre = GPUArray(_ΔLin_j_pre); lin_phi_j_pre = GPUArray(_phi_j_pre)
            stencil_k_pre = GPUArray(_Lin_k_pre); Δstencil_k_pre = GPUArray(_ΔLin_k_pre); lin_phi_k_pre = GPUArray(_phi_k_pre)
            stencil_R_j_pre = GPUArray(_Lin_j_pre); Δstencil_R_j_pre = GPUArray(_ΔLin_j_pre)
            stencil_R_k_pre = GPUArray(_Lin_k_pre); Δstencil_R_k_pre = GPUArray(_ΔLin_k_pre)

            filter_σ_pre = b.filter_σ
            is_interblock_pre = ntuple(
                fid -> owns_faces_pre[fid] && get(run_state.face_bc, (pre_bid, fid), -1) == 0,
                Val(6),
            )
            optional_buffers_pre = allocate_structured_optional_buffers(
                U_pre, Q_pre, nxp_pre, run_state.nyp, run_state.nzp, NG, Ncons,
            )

            run_state.blocks[pre_bid] = Block(
                pre_bid, nxp_pre, run_state.nyp, run_state.nzp, rx_pre, ry_pre, rz_pre, ox_pre, b.oy, b.oz,
                Q_pre, U_pre, ϕ_pre, Areai_pre, Areaj_pre, Areak_pre,
                nxi_pre, nyi_pre, nzi_pre, nxj_pre, nyj_pre, nzj_pre, nxk_pre, nyk_pre, nzk_pre, Vol_pre,
                x_pre, y_pre, z_pre, LTS_dt_pre, Un_pre,
                # CT face-B (precursor blocks — use nothing for now, CT not supported in CEBL)
                nothing, nothing, nothing, nothing, nothing, nothing,
                nothing, nothing, nothing, nothing,
                nothing, nothing, nothing, nothing, nothing, nothing,
                nothing, nothing, nothing,
                sbuf_hx_pre, sbuf_dx_pre, rbuf_hx_pre, rbuf_dx_pre,
                sbuf_hx2_pre, sbuf_dx2_pre, rbuf_hx2_pre, rbuf_dx2_pre,
                sbuf_hy_pre, sbuf_dy_pre, rbuf_hy_pre, rbuf_dy_pre,
                sbuf_hz_pre, sbuf_dz_pre, rbuf_hz_pre, rbuf_dz_pre,
                sbuf_hy2_pre, sbuf_dy2_pre, rbuf_hy2_pre, rbuf_dy2_pre,
                sbuf_hz2_pre, sbuf_dz2_pre, rbuf_hz2_pre, rbuf_dz2_pre,
                nb_pre, optional_buffers_pre.dU_rhs, optional_buffers_pre.delta_state,
                optional_buffers_pre.inverse_diagonal, optional_buffers_pre.sigma_i,
                optional_buffers_pre.sigma_j, optional_buffers_pre.sigma_k,
                optional_buffers_pre.previous_state, optional_buffers_pre.krylov_basis,
                optional_buffers_pre.base_residual, optional_buffers_pre.gmres_workspace,
                stencil_i_pre, Δstencil_i_pre, lin_phi_i_pre,
                stencil_j_pre, Δstencil_j_pre, lin_phi_j_pre,
                stencil_k_pre, Δstencil_k_pre, lin_phi_k_pre,
                stencil_R_i_pre, Δstencil_R_i_pre,
                stencil_R_j_pre, Δstencil_R_j_pre,
                stencil_R_k_pre, Δstencil_R_k_pre,
                filter_σ_pre, optional_buffers_pre.average_state, is_interblock_pre,
                nothing, nothing, nothing, nothing
            )

            # block_comms[bid + 5] already created above (collective).
            # SKIP write_precursor_mesh: it's a parallel HDF5 collective
            # that hung the run; the precursor mesh files (mesh_b5..b9.h5)
            # are pre-generated by Utils/gen_butterfly_cebl_len15*.jl
            # (or auto-cached from a previous successful run) and don't
            # need to be re-written every run.
            # if haskey(blocks, bid + 5)
            #     write_precursor_mesh(bid + 5, x_pre_h, y_pre_h, z_pre_h, nxp_pre, nyp, nzp, NG, ox_pre, b.oy, b.oz, block_comms[bid + 5])
            # end
        end
    end
    return nothing
end

function synchronize_initial_structured_metrics!(run_state::StructuredSolverState)
    if !isempty(run_state.connectivity)
        main_block_dims = [
            (Int(run_state.Nx_b[i]), Int(run_state.Ny_b[i]), Int(run_state.Nz_b[i]))
            for i in 1:run_state.Nblocks
        ]
        validate_multiblock_interface_coordinates!(
            run_state.blocks, run_state.connectivity, main_block_dims, NG;
            comm=_structured_case_communicator(run_state),
        )
    end
    # ─── Synchronize metrics for all blocks safely ───
    run_state.initial_metric_coordinates_h = Dict{Int,Any}()
    metric_interface_gate_enabled = lowercase(get(
        ENV, "STRUCTURED_METRIC_INTERFACE_GATE", "true",
    )) in ("true", "1", "yes", "on")
    metric_interface_relative_tolerance = _structured_metric_gate_tolerance(
        get(ENV, "STRUCTURED_METRIC_INTERFACE_REL_TOL", "1.0e-10"),
        "STRUCTURED_METRIC_INTERFACE_REL_TOL",
    )
    metric_interface_absolute_tolerance = _structured_metric_gate_tolerance(
        get(ENV, "STRUCTURED_METRIC_INTERFACE_ABS_TOL", "0.0"),
        "STRUCTURED_METRIC_INTERFACE_ABS_TOL",
    )

    function enforce_metric_interface_gate!(
        label, metric_values, metric_face_bc, metric_connectivity,
        metric_rank_offsets, metric_Nx_b, metric_Ny_b, metric_Nz_b,
    )
        metric_interface_gate_enabled || return (0.0, 0.0)
        absolute, relative = structured_shared_face_metric_residuals(
            metric_values, run_state.blocks, run_state.block_comms,
            metric_face_bc, metric_connectivity,
            metric_rank_offsets, run_state.Block_Nprocs,
            metric_Nx_b, metric_Ny_b, metric_Nz_b, NG,
        )
        if run_state.world_rank == 0
            @printf(
                "  %s shared-face metric gate: abs=%.6e rel=%.6e abs_tol=%.6e rel_tol=%.6e\n",
                label, absolute, relative,
                metric_interface_absolute_tolerance,
                metric_interface_relative_tolerance,
            )
        end
        (absolute <= metric_interface_absolute_tolerance ||
         relative <= metric_interface_relative_tolerance) || error(
            "$label shared-face metric mismatch: absolute=$absolute, " *
            "relative=$relative, absolute_tolerance=" *
            "$metric_interface_absolute_tolerance, relative_tolerance=" *
            "$metric_interface_relative_tolerance",
        )
        return absolute, relative
    end

    has_any_metrics = MPI.Allreduce(
        isempty(run_state.temp_metrics_h) ? Int32(0) : Int32(1),
        MPI.MAX, MPI.COMM_WORLD,
    ) != Int32(0)
    if has_any_metrics
        println("Rank $(run_state.world_rank): Synchronizing metrics for all main blocks...")

        if !isempty(run_state.temp_metrics_h)
            run_state.first_bid = minimum(keys(run_state.temp_metrics_h))
            run_state.b0 = run_state.blocks[run_state.first_bid]
            run_state.nxp, run_state.nyp, run_state.nzp = run_state.b0.Nx, run_state.b0.Ny, run_state.b0.Nz
        else
            run_state.first_bid = -1
            run_state.b0 = nothing
            run_state.nxp, run_state.nyp, run_state.nzp = 0, 0, 0
        end

        sync_dict = Dict{Int, Any}()
        for (bid, val) in run_state.temp_metrics_h
            sync_dict[bid] = (val[2], val[3], val[4], val[5], val[6], val[7], val[8], val[9], val[10], val[11], val[12], val[13])
        end

        debug_metric_closure = (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
            lowercase(get(ENV, "CT_DEBUG_METRIC_CLOSURE", "false")) in
            ("true", "1", "yes", "on")
        if ct_mode && debug_metric_closure && !isempty(run_state.temp_metrics_h)
            closure_l2, closure_max = ct_metric_closure_stats(run_state.temp_metrics_h, run_state.blocks)
            @printf("  CT metric closure before sync: L2=%.6e Linf=%.6e\n", closure_l2, closure_max)
        end
        if run_state.metric_mode == STRUCTURED_METRIC_LOCAL_CHART
            local_missing = length(run_state.temp_metric_auxiliary_h) != length(run_state.temp_metrics_h) ? 1 : 0
            any_missing = MPI.Allreduce(local_missing, MPI.MAX, MPI.COMM_WORLD) != 0
            if any_missing
                error(
                    local_missing != 0 ?
                    "local-chart metric mode requires an edge workspace for every local block" :
                    "local-chart metric mode aborted because another MPI rank lacked a block edge workspace",
                )
            end
            local_recompute = any(values(run_state.was_computed_h)) ? 1 : 0
            global_recompute = MPI.Allreduce(
                local_recompute, MPI.MAX, MPI.COMM_WORLD,
            ) != 0
            if global_recompute
                edge_err = nothing
                try
                    for (bid, auxiliary) in collect(run_state.temp_metric_auxiliary_h)
                        auxiliary[2] !== nothing && continue
                        coordinates, metrics = auxiliary[1], auxiliary[3]
                        block = run_state.blocks[bid]
                        workspace = compute_scmm_edge_potentials(
                            coordinates.x, coordinates.y, coordinates.z,
                            block.Nx, block.Ny, block.Nz, NG,
                        )
                        run_state.temp_metric_auxiliary_h[bid] =
                            (coordinates, workspace, metrics)
                        run_state.was_computed_h[bid] = true
                    end
                catch err
                    edge_err = err
                end
                if MPI.Allreduce(edge_err === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
                    edge_err !== nothing && throw(edge_err)
                    error("SCMM edge-potential computation failed on another MPI rank")
                end
                sync_all_interface_metric_edges!(
                    collect(keys(run_state.temp_metrics_h)), run_state.temp_metric_auxiliary_h,
                    run_state.face_bc, run_state.connectivity, run_state._rank_offsets_setup, run_state.Block_Nprocs,
                    run_state.Nx_b, run_state.Ny_b, run_state.Nz_b, NG,
                )
                main_block_ids = Set(0:run_state.Nblocks-1)
                metric_main_blocks = Dict(
                    bid => block for (bid, block) in run_state.blocks if bid in main_block_ids
                )
                metric_main_connectivity = Dict(
                    endpoint => conn for (endpoint, conn) in run_state.connectivity
                    if endpoint[1] in main_block_ids && conn.src_b in main_block_ids
                )
                metric_junction_plan = build_ct_junction_plan(
                    metric_main_blocks, metric_main_connectivity,
                    run_state.Block_Nprocs, run_state._rank_offsets_setup,
                    run_state.Nx_b, run_state.Ny_b, run_state.Nz_b,
                )
                sync_scmm_junction_metric_edges!(
                    run_state.temp_metric_auxiliary_h, metric_main_blocks,
                    metric_junction_plan, NG,
                )
                finalize_err = nothing
                try
                    for (bid, auxiliary) in run_state.temp_metric_auxiliary_h
                        coordinates, workspace, metrics = auxiliary
                        block = run_state.blocks[bid]
                        finalize_scmm_face_metrics!(
                            metrics, workspace, block.Nx, block.Ny, block.Nz, NG,
                        )
                        finalize_scmm_volumes!(
                            metrics, coordinates.x, coordinates.y, coordinates.z,
                            block.Nx, block.Ny, block.Nz, NG,
                        )
                        periodic = ntuple(3) do direction
                            low_face = 2direction - 1
                            high_face = 2direction
                            run_state.Block_Nprocs[bid + 1][direction] == 1 &&
                                Int32(get(run_state.face_bc, (bid, low_face), BC_INTERBLOCK)) ==
                                    Int32(BC_PERIODIC) &&
                                Int32(get(run_state.face_bc, (bid, high_face), BC_INTERBLOCK)) ==
                                    Int32(BC_PERIODIC)
                        end
                        _enforce_periodic_metric_ghosts!(
                            structured_metrics_tuple(metrics)...,
                            block.Nx, block.Ny, block.Nz, NG, periodic,
                        )
                    end
                catch err
                    finalize_err = err
                end
                if MPI.Allreduce(finalize_err === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
                    finalize_err !== nothing && throw(finalize_err)
                    error("SCMM metric finalization failed on another MPI rank")
                end
                ct_sync_rank_metric_halos_only!(
                    run_state.temp_metrics_h, run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                    face_bc=run_state.face_bc,
                )
            elseif run_state.world_rank == 0
                println("Rank 0: All local-chart metric caches are valid.")
            end
        else
            if ct_mode
                ct_sync_rank_metrics!(
                    run_state.temp_metrics_h, run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                    face_bc=run_state.face_bc,
                )
            end
            sync_all_interface_metrics!(
                collect(keys(run_state.temp_metrics_h)), sync_dict,
                run_state.face_bc, run_state.connectivity, run_state._rank_offsets_setup,
                run_state.Block_Nprocs, run_state.Nx_b, run_state.Ny_b, run_state.Nz_b, NG,
            )
        end
        sync_all_interface_volumes!(
            collect(keys(run_state.temp_metrics_h)), run_state.temp_metrics_h,
            run_state.face_bc, run_state.connectivity, run_state._rank_offsets_setup,
            run_state.Block_Nprocs, run_state.Nx_b, run_state.Ny_b, run_state.Nz_b, NG,
        )
        ct_sync_rank_metric_halos_only!(
            run_state.temp_metrics_h, run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
            face_bc=run_state.face_bc,
        )
        for (bid, val) in run_state.temp_metrics_h
            block = run_state.blocks[bid]
            periodic = ntuple(3) do direction
                low_face = 2direction - 1
                high_face = 2direction
                run_state.Block_Nprocs[bid + 1][direction] == 1 &&
                    Int32(get(run_state.face_bc, (bid, low_face), BC_INTERBLOCK)) ==
                        Int32(BC_PERIODIC) &&
                    Int32(get(run_state.face_bc, (bid, high_face), BC_INTERBLOCK)) ==
                        Int32(BC_PERIODIC)
            end
            any(periodic) && _fill_periodic_metric_ghosts!(
                val[14], block.Nx, block.Ny, block.Nz, NG, periodic, 0,
            )
        end
        if ct_mode && debug_metric_closure && !isempty(run_state.temp_metrics_h)
            closure_l2, closure_max = ct_metric_closure_stats(run_state.temp_metrics_h, run_state.blocks)
            @printf("  CT metric closure after sync:  L2=%.6e Linf=%.6e\n", closure_l2, closure_max)
        end
        if ct_mode
            closure_rel_l2, closure_rel_max = isempty(run_state.temp_metrics_h) ?
                (0.0, 0.0) :
                ct_metric_closure_relative_stats(run_state.temp_metrics_h, run_state.blocks)
            closure_tolerance = try
                parse(Float64, get(ENV, "CT_METRIC_CLOSURE_TOL", "1.0e-10"))
            catch
                1.0e-10
            end
            multi_rank = MPI.Initialized() && !MPI.Finalized() &&
                         MPI.Comm_size(MPI.COMM_WORLD) > 1
            global_rel_max = if multi_rank
                local_rel_max = isfinite(closure_rel_max) ? Float64(closure_rel_max) : Inf
                MPI.Allreduce(local_rel_max, MPI.MAX, MPI.COMM_WORLD)
            else
                Float64(closure_rel_max)
            end
            local_closure_ok = isfinite(closure_rel_l2) && isfinite(closure_rel_max) &&
                               closure_rel_max <= closure_tolerance
            global_closure_bad = multi_rank ?
                MPI.Allreduce(local_closure_ok ? Int32(0) : Int32(1), MPI.SUM, MPI.COMM_WORLD) :
                (local_closure_ok ? Int32(0) : Int32(1))
            if run_state.world_rank == 0
                @printf(
                    "  CT metric closure gate: local relative L2=%.6e global Linf=%.6e tol=%.6e\n",
                    closure_rel_l2, global_rel_max, closure_tolerance,
                )
            end
            global_closure_bad == 0 ||
                error(
                    "CT metric closure failed after synchronization: " *
                    "local relative Linf=$(closure_rel_max), global relative Linf=$(global_rel_max), " *
                    "tolerance=$(closure_tolerance)",
                )
        end
        enforce_metric_interface_gate!(
            "main-domain", run_state.temp_metrics_h, run_state.face_bc, run_state.connectivity,
            run_state._rank_offsets_setup, run_state.Nx_b, run_state.Ny_b, run_state.Nz_b,
        )

        for (bid, val) in run_state.temp_metrics_h
            cache_path = val[1]
            Areai_h, nxi_h, nyi_h, nzi_h = sync_dict[bid][1:4]
            Areaj_h, nxj_h, nyj_h, nzj_h = sync_dict[bid][5:8]
            Areak_h, nxk_h, nyk_h, nzk_h = sync_dict[bid][9:12]
            Vol_h = val[14]

            if cache_metrics && get(run_state.was_computed_h, bid, false)
                println("    Saving synchronized metrics cache to $cache_path")
                save_metrics_to_h5(cache_path, Areai_h, nxi_h, nyi_h, nzi_h, Areaj_h, nxj_h, nyj_h, nzj_h, Areak_h, nxk_h, nyk_h, nzk_h, Vol_h)
            end
            
            copyto!(run_state.blocks[bid].Areai, Areai_h); copyto!(run_state.blocks[bid].nxi, nxi_h); copyto!(run_state.blocks[bid].nyi, nyi_h); copyto!(run_state.blocks[bid].nzi, nzi_h)
            copyto!(run_state.blocks[bid].Areaj, Areaj_h); copyto!(run_state.blocks[bid].nxj, nxj_h); copyto!(run_state.blocks[bid].nyj, nyj_h); copyto!(run_state.blocks[bid].nzj, nzj_h)
            copyto!(run_state.blocks[bid].Areak, Areak_h); copyto!(run_state.blocks[bid].nxk, nxk_h); copyto!(run_state.blocks[bid].nyk, nyk_h); copyto!(run_state.blocks[bid].nzk, nzk_h)
            copyto!(run_state.blocks[bid].Vol, Vol_h)
        end

        _apply_post_metric_interface_protection!(
            run_state, run_state.temp_metrics_h, sync_dict,
            run_state.face_bc, run_state._rank_offsets_setup,
            run_state.Nx_b, run_state.Ny_b, run_state.Nz_b;
            is_precursor=false,
        )

        for (bid, auxiliary) in run_state.temp_metric_auxiliary_h
            run_state.initial_metric_coordinates_h[bid] = auxiliary[1]
        end
        # SCMM workspaces and synchronized host metrics are startup-only.
        # Keep only coordinates until vector-potential CT initialization has
        # formed one canonical line integral per physical edge.
        empty!(run_state.temp_metric_auxiliary_h)
        empty!(run_state.temp_metrics_h)
        empty!(run_state.was_computed_h)
    end

    if isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
        if run_state.world_rank == 0
            println("Rank 0: Synchronizing metrics for all precursor blocks (collective call)...")
        end

        sync_dict_pre = Dict{Int, Any}()
        for (bid, val) in run_state.temp_metrics_pre_h
            sync_dict_pre[bid] = (val[2], val[3], val[4], val[5], val[6], val[7], val[8], val[9], val[10], val[11], val[12], val[13])
        end
        
        n_main = Int(run_state.Nblocks)
        face_bc_pre = copy(run_state.face_bc)
        for (bid, val) in run_state.temp_metrics_pre_h
            for fid in 1:6
                if haskey(run_state.face_bc, (bid - n_main, fid))
                    face_bc_pre[(bid, fid)] = run_state.face_bc[(bid - n_main, fid)]
                end
            end
            face_bc_pre[(bid, 1)] = BC_PERIODIC
            face_bc_pre[(bid, 2)] = BC_PERIODIC
        end

        _rank_offsets_pre = copy(run_state._rank_offsets_setup)
        if !run_state.multi_block_mode
            resize!(_rank_offsets_pre, 2 * n_main + 1)
            run_state.end_bound = _rank_offsets_pre[n_main + 1]
            for i in n_main:(2 * n_main - 1)
                _rank_offsets_pre[i + 1] = _rank_offsets_pre[i - n_main + 1]
            end
            _rank_offsets_pre[2 * n_main + 1] = run_state.end_bound
        end
        Nx_b_pre = ((@__MODULE__).Nx_b..., ntuple(_ -> (@__MODULE__).cebl_Nx, n_main)...)
        Ny_b_pre = ((@__MODULE__).Ny_b..., (@__MODULE__).Ny_b...)
        Nz_b_pre = ((@__MODULE__).Nz_b..., (@__MODULE__).Nz_b...)

        if run_state.metric_mode == STRUCTURED_METRIC_LOCAL_CHART
            local_missing_pre = length(run_state.temp_metric_auxiliary_pre_h) != length(run_state.temp_metrics_pre_h) ? 1 : 0
            any_missing_pre = MPI.Allreduce(local_missing_pre, MPI.MAX, MPI.COMM_WORLD) != 0
            if any_missing_pre
                error(
                    local_missing_pre != 0 ?
                    "local-chart metric mode requires an edge workspace for every local CEBL precursor block" :
                    "local-chart metric mode aborted because another MPI rank lacked a CEBL precursor edge workspace",
                )
            end
            local_recompute_pre = any(values(run_state.was_computed_pre_h)) ? 1 : 0
            global_recompute_pre = MPI.Allreduce(
                local_recompute_pre, MPI.MAX, MPI.COMM_WORLD,
            ) != 0
            if global_recompute_pre
                edge_err_pre = nothing
                try
                    for (bid, auxiliary) in collect(run_state.temp_metric_auxiliary_pre_h)
                        auxiliary[2] !== nothing && continue
                        coordinates, metrics = auxiliary[1], auxiliary[3]
                        block = run_state.blocks[bid]
                        workspace = compute_scmm_edge_potentials(
                            coordinates.x, coordinates.y, coordinates.z,
                            block.Nx, block.Ny, block.Nz, NG,
                        )
                        run_state.temp_metric_auxiliary_pre_h[bid] =
                            (coordinates, workspace, metrics)
                        run_state.was_computed_pre_h[bid] = true
                    end
                catch err
                    edge_err_pre = err
                end
                if MPI.Allreduce(edge_err_pre === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
                    edge_err_pre !== nothing && throw(edge_err_pre)
                    error("CEBL precursor SCMM edge-potential computation failed on another MPI rank")
                end
                sync_all_interface_metric_edges!(
                    collect(keys(run_state.temp_metrics_pre_h)),
                    run_state.temp_metric_auxiliary_pre_h, face_bc_pre, run_state.connectivity,
                    _rank_offsets_pre, run_state.Block_Nprocs,
                    Nx_b_pre, Ny_b_pre, Nz_b_pre, NG,
                )
                precursor_block_ids = Set(run_state.Nblocks:2run_state.Nblocks-1)
                metric_precursor_blocks = Dict(
                    bid => block for (bid, block) in run_state.blocks
                    if bid in precursor_block_ids
                )
                metric_precursor_connectivity = Dict(
                    endpoint => conn for (endpoint, conn) in run_state.connectivity
                    if endpoint[1] in precursor_block_ids &&
                        conn.src_b in precursor_block_ids
                )
                metric_junction_plan_pre = build_ct_junction_plan(
                    metric_precursor_blocks, metric_precursor_connectivity,
                    run_state.Block_Nprocs, _rank_offsets_pre,
                    Nx_b_pre, Ny_b_pre, Nz_b_pre,
                )
                sync_scmm_junction_metric_edges!(
                    run_state.temp_metric_auxiliary_pre_h, metric_precursor_blocks,
                    metric_junction_plan_pre, NG,
                )
                finalize_err_pre = nothing
                try
                    for (bid, auxiliary) in run_state.temp_metric_auxiliary_pre_h
                        coordinates, workspace, metrics = auxiliary
                        block = run_state.blocks[bid]
                        finalize_scmm_face_metrics!(
                            metrics, workspace,
                            block.Nx, block.Ny, block.Nz, NG,
                        )
                        finalize_scmm_volumes!(
                            metrics, coordinates.x, coordinates.y, coordinates.z,
                            block.Nx, block.Ny, block.Nz, NG,
                        )
                        periodic = ntuple(3) do direction
                            low_face = 2direction - 1
                            high_face = 2direction
                            run_state.Block_Nprocs[bid + 1][direction] == 1 &&
                                Int32(get(face_bc_pre, (bid, low_face), BC_INTERBLOCK)) ==
                                    Int32(BC_PERIODIC) &&
                                Int32(get(face_bc_pre, (bid, high_face), BC_INTERBLOCK)) ==
                                    Int32(BC_PERIODIC)
                        end
                        _enforce_periodic_metric_ghosts!(
                            structured_metrics_tuple(metrics)...,
                            block.Nx, block.Ny, block.Nz, NG, periodic,
                        )
                    end
                catch err
                    finalize_err_pre = err
                end
                if MPI.Allreduce(finalize_err_pre === nothing ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD) != Int32(0)
                    finalize_err_pre !== nothing && throw(finalize_err_pre)
                    error("CEBL precursor SCMM metric finalization failed on another MPI rank")
                end
                ct_sync_rank_metric_halos_only!(
                    run_state.temp_metrics_pre_h, run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
                    face_bc=face_bc_pre,
                )
            elseif run_state.world_rank == 0
                println("Rank 0: All CEBL local-chart metric caches are valid.")
            end
        else
            # Called by ALL ranks collectively.
            sync_all_interface_metrics!(
                collect(keys(run_state.temp_metrics_pre_h)), sync_dict_pre,
                face_bc_pre, run_state.connectivity, _rank_offsets_pre,
                run_state.Block_Nprocs, Nx_b_pre, Ny_b_pre, Nz_b_pre, NG,
            )
        end
        sync_all_interface_volumes!(
            collect(keys(run_state.temp_metrics_pre_h)), run_state.temp_metrics_pre_h,
            face_bc_pre, run_state.connectivity, _rank_offsets_pre,
            run_state.Block_Nprocs, Nx_b_pre, Ny_b_pre, Nz_b_pre, NG,
        )
        ct_sync_rank_metric_halos_only!(
            run_state.temp_metrics_pre_h, run_state.blocks, run_state.block_comms, run_state.Block_Nprocs;
            face_bc=face_bc_pre,
        )
        for (bid, val) in run_state.temp_metrics_pre_h
            block = run_state.blocks[bid]
            periodic = ntuple(3) do direction
                low_face = 2direction - 1
                high_face = 2direction
                run_state.Block_Nprocs[bid + 1][direction] == 1 &&
                    Int32(get(face_bc_pre, (bid, low_face), BC_INTERBLOCK)) ==
                        Int32(BC_PERIODIC) &&
                    Int32(get(face_bc_pre, (bid, high_face), BC_INTERBLOCK)) ==
                        Int32(BC_PERIODIC)
            end
            any(periodic) && _fill_periodic_metric_ghosts!(
                val[14], block.Nx, block.Ny, block.Nz, NG, periodic, 0,
            )
        end
        enforce_metric_interface_gate!(
            "CEBL-precursor", run_state.temp_metrics_pre_h, face_bc_pre, run_state.connectivity,
            _rank_offsets_pre, Nx_b_pre, Ny_b_pre, Nz_b_pre,
        )
        
        for (bid, val) in run_state.temp_metrics_pre_h
            Areai_pre_h, nxi_pre_h, nyi_pre_h, nzi_pre_h = sync_dict_pre[bid][1:4]
            Areaj_pre_h, nxj_pre_h, nyj_pre_h, nzj_pre_h = sync_dict_pre[bid][5:8]
            Areak_pre_h, nxk_pre_h, nyk_pre_h, nzk_pre_h = sync_dict_pre[bid][9:12]
            
            copyto!(run_state.blocks[bid].Areai, Areai_pre_h); copyto!(run_state.blocks[bid].nxi, nxi_pre_h); copyto!(run_state.blocks[bid].nyi, nyi_pre_h); copyto!(run_state.blocks[bid].nzi, nzi_pre_h)
            copyto!(run_state.blocks[bid].Areaj, Areaj_pre_h); copyto!(run_state.blocks[bid].nxj, nxj_pre_h); copyto!(run_state.blocks[bid].nyj, nyj_pre_h); copyto!(run_state.blocks[bid].nzj, nzj_pre_h)
            copyto!(run_state.blocks[bid].Areak, Areak_pre_h); copyto!(run_state.blocks[bid].nxk, nxk_pre_h); copyto!(run_state.blocks[bid].nyk, nyk_pre_h); copyto!(run_state.blocks[bid].nzk, nzk_pre_h)
            copyto!(run_state.blocks[bid].Vol, val[14])
        end
        _apply_post_metric_interface_protection!(
            run_state, run_state.temp_metrics_pre_h, sync_dict_pre,
            face_bc_pre, _rank_offsets_pre,
            Nx_b_pre, Ny_b_pre, Nz_b_pre;
            is_precursor=true,
        )
        empty!(run_state.temp_metric_auxiliary_pre_h)
        empty!(run_state.temp_metrics_pre_h)
        empty!(run_state.was_computed_pre_h)
    end
    return nothing
end

function _apply_post_metric_interface_protection!(
    run_state::StructuredSolverState,
    temp_metrics_dict, metric_arrays_dict,
    face_bc_map, rank_offsets_vec, Nx_vec, Ny_vec, Nz_vec;
    is_precursor::Bool=false,
)
    has_any = MPI.Allreduce(
        isempty(temp_metrics_dict) ? Int32(0) : Int32(1), MPI.MAX, MPI.COMM_WORLD,
    ) != Int32(0)
    has_any || return nothing

    block_ids = sort(collect(keys(temp_metrics_dict)))
    face_tiers_by_block = Dict{Int, Dict{Int, Matrix{Int8}}}()
    for bid in block_ids
        b = run_state.blocks[bid]
        layout_idx = is_precursor ? (bid - Int(run_state.Nblocks) + 1) : (bid + 1)
        layout = run_state.Block_Nprocs[layout_idx]
        owns_faces = (
            b.rx == 0, b.rx == layout[1] - 1,
            b.ry == 0, b.ry == layout[2] - 1,
            b.rz == 0, b.rz == layout[3] - 1,
        )
        Areai_h, nxi_h, nyi_h, nzi_h,
        Areaj_h, nxj_h, nyj_h, nzj_h,
        Areak_h, nxk_h, nyk_h, nzk_h = metric_arrays_dict[bid]
        Vol_h = temp_metrics_dict[bid][14]
        face_tiers_by_block[bid] = classify_seam_interface_tiers(
            Areai_h, nxi_h, nyi_h, nzi_h,
            Areaj_h, nxj_h, nyj_h, nzj_h,
            Areak_h, nxk_h, nyk_h, nzk_h,
            Vol_h, face_bc_map, bid, b.Nx, b.Ny, b.Nz, NG;
            owns_faces=owns_faces,
            wlsq_mode=true,
        )
    end

    # Ensure Block_Nprocs spans precursor block IDs too if is_precursor
    layout_list = is_precursor ?
        vcat(collect(run_state.Block_Nprocs), collect(run_state.Block_Nprocs)) :
        run_state.Block_Nprocs
    sync_interface_protection_tiers!(
        block_ids, face_tiers_by_block, face_bc_map, run_state.connectivity,
        rank_offsets_vec, layout_list, Nx_vec, Ny_vec, Nz_vec,
    )

    wlsq_plan = build_structured_wlsq_patch_plan(
        run_state, block_ids, face_tiers_by_block, face_bc_map,
        rank_offsets_vec, layout_list, Nx_vec, Ny_vec, Nz_vec;
        is_precursor=is_precursor,
    )
    if is_precursor && run_state.communication.wlsq_patch_plan !== nothing
        run_state.communication.wlsq_patch_plan = merge_structured_wlsq_patch_plans(
            run_state.communication.wlsq_patch_plan, wlsq_plan,
        )
    else
        run_state.communication.wlsq_patch_plan = wlsq_plan
    end

    n_main = Int(run_state.Nblocks)
    for bid in block_ids
        b = run_state.blocks[bid]
        layout = layout_list[bid + 1]
        if layout[2] > 1 || layout[3] > 1
            comm = run_state.block_comms[bid]
            for fid in (1, 2)
                Int32(get(face_bc_map, (bid, fid), Int32(-1))) == Int32(0) || continue
                has_face = haskey(face_tiers_by_block[bid], fid) && !isempty(face_tiers_by_block[bid][fid])
                local_t = has_face ? maximum(face_tiers_by_block[bid][fid]) : Int8(0)
                global_t = MPI.Allreduce(local_t, MPI.MAX, comm)
                if has_face
                    fill!(face_tiers_by_block[bid][fid], global_t)
                end
            end
        end

        Ni = b.Nx + 2 * NG
        Nj = b.Ny + 2 * NG
        Nk = b.Nz + 2 * NG
        _Lin_i  = repeat(reshape(FT.(Linear),  1, 7), Ni, 1)
        _ΔLin_i = repeat(reshape(FT.(ΔLinear), 1, 7), Ni, 1)
        _phi_i  = fill(FT(Linear_ϕ), Ni)
        _flt_i  = zeros(FT, Ni)
        _Lin_j  = repeat(reshape(FT.(Linear),  1, 1, 7), Nj, Nk, 1)
        _ΔLin_j = repeat(reshape(FT.(ΔLinear), 1, 1, 7), Nj, Nk, 1)
        _phi_j  = fill(FT(Linear_ϕ), Nj, Nk)
        _flt_j  = zeros(FT, Nj, Nk)
        _Lin_k  = repeat(reshape(FT.(Linear),  1, 1, 7), Nj, Nk, 1)
        _ΔLin_k = repeat(reshape(FT.(ΔLinear), 1, 1, 7), Nj, Nk, 1)
        _phi_k  = fill(FT(Linear_ϕ), Nj, Nk)
        _flt_k  = zeros(FT, Nj, Nk)

        apply_cross_seam_interface_protection!(
            _Lin_i, _ΔLin_i, _phi_i,
            _Lin_j, _ΔLin_j, _phi_j,
            _Lin_k, _ΔLin_k, _phi_k,
            face_tiers_by_block[bid], bid, b.Nx, b.Ny, b.Nz, NG;
            verbose=(run_state.world_rank == 0),
            baseline_phi=Linear_ϕ,
            intf_filter_i=_flt_i,
            intf_filter_j=_flt_j,
            intf_filter_k=_flt_k,
            wlsq_mode=true,
        )

        _Lin_R_i  = copy(_Lin_i); _ΔLin_R_i = copy(_ΔLin_i)
        _Lin_R_j  = copy(_Lin_j); _ΔLin_R_j = copy(_ΔLin_j)
        _Lin_R_k  = copy(_Lin_k); _ΔLin_R_k = copy(_ΔLin_k)

        Areai_h = metric_arrays_dict[bid][1]
        Areaj_h = metric_arrays_dict[bid][5]
        Areak_h = metric_arrays_dict[bid][9]
        Vol_h   = temp_metrics_dict[bid][14]
        apply_arc_length_tier1_stencils!(
            _Lin_i, _ΔLin_i, _phi_i, _Lin_R_i, _ΔLin_R_i,
            _Lin_j, _ΔLin_j, _phi_j, _Lin_R_j, _ΔLin_R_j,
            _Lin_k, _ΔLin_k, _phi_k, _Lin_R_k, _ΔLin_R_k,
            face_tiers_by_block[bid], Areai_h, Areaj_h, Areak_h, Vol_h,
            bid, b.Nx, b.Ny, b.Nz, NG;
            baseline_phi=Linear_ϕ,
        )

        effective_sing = run_state.singularity_info
        if effective_sing !== nothing
            sing_bid = is_precursor ? (bid - n_main + 1) : (bid + 1)
            global_dims = (Int(Nx_vec[bid + 1]), Int(Ny_vec[bid + 1]), Int(Nz_vec[bid + 1]))
            apply_topology_smoothness_protection!(
                _Lin_j, _ΔLin_j, _phi_j,
                _Lin_k, _ΔLin_k, _phi_k,
                sing_bid, b.Nx, b.Ny, b.Nz, NG, effective_sing;
                verbose=(run_state.world_rank == 0),
                offsets=(b.ox, b.oy, b.oz),
                global_dims=global_dims,
                Lin_i=_Lin_i, ΔLin_i=_ΔLin_i, phi_i=_phi_i,
                face_bc=face_bc_map,
                face_bc_bid=bid,
                enforce_tier2_taper=true,
                intf_filter_i=_flt_i,
                intf_filter_j=_flt_j,
                intf_filter_k=_flt_k,
                wlsq_narrow_mode=wlsq_plan.active,
                Lin_R_i=_Lin_R_i, ΔLin_R_i=_ΔLin_R_i,
                Lin_R_j=_Lin_R_j, ΔLin_R_j=_ΔLin_R_j,
                Lin_R_k=_Lin_R_k, ΔLin_R_k=_ΔLin_R_k,
            )
        end

        if haskey(wlsq_plan.wlsq_cell_masks_h, bid)
            wmask = wlsq_plan.wlsq_cell_masks_h[bid]
            @inbounds for kk in 1:b.Nz, jj in 1:b.Ny
                if any(@view wmask[:, jj, kk])
                    _flt_j[jj + NG, kk + NG] = zero(FT)
                    _flt_k[jj + NG, kk + NG] = zero(FT)
                end
            end
            @inbounds for ii in 1:b.Nx
                if all(@view wmask[ii, :, :])
                    _flt_i[ii + NG] = zero(FT)
                end
            end
        end

        copyto!(b.stencil_i, _Lin_i); copyto!(b.Δstencil_i, _ΔLin_i); copyto!(b.lin_phi_i, _phi_i)
        copyto!(b.stencil_R_i, _Lin_R_i); copyto!(b.Δstencil_R_i, _ΔLin_R_i)
        copyto!(b.intf_filter_i, _flt_i)
        copyto!(b.stencil_j, _Lin_j); copyto!(b.Δstencil_j, _ΔLin_j); copyto!(b.lin_phi_j, _phi_j)
        copyto!(b.stencil_R_j, _Lin_R_j); copyto!(b.Δstencil_R_j, _ΔLin_R_j)
        copyto!(b.intf_filter_j, _flt_j)
        copyto!(b.stencil_k, _Lin_k); copyto!(b.Δstencil_k, _ΔLin_k); copyto!(b.lin_phi_k, _phi_k)
        copyto!(b.stencil_R_k, _Lin_R_k); copyto!(b.Δstencil_R_k, _ΔLin_R_k)
        copyto!(b.intf_filter_k, _flt_k)
    end
    return nothing
end
