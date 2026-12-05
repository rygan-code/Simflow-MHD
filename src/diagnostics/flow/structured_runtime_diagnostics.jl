if !@isdefined(_diagnostics_flag_enabled)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "diagnostics_module.jl"))
end

function _ct_owner_diagnostic_log(path::AbstractString, rank::Integer)
    owner_path = rank == 0 ? path : path * ".rank$rank"
    mkpath(dirname(abspath(owner_path)))
    return open(owner_path, "w")
end

function initialize_structured_runtime_diagnostics!(run_state::StructuredSolverState)
    # interface_trace producer-native target capture is a single-owner observational path.
    # Resolve ownership once after block loading so every MPI rank participates
    # in the same startup check, while only the owner allocates device scratch
    # and opens the output file.
    run_state.ct_interface_trace_cfg = nothing
    run_state.ct_interface_trace_scratch = nothing
    run_state.ct_interface_trace_capture_log = nothing
    run_state.ct_interface_trace_inv_volume = NaN
    @static if CT_INTERFACE_TRACE_ENABLED
        _interface_trace_owner_local = _structured_case_local!(
            run_state, :structured_diagnostics_owner_config,
        ) do
            run_state.ct_interface_trace_cfg = ct_interface_trace_capture_config(run_state.blocks)
            owner_local = false
            if run_state.ct_interface_trace_cfg.lcell != (0, 0, 0) &&
               haskey(run_state.blocks, run_state.ct_interface_trace_cfg.block)
                owner_local = run_state.blocks[run_state.ct_interface_trace_cfg.block].Bx_face !== nothing
            end
            return owner_local
        end
        _interface_trace_owner_count = MPI.Allreduce(
            Int64(_interface_trace_owner_local ? 1 : 0), MPI.SUM, MPI.COMM_WORLD,
        )
    end

    # Only local allocation, configuration and IO belong to this boundary;
    # the owner-count collective above must remain outside it.
    return _structured_case_local!(run_state, :structured_diagnostics_resources) do
        @static if CT_INTERFACE_TRACE_ENABLED
            _interface_trace_owner_count == 1 || error(
                "interface_trace target must have exactly one local CT owner; " *
                "block=$(run_state.ct_interface_trace_cfg.block) cell=$(run_state.ct_interface_trace_cfg.cell) " *
                "owners=$_interface_trace_owner_count",
            )
            if _interface_trace_owner_local
                run_state.ct_interface_trace_scratch = ct_interface_trace_scratch_new()
                ct_interface_trace_reset!(run_state.ct_interface_trace_scratch)
                _interface_trace_block = run_state.blocks[run_state.ct_interface_trace_cfg.block]
                _interface_trace_vol = Array(_interface_trace_block.Vol)
                _interface_trace_li, _interface_trace_lj, _interface_trace_lk = run_state.ct_interface_trace_cfg.lcell
                run_state.ct_interface_trace_inv_volume = Float64(_interface_trace_vol[
                    _interface_trace_li + NG, _interface_trace_lj + NG, _interface_trace_lk + NG,
                ])
                mkpath(dirname(abspath(run_state.ct_interface_trace_cfg.path)))
                run_state.ct_interface_trace_capture_log = open(run_state.ct_interface_trace_cfg.path, "w")
                _interface_trace_schema = ct_interface_trace_capture_schema()
                println(
                    run_state.ct_interface_trace_capture_log,
                    "# INTERFACE_TRACE producer-native target-cell capture; " *
                    "one record per selected RK stage",
                )
                println(
                    run_state.ct_interface_trace_capture_log,
                    "# target block=$(run_state.ct_interface_trace_cfg.block) global_cell=$(run_state.ct_interface_trace_cfg.cell) " *
                    "local_cell=$(run_state.ct_interface_trace_cfg.lcell) step=$(run_state.ct_interface_trace_cfg.step) " *
                    "stage=$(run_state.ct_interface_trace_cfg.stage) interval=$(run_state.ct_interface_trace_cfg.interval) " *
                    "compact=$(run_state.ct_interface_trace_cfg.compact)",
                )
                println(
                    run_state.ct_interface_trace_capture_log,
                    "# schema fields=$(_interface_trace_schema.fields) face_slots=$(_interface_trace_schema.face_slots) " *
                    "ncons=$(_interface_trace_schema.ncons) nprim=$(_interface_trace_schema.nprim) " *
                    "tangential_halo=$(STRUCTURED_FLUX_TANGENTIAL_HALO)",
                )
                println(
                    run_state.ct_interface_trace_capture_log,
                    "# final flux faces use Fx[i,j+halo,k+halo], " *
                    "Fy[i+halo,j,k+halo], Fz[i+halo,j+halo,k]",
                )
                flush(run_state.ct_interface_trace_capture_log)
            end
        end

        # NOTE: rank_offsets and ghost_pool are now initialized BEFORE warmup (line ~1113+)
        # to enable coordinate exchange for stencil setup.

        # CT energy diagnostics use only tiny reusable accumulators outside Block.
        # No allocation or kernel launch occurs when the environment flag is off.
        run_state.ct_energy_budget_scratch =
            _ct_energy_budget_enabled ? Dict{Int,Any}() : nothing
        run_state.ct_energy_budget_log = nothing
        # Read-only carrier positivity probe (default OFF; `nothing` and no
        # allocation at all when disabled).
        if @isdefined(CT_CARRIER_POSITIVITY_PROBE) && CT_CARRIER_POSITIVITY_PROBE
            nprocs_slots = hasproperty(run_state, :Block_Nprocs) &&
                run_state.Block_Nprocs !== nothing ?
                length(run_state.Block_Nprocs) : 0
            block_slots = isempty(run_state.blocks) ? 0 :
                maximum(Int, keys(run_state.blocks)) + 1
            run_state.ct_carrier_positivity_probe =
                ct_carrier_positivity_probe_alloc(max(nprocs_slots, block_slots))
        else
            run_state.ct_carrier_positivity_probe = nothing
        end
        # Global min(q) reduction (default OFF). One buffer per block, sized by the
        # per-block thread grid so every worker owns exactly one row: no atomics.
        if @isdefined(CT_CARRIER_MIN_PROBE) && CT_CARRIER_MIN_PROBE
            run_state.ct_carrier_min_probe = Dict{Int,Any}()
            for (bid, b) in run_state.blocks
                nb = (cld(b.Nx, nthreads[1]), cld(b.Ny, nthreads[2]),
                      cld(b.Nz, nthreads[3]))
                # The reduction kernel indexes by LINEAR THREAD id, whose range is
                # (number of CUDA blocks) * (threads per block). Sizing the buffer
                # by the block count alone wrote past its end and faulted with
                # "Invalid address access" in job 123216791.
                nworkers = nb[1] * nb[2] * nb[3] *
                           Int(nthreads[1]) * Int(nthreads[2]) * Int(nthreads[3])
                run_state.ct_carrier_min_probe[bid] =
                    ct_carrier_min_probe_alloc(
                        nworkers, Int(nthreads[1]) * Int(nthreads[2]) * Int(nthreads[3]))
            end
        end
        # Targeted q advection/cooling face diagnostics (default OFF). Only seven
        # cells are recorded, so this allocates no full-domain work buffer.
        if @isdefined(CT_CARRIER_FACE_DIAG) && CT_CARRIER_FACE_DIAG
            run_state.ct_carrier_face_diag = Dict{Int,Any}()
            for (bid, b) in run_state.blocks
                workspace = (
                    advection=gpu_zeros(
                        FT, CT_CARRIER_FACE_DIAG_CELLS,
                        CT_CARRIER_FACE_DIAG_AD_SLOTS,
                    ),
                    cooling=gpu_zeros(
                        FT, CT_CARRIER_FACE_DIAG_CELLS,
                        CT_CARRIER_FACE_DIAG_COOL_SLOTS,
                    ),
                )
                fill!(workspace.advection, FT(NaN))
                fill!(workspace.cooling, FT(NaN))
                run_state.ct_carrier_face_diag[bid] = workspace
            end
            if run_state.world_rank == 0
                println(
                    "CT_CARRIER_FACE_DIAG_CONFIG target=",
                    CT_CARRIER_FACE_DIAG_TARGET,
                    " steps=", CT_CARRIER_FACE_DIAG_STEPS,
                    " cells=center+6_neighbors",
                )
                flush(stdout)
            end
        end
        if _ct_energy_budget_enabled
            for (bid, b) in run_state.blocks
                run_state.ct_energy_budget_scratch[bid] = (
                    state=gpu_zeros(FT, CT_ENERGY_BUDGET_STATE_LEN),
                    base=gpu_zeros(FT, CT_ENERGY_BUDGET_STATE_LEN),
                    flux=gpu_zeros(FT, CT_ENERGY_BUDGET_FLUX_LEN),
            # Block-boundary energy-flux terms (ct_boundary_energy_budget.jl).
            # [1] physical domain boundary, [2] block/MPI interface.  Filled at the
            # same task-graph node as the mode-2 flux accumulation, because
            # shared_Fx holds ONE block's applied flux at a time.
            boundary=gpu_zeros(FT, CT_BOUNDARY_ENERGY_BUDGET_SLOTS),
            # Reused boundary-reduction workspace. The partial buffer and the BC
            # tuple used to be created inside ct_boundary_energy_budget_block! on
            # every block and every RK stage; both are now sized once here.
            boundary_partial=gpu_zeros(
                FT, 6,
                ct_boundary_budget_partial_workers(b.Nx, b.Ny, b.Nz),
            ),
            boundary_face_bc=ct_boundary_face_bc_tuple(
                run_state.face_bc, bid,
                (Int(b.rx), Int(b.ry), Int(b.rz)),
                Tuple(Int.(run_state.Block_Nprocs[bid + 1])),
            ),
                )
            end
            if run_state.world_rank == 0
                budget_path = get(
                    ENV, "OPENCFD_CT_ENERGY_BUDGET_FILE",
                    "ct_energy_budget.dat",
                )
                run_state.ct_energy_budget_log = (mkpath(dirname(abspath(budget_path))); open(abspath(budget_path), "w"))
                println(
                    run_state.ct_energy_budget_log,
                    "# CT energy budget; conservative U and face-B are sampled " *
                    "without modifying the numerical state",
                )
            end
        end

        # Read-only global ledger for the default split-field U5 correction.  It is
        # opt-in because host reduction is intentionally outside the production
        # hot path; the numerical commit is unchanged when the ledger is enabled.
        _split_energy_audit_path = get(
            ENV, "OPENCFD_CT_SPLIT_ENERGY_AUDIT_FILE", "",
        )
        run_state._split_energy_audit_enabled = CT_SPLIT_ENERGY_CLOSURE &&
            _split_energy_audit_path != ""
        run_state.split_energy_audit_log = nothing
        if run_state._split_energy_audit_enabled && run_state.world_rank == 0
            split_energy_audit_path = abspath(_split_energy_audit_path)
            mkpath(dirname(split_energy_audit_path))
            run_state.split_energy_audit_log = open(split_energy_audit_path, "w")
            println(
                run_state.split_energy_audit_log,
                "# step stage dt signed_volume_integral absolute_volume_integral " *
                "positive_volume_integral negative_volume_integral " *
                "correction_density_linf",
            )
        end

        # Read-only per-stage CT/split perturbation-b audit (default OFF). Its own
        # flag selects the single-cell report and co-enables the coarse budget so
        # the SSP-RK3 closure residual is emitted. When off, no audit scratch,
        # kernel, or audit log is created.
        # Config: target block id (default 0 for the single-block Mishra case) and
        # a block-global real-cell coordinate. The legacy Mishra array index
        # (ii,jj,kk)=(5,14,5) with NG=4 maps to real cell (1,10,1).
        run_state._ct_energy_audit_enabled = equation_type == :MHD && ct_mode && _diagnostics_flag_enabled(:ct_energy_audit, "OPENCFD_CT_ENERGY_AUDIT")
        run_state.ct_energy_audit_scratch = nothing
        run_state.ct_energy_audit_log = nothing
        run_state.ct_energy_audit_cfg = nothing

        if run_state._ct_energy_audit_enabled
            _audit_split = isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
                Bool((@__MODULE__).external_magnetic_background_splitting)
            _audit_block = parse(Int, get(ENV, "OPENCFD_CT_ENERGY_AUDIT_BLOCK", "0"))
            _audit_cell = ct_audit_parse_cell(
                get(ENV, "OPENCFD_CT_ENERGY_AUDIT_CELL", "1,10,1"),
            )   # 1-based block-global real cell; strict 3-integer validation
            run_state.ct_energy_audit_scratch = gpu_zeros(FT, CT_ENERGY_AUDIT_LEN)
            run_state.ct_energy_audit_cfg = (
                block=_audit_block, cell=_audit_cell, split_active=_audit_split,
            )
            if run_state.world_rank == 0
                audit_path = get(
                    ENV, "OPENCFD_CT_ENERGY_AUDIT_FILE", "ct_energy_audit.dat",
                )
                run_state.ct_energy_audit_log = (mkpath(dirname(abspath(audit_path))); open(abspath(audit_path), "w"))
                println(
                    run_state.ct_energy_audit_log,
                    "# CT energy audit; single-cell read-only sample per RK stage " *
                    "(b_flux=Q[B]-B0_cell, b_pressure from perturbation face-B). " *
                    "Co-enabled energy budget emits energy_flux_closure_residual " *
                    "with the SSP-RK3 carry term.",
                )
            end
        end

        # Phase 1D: default-OFF per-cell local energy audit. Separate switch from
        # the coarse energy budget above.  When disabled no scratch, buffer, kernel
        # or log file is created, so the default path is bit-identical.
        run_state._ct_local_audit_enabled = equation_type == :MHD && ct_mode && _diagnostics_flag_enabled(:ct_local_energy_audit, "OPENCFD_CT_LOCAL_ENERGY_AUDIT")
        run_state.ct_local_audit_scratch = nothing
        run_state.ct_local_audit_log = nothing
        run_state.ct_local_audit_cfg = nothing

        if run_state._ct_local_audit_enabled
            _local_split = isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
                Bool((@__MODULE__).external_magnetic_background_splitting)
            _local_block = parse(Int, get(
                ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_BLOCK", "0",
            ))
            _local_cell = ct_audit_parse_cell(
                get(ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_CELL", "1,10,1"),
            )
            _local_start_step = parse(Int, get(
                ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_START_STEP", "1",
            ))
            _local_end_step = parse(Int, get(
                ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_END_STEP", string(typemax(Int)),
            ))
            1 <= _local_start_step <= _local_end_step || throw(ArgumentError(
                "CT local energy audit requires 1 <= start_step <= end_step",
            ))
            # Resolve the single-owner local cell now (not per stage) so the audit
            # never changes the numerical task-graph and only the owning rank
            # samples. A non-owned target keeps cfg.local = (0,0,0).
            _local_lcell = (0, 0, 0)
            if haskey(run_state.blocks, _local_block)
                _b = run_state.blocks[_local_block]
                _owns, _li, _lj, _lk = ct_audit_global_to_local(
                    _local_cell, _b.ox, _b.oy, _b.oz,
                    _b.Nx, _b.Ny, _b.Nz,
                )
                _owns && (_local_lcell = (_li, _lj, _lk))
            end
            run_state.ct_local_audit_scratch = Dict{Int,Any}()
            for (bid, b) in run_state.blocks
                b.Bx_face === nothing && continue
                run_state.ct_local_audit_scratch[bid] = (
                    snap=gpu_zeros(FT, CT_LOCAL_SNAP_LEN),
                    flux=gpu_zeros(FT, 3),
                    face_transport=gpu_zeros(FT, CT_LOCAL_FACE_TRANSPORT_LEN),
                    split_correction=gpu_zeros(FT, 1),
                    faceb=gpu_zeros(FT, CT_LOCAL_FACEB_LEN),
                    face_geom=gpu_zeros(FT, CT_LOCAL_FACE_GEOM_LEN),
                )
            end
            run_state.ct_local_audit_cfg = (
                block=_local_block, cell=_local_cell, lcell=_local_lcell,
                split_active=_local_split,
                start_step=_local_start_step, end_step=_local_end_step,
            )
            if _local_lcell != (0, 0, 0) &&
               run_state.blocks[_local_block].Bx_face !== nothing
                local_audit_path = get(
                    ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_FILE",
                    "ct_local_energy_audit.dat",
                )
                run_state.ct_local_audit_log = _ct_owner_diagnostic_log(
                    local_audit_path, run_state.world_rank,
                )
                println(
                    run_state.ct_local_audit_log,
                    "# CT_LOCAL_AUDIT per-cell per-RK-stage sampler (Phase 1D/E, " *
                    "default OFF). step/stage/rank/block/global+local cell, " *
                    "T0-T5 energy + pressure by B_Q / LSQ2 / point6, six-face U5 " *
                    "divergence, U5 SSP-RK3 closure residual, face-B " *
                    "before/base/after, per-face loop-curl, and the exact CT " *
                    "magnetic-energy finite increment plus local Hodge comparison; " *
                    "applied six-face mass/momentum/EM transport and split closure " *
                    "are emitted when their production captures are available. " *
                    "No Poynting closure is " *
                    "emitted (curvilinear constructibility gap; see audit report).",
                )
            end
        end

        run_state._ct_resistive_local_audit_enabled = equation_type == :MHD && ct_mode &&
            resistive && ct_resistive_rkl2_active &&
            lowercase(get(ENV, "OPENCFD_CT_RESISTIVE_ENERGY_AUDIT", "false")) in
            ("1", "true", "yes", "on")
        run_state.ct_resistive_local_audit_scratch = nothing
        run_state.ct_resistive_local_audit_log = nothing
        run_state.ct_resistive_local_audit_cfg = nothing
        if run_state._ct_resistive_local_audit_enabled
            _resistive_audit_block = parse(Int, get(
                ENV, "OPENCFD_CT_RESISTIVE_ENERGY_AUDIT_BLOCK", "0",
            ))
            _resistive_audit_cell = ct_audit_parse_cell(get(
                ENV, "OPENCFD_CT_RESISTIVE_ENERGY_AUDIT_CELL", "2,23,1",
            ))
            _resistive_audit_lcell = (0, 0, 0)
            if haskey(run_state.blocks, _resistive_audit_block)
                _b = run_state.blocks[_resistive_audit_block]
                _owns, _li, _lj, _lk = ct_audit_global_to_local(
                    _resistive_audit_cell, _b.ox, _b.oy, _b.oz,
                    _b.Nx, _b.Ny, _b.Nz,
                )
                _owns && (_resistive_audit_lcell = (_li, _lj, _lk))
            end
            run_state.ct_resistive_local_audit_scratch = Dict{Int,Any}()
            for (bid, b) in run_state.blocks
                b.Bx_face === nothing && continue
                run_state.ct_resistive_local_audit_scratch[bid] = (
                    snap=gpu_zeros(FT, CT_LOCAL_SNAP_LEN),
                    faceb=gpu_zeros(FT, CT_LOCAL_FACEB_LEN),
                    geom=gpu_zeros(FT, CT_LOCAL_FACE_GEOM_LEN),
                    transport=gpu_zeros(FT, CT_RESISTIVE_LOCAL_TRANSPORT_LEN),
                    global_rates=(
                        magnetic=gpu_zeros(FT, size(b.Vol)...),
                        joule=gpu_zeros(FT, size(b.Vol)...),
                        energy=gpu_zeros(FT, size(b.Vol)...),
                    ),
                )
            end
            run_state.ct_resistive_local_audit_cfg = (
                block=_resistive_audit_block,
                cell=_resistive_audit_cell,
                lcell=_resistive_audit_lcell,
                split_active=isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
                    Bool((@__MODULE__).external_magnetic_background_splitting),
            )
            if _resistive_audit_lcell != (0, 0, 0) &&
               run_state.blocks[_resistive_audit_block].Bx_face !== nothing
                _resistive_audit_path = get(
                    ENV, "OPENCFD_CT_RESISTIVE_ENERGY_AUDIT_FILE",
                    "ct_resistive_energy_audit.dat",
                )
                run_state.ct_resistive_local_audit_log = _ct_owner_diagnostic_log(
                    _resistive_audit_path, run_state.world_rank,
                )
                println(run_state.ct_resistive_local_audit_log,
                    "# Read-only resistive RKL2 cell ledger; fields are key=value. " *
                    "face_flux and face_b order: xlo,xhi,ylo,yhi,zlo,zhi.")
                flush(run_state.ct_resistive_local_audit_log)
            end
        end

        # Default-off, full-interior pressure-consistency audit.  Unlike the
        # single-cell energy audit, this records the worst cell after named RK
        # task nodes.  The compile-time gate removes every hook from normal runs.
        run_state.ct_point6_pressure_audit_scratch = nothing
        run_state.ct_point6_pressure_audit_log = nothing
        run_state.ct_point6_pressure_audit_max_step = 0
        # EM production emission (default OFF): regenerate the three-snapshot
        # target/control `.dat` captures from the REAL production run.  Mirrors the
        # PRODUCER_FLUX host-side local-audit pattern; reads only the shared capture buffers.
        run_state.ct_em_prod_cfg = ct_em_production_capture_config(run_state.blocks)
        run_state.ct_em_prod_log = nothing
        if run_state.ct_em_prod_cfg.enabled &&
           run_state.ct_em_prod_cfg.lcell != (0, 0, 0) &&
           run_state.blocks[run_state.ct_em_prod_cfg.block].Bx_face !== nothing
            run_state.ct_em_prod_log = _ct_owner_diagnostic_log(
                run_state.ct_em_prod_cfg.path, run_state.world_rank,
            )
            println(
                run_state.ct_em_prod_log,
                "# CT_EM_CAPTURE production run step/stage six-face three-snapshot " *
                "capture. target=" * string(run_state.ct_em_prod_cfg.cell) *
                " block=" * string(run_state.ct_em_prod_cfg.block),
            )
            println(
                run_state.ct_em_prod_log,
                "# before=correction-before (high-order producer); after=correction-" *
                "after (low-order replaced); final=applied; written5/captured5=total " *
                "energy flux written vs captured PRODUCER_FLUX decomposition total[5]",
            )
        end
        @static if CT_POINT6_PRESSURE_AUDIT
            equation_type == :MHD && ct_mode || error(
                "CT_POINT6_PRESSURE_AUDIT requires equation_type=:MHD and ct_mode=true",
            )
            run_state.ct_point6_pressure_audit_scratch = Dict{Int,Any}()
            for (bid, b) in run_state.blocks
                b.Bx_face === nothing && continue
                run_state.ct_point6_pressure_audit_scratch[bid] = gpu_zeros(
                    FT, b.Nx, b.Ny, b.Nz, CT_POINT6_PRESSURE_AUDIT_FIELDS,
                )
            end
            run_state.ct_point6_pressure_audit_max_step = parse(Int, get(
                ENV, "OPENCFD_CT_POINT6_PRESSURE_AUDIT_MAX_STEP", "1",
            ))
            _ppa_path = get(
                ENV, "OPENCFD_CT_POINT6_PRESSURE_AUDIT_FILE",
                "ct_point6_pressure_audit.dat",
            )
            _ppa_rank_path = run_state.world_rank == 0 ? _ppa_path : _ppa_path * ".rank$(run_state.world_rank)"
            run_state.ct_point6_pressure_audit_log = (mkpath(dirname(abspath(_ppa_rank_path))); open(abspath(_ppa_rank_path), "w"))
            println(
                run_state.ct_point6_pressure_audit_log,
                "# Read-only CT task-node pressure audit. p_u_qb uses Q[B]; " *
                "p_u_face uses the configured authoritative face-B recovery. " *
                "Vol is not used because U stores intensive conservative state.",
            )
        end
        # Phase 1F: default-OFF per-face Rusanov/CT Poynting-closure sampler (host,
        # CPU-owner only). A separate switch from the base per-cell audit so it can
        # be toggled independently; requires the base audit host arrays.
        run_state._ct_local_rusanov_enabled =
            _DIAGNOSTICS_STATIC_ACTIVE &&
            equation_type == :MHD &&
            ct_mode &&
            Bool(run_state._ct_local_audit_enabled) &&
            isdefined(@__MODULE__, :CT_PRODUCER_FLUX_CAPTURE) &&
            Bool(getfield(@__MODULE__, :CT_PRODUCER_FLUX_CAPTURE)) &&
            _diagnostics_flag_enabled(
                :ct_local_energy_audit_rusanov,
                "OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV",
            )
        return nothing
    end
end
