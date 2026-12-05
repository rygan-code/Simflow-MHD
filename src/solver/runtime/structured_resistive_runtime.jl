if !@isdefined(CT_POSITIVITY_DIAGNOSTICS)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

include(joinpath(@__DIR__, "..", "..", "time", "resistive", "structured_resistive_plan.jl"))
include(joinpath(@__DIR__, "..", "..", "time", "resistive", "structured_resistive_workspace.jl"))
include(joinpath(@__DIR__, "..", "..", "time", "resistive", "structured_resistive_reconcile.jl"))

function initialize_structured_resistive_steps!(run_state::StructuredSolverState)
    function _structured_resistive_task_stage!(
        task, state::AbstractDict{Symbol,Any}, stage::Integer,
    )
        kind = state[:kind]
        kind == :none && return nothing
        kind == :rkl2 || throw(ArgumentError("unknown resistive stage kind $kind"))
        step = state[:tt]
            coefficients = state[:coefficients]
            first_stage = stage == 1
            coefficient = first_stage ? nothing :
                coefficients.stages[stage - 1]
            rhs_dt_coefficient = first_stage ?
                coefficients.mu_tilde1 * state[:step_dt] :
                coefficient.mu_tilde * state[:step_dt]
            stage_abscissa = first_stage ?
                coefficients.first_abscissa : coefficient.abscissa
            split_half = state[:split_half]
            diagnostic_stage = split_half * 100 + stage
            @static if CT_RESISTIVE_HODGE_COMPATIBLE
                prepare_structured_hodge_covectors!(task, :perturbation)
            end
            @static if CT_POSITIVITY_DIAGNOSTICS
                ct_reset_positivity!(
                    task.workspace.shared_ct_pos_meta, task.workspace.shared_ct_pos_values,
                )
            end
            for (bid, b) in task.mesh.blocks
                b.Bx_face === nothing && continue
                task.operations.compute_resistive_ct_edge_emf!(
                    b; reset_edges=true, recompute_face_flux=true,
                )
                @static if CT_DUAL_INTERNAL_ENERGY && !CT_RESISTIVE_INTERNAL_ENERGY_LEDGER &&
                           !CT_RESISTIVE_HODGE_COMPATIBLE
                    if b.rho_e_aux !== nothing
                        auxiliary_blocks = (
                            cld(b.Nx, nthreads[1]),
                            cld(b.Ny, nthreads[2]),
                            cld(b.Nz, nthreads[3]),
                        )
                        joule_rate = resistive_rkl2_joule_rate(task.workspace, bid)
                        cell_emf = resistive_cell_emf_workspace(task.workspace)
                        @gpu_launch threads=nthreads blocks=auxiliary_blocks ct_resistive_cell_joule_rate_kernel!(
                            joule_rate,
                            cell_emf.x,cell_emf.y,cell_emf.z,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        )
                    end
                end
                task.operations.finalize_local_ct_edge_emf!(bid, b;
                    metadata=structured_resistive_boundary_metadata(state, stage))
            end
            ct_sync_rank_sheets!(
                task.mesh.blocks, task.communication.block_comms, task.mesh.Block_Nprocs;
                sync_face_flux=false, sync_edges=true, face_bc=task.mesh.face_bc,
            )
            ct_sync_interface_sheets!(
                task.mesh.blocks, task.communication.ct_sync_plan;
                sync_face_flux=false, sync_edges=true,
            )
            ct_sync_junction_edges!(task.mesh.blocks, task.communication.ct_junction_plan)
            @static if CT_RESISTIVE_HODGE_COMPATIBLE
                prepare_structured_hodge_covectors!(task, :total)
            end

            for (bid, b) in task.mesh.blocks
                b.Bx_face === nothing && continue
                buffers = resistive_rkl2_buffers(task.workspace, bid)
                nb_ct = (
                    cld(b.Nx + 1, nthreads[1]),
                    cld(b.Ny + 1, nthreads[2]),
                    cld(b.Nz + 1, nthreads[3]),
                )
                nb_cell = (
                    cld(b.Nx, nthreads[1]),
                    cld(b.Ny, nthreads[2]),
                    cld(b.Nz, nthreads[3]),
                )
                task.operations.set_resistive_ct_face_energy!(b; additive=false)
                @static if CT_RESISTIVE_INTERNAL_ENERGY_LEDGER ||
                           (CT_DUAL_INTERNAL_ENERGY && CT_RESISTIVE_HODGE_COMPATIBLE)
                    joule_rate = resistive_rkl2_joule_rate(buffers)
                    magnetic = resistive_magnetic_state(b)
                    @gpu_launch threads=nthreads blocks=nb_cell ct_resistive_hodge_joule_rate_kernel!(
                        joule_rate,
                        magnetic.emf.x,magnetic.emf.y,magnetic.emf.z,b.x,b.y,b.z,
                        Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                    )
                end
                resistive_audit_before = nothing
                if task.diagnostics._ct_resistive_local_audit_enabled &&
                   task.diagnostics.ct_resistive_local_audit_cfg.block == bid &&
                   task.diagnostics.ct_resistive_local_audit_cfg.lcell != (0, 0, 0)
                    _cfg = task.diagnostics.ct_resistive_local_audit_cfg
                    _scratch = task.diagnostics.ct_resistive_local_audit_scratch[bid]
                    if length(task.mesh.blocks) > 1 ||
                       (@isdefined(CT_RESISTIVE_HODGE_COMPATIBLE) &&
                        CT_RESISTIVE_HODGE_COMPATIBLE)
                        _populate_resistive_cell_emf!(
                            task.workspace, b,
                            Bool(task.workspace.ct_background_split_enabled),
                        )
                    end
                    @static if CT_RESISTIVE_INTERNAL_ENERGY_LEDGER ||
                               (CT_DUAL_INTERNAL_ENERGY &&
                                CT_RESISTIVE_HODGE_COMPATIBLE)
                        _audit_joule_rate = resistive_rkl2_joule_rate(buffers)
                    else
                        _audit_joule_rate = nothing
                    end
                    _snap = ct_local_audit_snapshot!(
                        _scratch.snap, b, _cfg.lcell, _cfg.split_active,
                    )
                    _faceb = ct_local_audit_faceb!(
                        _scratch.faceb, b, _cfg.lcell, Int32(1),
                    )
                    _geom = ct_local_audit_face_geometry!(
                        _scratch.geom, b, _cfg.lcell,
                    )
                    _transport = ct_resistive_local_transport!(
                        _scratch.transport, b, _cfg.lcell,
                        task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz,
                        task.workspace.shared_cc_ex, task.workspace.shared_cc_ey, task.workspace.shared_cc_ez,
                        _audit_joule_rate,
                    )
                    _global_rates = ct_resistive_global_energy_rates!(
                        _scratch.global_rates, b,
                        task.workspace.shared_Fvx, task.workspace.shared_Fvy, task.workspace.shared_Fvz,
                        task.workspace.shared_cc_ex, task.workspace.shared_cc_ey, task.workspace.shared_cc_ez, nthreads;
                        hodge_joule_rate=_audit_joule_rate,
                    )
                    resistive_audit_before = (
                        snap=_snap, faceb=_faceb, geom=_geom,
                        transport=_transport, global_rates=_global_rates,
                    )
                end
                @static if CT_RESISTIVE_INTERNAL_ENERGY_LEDGER
                    if first_stage
                        @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6 &&
                                   !(@isdefined(isothermal_mhd) && isothermal_mhd)
                            ct_bootstrap_point6_internal_energy_averages!(
                                resistive_rkl2_internal_padded(buffers),b.Q,b.Vol,
                                b.Nx,b.Ny,b.Nz,FT(γ),
                            )
                            prepared_internal = resistive_rkl2_internal_padded(buffers)
                        else
                            prepared_internal = nothing
                        end
                        magnetic = resistive_magnetic_state(b)
                        energy = resistive_energy_state(b)
                        internal_ledger = resistive_rkl2_internal_ledger(buffers)
                        @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_internal_first_stage_kernel!(
                            energy.conserved,internal_ledger.current,internal_ledger.base,
                            internal_ledger.previous2,internal_ledger.first_value,
                            resistive_rkl2_joule_rate(buffers),
                            magnetic.current.x,magnetic.current.y,magnetic.current.z,
                            magnetic.background.x,magnetic.background.y,magnetic.background.z,
                            b.Areai,b.nxi,b.nyi,b.nzi,
                            b.Areaj,b.nxj,b.nyj,b.nzj,
                            b.Areak,b.nxk,b.nyk,b.nzk,
                            rhs_dt_coefficient,ct_cell_b_recovery,
                            prepared_internal,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                            energy.perturbation, magnetic.background_cell, energy.auxiliary,
                        )
                    else
                        internal_ledger = resistive_rkl2_internal_ledger(buffers)
                        @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_internal_stage_kernel!(
                            internal_ledger.current,internal_ledger.base,
                            internal_ledger.previous2,internal_ledger.first_value,
                            resistive_rkl2_joule_rate(buffers),rhs_dt_coefficient,
                            coefficient.mu,coefficient.nu,coefficient.base,
                            coefficient.gamma_ratio,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        )
                    end
                else
                    @static if CT_DUAL_INTERNAL_ENERGY
                        if b.rho_e_aux !== nothing
                            if first_stage
                                magnetic = resistive_magnetic_state(b)
                                energy = resistive_energy_state(b)
                                internal_ledger = resistive_rkl2_internal_ledger(buffers)
                                @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_internal_first_stage_kernel!(
                                    energy.conserved,internal_ledger.current,internal_ledger.base,
                                    internal_ledger.previous2,internal_ledger.first_value,
                                    resistive_rkl2_joule_rate(buffers),
                                    magnetic.current.x,magnetic.current.y,magnetic.current.z,
                                    magnetic.background.x,magnetic.background.y,magnetic.background.z,
                                    b.Areai,b.nxi,b.nyi,b.nzi,
                                    b.Areaj,b.nxj,b.nyj,b.nzj,
                                    b.Areak,b.nxk,b.nyk,b.nzk,
                                    rhs_dt_coefficient,ct_cell_b_recovery,energy.auxiliary,
                                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                                )
                            else
                                internal_ledger = resistive_rkl2_internal_ledger(buffers)
                                @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_internal_stage_kernel!(
                                    internal_ledger.current,internal_ledger.base,
                                    internal_ledger.previous2,internal_ledger.first_value,
                                    resistive_rkl2_joule_rate(buffers),rhs_dt_coefficient,
                                    coefficient.mu,coefficient.nu,coefficient.base,
                                    coefficient.gamma_ratio,
                                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                                )
                            end
                            energy = resistive_energy_state(b)
                            internal_ledger = resistive_rkl2_internal_ledger(buffers)
                            @gpu_launch threads=nthreads blocks=nb_cell ct_resistive_store_aux_kernel!(
                                energy.auxiliary,internal_ledger.current,
                                Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                            )
                        end
                    end
                    if first_stage
                        energy = resistive_energy_state(b)
                        face_flux = resistive_face_flux_workspace(task.workspace)
                        energy_history = resistive_rkl2_energy_history(buffers)
                        energy.perturbation !== nothing &&
                            energy_history.perturbation_base === nothing &&
                            throw(ArgumentError(
                                "split RKL2 energy requires a perturbation base buffer",
                            ))
                        @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_energy_first_stage_kernel!(
                            energy.conserved,energy.step_base,energy.perturbation,
                            energy_history.previous2,energy_history.first_increment,
                            face_flux.x,face_flux.y,face_flux.z,b.Vol,
                            rhs_dt_coefficient,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                            energy_history.perturbation_base,
                        )
                    else
                        energy = resistive_energy_state(b)
                        face_flux = resistive_face_flux_workspace(task.workspace)
                        energy_history = resistive_rkl2_energy_history(buffers)
                        energy.perturbation !== nothing &&
                            energy_history.perturbation_base === nothing &&
                            throw(ArgumentError(
                                "split RKL2 energy requires a perturbation base buffer",
                            ))
                        @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_energy_stage_kernel!(
                            energy.conserved,energy.step_base,energy.perturbation,
                            energy_history.previous2,energy_history.first_increment,
                            face_flux.x,face_flux.y,face_flux.z,b.Vol,
                            rhs_dt_coefficient,coefficient.mu,coefficient.nu,
                            coefficient.base,coefficient.gamma_ratio,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                            energy_history.perturbation_base,
                        )
                    end
                end
                @static if @isdefined(CT_RKL2_LEDGER_COMPATIBLE_WORK) && CT_RKL2_LEDGER_COMPATIBLE_WORK
                    magnetic = resistive_magnetic_state(b)
                    magnetic_history = resistive_rkl2_magnetic_history(buffers)
                    internal_ledger = resistive_rkl2_internal_ledger(buffers)
                    face_flux = resistive_face_flux_workspace(task.workspace)
                    @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_ledger_work_prepare_kernel!(
                        internal_ledger.current,internal_ledger.base,
                        internal_ledger.previous2,internal_ledger.first_value,
                        resistive_rkl2_joule_rate(buffers),b.U,
                        (face_flux.x,face_flux.y,face_flux.z),b.Vol,
                        (magnetic.current.x,magnetic.current.y,magnetic.current.z),
                        (magnetic.base.x,magnetic.base.y,magnetic.base.z),
                        (magnetic_history.previous2.x,magnetic_history.previous2.y,magnetic_history.previous2.z),
                        (magnetic_history.first_value.x,magnetic_history.first_value.y,magnetic_history.first_value.z),
                        (magnetic.background.x,magnetic.background.y,magnetic.background.z),
                        (b.Areai,b.nxi,b.nyi,b.nzi,b.Areaj,b.nxj,b.nyj,b.nzj,b.Areak,b.nxk,b.nyk,b.nzk),
                        rhs_dt_coefficient,
                        first_stage ? zero(FT) : coefficient.mu,
                        first_stage ? zero(FT) : coefficient.nu,
                        first_stage ? zero(FT) : coefficient.gamma_ratio,
                        first_stage,Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                    )
                end
                if first_stage
                    magnetic = resistive_magnetic_state(b)
                    magnetic_history = resistive_rkl2_magnetic_history(buffers)
                    @gpu_launch threads=nthreads blocks=nb_ct ct_rkl2_face_first_stage_kernel!(
                        magnetic.current.x, magnetic.current.y, magnetic.current.z,
                        magnetic.base.x, magnetic.base.y, magnetic.base.z,
                        magnetic_history.previous2.x, magnetic_history.previous2.y,
                        magnetic_history.previous2.z,
                        magnetic_history.first_value.x, magnetic_history.first_value.y, magnetic_history.first_value.z,
                        magnetic.emf.x, magnetic.emf.y, magnetic.emf.z,
                        rhs_dt_coefficient,
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                    )
                else
                    magnetic = resistive_magnetic_state(b)
                    magnetic_history = resistive_rkl2_magnetic_history(buffers)
                    @gpu_launch threads=nthreads blocks=nb_ct ct_rkl2_face_stage_kernel!(
                        magnetic.current.x, magnetic.current.y, magnetic.current.z,
                        magnetic.base.x, magnetic.base.y, magnetic.base.z,
                        magnetic_history.previous2.x, magnetic_history.previous2.y,
                        magnetic_history.previous2.z,
                        magnetic_history.first_value.x, magnetic_history.first_value.y, magnetic_history.first_value.z,
                        magnetic.emf.x, magnetic.emf.y, magnetic.emf.z,
                        rhs_dt_coefficient, coefficient.mu,
                        coefficient.nu, coefficient.base,
                        coefficient.gamma_ratio,
                        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
                    )
                end
                @static if CT_RESISTIVE_INTERNAL_ENERGY_LEDGER
                    magnetic = resistive_magnetic_state(b)
                    energy = resistive_energy_state(b)
                    internal_ledger = resistive_rkl2_internal_ledger(buffers)
                    @static if @isdefined(CT_RKL2_LEDGER_COMPATIBLE_WORK) && CT_RKL2_LEDGER_COMPATIBLE_WORK
                        magnetic_history = resistive_rkl2_magnetic_history(buffers)
                        @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_ledger_work_complete_kernel!(
                            internal_ledger.current,internal_ledger.first_value,
                            (magnetic.current.x,magnetic.current.y,magnetic.current.z),
                            (magnetic_history.previous2.x,magnetic_history.previous2.y,magnetic_history.previous2.z),
                            (magnetic.background.x,magnetic.background.y,magnetic.background.z),
                            (b.Areai,b.nxi,b.nyi,b.nzi,b.Areaj,b.nxj,b.nyj,b.nzj,b.Areak,b.nxk,b.nyk,b.nzk),
                            first_stage,Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        )
                    end
                    @gpu_launch threads=nthreads blocks=nb_cell ct_rkl2_recompose_total_energy_kernel!(
                        energy.conserved,internal_ledger.current,
                        magnetic.current.x,magnetic.current.y,magnetic.current.z,
                        magnetic.background.x,magnetic.background.y,magnetic.background.z,
                        b.Areai,b.nxi,b.nyi,b.nzi,
                        b.Areaj,b.nxj,b.nyj,b.nzj,
                        b.Areak,b.nxk,b.nyk,b.nzk,ct_cell_b_recovery,
                        Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        energy.perturbation,magnetic.background_cell,energy.auxiliary,
                    )
                    @static if ct_primitive_recovery == CT_PRIMITIVE_POINT6
                        internal_ledger = resistive_rkl2_internal_ledger(buffers)
                        @gpu_launch threads=nthreads blocks=nb_cell ct_point6_copy_internal_real_kernel!(
                            resistive_rkl2_internal_padded(buffers),internal_ledger.current,
                            Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                        )
                    end
                end
                if resistive_audit_before !== nothing
                    _cfg = task.diagnostics.ct_resistive_local_audit_cfg
                    _scratch = task.diagnostics.ct_resistive_local_audit_scratch[bid]
                    _after = ct_local_audit_snapshot!(
                        _scratch.snap, b, _cfg.lcell, _cfg.split_active,
                    )
                    _face_after = ct_local_audit_faceb!(
                        _scratch.faceb, b, _cfg.lcell, Int32(2),
                    )
                    _before = resistive_audit_before.snap
                    _transport = resistive_audit_before.transport
                    _invvol = _transport[10]
                    _energy_rate = _invvol * (
                        _transport[2] - _transport[1] +
                        _transport[4] - _transport[3] +
                        _transport[6] - _transport[5]
                    )
                    _joule_rate = _transport[11]
                    _lsq2_rate = ct_resistive_local_lsq2_rate(
                        resistive_audit_before.faceb,
                        resistive_audit_before.geom,
                        _invvol, _cfg.split_active,
                    )
                    _implied_eint_rate = _energy_rate -
                        _lsq2_rate.density_rate
                    _state_tuple(snap) = begin
                        @static if ct_cell_b_recovery == CT_CELL_B_POINT6
                            _internal_index = CT_LOCAL_SNAP_INT_P6
                            _magnetic_index = CT_LOCAL_SNAP_ME_P6
                        else
                            _internal_index = CT_LOCAL_SNAP_INT_LS
                            _magnetic_index = CT_LOCAL_SNAP_ME_LS
                        end
                        (
                            u5=snap[CT_LOCAL_SNAP_U5],
                            eint=snap[_internal_index],
                            me=snap[_magnetic_index],
                        )
                    end
                    _bstate = _state_tuple(_before)
                    _astate = _state_tuple(_after)
                    _history = get!(state, :_ct_resistive_audit_history) do
                        Dict{Int,Any}()
                    end
                    _block_history = get!(_history, bid) do
                        Dict{Symbol,Any}()
                    end
                    if first_stage
                        _expected = (
                            u5=_bstate.u5 + rhs_dt_coefficient*_energy_rate,
                            eint=_bstate.eint + rhs_dt_coefficient*_joule_rate,
                            me=_bstate.me + rhs_dt_coefficient*
                                (_energy_rate - _joule_rate),
                        )
                        _block_history[:base] = _bstate
                        _block_history[:first] = _astate
                        _block_history[:previous2] = _bstate
                    else
                        _base = _block_history[:base]
                        _first = _block_history[:first]
                        _previous2 = _block_history[:previous2]
                        _combine(current, previous2, base, first, rhs) =
                            ct_rkl2_combine(
                                current, previous2, base, first, rhs,
                                coefficient.mu, coefficient.nu,
                                coefficient.base, coefficient.gamma_ratio,
                            )
                        _expected = (
                            u5=_combine(
                                _bstate.u5, _previous2.u5, _base.u5,
                                _first.u5, rhs_dt_coefficient*_energy_rate,
                            ),
                            eint=_combine(
                                _bstate.eint, _previous2.eint, _base.eint,
                                _first.eint, rhs_dt_coefficient*_joule_rate,
                            ),
                            me=_combine(
                                _bstate.me, _previous2.me, _base.me,
                                _first.me, rhs_dt_coefficient*
                                    (_energy_rate - _joule_rate),
                            ),
                        )
                        _block_history[:previous2] = _bstate
                    end
                    if task.diagnostics.ct_resistive_local_audit_log !== nothing
                        _coeff = first_stage ?
                            (mu=NaN, nu=NaN, base=NaN, gamma_ratio=NaN) :
                            coefficient
                        _total_b_before = _before[CT_LOCAL_SNAP_BLS:CT_LOCAL_SNAP_BLS+2] .+
                            _before[CT_LOCAL_SNAP_B0:CT_LOCAL_SNAP_B0+2]
                        _total_b_after = _after[CT_LOCAL_SNAP_BLS:CT_LOCAL_SNAP_BLS+2] .+
                            _after[CT_LOCAL_SNAP_B0:CT_LOCAL_SNAP_B0+2]
                        println(task.diagnostics.ct_resistive_local_audit_log, join((
                            "step=$(step)", "half=$(split_half)", "stage=$(stage)",
                            "cell=$(_cfg.cell)", "rhs_dt=$(rhs_dt_coefficient)",
                            "mu=$(_coeff.mu)", "nu=$(_coeff.nu)",
                            "base_weight=$(_coeff.base)",
                            "gamma_ratio=$(_coeff.gamma_ratio)",
                            "energy_rate=$(_energy_rate)",
                            "joule_rate=$(_joule_rate)",
                            "lsq2_me_rate=$(_lsq2_rate.density_rate)",
                            "implied_eint_rate=$(_implied_eint_rate)",
                            "joule_gap=$(_implied_eint_rate-_joule_rate)",
                            "block_me_rate=$(resistive_audit_before.global_rates.magnetic)",
                            "block_joule_rate=$(resistive_audit_before.global_rates.joule)",
                            "block_energy_rate=$(resistive_audit_before.global_rates.energy)",
                            "block_hodge_gap=$(resistive_audit_before.global_rates.magnetic+resistive_audit_before.global_rates.joule)",
                            "u5_before=$(_bstate.u5)", "u5_after=$(_astate.u5)",
                            "u5_expected=$(_expected.u5)",
                            "u5_residual=$(_astate.u5-_expected.u5)",
                            "me_before=$(_bstate.me)", "me_after=$(_astate.me)",
                            "me_expected=$(_expected.me)",
                            "me_residual=$(_astate.me-_expected.me)",
                            "eint_before=$(_bstate.eint)",
                            "eint_after=$(_astate.eint)",
                            "eint_expected=$(_expected.eint)",
                            "eint_residual=$(_astate.eint-_expected.eint)",
                            "p_lsq2_after=$(_after[CT_LOCAL_SNAP_P_LS])",
                            "p_point6_after=$(_after[CT_LOCAL_SNAP_P_P6])",
                            "B_before=$(_total_b_before)",
                            "B_after=$(_total_b_after)",
                            "B_lsq=$(_lsq2_rate.magnetic)",
                            "dBdt_lsq=$(_lsq2_rate.magnetic_rate)",
                            "face_flux=$(_transport[1:6])",
                            "cell_emf=$(_transport[7:9])",
                            "cell_emf_valid=$(_audit_joule_rate === nothing)",
                            "joule_source=$(_transport[11])",
                            "face_b_before=$(resistive_audit_before.faceb[1:6])",
                            "face_b_after=$(_face_after[19:24])",
                        ), " "))
                        flush(task.diagnostics.ct_resistive_local_audit_log)
                    end
                end
            end
            reconcile_structured_resistive_rkl2_stage!(
                task, state, stage_abscissa, step, diagnostic_stage,
            )
        return nothing
    end

    # Provider-level resistive transaction.  The graph owns the physical-step
    # boundary and split-source reconciliation; stage callbacks own only one
    # numerical RKL2 substep.
    structured_resistive_task_callbacks = Dict{Symbol,Function}()
    structured_resistive_task_callbacks[:resistive_prepare] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            state = task.step
            state[:split_source_active] = false
            StructuredTaskDone
        end
    structured_resistive_task_callbacks[:resistive_stage] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            _structured_resistive_task_stage!(
                task, task.step, structured_task_stage(node),
            )
            StructuredTaskDone
        end
    structured_resistive_task_callbacks[:resistive_reconcile] =
        (ctx, rt, node) -> begin
            task = structured_task_execution(ctx)
            reconcile_structured_resistive_split_tail!(task, task.step)
            StructuredTaskDone
        end
    structured_resistive_task_callbacks[:resistive_positivity] =
        StructuredTaskNoop("each resistive substep checks positivity after face-B/Q reconciliation; outer state barrier")

    function initialize_structured_resistive_task_context!(stage_count::Integer)
        if run_state.structured_resistive_task_context !== nothing &&
           get(run_state.structured_resistive_task_context.runtime_options,
               :stage_count, 0) == stage_count
            return run_state.structured_resistive_task_context
        end
        context = _structured_case_local!(run_state, :structured_resistive_graph_build) do
            resistive_graph = build_structured_resistive_task_graph(
                stage_count=stage_count,
                callbacks=structured_resistive_task_callbacks,
            )
            StructuredTaskContext(
                resistive_graph;
                blocks=run_state.blocks,
                connectivity=run_state.connectivity,
                mpi_requests=run_state.block_comms,
                shared_scratch=(run_state.shared_Fx, run_state.shared_Fy, run_state.shared_Fz,
                                run_state.shared_Fvx, run_state.shared_Fvy, run_state.shared_Fvz),
                runtime_options=(equation_type=equation_type,
                                 ct_mode=run_state.structured_task_ct_active,
                                 stage_count=Int(stage_count)),
            )
        end
        run_state.structured_resistive_task_context = context
        resistive_graph = context.graph
        graph_min = MPI.Allreduce(
            resistive_graph.signature, MPI.MIN, MPI.COMM_WORLD,
        )
        graph_max = MPI.Allreduce(
            resistive_graph.signature, MPI.MAX, MPI.COMM_WORLD,
        )
        graph_min == graph_max || error(
            "structured resistive graph signature differs across MPI ranks: " *
            "min=$graph_min max=$graph_max",
        )
        run_state.world_rank == 0 && println(
            ">>> Structured resistive graph signature=$(resistive_graph.signature)",
        )
        return run_state.structured_resistive_task_context
    end

    run_state.run_structured_resistive_taskgraph_step! = function(
        tt_val::Integer, active_time_val, current_dt_val;
        phase::Symbol=:post,
        split_dt=nothing,
        split_start_time=nothing,
        split_half::Integer=2,
    )
        phase in (:pre, :post) || throw(ArgumentError(
            "resistive taskgraph phase must be :pre or :post",
        ))
        interval = structured_resistive_interval(
            active_time_val, current_dt_val;
            split_dt=split_dt, split_start_time=split_start_time,
        )
        plan = plan_structured_resistive_stages(
            run_state.mesh, interval.step_dt, interval.start_time, Int(tt_val);
            split_half=split_half,
            active_time=active_time_val, physical_dt=current_dt_val,
        )
        schedule = resistive_step_state(plan)
        initialize_structured_resistive_task_context!(
            schedule[:stage_count],
        )
        state = schedule
        state[:tt] = Int(tt_val)
        state[:active_time] = FT(plan.active_time_input)
        state[:current_dt] = FT(plan.physical_dt_input)
        state[:phase] = phase
        state[:split_source_active] = false
        context = run_state.structured_resistive_task_context
        execution = structured_callback_execution(run_state, state, Val(:resistive))
        run_state.structured_resistive_task_state[] = state
        try
            with_structured_task_execution!(context, execution) do
                begin_structured_task_stage!(
                    context,
                    StructuredTaskEpoch(Int(tt_val), 4, 0);
                    seed_resources=[:RK_COMMITTED_STATE],
                )
                run_structured_task_graph!(context.runtime)
            end
        finally
            run_state.structured_resistive_task_state[] = nothing
        end
        return state
    end
    return nothing
end
