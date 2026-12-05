# Unified Fluent-style diagnostics & monitors aggregator (`diagnostics_monitors`).
#
# All 34 optional monitoring, time-averaging, entropy, runtime-check, CT audit,
# and flux-capture files under `src/diagnostics/` are orchestrated from this single
# module hub with compile-time `@static` elimination when
# `ENABLE_DIAGNOSTICS_MODULE == false` and per-feature config/ENV gating inside
# `config/modules/diagnostics_monitors.toml`.

const _DIAGNOSTICS_DIR = @__DIR__
const _DIAGNOSTICS_SRC_DIR = dirname(_DIAGNOSTICS_DIR)
const _DIAGNOSTICS_STATIC_ACTIVE =
    !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE

function _diagnostics_flag_enabled(sym::Symbol, env_key::AbstractString)
    _DIAGNOSTICS_STATIC_ACTIVE || return false
    val = isdefined(@__MODULE__, sym) ? getfield(@__MODULE__, sym) : nothing
    val isa Bool && return val
    return lowercase(strip(get(ENV, env_key, "false"))) in ("1", "true", "yes", "on")
end

if !@isdefined(_entropy_diagnostic_enabled)
    const _entropy_diagnostic_enabled::Bool =
        _diagnostics_flag_enabled(:entropy, "OPENCFD_ENTROPY_DIAGNOSTIC")
end

macro diagnostics_phase(phase_expr)
    phase_expr isa QuoteNode || throw(ArgumentError("@diagnostics_phase expects a symbol literal, got $phase_expr"))
    phase = phase_expr.value::Symbol
    if phase === :postprocessing
        return esc(quote
            @static if _DIAGNOSTICS_STATIC_ACTIVE
                include(joinpath(_DIAGNOSTICS_DIR, "flow", "structured_postprocessing.jl"))
            else
                include(joinpath(_DIAGNOSTICS_SRC_DIR, "io", "probes.jl"))
                checkerboard_diagnostic!(args...; kwargs...) = nothing
            end
        end)
    elseif phase === :em_early
        return esc(quote
            @static if _EM_STATIC_ACTIVE
                @static if _DIAGNOSTICS_STATIC_ACTIVE
                    include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_lowbeta_diagnostics.jl"))
                else
                    ct_lowbeta_diagnostic_snapshot(args...; kwargs...) = nothing
                    print_ct_lowbeta_diagnostics(args...; kwargs...) = nothing
                end
            end
        end)
    elseif phase === :em_validate_and_emit
        return esc(quote
            @static if _EM_STATIC_ACTIVE
                @static if _DIAGNOSTICS_STATIC_ACTIVE
                    include(joinpath(_DIAGNOSTICS_DIR, "ct", "capture", "ct_em_final_write_validate.jl"))
                    include(joinpath(_DIAGNOSTICS_DIR, "ct", "capture", "ct_diagnostic_config.jl"))
                    if @isdefined(CT_EM_PRODUCTION_CAPTURE_ENABLED) && CT_EM_PRODUCTION_CAPTURE_ENABLED
                        include(joinpath(_DIAGNOSTICS_DIR, "ct", "capture", "ct_em_production_emit.jl"))
                    end
                else
                    ct_em_validate_final_writes!(args...; kwargs...) = nothing
                end
            end
        end)
    elseif phase === :em_interface_trace
        return esc(quote
            @static if _EM_STATIC_ACTIVE && _DIAGNOSTICS_STATIC_ACTIVE
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "capture", "ct_interface_trace.jl"))
            end
        end)
    elseif phase === :em_audits
        return esc(quote
            @static if _EM_STATIC_ACTIVE && _DIAGNOSTICS_STATIC_ACTIVE
                @static if CT_SOLVER_HODGE_CAPTURE
                    include(joinpath(_DIAGNOSTICS_DIR, "ct", "reference", "ct_solver_hodge_face_power.jl"))
                end
                @static if CT_HODGE_RIEMANN_PAIRING
                    include(joinpath(_DIAGNOSTICS_DIR, "ct", "capture", "ct_hodge_riemann_pairing.jl"))
                end
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_energy_budget.jl"))
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_carrier_positivity_probe.jl"))
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_carrier_min_probe.jl"))
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_boundary_energy_budget.jl"))
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_local_energy_audit.jl"))
                include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_point6_pressure_audit.jl"))
            end
        end)
    elseif phase === :core_kernels
        return esc(quote
            @static if _DIAGNOSTICS_STATIC_ACTIVE
                include(joinpath(_DIAGNOSTICS_DIR, "checks", "nan_diagnostic.jl"))
                include(joinpath(_DIAGNOSTICS_DIR, "flow", "entropy_diagnostic.jl"))
            else
                _has_nan(_Q; kwargs...) = (false, Int64(0))
                macro check_nan(_args...)
                    return :(nothing)
                end
            end
        end)
    elseif phase === :ghost_init
        return esc(quote
            @static if _EM_STATIC_ACTIVE
                @static if _DIAGNOSTICS_STATIC_ACTIVE
                    include(joinpath(_DIAGNOSTICS_DIR, "checks", "structured_ghost_diagnostics.jl"))
                else
                    function initialize_structured_ghost_diagnostics!(run_state)
                        run_state._ct_should_report_fallback = (_::Integer) -> false
                        run_state._structured_ghost_stage_nan_report! = (_label, _bid, _b) -> nothing
                        return nothing
                    end
                end
            end
        end)
    elseif phase === :runtime_init
        return esc(quote
            @static if _EM_STATIC_ACTIVE
                @static if _DIAGNOSTICS_STATIC_ACTIVE
                    include(joinpath(_DIAGNOSTICS_DIR, "ct", "audits", "ct_carrier_face_diag.jl"))
                    include(joinpath(_DIAGNOSTICS_DIR, "flow", "structured_runtime_diagnostics.jl"))
                else
                    function initialize_structured_runtime_diagnostics!(run_state)
                        run_state.ct_interface_trace_cfg = nothing
                        run_state.ct_interface_trace_scratch = nothing
                        run_state.ct_interface_trace_capture_log = nothing
                        run_state.ct_interface_trace_inv_volume = NaN
                        run_state.ct_energy_budget_scratch = nothing
                        run_state.ct_energy_budget_log = nothing
                        run_state.ct_carrier_positivity_probe = nothing
                        run_state.ct_carrier_min_probe = Dict{Int,Any}()
                        run_state.ct_carrier_face_diag = Dict{Int,Any}()
                        run_state._split_energy_audit_enabled = false
                        run_state.split_energy_audit_log = nothing
                        run_state._ct_energy_audit_enabled = false
                        run_state.ct_energy_audit_scratch = nothing
                        run_state.ct_energy_audit_log = nothing
                        run_state.ct_energy_audit_cfg = nothing
                        run_state._ct_local_audit_enabled = false
                        run_state.ct_local_audit_scratch = nothing
                        run_state.ct_local_audit_log = nothing
                        run_state.ct_local_audit_cfg = nothing
                        run_state._ct_resistive_local_audit_enabled = false
                        run_state.ct_resistive_local_audit_scratch = nothing
                        run_state.ct_resistive_local_audit_log = nothing
                        run_state.ct_resistive_local_audit_cfg = nothing
                        run_state.ct_point6_pressure_audit_scratch = nothing
                        run_state.ct_point6_pressure_audit_log = nothing
                        run_state.ct_point6_pressure_audit_max_step = 0
                        run_state.ct_em_prod_cfg = (
                            enabled=false, block=-1, cell=(0, 0, 0),
                            lcell=(0, 0, 0), path="", step=-1,
                        )
                        run_state.ct_em_prod_log = nothing
                        run_state._ct_local_rusanov_enabled = false
                        return nothing
                    end
                end
            end
        end)
    elseif phase === :stage_audits
        return esc(quote
            @static if _EM_STATIC_ACTIVE
                @static if _DIAGNOSTICS_STATIC_ACTIVE
                    include(joinpath(_DIAGNOSTICS_DIR, "checks", "structured_stage_audits.jl"))
                else
                    ct_local_audit_replay_before_update!(args...; kwargs...) = nothing
                    function initialize_structured_stage_audits!(run_state)
                        run_state._ct_point6_pressure_audit_node! = (args...; kwargs...) -> nothing
                        run_state._ct_local_audit_seed! = (_state, _stage::Int) -> nothing
                        run_state._ct_local_audit_div! = (_state, _stage::Int, _bid::Int; kwargs...) -> nothing
                        run_state._ct_local_audit_split_correction! = (args...) -> nothing
                        run_state._ct_local_audit_faceb! = (args...) -> nothing
                        run_state._capture_solver_hodge_stage! = (args...) -> false
                        run_state._ct_local_audit_after_face_update! = (_state, _stage::Int) -> nothing
                        run_state._ct_local_audit_after_recovery! = (_state, _stage::Int) -> nothing
                        run_state._ct_local_audit_after_positivity! = (_state, _stage::Int) -> nothing
                        run_state._ct_local_audit_stage_close! = (args...) -> nothing
                        run_state._ct_fofc_anchor_diagnostic_enabled = false
                        run_state._ct_first_violation_locate! = (_state) -> nothing
                        return nothing
                    end
                end
            end
        end)
    elseif phase === :evolution_witness
        return esc(quote
            @static if _DIAGNOSTICS_STATIC_ACTIVE
                include(joinpath(_DIAGNOSTICS_DIR, "checks", "structured_evolution_witness.jl"))
            else
                function initialize_structured_evolution_witness!(run_state)
                    run_state.global_mass_audit_log = nothing
                    run_state._evolution_witness_path = ""
                    run_state._evolution_witness_enabled = false
                    run_state._evolution_witness_io = Ref{Any}(nothing)
                    run_state._evolution_witness_base = Dict{Int,Array{FT,4}}()
                    run_state.structured_post_task_callbacks[:post_maintenance] =
                        (ctx, rt, node) -> begin
                            state = run_state.structured_post_task_state[]
                            step = state[:tt]
                            step % 10000 == 0 && GC.gc(true)
                            step % 10000 != 0 && step % 2000 == 0 && GC.gc(false)
                            if run_state.world_rank == 0 && (step % 100 == 0 || step <= 20)
                                println(">>> taskgraph post-step complete: step=$step")
                                if get(state, :fringe_residual, -1.0) >= 0.0
                                    @printf("  Fringe inlet residual = %.4e\n", state[:fringe_residual])
                                end
                                flush(stdout)
                            end
                            StructuredTaskDone
                        end
                    return nothing
                end
            end
        end)
    else
        throw(ArgumentError("unknown @diagnostics_phase :$phase"))
    end
end
