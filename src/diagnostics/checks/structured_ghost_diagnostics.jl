function initialize_structured_ghost_diagnostics!(run_state::StructuredSolverState)
    _structured_ghost_stage_nan_diag = lowercase(get(
        ENV, "OPENCFD_STRUCTURED_GHOST_STAGE_NAN_DIAG", "false",
    )) in ("1", "true", "yes", "on")
    _ct_fallback_report_interval_raw = get(
        ENV, "OPENCFD_CT_FALLBACK_REPORT_INTERVAL", "1",
    )
    _ct_fallback_report_interval = try
        parse(Int, strip(_ct_fallback_report_interval_raw))
    catch
        error(
            "OPENCFD_CT_FALLBACK_REPORT_INTERVAL must be a " *
            "non-negative integer, got: " *
            "$(repr(_ct_fallback_report_interval_raw))",
        )
    end
    _ct_fallback_report_interval >= 0 || error(
        "OPENCFD_CT_FALLBACK_REPORT_INTERVAL must be non-negative, got " *
        "$(_ct_fallback_report_interval)",
    )
    run_state._ct_should_report_fallback = (step::Integer) -> _ct_fallback_report_interval > 0 &&
        mod(step, _ct_fallback_report_interval) == 0

    run_state._structured_ghost_stage_nan_report! = function(label, bid, b)
        _structured_ghost_stage_nan_diag || return nothing
        gpu_sync()
        q_host = Array(b.Q)
        nan_indices = findall(isnan, q_host)
        nonfinite_indices = findall(value -> !isfinite(value), q_host)
        counts = ntuple(
            n -> count(index -> index[4] == n, nonfinite_indices),
            size(q_host, 4),
        )
        sample = Tuple(q_host[3,3,3,:])
        first_nonfinite = isempty(nonfinite_indices) ?
            nothing : first(nonfinite_indices)
        println(
            "STRUCTURED_GHOST_STAGE_NAN stage=$(label) rank=$(run_state.world_rank) " *
            "block=$(bid) first_nonfinite=$(first_nonfinite) nonfinite=" *
            "$(length(nonfinite_indices)) nan=$(length(nan_indices)) " *
            "by_component=$(counts) q_3_3_3=$(sample)",
        )
        flush(stdout)
        return nothing
    end
    return nothing
end
