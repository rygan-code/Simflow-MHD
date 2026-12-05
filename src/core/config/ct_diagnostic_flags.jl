# Compile-time observational flags, fixed when a configured runtime is loaded.
const _DIAG_FLAGS_MODULE_ACTIVE::Bool =
    !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE
const _DIAG_FLAGS_EM_ACTIVE::Bool =
    !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE

function _ct_diag_flag(sym::Symbol, env_key::AbstractString)
    (_DIAG_FLAGS_MODULE_ACTIVE && _DIAG_FLAGS_EM_ACTIVE) || return false
    val = isdefined(@__MODULE__, sym) ? getfield(@__MODULE__, sym) : nothing
    val isa Bool && return val
    return lowercase(strip(get(ENV, env_key, "false"))) in ("1", "true", "yes", "on")
end

if !@isdefined(CT_INTERFACE_TRACE_ENABLED)
    const CT_INTERFACE_TRACE_ENABLED::Bool =
        _ct_diag_flag(:ct_interface_trace, "OPENCFD_CT_INTERFACE_TRACE")
end
if !@isdefined(CT_POINT6_PRESSURE_AUDIT)
    const CT_POINT6_PRESSURE_AUDIT::Bool =
        _ct_diag_flag(:ct_point6_pressure_audit, "OPENCFD_CT_POINT6_PRESSURE_AUDIT")
end
if !@isdefined(CT_EM_PRODUCTION_CAPTURE_ENABLED)
    const CT_EM_PRODUCTION_CAPTURE_ENABLED::Bool =
        _ct_diag_flag(:ct_em_production_capture, "OPENCFD_CT_EM_PRODUCTION_CAPTURE")
end
if !@isdefined(CT_SOLVER_HODGE_CAPTURE)
    const CT_SOLVER_HODGE_CAPTURE::Bool = false
end
if !@isdefined(CT_HODGE_RIEMANN_PAIRING)
    const CT_HODGE_RIEMANN_PAIRING::Bool = false
end
const CT_DIAGNOSTIC_FLAGS_LOADED = true
