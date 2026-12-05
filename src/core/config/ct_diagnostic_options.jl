# Host-only diagnostic option parsing; no numerical state or device allocation.

# ─── Cell-config parsing ──────────────────────────────────────────────────────
# OPENCFD_CT_ENERGY_AUDIT_CELL must be exactly three comma-separated integers
# giving a 1-based BLOCK-GLOBAL real-cell coordinate (i,j,k). Any malformed
# value raises a loud error instead of being silently accepted.
function ct_audit_parse_cell(s::AbstractString)
    parts = split(s, ',')   # keep empties so "5,,14" and "5,14,5," are rejected
    if length(parts) != 3
        error(
            "OPENCFD_CT_ENERGY_AUDIT_CELL must be three comma-separated " *
            "integers (i,j,k), got: \"$(s)\"",
        )
    end
    values = try
        parse.(Int, strip.(parts))
    catch
        error(
            "OPENCFD_CT_ENERGY_AUDIT_CELL must be three comma-separated " *
            "integers (i,j,k), got: \"$(s)\"",
        )
    end
    return (values[1], values[2], values[3])
end

function ct_interface_trace_parse_cell(raw)
    parts = split(strip(String(raw)), ',')
    length(parts) == 3 || throw(ArgumentError(
        "interface_trace target cell must be three comma-separated integers, got '$raw'",
    ))
    values = map(parts) do part
        value = tryparse(Int, strip(part))
        value === nothing && throw(ArgumentError(
            "interface_trace target cell contains a non-integer component: '$raw'",
        ))
        value
    end
    all(>(0), values) || throw(ArgumentError(
        "interface_trace target cell coordinates must be positive, got '$raw'",
    ))
    return (values[1], values[2], values[3])
end

function ct_interface_trace_parse_selector(raw, name)
    value = tryparse(Int, strip(String(raw)))
    value === nothing && throw(ArgumentError(
        "$name must be an integer, got '$raw'",
    ))
    value >= -1 || throw(ArgumentError(
        "$name must be -1 or a non-negative integer, got '$raw'",
    ))
    return value
end

function ct_interface_trace_options()
    block = parse(Int, get(ENV, "OPENCFD_CT_INTERFACE_TRACE_BLOCK", "0"))
    block >= 0 || throw(ArgumentError(
        "OPENCFD_CT_INTERFACE_TRACE_BLOCK must be non-negative, got '$block'",
    ))
    cell = ct_interface_trace_parse_cell(get(ENV, 
        "OPENCFD_CT_INTERFACE_TRACE_CELL", "1,5,2",
    ))
    step = ct_interface_trace_parse_selector(
        get(ENV, "OPENCFD_CT_INTERFACE_TRACE_STEP", "192"),
        "OPENCFD_CT_INTERFACE_TRACE_STEP",
    )
    stage = ct_interface_trace_parse_selector(
        get(ENV, "OPENCFD_CT_INTERFACE_TRACE_STAGE", "1"),
        "OPENCFD_CT_INTERFACE_TRACE_STAGE",
    )
    interval = parse(Int, get(ENV, "OPENCFD_CT_INTERFACE_TRACE_INTERVAL", "1"))
    interval > 0 || throw(ArgumentError(
        "OPENCFD_CT_INTERFACE_TRACE_INTERVAL must be positive, got '$interval'",
    ))
    path = strip(get(ENV, "OPENCFD_CT_INTERFACE_TRACE_FILE", "ct_interface_trace_capture.dat"))
    isempty(path) && throw(ArgumentError(
        "OPENCFD_CT_INTERFACE_TRACE_FILE must not be empty",
    ))
    compact = lowercase(get(ENV, "OPENCFD_CT_INTERFACE_TRACE_COMPACT", "false")) in
        ("1", "true", "yes", "on")
    return (;block,cell,step,stage,interval,path,compact)
end

function ct_em_production_capture_options(;default_cell="1,10,1")
    enabled = CT_EM_PRODUCTION_CAPTURE_ENABLED
    block = parse(Int, get(ENV, "OPENCFD_CT_EM_CAPTURE_BLOCK", "0"))
    cell = ct_audit_parse_cell(get(ENV, "OPENCFD_CT_EM_CAPTURE_CELL", default_cell))
    path = get(ENV, "OPENCFD_CT_EM_CAPTURE_FILE", "ct_em_capture.dat")
    step = parse(Int, get(ENV, "OPENCFD_CT_EM_CAPTURE_STEP", "-1"))
    return (;enabled,block,cell,path,step)
end
const CT_DIAGNOSTIC_OPTIONS_LOADED = true
