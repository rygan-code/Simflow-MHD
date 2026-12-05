# Native configured 3-D Orszag-Tang executable, including metric-CT variants.
using Simflow, TOML

function build_orszag_tang_3d_case(arguments=String[]; environment=ENV)
    project_root = abspath(joinpath(@__DIR__, "..", ".."))
    document = Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root, "config", "cases", "orszag_tang_3d")))
    delete!(document, "modules")
    parameters = document["structured"]["parameters"]
    positional = filter(!=("--validate-only"), arguments)
    length(positional) <= 1 || throw(ArgumentError("usage: run.jl [nsteps] [--validate-only]"))
    isempty(positional) || (document["time"]["max_steps"] = parse(Int, only(positional)))
    truth(value) = lowercase(value) in ("1", "true", "yes", "on")
    ct = truth(get(environment, "OT3D_CT", "false"))
    document["physics"]["ct"] = ct
    strict_ct = ct && truth(get(environment, "OT3D_STRICT_CT", "true"))
    characteristic = ct && truth(get(environment, "OT3D_CHARACTERISTIC", "false"))
    document["numerics"]["riemann"] = ct ? "hlld" : "rusanov"
    parameters["reconstruction"] = characteristic ? "eigen" :
        (strict_ct ? "primitive" : "conservative")
    parameters["ct_positivity_diagnostics"] = strict_ct
    parameters["ct_first_order_flux_correction"] = strict_ct
    if haskey(environment, "OT3D_METRIC_CT_STATE")
        parts = strip.(split(environment["OT3D_METRIC_CT_STATE"], ','))
        length(parts) == 10 || error("OT3D_METRIC_CT_STATE must contain 10 comma-separated values")
        parameters["metric_ct_uniform_state"] = parse.(Float64, parts)
    end
    haskey(environment, "OT3D_MESH_DIR") && (document["mesh"]["path"] = abspath(environment["OT3D_MESH_DIR"]))
    if haskey(environment, "OT3D_PERIODIC")
        parts = strip.(split(environment["OT3D_PERIODIC"], ','))
        length(parts) == 3 || error("OT3D_PERIODIC must contain three comma-separated booleans")
        document["structured"]["periodic"] = truth.(parts)
    end
    document["initializer"] = get(environment, "OT3D_TEST_CASE", "OrszagTang3D")
    document["numerics"]["cfl"] = parse(Float64, get(environment, "OT3D_CFL", "0.3"))
    document["time"]["final_time"] = parse(Float64, get(environment, "OT3D_FINAL_TIME", "1.0"))
    haskey(environment, "OT3D_STATS_FILE") && (parameters["diagnostic_file"] = abspath(environment["OT3D_STATS_FILE"]))
    parameters["diagnostic_interval"] = parse(Int, get(environment, "OT3D_STATS_INTERVAL", "20"))
    config = Simflow.case_config_from_document(document)
    return Simflow.validate_case_config(config)
end

function main(arguments=ARGS; environment=ENV)
    project_root = abspath(joinpath(@__DIR__, "..", ".."))
    config = build_orszag_tang_3d_case(arguments; environment)
    validate_only = "--validate-only" in arguments
    result = Simflow.run_case!(config; project_root, validate_only)
    println(validate_only ? "CASE_CONFIG_VALID name=$(config.name) backend=structured" :
        "CASE_COMPLETE name=$(config.name) steps=$(result.steps) time=$(result.time)")
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
