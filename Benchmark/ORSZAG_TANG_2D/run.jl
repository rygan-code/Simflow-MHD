# Native configured 2-D Orszag-Tang executable.
using Simflow, TOML

function build_orszag_tang_2d_case(arguments=String[]; environment=ENV)
    project_root = abspath(joinpath(@__DIR__, "..", ".."))
    document = Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root, "config", "cases", "orszag_tang_2d")))
    delete!(document, "modules")
    parameters = document["structured"]["parameters"]
    positional = filter(!=("--validate-only"), arguments)
    length(positional) <= 1 || throw(ArgumentError("usage: run.jl [nsteps] [--validate-only]"))
    isempty(positional) || (document["time"]["max_steps"] = parse(Int, only(positional)))
    truth(value) = lowercase(value) in ("1", "true", "yes", "on")
    scheme = lowercase(get(environment, "OT2D_CT_SCHEME", "weno7"))
    scheme in ("sg07", "weno7") || error("OT2D_CT_SCHEME must be sg07 or weno7")
    parameters["ct_emf_scheme"] = scheme == "weno7" ? 7 : 2
    edge_mode = lowercase(strip(get(environment, "OT2D_WENO7_EDGE_MODE", "hybrid")))
    edge_mode in ("hybrid", "all_sg07") || error("OT2D_WENO7_EDGE_MODE must be hybrid or all_sg07")
    parameters["ct_weno7_sg07_selective_only"] = edge_mode == "hybrid"
    parameters["initial_state_mode"] = lowercase(get(environment, "OT2D_INITIAL_STATE_MODE", "quadrature6"))
    characteristic = truth(get(
        environment, "OT2D_CHARACTERISTIC", scheme == "weno7" ? "true" : "false",
    ))
    parameters["reconstruction"] = characteristic ? "eigen" : "conservative"
    haskey(environment, "OT2D_MESH_DIR") && (document["mesh"]["path"] = abspath(environment["OT2D_MESH_DIR"]))
    fixed_dt = strip(get(environment, "OT2D_FIXED_DT", ""))
    parameters["adaptive_dt"] = isempty(fixed_dt)
    parameters["dt"] = isempty(fixed_dt) ? 0.001 : parse(Float64, fixed_dt)
    document["numerics"]["cfl"] = parse(Float64, get(environment, "OT_CFL", "0.3"))
    document["time"]["final_time"] = parse(Float64, get(environment, "OT_FINAL_TIME", "4.05"))
    haskey(environment, "OT2D_STATS_FILE") && (parameters["diagnostic_file"] = abspath(environment["OT2D_STATS_FILE"]))
    raw_times = strip.(split(get(environment, "OT2D_SNAPSHOT_TIMES", "0.5,1.0,2.0,3.0,4.0"), ','))
    parameters["snapshot_times"] = sort!(unique!(parse.(Float64, filter(!isempty, raw_times))))
    all(>=(0.0), parameters["snapshot_times"]) || error("OT2D_SNAPSHOT_TIMES must contain non-negative times")
    parameters["snapshot_checkpoints"] = truth(get(environment, "OT2D_SNAPSHOT_CHECKPOINTS", "false"))
    config = Simflow.case_config_from_document(document)
    return Simflow.validate_case_config(config)
end

function main(arguments=ARGS; environment=ENV)
    project_root = abspath(joinpath(@__DIR__, "..", ".."))
    config = build_orszag_tang_2d_case(arguments; environment)
    validate_only = "--validate-only" in arguments
    result = Simflow.run_case!(config; project_root, validate_only)
    println(validate_only ? "CASE_CONFIG_VALID name=$(config.name) backend=structured" :
        "CASE_COMPLETE name=$(config.name) steps=$(result.steps) time=$(result.time)")
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
