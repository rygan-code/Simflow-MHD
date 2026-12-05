# Benchmark-local CPU fixture runner for OTv carrier diagnostics.
#
# This runner changes only the case document used for this process. It does
# not modify the production solver or the shared baseline case TOML.

using Simflow, TOML

module OT2DBase
include(joinpath(@__DIR__, "run.jl"))
end

function main(arguments=ARGS; environment=ENV)
    steps = isempty(arguments) ? 161 : parse(Int, only(arguments))
    case_dir = abspath(get(
        environment, "OT2D_CASE_DIR", joinpath(@__DIR__, "cpu_fixture"),
    ))
    mkpath(case_dir)
    stats_path = joinpath(case_dir, "stats.dat")
    options = copy(environment)
    options["OT2D_SNAPSHOT_TIMES"] = ""
    options["OT2D_STATS_FILE"] = stats_path
    options["OT_FINAL_TIME"] = get(environment, "OT_FINAL_TIME", "1.0")
    options["OT_CFL"] = get(environment, "OT_CFL", "0.3")
    config = OT2DBase.build_orszag_tang_2d_case(
        [string(steps)]; environment=options,
    )
    document = Simflow.case_config_document(config)
    document["backend"]["device"] = "cpu"
    document["output"]["directory"] = joinpath(case_dir, "PLT")
    parameters = document["structured"]["parameters"]
    parameters["diagnostic_file"] = stats_path
    parameters["snapshot_times"] = Float64[]
    parameters["snapshot_checkpoints"] = false
    truth(value) = lowercase(value) in ("1", "true", "yes", "on")
    parameters["interface_filter_enabled"] = truth(get(
        environment, "OT2D_INTERFACE_FILTER", "false",
    ))
    config = Simflow.validate_case_config(
        Simflow.case_config_from_document(document),
    )
    Simflow.write_effective_case_config(
        joinpath(case_dir, "effective_case.toml"), config,
    )
    result = Simflow.run_case!(
        config; project_root=abspath(joinpath(@__DIR__, "..", "..")),
    )
    println(
        "CASE_COMPLETE name=$(config.name) steps=$(result.steps) " *
        "time=$(result.time)",
    )
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
