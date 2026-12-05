# Benchmark-local CPU runner for the MetricCT analytic carrier fixtures.
#
# This runner changes only the case document used by this process. The
# production solver and the existing metric-CT reference files are unchanged.

using Simflow, TOML

module MetricCTBase
include(joinpath(@__DIR__, "..", "ORSZAG_TANG_3D", "run.jl"))
end

function main(arguments=ARGS; environment=ENV)
    steps = isempty(arguments) ? 50 : parse(Int, only(arguments))
    case_dir = abspath(get(
        environment, "METRIC_CT_CASE_DIR",
        joinpath(@__DIR__, "cpu_fixture"),
    ))
    mkpath(case_dir)
    stats_path = joinpath(case_dir, "metric_ct_stats.dat")
    carrier_stats_path = joinpath(case_dir, "carrier_stats.dat")
    options = copy(environment)
    options["OT3D_CT"] = "true"
    options["OT3D_STRICT_CT"] = "true"
    options["OT3D_CHARACTERISTIC"] = "false"
    options["OT3D_STATS_INTERVAL"] = "1"
    options["OT3D_STATS_FILE"] = stats_path
    options["OT3D_FINAL_TIME"] = get(environment, "OT3D_FINAL_TIME", "0.1")
    options["OT3D_CFL"] = get(environment, "OT3D_CFL", "0.3")
    config = MetricCTBase.build_orszag_tang_3d_case(
        [string(steps)]; environment=options,
    )
    document = Simflow.case_config_document(config)
    document["backend"]["device"] = "cpu"
    document["output"]["directory"] = joinpath(case_dir, "PLT")
    parameters = document["structured"]["parameters"]
    parameters["diagnostic_file"] = stats_path
    parameters["diagnostic_interval"] = 1
    parameters["interface_filter_enabled"] = false
    config = Simflow.validate_case_config(
        Simflow.case_config_from_document(document),
    )
    ENV["OT3D_STATS_FILE"] = stats_path
    ENV["METRIC_CT_CARRIER_STATS_FILE"] = carrier_stats_path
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
