# Run a circularly polarized Alfven wave on the warped single-block mesh.

module MetricCTBase
include(joinpath(@__DIR__, "..", "ORSZAG_TANG_3D", "run.jl"))
end

function metric_alfven_options(environment)
    options = copy(environment)
    options["OT3D_CT"] = "true"
    options["OT3D_STRICT_CT"] = "true"
    options["OT3D_CHARACTERISTIC"] = get(environment, "METRIC_CT_CHARACTERISTIC", "false")
    options["OT3D_TEST_CASE"] = "MetricCTAlfven"
    options["OT3D_MESH_DIR"] = get(environment, "METRIC_CT_MESH_DIR", joinpath(@__DIR__, "MESH_N16"))
    options["OT3D_STATS_FILE"] = get(environment, "METRIC_CT_STATS_FILE", joinpath(@__DIR__, "alfven_stats.dat"))
    options["OT3D_FINAL_TIME"] = get(environment, "METRIC_CT_FINAL_TIME", "0.1")
    options["OT3D_STATS_INTERVAL"] = "1"
    return options
end

build_metric_alfven_case(arguments=String[]; environment=ENV) =
    MetricCTBase.build_orszag_tang_3d_case(arguments; environment=metric_alfven_options(environment))

main(arguments=ARGS; environment=ENV) =
    MetricCTBase.main(arguments; environment=metric_alfven_options(environment))

abspath(PROGRAM_FILE) == (@__FILE__) && main()
