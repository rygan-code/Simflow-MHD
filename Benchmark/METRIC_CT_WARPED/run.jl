# Run the warped single-block metric-CT uniform-state regression.

module MetricCTBase
include(joinpath(@__DIR__, "..", "ORSZAG_TANG_3D", "run.jl"))
end

function metric_uniform_options(environment)
    options = copy(environment)
    options["OT3D_CT"] = "true"
    options["OT3D_STRICT_CT"] = "true"
    options["OT3D_TEST_CASE"] = "MetricCTUniform"
    get!(options, "OT3D_MESH_DIR", joinpath(@__DIR__, "MESH"))
    get!(options, "OT3D_FINAL_TIME", "0.1")
    get!(options, "OT3D_STATS_INTERVAL", "1")
    return options
end

build_metric_uniform_case(arguments=String[]; environment=ENV) =
    MetricCTBase.build_orszag_tang_3d_case(arguments; environment=metric_uniform_options(environment))

main(arguments=ARGS; environment=ENV) =
    MetricCTBase.main(arguments; environment=metric_uniform_options(environment))

abspath(PROGRAM_FILE) == (@__FILE__) && main()
