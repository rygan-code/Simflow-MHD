# Native metric CT multiblock acceptance case; the solver owns MPI lifetime.
using Simflow
module MetricCTBase
include(joinpath(@__DIR__,"..","ORSZAG_TANG_3D","run.jl"))
end

function build_metric_ct_multiblock_case(arguments=String[];environment=ENV)
    options=copy(environment)
    merge!(options,Dict("OT3D_CT"=>"true","OT3D_STRICT_CT"=>"true",
        "OT3D_TEST_CASE"=>"MetricCTUniform","OT3D_MESH_DIR"=>joinpath(@__DIR__,"MESH")))
    for (key,value) in ("OT3D_PERIODIC"=>"true,false,true","OT3D_FINAL_TIME"=>"0.1",
        "OT3D_STATS_INTERVAL"=>"1","OT3D_STATS_FILE"=>joinpath(@__DIR__,"metric_stats.dat"))
        get!(options,key,value)
    end
    document=Simflow.case_config_document(MetricCTBase.build_orszag_tang_3d_case(arguments;environment=options))
    push!(document["structured"]["extensions"],"config/extensions/metric_ct_multiblock.jl")
    document["structured"]["parameters"]["metric_ct_interface_stats_file"]=abspath(get(environment,
        "METRIC_CT_INTERFACE_STATS_FILE",joinpath(@__DIR__,"interface_stats.dat")))
    return Simflow.validate_case_config(Simflow.case_config_from_document(document))
end

function main(arguments=ARGS;environment=ENV)
    config=build_metric_ct_multiblock_case(arguments;environment)
    return Simflow.run_case!(config;project_root=abspath(joinpath(@__DIR__,"..","..")),
        validate_only="--validate-only" in arguments)
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
