# Native configured MPI Sod shock tube; solver lifecycle owns MPI resources.
using Simflow, TOML

function build_euler_sod_mpi_case(arguments=String[])
    root=abspath(joinpath(@__DIR__,"..",".."))
    document=Simflow.case_config_document(Simflow.load_case_config(joinpath(root,"config","cases","unstructured_sod")))
    delete!(document,"modules")
    positional=filter(!=("--validate-only"),arguments)
    length(positional)<=1 || throw(ArgumentError("usage: euler_sod_mpi.jl [nsteps] [--validate-only]"))
    document["time"]["max_steps"]=isempty(positional) ? 5000 : parse(Int,only(positional))
    document["time"]["output_interval"]=500
    document["parallel"]=Dict("enabled"=>true,"partitioner"=>"metis","gpu_aware"=>false,
        "compute_imbalance"=>1.05,"memory_imbalance"=>1.05,"max_ghost_ratio"=>0.5)
    document["output"]["directory"]="PLT_UNSTRUCT_MPI"
    return Simflow.validate_case_config(Simflow.case_config_from_document(document))
end

function main(arguments=ARGS)
    config=build_euler_sod_mpi_case(arguments)
    return Simflow.run_case!(config;project_root=abspath(joinpath(@__DIR__,"..","..")),
        validate_only="--validate-only" in arguments)
end

abspath(PROGRAM_FILE)==(@__FILE__) && main()
