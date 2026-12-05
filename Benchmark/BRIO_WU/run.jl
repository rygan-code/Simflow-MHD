# Native configured Brio-Wu executable.
using Simflow, TOML
function main(arguments=ARGS;environment=ENV)
    positional=filter(argument -> argument!="--validate-only",arguments)
    length(positional)<=1 || throw(ArgumentError("usage: run.jl [nsteps] [--validate-only]"))
    project_root=abspath(joinpath(@__DIR__,"..",".."))
    document=Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root,"config","cases","brio_wu")))
    delete!(document,"modules")
    isempty(positional) || (document["time"]["max_steps"]=parse(Int,only(positional)))
    document["backend"]["device"]=get(environment,"OPENCFD_DEVICE",document["backend"]["device"])
    haskey(environment,"OPENCFD_WRITE_OUTPUT") &&
        (document["output"]["write"]=lowercase(environment["OPENCFD_WRITE_OUTPUT"])=="true")
    config=Simflow.case_config_from_document(document)
    validate_only="--validate-only" in arguments
    result=Simflow.run_case!(config;project_root,validate_only)
    validate_only && println("CASE_CONFIG_VALID name=$(config.name) backend=structured")
    return result
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
