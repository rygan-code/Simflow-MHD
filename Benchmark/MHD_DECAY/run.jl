# Native configured MHDdecay executable.
# julia --project=../.. run.jl [nsteps] [--validate-only]
using Simflow, TOML

function main(arguments=ARGS)
    project_root = abspath(joinpath(@__DIR__, "..", ".."))
    document = Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root, "config", "cases", "mhd_decay")))
    delete!(document, "modules")
    positional = filter(!=("--validate-only"), arguments)
    length(positional) <= 1 || throw(ArgumentError("usage: run.jl [nsteps] [--validate-only]"))
    isempty(positional) || (document["time"]["max_steps"] = parse(Int, only(positional)))
    config = Simflow.case_config_from_document(document)
    validate_only = "--validate-only" in arguments
    result = Simflow.run_case!(config; project_root, validate_only)
    println(validate_only ? "CASE_CONFIG_VALID name=$(config.name) backend=structured" :
        "CASE_COMPLETE name=$(config.name) steps=$(result.steps) time=$(result.time)")
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
