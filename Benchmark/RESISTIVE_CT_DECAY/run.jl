# Native configured resistive CT decay executable.
using Simflow, TOML
function main(arguments=ARGS;environment=ENV)
    all(==("--validate-only"),arguments) || throw(ArgumentError("usage: run.jl [--validate-only]"))
    project_root=abspath(joinpath(@__DIR__,"..",".."))
    document=Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root,"config","cases","resistive_ct_decay")))
    delete!(document,"modules")
    parameters=document["structured"]["parameters"]
    parameters["ct_resistive_integrator"]=lowercase(get(environment,"RESISTIVE_CT_DECAY_INTEGRATOR","explicit"))
    parameters["dt"]=parse(Float64,get(environment,"RESISTIVE_CT_DECAY_DT","0.00025"))
    steps=parse(Int,get(environment,"RESISTIVE_CT_DECAY_STEPS","400"))
    document["time"]["max_steps"]=steps
    document["time"]["output_interval"]=steps
    parameters["step_chk"]=steps
    document["backend"]["device"]=get(environment,"OPENCFD_DEVICE",document["backend"]["device"])
    for (key,name,default) in (
        ("decay_max_amplitude_relative","RESISTIVE_CT_DECAY_MAX_AMPLITUDE_REL","0.03"),
        ("decay_max_total_relative","RESISTIVE_CT_DECAY_MAX_TOTAL_REL","1e-10"),
        ("decay_max_heating_closure","RESISTIVE_CT_DECAY_MAX_HEATING_CLOSURE","0.03"),
        ("decay_max_divb","RESISTIVE_CT_DECAY_MAX_DIVB","1e-11"))
        parameters[key]=parse(Float64,get(environment,name,default))
    end
    config=Simflow.case_config_from_document(document)
    validate_only="--validate-only" in arguments
    result=Simflow.run_case!(config;project_root,validate_only)
    validate_only && println("CASE_CONFIG_VALID name=$(config.name) backend=structured")
    return result
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
