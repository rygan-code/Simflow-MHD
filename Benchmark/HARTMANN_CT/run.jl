# Native configured Hartmann CT executable.
# julia --project=../.. run.jl [--validate-only]
using Simflow, TOML

function main(arguments=ARGS; environment=ENV)
    all(==("--validate-only"), arguments) || throw(ArgumentError(
        "usage: run.jl [--validate-only]"))
    project_root = abspath(joinpath(@__DIR__, "..", ".."))
    document = Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root, "config", "cases", "hartmann_ct")))
    delete!(document, "modules")
    parameters = document["structured"]["parameters"]
    # Environment compatibility is decoded once at the executable boundary.
    parameters["ct_resistive_integrator"] = lowercase(get(environment, "HARTMANN_CT_INTEGRATOR", "explicit"))
    parameters["dt"] = parse(Float64, get(environment, "HARTMANN_CT_DT", "0.001"))
    steps = parse(Int, get(environment, "HARTMANN_CT_STEPS", "5000"))
    document["time"]["max_steps"] = steps
    document["time"]["output_interval"] = steps
    parameters["step_chk"] = steps
    for (key, name, default) in (
        ("hartmann_max_u_l2", "HARTMANN_CT_MAX_U_L2", "0.08"),
        ("hartmann_max_b_l2", "HARTMANN_CT_MAX_B_L2", "0.15"),
        ("hartmann_max_divb", "HARTMANN_CT_MAX_DIVB", "1e-11"),
    )
        parameters[key] = parse(Float64, get(environment, name, default))
    end
    config = Simflow.case_config_from_document(document)
    validate_only = "--validate-only" in arguments
    result = Simflow.run_case!(config; project_root, validate_only)
    validate_only && println("CASE_CONFIG_VALID name=$(config.name) backend=structured")
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
