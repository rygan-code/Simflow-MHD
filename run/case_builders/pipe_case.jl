using Simflow
using TOML
using HDF5

"""Load a complete pipe case document and apply explicit launcher options."""
function build_pipe_case(variant::Symbol; project_root, arguments=ARGS, environment=ENV)
    variants=(:pipe_baseline,:pipe_caseB,:pipe_caseC,:pipe_cebl_diffrot,:pipe_no_cebl)
    variant in variants || throw(ArgumentError("unknown pipe case $variant"))
    document=case_config_document(load_case_config(joinpath(project_root,"config","cases",string(variant))))
    options=Dict{String,String}()
    positional=String[]
    value_options=Set(("--mesh_dir","--cfl","--step_plt","--step_chk","--init_rpo",
        "--save_rpo","--run_time","--device","--restart"))
    index=1
    while index<=length(arguments)
        argument=arguments[index]
        if argument in ("--validate-only","--help","-h")
            index+=1
            continue
        elseif startswith(argument,"--")
            parts=split(argument,'=';limit=2)
            key=first(parts)
            key in value_options || throw(ArgumentError("unknown pipe option $key"))
            if length(parts)==2
                options[key]=parts[2]
            else
                index+=1
                index<=length(arguments) || throw(ArgumentError("$key requires a value"))
                options[key]=arguments[index]
            end
        else
            push!(positional,argument)
        end
        index+=1
    end
    length(positional)<=1 || throw(ArgumentError("expected at most one positional step count"))
    isempty(positional) || (document["time"]["max_steps"]=parse(Int,only(positional)))
    haskey(options,"--mesh_dir") && (document["mesh"]["path"]=options["--mesh_dir"])
    document["mesh"]["path"]=abspath(joinpath(project_root,document["mesh"]["path"]))
    mesh_file=joinpath(document["mesh"]["path"],"mesh_b0.h5")
    if isfile(mesh_file)
        document["structured"]["ghost_width"]=max(4,Int(h5read(mesh_file,"NG")))
    end
    haskey(options,"--cfl") && (document["numerics"]["cfl"]=parse(Float64,options["--cfl"]))
    haskey(options,"--step_plt") && (document["time"]["output_interval"]=parse(Int,options["--step_plt"]))
    parameters=document["structured"]["parameters"]
    haskey(options,"--step_chk") && (parameters["step_chk"]=parse(Int,options["--step_chk"]))
    haskey(options,"--restart") && (parameters["restart"]=options["--restart"])
    document["backend"]["device"]=lowercase(get(options,"--device",
        get(environment,"OPENCFD_DEVICE",document["backend"]["device"])))
    if haskey(environment,"OPENCFD_WRITE_OUTPUT")
        document["output"]["write"]=lowercase(environment["OPENCFD_WRITE_OUTPUT"])=="true"
    end
    rpo_keys=("--init_rpo","--save_rpo","--run_time")
    if any(key -> haskey(options,key),rpo_keys)
        all(key -> haskey(options,key),rpo_keys) || throw(ArgumentError(
            "RPO execution requires --init_rpo, --save_rpo and --run_time"))
        parameters["rpo_mode"]=true
        parameters["init_rpo_path"]=abspath(options["--init_rpo"])
        parameters["save_rpo_path"]=abspath(options["--save_rpo"])
        document["time"]["final_time"]=parse(Float64,options["--run_time"])
        document["time"]["max_steps"]=999999999
    end
    return Simflow.case_config_from_document(document)
end

function run_pipe_case(variant::Symbol;project_root,arguments=ARGS,environment=ENV)
    if any(argument -> argument in ("--help","-h"),arguments)
        println("Usage: $(variant).jl [nsteps] [--mesh_dir=PATH] [--cfl=FLOAT] " *
            "[--step_plt=N] [--step_chk=N] [--restart=STEP] [--device=cpu|cuda|rocm] [--validate-only]")
        println("RPO: --init_rpo=PREFIX --save_rpo=PREFIX --run_time=TIME")
        return nothing
    end
    config=build_pipe_case(variant;project_root=project_root,arguments=arguments,environment=environment)
    validate_only="--validate-only" in arguments
    if validate_only
        validated=Simflow.validate_case_config(config)
        println("PIPE_CONFIG_VALID name=$(validated.name) device=$(validated.backend.device)")
        return (validated=true,config=validated)
    end
    result=Simflow.run_case!(config;project_root=project_root,validate_only=false)
    println("PIPE_RUN_COMPLETE name=$(config.name) steps=$(result.steps) time=$(result.time)")
    return result
end
