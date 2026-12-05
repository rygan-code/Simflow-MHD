# Native C1 acceptance runner. Configuration and observers replace source rewriting.
using MPI, Simflow, TOML
module OT2DC1Base
include(joinpath(@__DIR__,"..","ORSZAG_TANG_2D","run.jl"))
end

function build_ot2d_c1_case(arguments=String[];environment=ENV)
    options=copy(environment)
    case_id=get(environment,"OT2D_CASE_ID","OT2D-C1-UNNAMED")
    directory=abspath(get(environment,"OT2D_CASE_DIR",joinpath(@__DIR__,"cases",case_id)))
    defaults=Dict("OT2D_MESH_DIR"=>joinpath(@__DIR__,"mesh","warped_N32"),
        "OT_CFL"=>"0.2","OT2D_SNAPSHOT_TIMES"=>"","OT2D_SNAPSHOT_CHECKPOINTS"=>"true")
    for (key,value) in defaults
        get!(options,key,value)
    end
    riemann=parse(Int,get(environment,"OT2D_RIEMANN_ID","4"))
    methods=Dict(1=>"rusanov",4=>"hlld",5=>"kep",6=>"hlle")
    haskey(methods,riemann) || throw(ArgumentError("unsupported OT2D_RIEMANN_ID=$riemann"))
    riemann != 4 && get!(options,"OT2D_CHARACTERISTIC","false")
    options["OT_FINAL_TIME"]=get(environment,"OT2D_FINAL_TIME","0.1")
    options["OT2D_STATS_FILE"]=joinpath(directory,"stats.dat")
    args=copy(arguments)
    all(==("--validate-only"),args) && push!(args,"100")
    document=Simflow.case_config_document(OT2DC1Base.build_orszag_tang_2d_case(args;environment=options))
    parameters=document["structured"]["parameters"]
    override=strip(get(environment,"OT2D_MAX_STEPS",""))
    isempty(override) || (document["time"]["max_steps"]=parse(Int,override))
    truth(value)=lowercase(value) in ("1","true","yes","on")
    parameters["interface_filter_enabled"]=truth(get(environment,"OT2D_INTERFACE_FILTER","true"))
    document["numerics"]["riemann"]=methods[riemann]
    env_doc=get!(document,"environment",Dict{String,Any}())
    env_doc["OT2D_DEBUG_INITIAL_FIELD"]=truth(get(environment,"OT2D_DEBUG_INITIAL_FIELD","false")) ? "true" : "false"
    env_doc["OT2D_DEBUG_INTERFACE_FLUX"]=truth(get(environment,"OT2D_DEBUG_INTERFACE_FLUX","false")) ? "true" : "false"
    for envkey in ("OT2D_DEBUG_STAGE_STEPS","OT2D_DEBUG_STAGE_RKS")
        steps=parse.(Int,filter(!isempty,strip.(split(get(environment,envkey,"1"),','))))
        env_doc[envkey]=join(steps,',')
    end
    parameters["checkpoint_dir"]=joinpath(directory,"CHK")
    document["output"]["directory"]=joinpath(directory,"PLT")
    push!(document["structured"]["extensions"],"config/extensions/orszag_tang_2d_c1.jl")
    return Simflow.validate_case_config(Simflow.case_config_from_document(document))
end

function main(arguments=ARGS;environment=ENV)
    config=build_ot2d_c1_case(arguments;environment)
    validate_only="--validate-only" in arguments
    if !validate_only
        MPI.Initialized() || MPI.Init()
        comm = MPI.COMM_WORLD
        directory=dirname(config.structured.parameters[:diagnostic_file])
        write_err = nothing
        if MPI.Comm_rank(comm) == 0
            try
                mkpath(directory)
                parameters=config.structured.parameters
                open(joinpath(directory,"manifest.txt"),"w") do io
                    for (key,value) in (
                        "case_id"=>get(environment,"OT2D_CASE_ID","OT2D-C1-UNNAMED"),
                        "mesh_dir"=>config.mesh.path,"case_dir"=>directory,
                        "final_time"=>config.time.final_time,"cfl"=>config.numerics.cfl,
                        "ct_scheme"=>get(environment,"OT2D_CT_SCHEME","weno7"),
                        "weno7_edge_mode"=>get(environment,"OT2D_WENO7_EDGE_MODE","hybrid"),
                        "initial_state_mode"=>parameters[:initial_state_mode],
                        "structured_scheduler"=>"taskgraph",
                        "snapshot_times"=>join(parameters[:snapshot_times],','),
                        "snapshot_checkpoints"=>parameters[:snapshot_checkpoints],
                        "fixed_dt"=>get(environment,"OT2D_FIXED_DT",""),
                        "ct_initial_face_flux"=>"orszag_tang_vector_potential",
                        "steps"=>config.time.max_steps,"max_steps_override"=>get(environment,"OT2D_MAX_STEPS",""),
                        "interface_filter_enabled"=>parameters[:interface_filter_enabled],
                        "riemann_id"=>get(environment,"OT2D_RIEMANN_ID","4"),
                        "host"=>get(environment,"HOSTNAME","unknown"),"julia_version"=>VERSION)
                        println(io,key,"=",value)
                    end
                end
                # Keep the effective input beside the benchmark's diagnostic artifacts.
                Simflow.write_effective_case_config(joinpath(directory,"manifest.toml"),config)
            catch err
                write_err = err
            end
        end
        err_flag = write_err === nothing ? 0 : 1
        any_failed = (MPI.Comm_size(comm) > 1 ? MPI.Allreduce(err_flag, +, comm) : err_flag) > 0
        if any_failed
            write_err !== nothing ? throw(write_err) : error("Rank-0 OT2D-C1 manifest write failed")
        end
        MPI.Barrier(comm)
    end
    return Simflow.run_case!(config;project_root=abspath(joinpath(@__DIR__,"..","..")),validate_only)
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
