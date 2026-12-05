using Simflow, TOML, Dates
const ROOT=abspath(joinpath(@__DIR__,"..",".."))
function main(args=ARGS)
    opts=Dict("model"=>"hel2","profile"=>"smoke","device"=>"cpu","amplitude"=>"0.01")
    validate=false
    for arg in args
        if arg=="--validate-only"
            validate=true; continue
        end
        startswith(arg,"--") && occursin('=',arg) || error("use --model=hel2|uni --profile=smoke|pilot|reference --device=cpu|cuda --amplitude=0|0.01 [--validate-only]")
        key,value=split(arg[3:end],'=';limit=2)
        haskey(opts,key) || error("unknown option: $key")
        opts[key]=value
    end
    opts["model"] in ("hel2","uni") || error("invalid model")
    opts["profile"] in ("smoke","pilot","reference") || error("invalid profile")
    amplitude=parse(Float64,opts["amplitude"])
    isfinite(amplitude) && 0<=amplitude<=0.01 || error("amplitude must be in [0,0.01]")
    profile=opts["profile"]
    cells,stop,steps=profile=="smoke" ? ([16,16,8],0.002,4) :
        profile=="pilot" ? ([64,64,32],0.2,10000) : ([200,200,100],15.,200000)
    stamp=Dates.format(now(),"yyyymmdd-HHMMSS-sss")
    out=joinpath(@__DIR__,"outputs","$(opts["model"])-$(profile)-a$(amplitude)-$stamp")
    mkpath(out)
    # Copy extension and immutable per-run options together, so parallel runs
    # cannot change one another's initialization or metadata.
    cp(joinpath(@__DIR__,"extension.jl"),joinpath(out,"extension.jl"))
    open(joinpath(out,"options.toml"),"w") do io
        TOML.print(io,Dict("helical"=>opts["model"]=="hel2","amplitude"=>amplitude,
            "diagnostic_interval"=>profile=="smoke" ? 1 : 100,"target_time"=>stop))
    end
    doc=Dict{String,Any}(
        "name"=>"agn_borse_$(opts["model"])","initializer"=>"Custom",
        "backend"=>Dict("mesh_type"=>"structured","device"=>opts["device"]),
        "mesh"=>Dict("kind"=>"cartesian","cells"=>cells,"lower"=>[-2.,-2.,0.],"upper"=>[2.,2.,2.],
            "boundaries"=>Dict("xlo"=>"zero_gradient","xhi"=>"zero_gradient","ylo"=>"zero_gradient","yhi"=>"zero_gradient","zlo"=>"periodic","zhi"=>"periodic")),
        "physics"=>Dict("equations"=>"MHD","gamma"=>5/3,"gas_constant"=>1.,"viscous"=>false,"resistive"=>false,"ct"=>true),
        "numerics"=>Dict("order"=>7,"riemann"=>"hlld","cfl"=>0.2,"density_floor"=>1e-10,"pressure_floor"=>1e-10),
        "time"=>Dict("final_time"=>stop,"max_steps"=>steps,"output_interval"=>profile=="smoke" ? 1 : 100),
        "parallel"=>Dict("enabled"=>false,"partitioner"=>"manual"),
        "output"=>Dict("directory"=>joinpath(out,"PLT"),"write"=>true),
        "structured"=>Dict("precision"=>"float64","ghost_width"=>4,"periodic"=>[false,false,true],"rank_layout"=>[[1,1,1]],
            "extensions"=>[joinpath(out,"extension.jl")],
            "parameters"=>Dict("initial_state_mode"=>"legacy_point","ct_characteristic_reconstruction"=>2,
                "ct_emf_scheme"=>2,"structured_face_quadrature"=>2,"adaptive_dt"=>profile!="smoke","dt"=>0.0005,
                "debug_nan"=>true,"flow_forcing"=>false,"filtering"=>false,"diagnostic_file"=>joinpath(out,"diagnostics.csv"))))
    open(joinpath(out,"requested_case.toml"),"w") do io; TOML.print(io,doc); end
    config=Simflow.case_config_from_document(doc)
    result=Simflow.run_case!(config;project_root=ROOT,validate_only=validate)
    if !validate
        result.time>=stop*(1-1e-10) || error("step limit reached before target time; inspect $out")
        open(joinpath(out,"completed.txt"),"w") do io
            println(io,"time=$(result.time) steps=$(result.steps) profile=$profile")
            println(io,"Completion is not equilibrium, convergence, or long-time stability acceptance.")
        end
    end
    println("AGN_OUTPUT=$out")
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
