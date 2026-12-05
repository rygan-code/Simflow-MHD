using Simflow, TOML, Dates, HDF5
const ROOT=abspath(joinpath(@__DIR__,"..",".."))
function main(args=ARGS; output_root=joinpath(@__DIR__,"outputs"))
    opts=Dict("profile"=>"check","device"=>"cpu","precision"=>"float64","r0"=>"unverified","tau-k"=>"unverified","rotation"=>"true")
    prepare=false
    for arg in args
        if arg=="--prepare-only"; prepare=true; continue; end
        startswith(arg,"--") && occursin('=',arg) || error("use --profile=check|paper --device=cpu|cuda|rocm --precision=float32|float64 --r0=VALUE --tau-k=VALUE --rotation=true|false [--prepare-only]")
        k,v=split(arg[3:end],'=';limit=2); haskey(opts,k)||error("unknown option $k"); opts[k]=v
    end
    opts["device"] in ("cpu","cuda","rocm") || error("invalid device")
    opts["precision"] in ("float32","float64") || error("invalid precision")
    opts["profile"] in ("check","paper") || error("invalid profile")
    # Never silently attribute a guessed field scale/cooling time to Moll 2009.
    any(opts[k]=="unverified" for k in ("r0","tau-k")) && error("Moll 2009 does not state R0 and tau_K numerically. Supply explicit --r0 and --tau-k for a documented provisional run.")
    r0=parse(Float64,opts["r0"]); tau=parse(Float64,opts["tau-k"])
    isfinite(r0)&&r0>=0&&isfinite(tau)&&tau>0 || error("R0>=0 and tau_K>0 required")
    opts["rotation"] in ("true","false")||error("invalid rotation")
    paper=opts["profile"]=="paper"; cells=paper ? [768,128,128] : [64,24,24]
    stop=paper ? 1055/sqrt(5/3) : 0.004
    out=joinpath(output_root, "$(opts["profile"])-rot$(opts["rotation"])-"*Dates.format(now(),"yyyymmdd-HHMMSS-sss")); mkpath(out)
    for f in ("extension.jl","boundary.jl","parallel_boundary.jl","backend_kernels.jl","verification.jl"); cp(joinpath(@__DIR__,f),joinpath(out,f)); end
    open(joinpath(out,"options.toml"),"w") do io
        TOML.print(io,Dict("rotating"=>opts["rotation"]=="true","target_time"=>stop,"r0"=>r0,"tau_k_paper"=>tau,
            "parameter_status"=>"R0 and tau_K are explicitly supplied, NOT verified Moll 2009 values", "cells"=>cells))
    end
    # Standard spherical chart; the jet axis is +y, theta=phi=pi/2.
    nr,nt,nf=cells; half=deg2rad(33.8)/2
    rr=exp.(range(log(5.),log(1005.),length=nr+1)); rr[1]=5.; rr[end]=1005.
    th=range(pi/2-half,pi/2+half,length=nt+1); ph=range(pi/2-half,pi/2+half,length=nf+1)
    xyz=Array{Float64}(undef,3,nr+1,nt+1,nf+1)
    for k in 1:nf+1,j in 1:nt+1,i in 1:nr+1
        xyz[:,i,j,k].=(rr[i]*sin(th[j])*cos(ph[k]),rr[i]*sin(th[j])*sin(ph[k]),rr[i]*cos(th[j]))
    end
    meshfile=joinpath(out,"spherical_mesh.h5")
    h5open(meshfile,"w") do f
        for (name,n) in zip(("Nx","Ny","Nz"),cells); f[name]=Int32(n); end
        f["NG"]=Int32(4); f["coords"]=xyz
    end
    open(joinpath(out,"mesh_audit.toml"),"w") do io
        TOML.print(io,Dict("r_min"=>rr[1],"r_max"=>rr[end],"angular_extent_deg"=>33.8,"cells"=>cells,
            "dr_first"=>rr[2]-rr[1],"dr_last"=>rr[end]-rr[end-1],"jet_axis"=>"+y",
            "radial_spacing"=>"logarithmic","angular_spacing"=>"uniform","resolution_matches_paper"=>paper))
    end
    doc=Dict{String,Any}("name"=>"moll2009_spherical_provisional","initializer"=>"Custom",
        "backend"=>Dict("mesh_type"=>"structured","device"=>opts["device"]),
        "mesh"=>Dict("kind"=>"hdf5","path"=>meshfile,"boundaries"=>Dict(f=>"zero_gradient" for f in ("xlo","xhi","ylo","yhi","zlo","zhi"))),
        "modules"=>Dict("enabled"=>["hydro","electromagnetics","diagnostics_monitors"]),
        "physics"=>Dict("equations"=>"MHD","gamma"=>5/3,"gas_constant"=>1.,"viscous"=>false,"resistive"=>false,"ct"=>true),
        "numerics"=>Dict("order"=>7,"riemann"=>"hlle","cfl"=>0.2,"density_floor"=>1e-14,"pressure_floor"=>1e-16),
        "time"=>Dict("final_time"=>stop,"max_steps"=>paper ? 100000000 : 4,"output_interval"=>paper ? 1000 : 4),
        "parallel"=>Dict("enabled"=>false,"partitioner"=>"manual"),
        "output"=>Dict("directory"=>joinpath(out,"PLT"),"write"=>true),
        "structured"=>Dict("precision"=>opts["precision"],"ghost_width"=>4,"periodic"=>[false,false,false],"rank_layout"=>[[1,1,1]],
            "extensions"=>[joinpath(out,"extension.jl")],"parameters"=>Dict("initial_state_mode"=>"legacy_point",
            "ct_characteristic_reconstruction"=>2,"ct_emf_scheme"=>2,"ct_first_order_flux_correction"=>true,
            "structured_face_quadrature"=>2,"adaptive_dt"=>paper,"dt"=>0.001,"debug_nan"=>true,
            "flow_forcing"=>false,"filtering"=>false,"diagnostic_file"=>joinpath(out,"diagnostics.csv"))))
    case_dir=joinpath(out,"case")
    Simflow.save_case_directory(case_dir,doc;default_name="moll2009_spherical_provisional")
    config=Simflow.load_case_config(case_dir)
    if prepare
        Simflow.validate_case_config(config); println("PREPARED=$case_dir"); return config
    end
    result=Simflow.run_case!(config;project_root=ROOT)
    result.time>=stop*(1-1e-10)||error("target not reached")
    write(joinpath(out,"completed.txt"),"time=$(result.time) steps=$(result.steps)\nThis is a numerical check, not paper reproduction acceptance.\n")
    println("MOLL_SPHERICAL_OUTPUT=$out")
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
