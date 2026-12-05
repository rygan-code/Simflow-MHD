# Isolated fresh-initial-state cases; no existing run directory is reused.
include(joinpath(@__DIR__,"prepare_parallel.jl"))
function prepare_verification(args=ARGS)
    opts=Dict("cells"=>"64,24,24","blocks"=>"4","ranks"=>"auto","rotation"=>"true",
        "device"=>"cpu","time"=>"0.1920207074915779","dt"=>"0.001",
        "verification"=>"true","filter"=>"true","tag"=>"verification")
    for arg in args
        startswith(arg,"--")&&occursin('=',arg)||error("use --name=value")
        k,v=split(arg[3:end],'=';limit=2);haskey(opts,k)||error("unknown option $k")
        opts[k]=v
    end
    cells=parse.(Int,split(opts["cells"],','));length(cells)==3||error("three cell counts required")
    all(cells.>=8)&&iseven(cells[2])&&iseven(cells[3])||error("invalid cells")
    nb=parse(Int,opts["blocks"]);nb in (1,4)||error("blocks must be 1 or 4")
    ranks=opts["ranks"]=="auto" ? nb : parse(Int,opts["ranks"])
    ranks in (1,nb)||error("use one rank or one rank per block")
    target=parse(Float64,opts["time"]);dt=parse(Float64,opts["dt"])
    target>0&&dt>0||error("positive time and dt required")
    baseargs=["--r0=5","--tau-k=2","--rotation="*opts["rotation"],"--device="*opts["device"]]
    base_case=if nb==4
        prepare_parallel(baseargs)
    else
        cfg=main(vcat(baseargs,["--prepare-only"]))
        joinpath(dirname(cfg.mesh.path),"case")
    end
    dir=dirname(base_case);doc=Simflow.case_config_document(Simflow.load_case_directory(base_case))
    nr,nt,nf=cells; half=deg2rad(33.8)/2
    rr=exp.(range(log(5.),log(1005.),length=nr+1));rr[1]=5.;rr[end]=1005.
    th=range(pi/2-half,pi/2+half,length=nt+1);ph=range(pi/2-half,pi/2+half,length=nf+1)
    xyz=Array{Float64}(undef,3,nr+1,nt+1,nf+1)
    for k in 1:nf+1,j in 1:nt+1,i in 1:nr+1
        xyz[:,i,j,k].=(rr[i]*sin(th[j])*cos(ph[k]),rr[i]*sin(th[j])*sin(ph[k]),rr[i]*cos(th[j]))
    end
    function write_mesh(file,coords,dims)
        h5open(file,"w") do f
            f["NG"]=Int32(4)
            for (n,v) in zip(("Nx","Ny","Nz"),dims);f[n]=Int32(v);end
            f["coords"]=coords
        end
    end
    write_mesh(joinpath(dir,"spherical_mesh.h5"),xyz,cells)
    if nb==4
        mesh=doc["mesh"]["path"]
        for k in 0:1,j in 0:1
            bid=j+2k
            write_mesh(joinpath(mesh,"mesh_b$(bid).h5"),
                xyz[:,:,j*(nt÷2)+1:(j+1)*(nt÷2)+1,k*(nf÷2)+1:(k+1)*(nf÷2)+1],
                (nr,nt÷2,nf÷2))
        end
        h5open(joinpath(mesh,"block_connectivity.h5"),"r+") do f
            write(f["Nx_b"],fill(Int32(nr),4))
            write(f["Ny_b"],fill(Int32(nt÷2),4))
            write(f["Nz_b"],fill(Int32(nf÷2),4))
        end
    end
    options=TOML.parsefile(joinpath(dir,"options.toml"))
    options["cells"]=cells;options["target_time"]=target
    options["verification"]=parse(Bool,opts["verification"])
    options["verification_stride"]=10;options["diagnostic_stride"]=10
    options["verification_tag"]=opts["tag"]
    open(io->TOML.print(io,options),joinpath(dir,"options.toml"),"w")
    doc["name"]="moll_callback_verification_"*opts["tag"]
    doc["time"]["final_time"]=target
    doc["time"]["max_steps"]=ceil(Int,target/dt)+2
    doc["time"]["output_interval"]=1000000
    doc["numerics"]["cfl"]=0.1
    if ranks==1
        doc["parallel"]["enabled"]=false
        # Automatic ownership permits several complete blocks on one rank.
        doc["structured"]["rank_layout"]=Any[]
    end
    p=doc["structured"]["parameters"]
    p["adaptive_dt"]=false;p["dt"]=dt;p["chk_out"]=false
    p["interface_filter_enabled"]=parse(Bool,opts["filter"])
    p["ct_em_flux_capture"]=options["verification"]
    p["restart"]="none"
    case_dir=joinpath(dir,"verification_case")
    Simflow.save_case_directory(case_dir,doc;default_name=doc["name"])
    Simflow.validate_case_config(Simflow.load_case_config(case_dir))
    println("VERIFICATION_CONFIG=$case_dir")
    case_dir
end
abspath(PROGRAM_FILE)==(@__FILE__)&&prepare_verification()
