# Run ONCE, before mpiexec; simulation ranks consume the same immutable TOML.
include(joinpath(@__DIR__,"run.jl"))
include(joinpath(ROOT,"src","mesh","topology","structured_interface_transform.jl"))
include(joinpath(ROOT,"Utils","structured_connectivity_metadata.jl"))
function prepare_parallel(args=ARGS)
    cfg=main(vcat(args,["--prepare-only"]))
    dir=dirname(cfg.mesh.path)
    doc=Simflow.case_config_document(Simflow.load_case_directory(joinpath(dir,"case")))
    xyz=h5read(cfg.mesh.path,"coords")
    nx,ny,nz=size(xyz,2)-1,size(xyz,3)-1,size(xyz,4)-1
    iseven(ny)&&iseven(nz)||error("angular cell counts must be even")
    mesh=joinpath(dir,"MESH"); mkpath(mesh)
    for k in 0:1,j in 0:1
        bid=j+2k
        h5open(joinpath(mesh,"mesh_b$(bid).h5"),"w") do f
            f["NG"]=Int32(4); f["Nx"]=Int32(nx)
            f["Ny"]=Int32(ny÷2); f["Nz"]=Int32(nz÷2)
            f["coords"]=xyz[:,:,j*(ny÷2)+1:(j+1)*(ny÷2)+1,k*(nz÷2)+1:(k+1)*(nz÷2)+1]
        end
    end
    rows=Vector{Vector{Int32}}()
    bc=fill(Int32(11),4,6)
    for (a,fa,b,fb) in ((0,4,1,3),(2,4,3,3),(0,6,2,5),(1,6,3,5))
        push!(rows,Int32[a,fa,b,fb],Int32[b,fb,a,fa])
        bc[a+1,fa]=0;bc[b+1,fb]=0
    end
    conn=reduce(vcat,permutedims.(rows)); rev=zeros(Int32,size(conn,1))
    h5open(joinpath(mesh,"block_connectivity.h5"),"w") do f
        f["Nblocks"]=Int32(4);f["Nx_b"]=fill(Int32(nx),4)
        f["Ny_b"]=fill(Int32(ny÷2),4);f["Nz_b"]=fill(Int32(nz÷2),4)
        f["connectivity"]=conn;f["reverse_tan"]=rev;f["flip_normal"]=rev
        f["axis_map"]=structured_connectivity_axis_map(conn,rev)
        f["face_bc"]=bc
    end
    doc["mesh"]["path"]=mesh
    doc["parallel"]["enabled"]=true
    doc["parallel"]["gpu_aware"]=false
    doc["structured"]["rank_layout"]=[[1,1,1] for _ in 1:4]
    doc["numerics"]["cfl"]=0.1
    p=doc["structured"]["parameters"]
    p["debug_sync"]=true;p["chk_out"]=true;p["step_chk"]=100
    p["checkpoint_dir"]=joinpath(dir,"CHK")
    case_dir=joinpath(dir,"parallel_case")
    Simflow.save_case_directory(case_dir,doc;default_name="moll2009_spherical_provisional")
    Simflow.validate_case_config(Simflow.load_case_config(case_dir))
    println("PARALLEL_CONFIG=$case_dir")
    return case_dir
end
abspath(PROGRAM_FILE)==(@__FILE__) && prepare_parallel()
