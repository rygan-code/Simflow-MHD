import MPI
let bl_root = abspath(joinpath(@__DIR__, "..", ".."))
    bl_mesh_dir = joinpath(bl_root, "Benchmark", "BL", "bl_mesh")
    MPI.Initialized() || MPI.Init()
    need_gen = if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        !isfile(joinpath(bl_mesh_dir, "block_connectivity.h5")) ||
            !isfile(joinpath(bl_mesh_dir, "mesh_b0.h5"))
    else
        false
    end
    need_flag = MPI.Comm_size(MPI.COMM_WORLD) == 1 ?
        (need_gen ? Int32(1) : Int32(0)) :
        MPI.Bcast(Int32[need_gen ? 1 : 0], 0, MPI.COMM_WORLD)[1]
    if need_flag != 0
        gen_err = nothing
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            try
                gen_mod = Module(gensym(:BLMeshGen))
                Base.include(gen_mod, joinpath(bl_root, "Benchmark", "BL", "gen_bl_mesh.jl"))
                Base.invokelatest(gen_mod.generate_bl_mesh, bl_mesh_dir)
            catch err
                gen_err = err
            end
        end
        err_flag = gen_err === nothing ? 0 : 1
        failed = MPI.Comm_size(MPI.COMM_WORLD) == 1 ? err_flag : MPI.Allreduce(err_flag, +, MPI.COMM_WORLD)
        if failed != 0
            gen_err !== nothing ? throw(gen_err) : error("Rank-0 BL mesh generation failed")
        end
        MPI.Comm_size(MPI.COMM_WORLD) > 1 && MPI.Barrier(MPI.COMM_WORLD)
    end
end

const BENCHMARK_CASE = (
    name="FlatPlate",
    mesh="Benchmark/BL/bl_mesh",
    gamma=1.4,
    gas_constant=287.0,
    wall_temperature=300.0,
    mach=2.0,
    sutherland_temperature=110.4,
    sutherland_constant=0.002366 * (300.0 + 110.4) / (300.0^1.5),
    periodic=(false, false, true),
    boundary_types=(3,4,1,10,2,2),
    cfl=0.8,
    final_time=1.2,
    max_steps=12000,
    output_interval=100,
    viscous=true,
    viscous_order=6,
    riemann_id=1,
    characteristic=true,
    hybrid_phi1=0.0,
    write_output=false,
)
include(joinpath(@__DIR__, "_structured_single_block.jl"))
