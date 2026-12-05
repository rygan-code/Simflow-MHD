const BENCHMARK_CASE = (
    name="Sod",
    mesh="Benchmark/SOD/sod_mesh.h5",
    gamma=1.4,
    gas_constant=1.0,
    wall_temperature=0.0,
    periodic=(false, true, true),
    boundary_types=(11,11,2,2,2,2),
    cfl=0.1,
    final_time=0.2,
    max_steps=2000,
    output_interval=10,
    riemann_id=1,
    characteristic=true,
    write_output=false,
)
include(joinpath(@__DIR__, "_structured_single_block.jl"))
