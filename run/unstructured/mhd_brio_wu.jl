const FT = Float64
const equation_type = :MHD
const Ncons = 9
const Nprim = 10
const gamma_gas = FT(2.0)
const var"γ" = gamma_gas
const Rg = one(FT)
const Pr = FT(0.72)
const Tw = zero(FT)
const viscous = false
const resistive = false
const cr_glm = FT(0.18)
const mesh_type = :unstructured

const PROJECT_ROOT = abspath(joinpath(@__DIR__, "..", ".."))
using Simflow
Simflow.load_unstructured_solver_stack!(Main)

function main()
    nx = length(ARGS) >= 1 ? parse(Int,ARGS[1]) : 200
    final_time = length(ARGS) >= 2 ? parse(FT,ARGS[2]) : FT(0.1)
    zero_gradient = Int(BC_ZERO_GRADIENT)
    block = gen_cartesian_unstruct(
        nx,1,1,zero(FT),one(FT),zero(FT),one(FT),zero(FT),one(FT),
        zero_gradient,zero_gradient,zero_gradient,
        zero_gradient,zero_gradient,zero_gradient,
    )
    result = run_solver_backend!(
        select_spatial_backend(mesh_type),
        block,"BrioWu",final_time,100000,FT(0.3),500,
        "PLT_UNSTRUCT_MHD",1,Int32(0),
    )
    conservative = Array(block.U)[1:block.ncell,:]
    primitive = Array(block.Q)[1:block.ncell,:]
    mass = sum(conservative[:,1])/nx
    energy = sum(conservative[:,5])/nx
    println("Brio-Wu GLM-MHD complete: steps=$(result.steps) " *
        "mass=$mass energy=$energy min_rho=$(minimum(primitive[:,1])) " *
        "min_p=$(minimum(primitive[:,5]))")
end

main()
