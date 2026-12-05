using Statistics

const FT = Float64
const equation_type = :compressible
const Ncons = 5
const Nprim = 6
const gamma_gas = FT(1.4)
const var"γ" = gamma_gas
const Rg = one(FT)
const Cp = gamma_gas/(gamma_gas-one(FT))
const Pr = FT(0.72)
const C_s = FT(0.2)
const T_s = one(FT)
const Tw = zero(FT)
const viscous = true
const mesh_type = :unstructured

const PROJECT_ROOT = abspath(joinpath(@__DIR__, "..", ".."))
using Simflow
Simflow.load_unstructured_solver_stack!(Main)

function main()
    ny = length(ARGS) >= 1 ? parse(Int,ARGS[1]) : 64
    final_time = length(ARGS) >= 2 ? parse(FT,ARGS[2]) : FT(0.05)
    zero_gradient = Int(BC_ZERO_GRADIENT)
    wall = Int(BC_ADIABATIC_WALL)
    block = gen_cartesian_unstruct(
        1,ny,1,zero(FT),one(FT),zero(FT),one(FT),zero(FT),one(FT),
        zero_gradient,zero_gradient,wall,wall,zero_gradient,zero_gradient,
    )
    amplitude = FT(1.0e-3)
    host_q = Array(block.Q)
    centers_y = Array(block.cell_cy)
    for cell in 1:block.ncell
        host_q[cell,:] .= (
            one(FT), amplitude*sin(FT(pi)*centers_y[cell]),
            zero(FT),zero(FT),one(FT),one(FT),
        )
    end
    copyto!(block.Q,host_q)
    unstruct_prim2c!(block)
    result = run_solver_backend!(
        select_spatial_backend(mesh_type),
        block,"ShearDiffusion",final_time,100000,FT(0.3),500,
        "PLT_UNSTRUCT_NS",1,Int32(1);
        initialize_state=false,
    )
    numerical = Array(block.Q)[1:block.ncell,2]
    viscosity = unstruct_viscosity(one(FT))
    exact = amplitude .* sin.(FT(pi).*centers_y[1:block.ncell]) .*
        exp(-viscosity*FT(pi)^2*final_time)
    relative_l2 = sqrt(mean((numerical-exact).^2))/amplitude
    println("Navier-Stokes shear diffusion complete: " *
        "cells=$ny steps=$(result.steps) relative_L2=$relative_l2")
end

main()
