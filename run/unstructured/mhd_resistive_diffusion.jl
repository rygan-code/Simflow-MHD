using Statistics

const FT=Float64
const equation_type=:MHD
const Ncons=9
const Nprim=10
const gamma_gas=FT(5)/FT(3)
const var"γ"=gamma_gas
const Rg=one(FT)
const Pr=FT(0.72)
const Tw=zero(FT)
const viscous=false
const resistive=true
const var"η_mhd"=length(ARGS)>=4 ? parse(FT,ARGS[4]) : FT(0.05)
const cr_glm=FT(0.18)
const ct_mode=length(ARGS)<3 || lowercase(ARGS[3])=="ct"
const mesh_type=:unstructured

const PROJECT_ROOT=abspath(joinpath(@__DIR__,"..",".."))
using Simflow
Simflow.load_unstructured_solver_stack!(Main)

function main()
    nx=length(ARGS)>=1 ? parse(Int,ARGS[1]) : 64
    final_time=length(ARGS)>=2 ? parse(FT,ARGS[2]) : FT(0.05)
    zero_gradient=Int(BC_ZERO_GRADIENT)
    block=gen_cartesian_unstruct(
        nx,1,1,zero(FT),one(FT),zero(FT),one(FT),zero(FT),one(FT),
        zero_gradient,zero_gradient,zero_gradient,
        zero_gradient,zero_gradient,zero_gradient)
    amplitude=FT(1.0e-4)
    host_q=Array(block.Q)
    centers=Array(block.cell_cx)
    for cell in 1:block.ncell
        host_q[cell,:].=(one(FT),zero(FT),zero(FT),zero(FT),one(FT),one(FT),
            zero(FT),amplitude*cos(FT(pi)*centers[cell]),zero(FT),zero(FT))
    end
    copyto!(block.Q,host_q)
    unstruct_prim2c!(block)
    result=run_solver_backend!(
        select_spatial_backend(mesh_type),block,"MagneticDiffusion",
        final_time,100000,FT(0.25),500,"PLT_UNSTRUCT_RESISTIVE",2,Int32(0);
        initialize_state=false)
    numerical=Array(block.Q)[1:block.ncell,8]
    exact=amplitude .* cos.(FT(pi).*centers[1:block.ncell]) .*
        exp(-η_mhd*FT(pi)^2*final_time)
    relative_l2=sqrt(mean((numerical-exact).^2))/amplitude
    divergence=ct_mode ? maximum(abs,unstruct_ct_divergence(block)) : NaN
    println("Resistive MHD complete: mode=$(ct_mode ? "CT" : "GLM") " *
        "cells=$nx steps=$(result.steps) relative_L2=$relative_l2 divB=$divergence")
end

main()
