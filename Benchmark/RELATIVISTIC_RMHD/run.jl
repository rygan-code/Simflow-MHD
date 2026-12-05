module RelativisticMHDExperiment

using StaticArrays, LinearAlgebra, Printf, Simflow
load_relativistic_solver_stack!(@__MODULE__)
include(joinpath(@__DIR__,"..","..","tests","reference","relativistic","RMHDAlfvenWave.jl"))
using .RelativisticHydro

function run_alfven(cells;periods=1.)
    cells >= 8 || throw(ArgumentError("at least eight cells are required"))
    parameters = RMHDAlfvenWave.wave_parameters()
    model = IdealMagnetofluid(GammaLawEOS(parameters.gamma))
    dx = 1/cells
    final_time = periods/parameters.speed
    positions = [(cell-0.5)*dx for cell in 1:cells]
    initial = [conservative_to_primitive(model,
        RMHDAlfvenWave.conservative_average(parameters,position,0.,dx)) for position in positions]
    numerical = evolve_reference_1d(model,initial;dx,final_time,boundary=:periodic,
        spatial_order=2,time_integrator=:ssprk3)
    exact = [RMHDAlfvenWave.conservative_average(parameters,position,final_time,dx) for position in positions]
    error = sum(norm(numerical.conservative[cell][7:8]-exact[cell][7:8]) for cell in 1:cells)/cells
    conservation = numerical.final_integral-numerical.initial_integral-numerical.boundary_exchange
    return (; numerical,error,conservation,parameters)
end

function run_shock(cells;final_time=0.4)
    model = IdealMagnetofluid(GammaLawEOS(2.))
    initial = [cell <= cells÷2 ? SVector(1.,0.,0.,0.,1.,0.5,1.,0.) :
        SVector(0.125,0.,0.,0.,0.1,0.5,-1.,0.) for cell in 1:cells]
    return evolve_reference_1d(model,initial;dx=1/cells,final_time,
        spatial_order=2,time_integrator=:ssprk3)
end

function main(arguments=ARGS)
    resolutions = isempty(arguments) ? [40,80,160] : parse.(Int,arguments)
    println("cells,steps,rejected,alfven_B_L1,conservation_Linf")
    results = []
    for cells in resolutions
        result = run_alfven(cells)
        @printf("%d,%d,%d,%.10e,%.10e\n",cells,result.numerical.steps,
            result.numerical.rejected_steps,result.error,maximum(abs,result.conservation))
        push!(results,result)
    end
    return results
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && RelativisticMHDExperiment.main()
