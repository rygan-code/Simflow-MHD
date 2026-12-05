module RelativisticRiemannBenchmark

using StaticArrays, LinearAlgebra, Printf, Simflow
load_relativistic_solver_stack!(@__MODULE__)
include(joinpath(@__DIR__,"..","..","tests","reference","relativistic","SRHDExactRiemann.jl"))
using .RelativisticHydro, .SRHDExactRiemann

function standard_problems()
    return (
        (name="mild_blast",left=SVector(10.,0.,0.,0.,40/3),right=SVector(1.,0.,0.,0.,1e-6),gamma=5/3,time=0.4),
        (name="strong_blast",left=SVector(1.,0.,0.,0.,1000.),right=SVector(1.,0.,0.,0.,0.01),gamma=5/3,time=0.4),
        (name="two_shocks",left=SVector(1.,0.5,0.,0.,0.1),right=SVector(1.,-0.5,0.,0.,0.1),gamma=5/3,time=0.4),
        (name="two_rarefactions",left=SVector(1.,-0.2,0.,0.,1.),right=SVector(1.,0.2,0.,0.,1.),gamma=5/3,time=0.4),
    )
end

function run_problem(problem,cells::Int)
    cells >= 20 && iseven(cells) || throw(ArgumentError("use an even cell count >= 20 to align initial discontinuity"))
    model = IdealHydro(GammaLawEOS(problem.gamma))
    exact = exact_riemann(problem.left,problem.right,problem.gamma)
    edges = collect(range(0.,1.;length=cells+1))
    initial = [cell <= cells÷2 ? problem.left : problem.right for cell in 1:cells]
    numerical = evolve_reference_1d(model,initial;dx=1/cells,final_time=problem.time,
        spatial_order=2,time_integrator=:ssprk3)
    reference = cell_averages(exact,edges,problem.time;origin=0.5)
    absolute_l1 = sum(abs.(numerical.conservative[cell]-reference[cell]) for cell in 1:cells)/cells
    norm_l1 = sum(abs.(state) for state in reference)/cells
    relative_l1 = SVector{5,Float64}(ntuple(component ->
        iszero(norm_l1[component]) ? absolute_l1[component] : absolute_l1[component]/norm_l1[component],5))
    conservation = numerical.final_integral-numerical.initial_integral-numerical.boundary_exchange
    return (; name=problem.name, cells, numerical, exact, reference, absolute_l1, relative_l1, conservation)
end

function main(arguments=ARGS)
    resolutions = isempty(arguments) ? [80,160,320] : parse.(Int,arguments)
    println("problem,cells,steps,rejected,D_L1,Sx_L1,tau_L1,D_relative_L1,conservation_Linf")
    results = Any[]
    for problem in standard_problems(), cells in resolutions
        result = run_problem(problem,cells)
        @printf("%s,%d,%d,%d,%.10e,%.10e,%.10e,%.10e,%.10e\n",
            problem.name,cells,result.numerical.steps,result.numerical.rejected_steps,
            result.absolute_l1[1],result.absolute_l1[2],result.absolute_l1[5],result.relative_l1[1],
            maximum(abs,result.conservation))
        push!(results,result)
    end
    return results
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && RelativisticRiemannBenchmark.main()
