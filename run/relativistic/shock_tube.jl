using StaticArrays, Simflow
load_relativistic_solver_stack!(@__MODULE__)
using .RelativisticHydro

function main(arguments=ARGS)
    length(arguments) <= 4 || error("usage: shock_tube.jl [cells=200] [final_time=0.2] [order=1] [integrator]")
    cells = isempty(arguments) ? 200 : parse(Int, arguments[1])
    final_time = length(arguments) < 2 ? 0.2 : parse(Float64, arguments[2])
    cells >= 2 || error("cells must be at least two")
    spatial_order = length(arguments) < 3 ? 1 : tryparse(Int,arguments[3])
    spatial_order in (1,2) || error("order must be 1 or 2")
    time_integrator = length(arguments) < 4 ? (spatial_order == 1 ? :euler : :ssprk3) : Symbol(arguments[4])
    model = IdealHydro(GammaLawEOS(5/3))
    initial = [cell <= cells÷2 ? SVector(1.,0.,0.,0.,10.) :
        SVector(1.,0.,0.,0.,0.1) for cell in 1:cells]
    result = evolve_reference_1d(model, initial; dx=1/cells, final_time=final_time,
        spatial_order=spatial_order, time_integrator=time_integrator)
    residual = result.final_integral - result.initial_integral - result.boundary_exchange
    println("SRHD_REFERENCE_COMPLETE cells=$cells steps=$(result.steps) time=$(result.time)")
    println("rho_min=$(minimum(state -> state[1],result.primitive)) " *
        "pressure_min=$(minimum(state -> state[5],result.primitive)) " *
        "lorentz_max=$(maximum(state -> lorentz_factor(model,state),result.primitive))")
    println("conservation_residual=$residual")
    println("order=$spatial_order integrator=$time_integrator rejected_steps=$(result.rejected_steps)")
    return result
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
