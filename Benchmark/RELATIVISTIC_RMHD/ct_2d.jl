module RelativisticCTExperiment

using StaticArrays, LinearAlgebra, Printf
include(joinpath(@__DIR__,"run.jl"))
using .RelativisticMHDExperiment.RelativisticHydro
const RH = RelativisticMHDExperiment.RelativisticHydro
const Wave = RelativisticMHDExperiment.RMHDAlfvenWave

function alfven_fluxes(cells,time,parameters)
    dx = 1/cells
    potential = [-parameters.amplitude*parameters.field/(2pi*sqrt(2))*
        sinpi(2*((horizontal-1)*dx+(vertical-1)*dx-sqrt(2)*parameters.speed*time))
        for horizontal in 1:cells,vertical in 1:cells]
    return ct_fluxes_from_potential(potential;dx,dy=dx,
        mean_field=SVector(parameters.field/sqrt(2),parameters.field/sqrt(2)))
end

function initial_alfven(cells)
    cells >= 2 || throw(ArgumentError("at least two cells per axis are required"))
    parameters = Wave.wave_parameters()
    model = IdealMagnetofluid(GammaLawEOS(parameters.gamma))
    dx = 1/cells
    fluxes = alfven_fluxes(cells,0.,parameters)
    primitive = [begin
        phase = 2pi*((horizontal-0.5)*dx+(vertical-0.5)*dx)
        tangential = -parameters.speed*parameters.amplitude*cos(phase)
        vertical_velocity = -parameters.speed*parameters.amplitude*sin(phase)
        magnetic_x = (fluxes.x_flux[horizontal,vertical]+fluxes.x_flux[mod1(horizontal+1,cells),vertical])/(2dx)
        magnetic_y = (fluxes.y_flux[horizontal,vertical]+fluxes.y_flux[horizontal,mod1(vertical+1,cells)])/(2dx)
        SVector(parameters.density,-tangential/sqrt(2),tangential/sqrt(2),vertical_velocity,
            parameters.pressure,magnetic_x,magnetic_y,parameters.amplitude*parameters.field*sin(phase))
    end for horizontal in 1:cells,vertical in 1:cells]
    state = magnetic_ct_state(model,primitive;dx,dy=dx,fluxes...)
    return (; model,state,parameters)
end

function run_alfven(cells;final_time=0.15,spatial_order=2)
    problem = initial_alfven(cells)
    result = evolve_reference_2d(problem.model,problem.state;final_time,spatial_order)
    exact = alfven_fluxes(cells,final_time,problem.parameters)
    error = (sum(abs,result.state.x_flux-exact.x_flux)+sum(abs,result.state.y_flux-exact.y_flux))/cells
    return (; result,error)
end

function run_blast(cells;final_time=0.1,spatial_order=2)
    model = IdealMagnetofluid(GammaLawEOS(4/3))
    dx = 1/cells
    primitive = [SVector(1.,0.,0.,0.,
        hypot((horizontal-0.5)*dx-0.5,(vertical-0.5)*dx-0.5) < 0.15 ? 10. : 0.1,
        1/sqrt(2),1/sqrt(2),0.) for horizontal in 1:cells,vertical in 1:cells]
    state = magnetic_ct_state(model,primitive;dx,dy=dx,
        x_flux=fill(dx/sqrt(2),cells,cells),y_flux=fill(dx/sqrt(2),cells,cells))
    return evolve_reference_2d(model,state;final_time,spatial_order)
end

function main(arguments=ARGS)
    full_period = !isempty(arguments) && arguments[1] == "--period"
    grid_arguments = full_period ? arguments[2:end] : arguments
    resolutions = isempty(grid_arguments) ? [12,24,48] : parse.(Int,grid_arguments)
    final_time = full_period ? inv(sqrt(2.)*Wave.wave_parameters().speed) : 0.15
    println("cells_per_axis,final_time,steps,rejected,face_B_L1,divergence_drift,conservation_Linf")
    results = []
    for cells in resolutions
        record = run_alfven(cells;final_time)
        result = record.result
        @printf("%d,%.10e,%d,%d,%.10e,%.10e,%.10e\n",cells,result.time,result.steps,result.rejected_steps,
            record.error,result.divergence_drift,maximum(abs,result.final_integral-result.initial_integral))
        push!(results,record)
    end
    return results
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && RelativisticCTExperiment.main()
