module RelativisticRecoveryBenchmark

using StaticArrays, LinearAlgebra, Printf, Simflow
load_relativistic_solver_stack!(@__MODULE__)
include(joinpath(@__DIR__,"..","..","tests","reference","relativistic","RMHDRecoveryReference.jl"))
using .RelativisticHydro, .RMHDRecoveryReference

function run_scan(::Type{T}) where {T}
    records = []
    for problem in RMHDRecoveryReference.scan_cases(T)
        model = IdealMagnetofluid(GammaLawEOS(problem.gamma))
        conservative = RMHDRecoveryReference.conservative_reference(problem.primitive,problem.gamma)
        result = recover_primitive(model,conservative)
        pressure_error = abs(result.primitive[5]/problem.primitive[5]-1)
        density_error = abs(result.primitive[1]/problem.primitive[1]-1)
        velocity_error = norm(result.primitive[2:4]-problem.primitive[2:4])
        push!(records,(; problem,result,pressure_error,density_error,velocity_error))
    end
    return records
end

function main(arguments=ARGS)
    isempty(arguments) || arguments == ["--details"] || error("usage: run.jl [--details]")
    println("precision,cases,success,invalid,no_convergence,precision_loss,max_pressure_relative_error,max_roundtrip_error")
    scans = []
    for precision in (Float32,Float64)
        records = run_scan(precision)
        accepted = filter(record -> record.result.status == RecoverySuccess,records)
        counts = [count(record -> record.result.status == status,records)
            for status in (RecoverySuccess,RecoveryInvalidState,RecoveryNoConvergence,RecoveryPrecisionLoss)]
        maximum_pressure = isempty(accepted) ? NaN : maximum(record.pressure_error for record in accepted)
        maximum_roundtrip = isempty(accepted) ? NaN : maximum(record.result.roundtrip_error for record in accepted)
        @printf("%s,%d,%d,%d,%d,%d,%.10e,%.10e\n",string(precision),length(records),counts...,
            maximum_pressure,maximum_roundtrip)
        push!(scans,records)
    end
    if arguments == ["--details"]
        println("precision,gamma,W_target,p_over_rho,B2_over_rho,orientation,status,iterations,p_relative_error,rho_relative_error,velocity_absolute_error,pressure_roundoff,roundtrip_error")
        for records in scans, record in records
            problem,result = record.problem,record.result
            @printf("%s,%.8g,%.8g,%.8g,%.8g,%s,%s,%d,%.10e,%.10e,%.10e,%.10e,%.10e\n",
                string(eltype(result.primitive)),problem.gamma,problem.lorentz,problem.pressure_ratio,
                problem.magnetic_ratio,problem.orientation,string(result.status),result.iterations,
                record.pressure_error,record.density_error,record.velocity_error,
                result.pressure_roundoff,result.roundtrip_error)
        end
    end
    return scans
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && RelativisticRecoveryBenchmark.main()
