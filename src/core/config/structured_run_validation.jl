# Preserve the raw-entry API while sharing its rules with configured prepare.
if !@isdefined(ClassicAlgorithmValidation)
    Base.include(@__MODULE__,joinpath(@__DIR__,"classic_algorithm_validation.jl"))
end
function validate_structured_run_configuration(args...;kwargs...)
    return ClassicAlgorithmValidation.validate_structured_run(args...;kwargs...)
end
