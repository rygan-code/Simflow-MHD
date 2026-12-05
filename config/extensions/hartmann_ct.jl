# simflow-extension-loading: purelocal
# Physical acceptance diagnostics loaded into the native case runtime.
include(joinpath(@__DIR__, "..", "..", "Benchmark", "HARTMANN_CT", "hartmann_diagnostics.jl"))

function configured_case_diagnostics!(result)
    length(result.blocks) == 1 && MPI.Comm_size(MPI.COMM_WORLD) == 1 ||
        error("Hartmann CT diagnostic currently requires one block on one MPI rank")
    diagnostics = verify_hartmann_ct(first(values(result.blocks));
        output_dir=plot_directory, max_u_l2=hartmann_max_u_l2,
        max_b_l2=hartmann_max_b_l2, max_divb=hartmann_max_divb)
    @printf("HARTMANN_CT_COMPLETE steps=%d time=%.8e\n", result.steps, result.time)
    return diagnostics
end

function validate_configured_case!()
    NG >= 4 || error("resistive CT requires NG >= 4")
    Nblocks == 1 && MPI.Comm_size(MPI.COMM_WORLD) == 1 ||
        error("Hartmann CT diagnostic currently requires one block on one MPI rank")
    all(value -> isfinite(value) && value >= 0,
        (hartmann_max_u_l2, hartmann_max_b_l2, hartmann_max_divb)) ||
        error("Hartmann diagnostic thresholds must be finite and non-negative")
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
