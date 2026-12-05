# simflow-extension-loading: purelocal
include(joinpath(@__DIR__, "..", "..", "Benchmark", "RESISTIVE_CT_DECAY", "decay_diagnostics.jl"))

@inline function decay_vector_potential(x, y, z, time)
    wave_number = FT(2) * FT(pi) / Lx
    return SVector{3,FT}(zero(FT),
        decay_amplitude / wave_number * sin(wave_number*x),
        decay_amplitude / wave_number * cos(wave_number*x))
end

function in_situ_ct_initial_edge_integral_process(
    blocks, world_rank, Block_Nprocs, block_comms, metric_coordinates,
)
    for block in values(blocks)
        ct_initial_edge_line_integrals_from_vector_potential!(
            block, decay_vector_potential;
            coordinates=get(metric_coordinates, block.id, nothing),
            junction_fallback=(structured_metric_mode_setting() != STRUCTURED_METRIC_LOCAL_CHART))
    end
    return nothing
end

function configured_case_diagnostics!(result)
    length(result.blocks)==1 && MPI.Comm_size(MPI.COMM_WORLD)==1 ||
        error("resistive CT decay diagnostic requires one block on one MPI rank")
    metrics=verify_resistive_ct_decay(first(values(result.blocks)),result.time;
        output_dir=plot_directory,max_amplitude=decay_max_amplitude_relative,
        max_total=decay_max_total_relative,max_closure=decay_max_heating_closure,
        max_divb=decay_max_divb)
    @printf("RESISTIVE_CT_DECAY_COMPLETE steps=%d time=%.8e\n",result.steps,result.time)
    return metrics
end

function validate_configured_case!()
    NG>=4 || error("resistive CT requires NG >= 4")
    Nblocks==1 && MPI.Comm_size(MPI.COMM_WORLD)==1 ||
        error("resistive CT decay diagnostic requires one block on one MPI rank")
    all(value -> isfinite(value) && value>=0,
        (decay_max_amplitude_relative,decay_max_total_relative,decay_max_heating_closure,decay_max_divb)) ||
        error("resistive CT diagnostic thresholds must be finite and non-negative")
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_ct_initial_edge_integral_process, :purelocal)
