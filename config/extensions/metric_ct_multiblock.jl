# simflow-extension-loading: purelocal
# Additional interface acceptance observer in the isolated OT3D runtime.
include(joinpath(@__DIR__,"..","..","Benchmark","METRIC_CT_MULTIBLOCK","interface_diagnostics.jl"))

function configure_case_extensions!(builder)
    topology=(ctx)->begin
        MPI.Comm_size(MPI.COMM_WORLD)==2 || error("metric CT multiblock acceptance requires exactly 2 MPI ranks")
        println("[metric-ct-topology] rank=$(ctx.world_rank)")
        return nothing
    end
    Simflow.register_case_extension!(builder,:setup,:metric_topology,
        topology;contract=:purelocal)
    return nothing
end

function in_situ_post_process(tt::Integer,active_time,current_dt,blocks,world_rank,Block_Nprocs,block_comms)
    invoke(in_situ_post_process,Tuple{Any,Any,Any,Any,Any,Any,Any},
        tt,active_time,current_dt,blocks,world_rank,Block_Nprocs,block_comms)
    metric_ct_interface_post_process(tt,active_time,current_dt,blocks,world_rank,Block_Nprocs)
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :configure_case_extensions!, :purelocal)
