# Explicit policy for non-positive thermodynamic states.

if !@isdefined(FT)
    const FT = Float64
end
if !@isdefined(density_floor)
    const density_floor::FT = zero(FT)
end
if !@isdefined(pressure_floor)
    const pressure_floor::FT = zero(FT)
end
density_floor >= zero(FT) || throw(ArgumentError(
    "density_floor must be nonnegative",
))
pressure_floor >= zero(FT) || throw(ArgumentError(
    "pressure_floor must be nonnegative",
))
const POSITIVITY_POLICY_LOADED::Bool = true

@inline positivity_is_invalid(density, pressure) =
    !(isfinite(density) && isfinite(pressure) &&
      density > zero(density) && pressure > zero(pressure) &&
      density >= density_floor && pressure >= pressure_floor)

function reset_positivity_diagnostics!(repair_count)
    fill!(repair_count, Int32(0))
    return
end

@inline function _positivity_multi_rank_active(comm)
    return comm !== nothing &&
        isdefined(@__MODULE__, :MPI) &&
        isdefined(MPI, :Initialized) &&
        isdefined(MPI, :Comm_size) &&
        MPI.Initialized() &&
        MPI.Comm_size(comm) > 1
end

function positivity_abort_collective!(local_message::Union{Nothing,AbstractString};
                                      context::AbstractString, comm=nothing)
    if _positivity_multi_rank_active(comm)
        local_flag = local_message === nothing ? Int32(0) : Int32(1)
        global_failures = Int(MPI.Allreduce(local_flag, +, comm))
        if global_failures > 0
            message = local_message !== nothing ? local_message :
                "positivity violation on another MPI rank in $context (failing_ranks=$global_failures)"
            error(message)
        end
        return nothing
    end
    local_message === nothing || error(local_message)
    return nothing
end

function positivity_report_or_throw!(repair_count;
                                     context::AbstractString,
                                     comm=nothing,
                                     defer_throw::Bool=false)
    count = Int(only(Array(repair_count)))
    multi_rank = !defer_throw && _positivity_multi_rank_active(comm)
    if count == 0
        if multi_rank
            global_count = Int(MPI.Allreduce(Int64(0), +, comm))
            global_count > 0 && error(
                "positivity violation on another MPI rank in $context: total_cells=$global_count",
            )
        end
        return defer_throw ? (count=0, message=nothing) : (count=0,)
    end
    message = "positivity violation in $context: cells=$count"
    if defer_throw
        return (count=count, message=message)
    elseif multi_rank
        MPI.Allreduce(Int64(count), +, comm)
        error(message)
    else
        error(message)
    end
end
