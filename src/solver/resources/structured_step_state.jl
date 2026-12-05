# FT-specific step-local numeric owners. Dynamic observations have a separate
# sidecar; Symbol access views the same typed storage. Shared Base methods are
# loaded with the package so old-world callers can inspect returned states.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
import .Simflow: StructuredStepState, StepObservations, step_observations,
    _STEP_FORCING_KEYS, _STEP_FOFC_KEYS, _STEP_INTERNAL_FIELDS, _STEP_RESERVED_KEYS,
    _step_numeric_keys, _step_key_index, _step_key_owner

Base.@kwdef mutable struct StepForcing
    forcex::Union{Nothing,FT} = nothing
    flowx::Union{Nothing,FT} = nothing
    cmf_f1_val::Union{Nothing,FT} = nothing
    deschamps_f1_val::Union{Nothing,FT} = nothing
    deschamps_flowx_val::Union{Nothing,FT} = nothing
    hit_u_mean::Union{Nothing,FT} = nothing
    hit_v_mean::Union{Nothing,FT} = nothing
    hit_w_mean::Union{Nothing,FT} = nothing
    hit_Bx_mean::Union{Nothing,FT} = nothing
    hit_By_mean::Union{Nothing,FT} = nothing
    hit_Bz_mean::Union{Nothing,FT} = nothing
end

Base.@kwdef mutable struct FOFCControl
    # Keep the existing three-stage host vectors and their in-place identity.
    fofc_next_iteration::Vector{Int} = zeros(Int, 3)
    fofc_last_iteration::Vector{Int} = zeros(Int, 3)
end

mutable struct RKStepState <: StructuredStepState
    tt::Union{Nothing,Int}
    active_time::Union{Nothing,FT}
    current_dt::Union{Nothing,FT}
    rk_stage::Union{Nothing,Int}
    split_source_active::Union{Nothing,Bool}
    forcing::StepForcing
    fofc::FOFCControl
    observations::StepObservations
    present::UInt64
end

mutable struct ImplicitStepState <: StructuredStepState
    tt::Union{Nothing,Int}
    active_time::Union{Nothing,FT}
    current_dt::Union{Nothing,FT}
    prepared::Union{Nothing,Bool}
    converged::Union{Nothing,Bool}
    inner_iterations::Union{Nothing,Int}
    implicit_start::Union{Nothing,Int}
    inner_iteration::Union{Nothing,Int}
    stop::Union{Nothing,Bool}
    last_update::Union{Nothing,Bool}
    implicit_time::Union{Nothing,FT}
    bdf2_active::Union{Nothing,Bool}
    bdf2_coefficients::Union{Nothing,NTuple{3,FT}}
    residual::Union{Nothing,FT}
    previous_residual::Union{Nothing,FT}
    best_residual::Union{Nothing,FT}
    # Existing per-block provider reports/references remain heterogeneous.
    # These are algorithm inputs/results, not dynamic diagnostic records.
    linear_results::Union{Nothing,Dict{Int,Any}}
    nonlinear_references::Union{Nothing,Dict{Int,Any}}
    forcing::StepForcing
    observations::StepObservations
    present::UInt64
end

const RKL2StageCoefficients = NamedTuple{
    (:stage, :mu, :nu, :base, :mu_tilde, :gamma_ratio, :abscissa),
    Tuple{Int,FT,FT,FT,FT,FT,FT}}
const RKL2ScheduleCoefficients = NamedTuple{
    (:stage_count, :w1, :mu_tilde1, :first_abscissa, :stages),
    Tuple{Int,FT,FT,FT,Vector{RKL2StageCoefficients}}}

mutable struct ResistiveStepState <: StructuredStepState
    tt::Union{Nothing,Int}
    active_time::Union{Nothing,FT}
    current_dt::Union{Nothing,FT}
    phase::Union{Nothing,Symbol}
    split_source_active::Union{Nothing,Bool}
    kind::Union{Nothing,Symbol}
    stage_count::Union{Nothing,Int}
    step_dt::Union{Nothing,FT}
    start_time::Union{Nothing,FT}
    split_half::Union{Nothing,Int}
    coefficients::Union{Nothing,RKL2ScheduleCoefficients}
    observations::StepObservations
    present::UInt64
end

mutable struct PostStepState <: StructuredStepState
    tt::Union{Nothing,Int}
    active_time::Union{Nothing,FT}
    current_dt::Union{Nothing,FT}
    # Result time t+dt. The outer accepted clock is committed after post.
    committed_time::Union{Nothing,FT}
    force_plot::Union{Nothing,Bool}
    observations::StepObservations
    present::UInt64
end

# Pair constructors preserve the old per-path seed and missing-key semantics.
for State in (:RKStepState, :ImplicitStepState, :ResistiveStepState, :PostStepState)
    @eval function $State(; kwargs...)
        defaults = map(fieldnames($State)) do key
            key === :forcing && return StepForcing()
            key === :fofc && return FOFCControl()
            key === :observations && return StepObservations()
            key === :present && return UInt64(0)
            return nothing
        end
        state = $State(defaults...)
        for (key, value) in kwargs
            key in _STEP_INTERNAL_FIELDS && throw(ArgumentError("internal step field $key is not a numeric constructor key"))
            state[key] = value
        end
        return state
    end
    @eval function $State(first::Pair{Symbol}, rest::Pair{Symbol}...)
        state = $State()
        for (key, value) in (first, rest...); state[key] = value; end
        return state
    end
end
