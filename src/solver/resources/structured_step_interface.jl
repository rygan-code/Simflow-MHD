# Load with the Simflow package, before a case module creates its FT-specific
# concrete states. Old-world callers can use a returned step's Symbol view;
# case loading does not add methods to Base's dictionary/property interfaces.
abstract type StructuredStepState <: AbstractDict{Symbol,Any} end

# Only observation/extension records belong here. Public writes cannot shadow
# a current numeric key; the internal data field is not a mutation API.
struct StepObservations <: AbstractDict{Symbol,Any}
    data::Dict{Symbol,Any}
end
StepObservations() = StepObservations(Dict{Symbol,Any}())

# The current numeric contract is independent of FT and of a dynamic case's
# concrete type. Field introspection below retains each path's key ordering.
const _STEP_FORCING_KEYS = (
    :forcex, :flowx, :cmf_f1_val, :deschamps_f1_val, :deschamps_flowx_val,
    :hit_u_mean, :hit_v_mean, :hit_w_mean, :hit_Bx_mean, :hit_By_mean, :hit_Bz_mean)
const _STEP_FOFC_KEYS = (:fofc_next_iteration, :fofc_last_iteration)
const _STEP_INTERNAL_FIELDS = (:forcing, :fofc, :observations, :present)
const _STEP_RESERVED_KEYS = (
    :tt, :active_time, :current_dt, :rk_stage, :split_source_active,
    :prepared, :converged, :inner_iterations, :implicit_start, :inner_iteration,
    :stop, :last_update, :implicit_time, :bdf2_active, :bdf2_coefficients,
    :residual, :previous_residual, :best_residual, :linear_results,
    :nonlinear_references, :phase, :kind, :stage_count,
    :step_dt, :start_time, :split_half, :coefficients, :committed_time, :force_plot,
    _STEP_FORCING_KEYS..., _STEP_FOFC_KEYS...)

function _step_numeric_keys(::Type{S}) where {S<:StructuredStepState}
    direct = filter(key -> !(key in _STEP_INTERNAL_FIELDS), fieldnames(S))
    return (direct..., (hasfield(S, :forcing) ? _STEP_FORCING_KEYS : ())...,
            (hasfield(S, :fofc) ? _STEP_FOFC_KEYS : ())...)
end
@inline function _step_key_index(state::StructuredStepState, key::Symbol)
    return findfirst(==(key), _step_numeric_keys(typeof(state)))
end
@inline function _step_key_owner(state::StructuredStepState, key::Symbol)
    key in _STEP_FORCING_KEYS && hasfield(typeof(state), :forcing) &&
        return getfield(state, :forcing)
    key in _STEP_FOFC_KEYS && hasfield(typeof(state), :fofc) &&
        return getfield(state, :fofc)
    return state
end
step_observations(state::StructuredStepState) = getfield(state, :observations)
# Legacy observation helpers and lightweight fixtures may still pass a Dict.
step_observations(state::AbstractDict) = state

Base.haskey(state::StepObservations, key::Symbol) = haskey(state.data, key)
Base.getindex(state::StepObservations, key::Symbol) = state.data[key]
Base.get(state::StepObservations, key::Symbol, default) = get(state.data, key, default)
Base.iterate(state::StepObservations, args...) = iterate(state.data, args...)
Base.length(state::StepObservations) = length(state.data)
function Base.setindex!(state::StepObservations, value, key::Symbol)
    key in _STEP_RESERVED_KEYS && throw(ArgumentError("numeric key $key cannot be an observation"))
    state.data[key] = value
    return state
end
function Base.get!(default::Union{Function,Type}, state::StepObservations, key::Symbol)
    haskey(state, key) && return state[key]
    key in _STEP_RESERVED_KEYS && throw(ArgumentError("numeric key $key cannot be an observation"))
    value = default(); state[key] = value; return state[key]
end
function Base.get!(state::StepObservations, key::Symbol, default)
    haskey(state, key) && return state[key]
    state[key] = default; return state[key]
end
function Base.delete!(state::StepObservations, key::Symbol)
    key in _STEP_RESERVED_KEYS && throw(ArgumentError("numeric key $key cannot be an observation"))
    delete!(state.data, key)
    return state
end
function Base.pop!(state::StepObservations, key::Symbol)
    key in _STEP_RESERVED_KEYS && throw(ArgumentError("numeric key $key cannot be an observation"))
    return pop!(state.data, key)
end
function Base.pop!(state::StepObservations, key::Symbol, default)
    key in _STEP_RESERVED_KEYS && throw(ArgumentError("numeric key $key cannot be an observation"))
    return pop!(state.data, key, default)
end

# A direct top-level typed write publishes the same availability as a Symbol
# write. Nested owners and the presence word remain internal bookkeeping.
function Base.setproperty!(state::StructuredStepState, key::Symbol, value)
    owner_type = typeof(state)
    converted = convert(fieldtype(owner_type, key), value)
    setfield!(state, key, converted)
    index = _step_key_index(state, key)
    index === nothing || setfield!(state, :present,
        getfield(state, :present) | (UInt64(1) << (index - 1)))
    return converted
end

function Base.haskey(state::StructuredStepState, key::Symbol)
    index = _step_key_index(state, key)
    return index === nothing ? haskey(step_observations(state), key) :
        !iszero(getfield(state, :present) & (UInt64(1) << (index - 1)))
end
function Base.getindex(state::StructuredStepState, key::Symbol)
    index = _step_key_index(state, key)
    index === nothing && return step_observations(state)[key]
    haskey(state, key) || throw(KeyError(key))
    return getfield(_step_key_owner(state, key), key)
end
function Base.setindex!(state::StructuredStepState, value, key::Symbol)
    index = _step_key_index(state, key)
    if index === nothing
        key in _STEP_RESERVED_KEYS && throw(ArgumentError("numeric key $key is not valid for $(typeof(state))"))
        step_observations(state)[key] = value
    else
        owner = _step_key_owner(state, key)
        converted = convert(fieldtype(typeof(owner), key), value)
        key in _STEP_FOFC_KEYS && length(converted) != 3 &&
            throw(ArgumentError("FOFC control requires three RK stages"))
        setfield!(owner, key, converted)
        setfield!(state, :present,
            getfield(state, :present) | (UInt64(1) << (index - 1)))
    end
    return state
end
Base.get(state::StructuredStepState, key::Symbol, default) = haskey(state, key) ? state[key] : default
function Base.get!(default::Union{Function,Type}, state::StructuredStepState, key::Symbol)
    haskey(state, key) && return state[key]
    value = default(); state[key] = value; return state[key]
end
function Base.get!(state::StructuredStepState, key::Symbol, default)
    haskey(state, key) && return state[key]
    state[key] = default; return state[key]
end
function Base.delete!(state::StructuredStepState, key::Symbol)
    if _step_key_index(state, key) !== nothing || key in _STEP_RESERVED_KEYS
        throw(ArgumentError("numeric key $key cannot be deleted from $(typeof(state))"))
    end
    delete!(step_observations(state), key)
    return state
end
function Base.pop!(state::StructuredStepState, key::Symbol)
    if _step_key_index(state, key) !== nothing || key in _STEP_RESERVED_KEYS
        throw(ArgumentError("numeric key $key cannot be popped from $(typeof(state))"))
    end
    return pop!(step_observations(state), key)
end
function Base.pop!(state::StructuredStepState, key::Symbol, default)
    if _step_key_index(state, key) !== nothing || key in _STEP_RESERVED_KEYS
        throw(ArgumentError("numeric key $key cannot be popped from $(typeof(state))"))
    end
    return pop!(step_observations(state), key, default)
end
function Base.iterate(state::StructuredStepState, iteration=(1, nothing))
    index, side_iteration = iteration
    numeric_keys = _step_numeric_keys(typeof(state))
    while index <= length(numeric_keys)
        key = numeric_keys[index]; index += 1
        haskey(state, key) && return (key => state[key], (index, nothing))
    end
    item = side_iteration === nothing ? iterate(step_observations(state)) :
        iterate(step_observations(state), side_iteration)
    item === nothing && return nothing
    pair, next = item
    return (pair, (index, next))
end
Base.length(state::StructuredStepState) = count_ones(getfield(state, :present)) + length(step_observations(state))
