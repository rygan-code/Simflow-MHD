# Host observer borrows carry semantic epochs, not device completion stamps.
# Numerical owners and the original sampling point retain all write authority.
struct StructuredObserverArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    storage::A
    active::Base.RefValue{Bool}
end

function _check_observer_borrow(array::StructuredObserverArray)
    getfield(array, :active)[] || throw(ArgumentError("observer field borrow has expired"))
    return nothing
end
Base.getproperty(::StructuredObserverArray, ::Symbol) =
    throw(ArgumentError("observer fields expose only the read-only array interface"))
Base.propertynames(::StructuredObserverArray, private::Bool=false) = ()
Base.size(array::StructuredObserverArray) = (_check_observer_borrow(array); size(getfield(array, :storage)))
Base.axes(array::StructuredObserverArray) = (_check_observer_borrow(array); axes(getfield(array, :storage)))
Base.IndexStyle(::Type{StructuredObserverArray{T,N,A}}) where {T,N,A} = Base.IndexStyle(A)
Base.getindex(array::StructuredObserverArray, indices...) =
    (_check_observer_borrow(array); getindex(getfield(array, :storage), indices...))
# Keep native device readback/view dispatch. Generic host Array conversion
# would scalar-index a GPU array; views retain the same scoped lease.
Base.Array(array::StructuredObserverArray) =
    (_check_observer_borrow(array); Array(getfield(array, :storage)))
Base.copy(array::StructuredObserverArray) =
    (_check_observer_borrow(array); copy(getfield(array, :storage)))
Base.view(array::StructuredObserverArray, indices...) =
    (_check_observer_borrow(array); StructuredObserverArray(view(getfield(array, :storage), indices...), getfield(array, :active)))
function Base.setindex!(array::StructuredObserverArray, value, indices...)
    _check_observer_borrow(array)
    throw(ArgumentError("observer fields are read-only"))
end
function Base.fill!(array::StructuredObserverArray, value)
    _check_observer_borrow(array)
    throw(ArgumentError("observer fields are read-only"))
end

"""Immutable metadata and scoped fields; copy a payload inside the callback to retain it."""
struct StructuredObserverEvent{M,E,F}
    metadata::M
    epochs::E
    fields::F
end

_observer_scalar(value) = value === nothing || value isa Symbol ||
    (value isa Number && isbitstype(typeof(value)))
_observer_topology_key(value) = _observer_scalar(value) ||
    (value isa Tuple && all(_observer_topology_key, value))

# A private topology copy, with scoped read-only leaves. Returning keys never
# lends the original owner dictionary or a mutable key.
struct StructuredObserverMap{K,V} <: AbstractDict{K,V}
    storage::Dict{K,V}
    active::Base.RefValue{Bool}
end
function _check_observer_borrow(map::StructuredObserverMap)
    getfield(map, :active)[] || throw(ArgumentError("observer topology borrow has expired"))
    return nothing
end
Base.getproperty(::StructuredObserverMap, ::Symbol) =
    throw(ArgumentError("observer topology exposes only the read-only dictionary interface"))
Base.propertynames(::StructuredObserverMap, private::Bool=false) = ()
Base.length(map::StructuredObserverMap) = (_check_observer_borrow(map); length(getfield(map, :storage)))
Base.haskey(map::StructuredObserverMap, key) = (_check_observer_borrow(map); haskey(getfield(map, :storage), key))
Base.getindex(map::StructuredObserverMap, key) = (_check_observer_borrow(map); getindex(getfield(map, :storage), key))
Base.iterate(map::StructuredObserverMap, state...) = (_check_observer_borrow(map); iterate(getfield(map, :storage), state...))
Base.setindex!(map::StructuredObserverMap, value, key) = throw(ArgumentError("observer topology is read-only"))
Base.delete!(map::StructuredObserverMap, key) = throw(ArgumentError("observer topology is read-only"))
Base.empty!(map::StructuredObserverMap) = throw(ArgumentError("observer topology is read-only"))

function _observer_field(value, active, visiting=Base.IdSet{Any}())
    if value isa AbstractArray
        isbitstype(eltype(value)) || throw(ArgumentError(
            "observer arrays require immutable bits elements"))
        return StructuredObserverArray(value, active)
    end
    value isa NamedTuple && return map(item -> _observer_field(item, active, visiting), value)
    value isa Tuple && return map(item -> _observer_field(item, active, visiting), value)
    if value isa Dict
        all(_observer_topology_key, keys(value)) || throw(ArgumentError("observer topology keys must be immutable descriptors"))
        value in visiting && throw(ArgumentError("observer topology cannot contain cycles"))
        push!(visiting,value)
        try
            borrowed = Dict(key => _observer_field(item, active, visiting) for (key,item) in value)
            return StructuredObserverMap(borrowed, active)
        finally
            delete!(visiting,value)
        end
    end
    value isa String && return value # Display/file labels only; metadata stays scalar.
    _observer_scalar(value) && return value
    throw(ArgumentError("observer fields must be arrays or immutable scalar descriptors"))
end

function _prepare_structured_observer_event(; metadata::NamedTuple,
                                            epochs::NamedTuple, fields::NamedTuple)
    # Metadata/epochs are descriptors, never a route to run/control/workspace.
    all(_observer_scalar, values(metadata)) ||
        throw(ArgumentError("observer metadata must be immutable scalar descriptors"))
    all(value -> value isa Symbol, values(epochs)) ||
        throw(ArgumentError("observer epochs must be semantic symbols"))
    active = Ref(true)
    try
        borrowed = map(value -> _observer_field(value, active), fields)
        return StructuredObserverEvent(metadata, epochs, borrowed), active
    catch
        active[] = false
        rethrow()
    end
end

function with_structured_observer_event(observer; metadata::NamedTuple,
                                        epochs::NamedTuple, fields::NamedTuple)
    event, active = _prepare_structured_observer_event(;metadata,epochs,fields)
    try
        return observer(event)
    finally
        active[] = false
    end
end

# Only trusted internal native samplers may unwrap a live borrow. This is not
# a public GPU read-only array adapter or a sandbox against Julia reflection.
_observer_native_field(value) = value
_observer_native_field(value::NamedTuple) = map(_observer_native_field, value)
_observer_native_field(value::Tuple) = map(_observer_native_field, value)
function _observer_native_field(value::StructuredObserverMap)
    _check_observer_borrow(value)
    return Dict(key => _observer_native_field(item) for (key,item) in value)
end
function _observer_native_field(array::StructuredObserverArray)
    _check_observer_borrow(array)
    return getfield(array, :storage)
end
_observer_native_fields(event::StructuredObserverEvent) = map(_observer_native_field, event.fields)

"""Epochs at the existing RK pressure-audit call sites, selected by metadata operation."""
function structured_rk_observer_epochs(operation::Symbol; ct::Bool, compatible::Bool)
    compatible && !ct && throw(ArgumentError("compatible CT observer requires CT"))
    face_input = ct ? :stage_input : :absent
    if operation in (:rk_flux, :rk_face_average, :rk_fofc_correct, :rk_fofc_scale)
        return (; U=:stage_input, candidate_U=:absent, Q=:stage_input,
            cell_B=:q_stage_input, face_B=face_input, ghost=:not_asserted,
            geometry=:fixed, consistency=:not_asserted)
    elseif operation in (:rk_divergence, :rk_face_b_update, :rk_face_barrier)
        !ct && operation != :rk_divergence &&
            throw(ArgumentError("face observer requires CT"))
        face = operation == :rk_face_b_update ? :local_stage_update :
            operation == :rk_face_barrier ? :shared_stage_update : face_input
        return (; U=compatible ? :transport_input : :stage_transport_published,
            candidate_U=compatible ? :stage_transport_candidate : :absent,
            Q=ct ? :stale_after_transport : :fused_transport_recovered,
            cell_B=ct ? :stale_in_q : :fused_transport_recovered,
            face_B=face, ghost=:not_asserted, geometry=:fixed, consistency=:not_asserted)
    elseif operation == :rk_stage_sync
        return (; U=:stage_recovery_completed, candidate_U=:absent,
            Q=:stage_recovery_completed, face_B=ct ? :shared_stage_update : :absent,
            cell_B=:stage_recovery_completed, ghost=:not_asserted,
            geometry=:fixed, consistency=:recovery_completed)
    end
    throw(ArgumentError("no observer epoch contract for operation $operation"))
end

# No shared flux/EMF scratch is lent here: reconstruction and overlap may reuse
# it, especially after recovery's sync starts the next stage's interior flux.
const _PRESSURE_OBSERVER_FIELDS = (
    :U, :Q, :Vol, :Bx_face, :By_face, :Bz_face, :B0_cell,
    :Areai, :nxi, :nyi, :nzi, :Areaj, :nxj, :nyj, :nzj,
    :Areak, :nxk, :nyk, :nzk, :Nx, :Ny, :Nz, :id, :ox, :oy, :oz,
)

function with_structured_pressure_observer(observer, block;
    metadata::NamedTuple, ct::Bool, compatible::Bool, candidate_U=nothing,
)
    epochs = structured_rk_observer_epochs(metadata.operation; ct, compatible)
    needs_candidate = epochs.candidate_U == :stage_transport_candidate
    needs_candidate && candidate_U === nothing &&
        throw(ArgumentError("compatible observer requires the actual transport candidate"))
    fields = NamedTuple{_PRESSURE_OBSERVER_FIELDS}(
        map(name -> getproperty(block, name), _PRESSURE_OBSERVER_FIELDS))
    fields = merge(fields, (; candidate_U=needs_candidate ? candidate_U : nothing))
    return with_structured_observer_event(observer; metadata, epochs, fields)
end
