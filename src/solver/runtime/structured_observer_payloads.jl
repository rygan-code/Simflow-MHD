# An observation payload owns copies of its data. It may outlive the scoped
# event, but never extends a borrow or grants access to numerical owners.
struct StructuredObserverPayload{M,E,D}
    metadata::M
    epochs::E
    data::D

    # Keep the ordinary constructor safe too: there is no unchecked public
    # constructor that can retain a live array/map borrow as payload data.
    function StructuredObserverPayload(metadata::NamedTuple, epochs::NamedTuple, data)
        all(_observer_scalar, values(metadata)) || throw(ArgumentError(
            "observer payload metadata must be immutable scalar descriptors"))
        all(value -> value isa Symbol, values(epochs)) || throw(ArgumentError(
            "observer payload epochs must be semantic symbols"))
        owned = _copy_observer_payload_data(data, IdDict{Any,Nothing}())
        return new{typeof(metadata),typeof(epochs),typeof(owned)}(metadata, epochs, owned)
    end
end

_observer_payload_key(key) = key isa Symbol || isbitstype(typeof(key))

function _copy_observer_payload_data(value, ancestors::IdDict{Any,Nothing})
    if value isa StructuredObserverArray
        # Copy the original array backend. Iterating a host facade would impose
        # scalar reads or hidden host staging on a native device array.
        return _copy_observer_payload_data(_observer_native_field(value), ancestors)
    elseif value isa StructuredObserverMap
        return _copy_observer_payload_data(_observer_native_field(value), ancestors)
    elseif value isa AbstractArray
        isbitstype(eltype(value)) || throw(ArgumentError(
            "observer payload arrays require immutable bits elements"))
        owned = copy(value)
        owned isa AbstractArray || throw(ArgumentError(
            "observer payload array copy must return an array"))
        owned isa StructuredObserverArray && throw(ArgumentError(
            "observer payload array copy must not return a borrow"))
        # Standard backend copy contracts provide independent storage. Reject
        # explicit aliases, including a custom copy that returns a new view.
        owned === value && throw(ArgumentError(
            "observer payload array copy retained its source"))
        !isempty(value) && Base.mightalias(value, owned) && throw(ArgumentError(
            "observer payload array copy aliases its source"))
        isbitstype(eltype(owned)) || throw(ArgumentError(
            "observer payload array copy requires immutable bits elements"))
        eltype(owned) === eltype(value) && size(owned) == size(value) ||
            throw(ArgumentError("observer payload array copy changed its representation"))
        return owned
    elseif value isa NamedTuple
        return map(item -> _copy_observer_payload_data(item, ancestors), value)
    elseif value isa Tuple
        return map(item -> _copy_observer_payload_data(item, ancestors), value)
    elseif value isa Dict
        all(_observer_payload_key, keys(value)) || throw(ArgumentError(
            "observer payload dictionary keys must be bits values or symbols"))
        haskey(ancestors, value) && throw(ArgumentError(
            "observer payload data must not contain cyclic dictionaries"))
        ancestors[value] = nothing
        try
            # A new Dict owns every recursively copied value. Arbitrary
            # AbstractDict implementations are not an extension escape hatch.
            return Dict(key => _copy_observer_payload_data(item, ancestors)
                for (key, item) in value)
        finally
            delete!(ancestors, value)
        end
    elseif _observer_scalar(value) || value isa String
        return value
    end
    throw(ArgumentError(
        "observer payload data must be arrays, named records, tuples, dictionaries or immutable descriptors"))
end

"""Copy observation data while its event is live, preserving the native array backend.

The returned payload owns independent data; formatting or delayed I/O must use
that payload. This trusted-code API does not inspect an emitter's closure or
provide a sandbox against Julia reflection. It adds no device synchronization,
communication, host staging, or guarantee of device-copy completion.
"""
function copy_structured_observer_payload(event::StructuredObserverEvent; data=event.fields)
    # Check all the event's array/map borrows, including nested records, before
    # accepting a selected scalar result. An expired array/map event cannot be
    # used to manufacture a new payload by omitting borrowed fields from `data`.
    # Scalar-only events have no leased resources; their descriptors are safe
    # to retain under the event interface's existing contract.
    _observer_native_fields(event)
    return StructuredObserverPayload(event.metadata, event.epochs, data)
end

"""Run formatting/I/O with an owned payload, without a borrowed event parameter."""
emit_structured_observer_payload(emitter, payload::StructuredObserverPayload) = emitter(payload)
