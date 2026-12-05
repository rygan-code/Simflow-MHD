# Host-side case registration. Numerical callers choose the fixed invocation
# slots and own state publication; case code receives no callback table here.
# Frozen bindings are shallow: callable captures and opaque boundary providers
# retain their original identities. This interface is not a Julia sandbox.

const _CASE_EXTENSION_SLOTS = (
    :rk_source_after, :post_update_before, :setup,
    :ghost_complete, :rk_flux_applied, :post_observe, :operation_observe,
)
const _CASE_EXTENSION_COLLECTIVE_SLOTS = (
    :post_update_before, :ghost_complete, :post_observe,
)

function _case_extension_name(value)
    value isa Union{Symbol,AbstractString} || throw(ArgumentError(
        "case extension name must be a Symbol or string"))
    name = Symbol(value)
    isempty(strip(String(name))) && throw(ArgumentError(
        "case extension name cannot be empty"))
    return name
end

function _case_extension_version(value)
    value isa Integer && !(value isa Bool) && value > 0 && value <= typemax(Int) ||
        throw(ArgumentError("case extension version must be a positive Int"))
    return Int(value)
end

function _validate_case_extension_slot(slot, contract)
    slot isa Symbol && slot in _CASE_EXTENSION_SLOTS || throw(ArgumentError(
        "unsupported case extension slot $slot"))
    contract in (:purelocal, :collective) || throw(ArgumentError(
        "unsupported case extension communication contract $contract"))
    contract === :collective && !(slot in _CASE_EXTENSION_COLLECTIVE_SLOTS) &&
        throw(ArgumentError("case extension slot $slot requires :purelocal"))
    return nothing
end

"""
One named invocation in a fixed numerical/observational slot. Registration does
not invoke the callback or inspect its captured state. The callback receives
the slot's borrowing context when the numerical owner calls it. In particular,
`:operation_observe` is a pure-local observation after a successful native
ghost/RK operation, with explicit operation/stage/block/iteration/phase and a
display label; it is not a graph, callback replacement or stage-Ref interface.
Arbitrary callable validity and internal communication remain the author's
contract.
"""
struct CaseExtensionEntry{F}
    slot::Symbol
    name::Symbol
    callback::F
    contract::Symbol
    version::Int
    function CaseExtensionEntry(slot, name, callback;
            contract=:purelocal, version=1)
        _validate_case_extension_slot(slot, contract)
        registered_name = _case_extension_name(name)
        registered_version = _case_extension_version(version)
        callback === nothing && throw(ArgumentError(
            "case extension requires a callback"))
        return new{typeof(callback)}(slot, registered_name, callback,
            contract, registered_version)
    end
end

"""A case-owned registration builder; ordinary registration closes at freeze."""
mutable struct CaseExtensionBuilder
    entries::Vector{CaseExtensionEntry}
    boundary::Any
    closed::Bool
end

CaseExtensionBuilder() = CaseExtensionBuilder(CaseExtensionEntry[], nothing, false)

"""Prepared ordered invocations and one opaque, runtime-owned BC provider."""
struct PreparedCaseExtensions{E<:Tuple,B}
    entries::E
    boundary::B
end

function _require_case_extension_registration_open(builder::CaseExtensionBuilder)
    builder.closed && throw(ArgumentError("case extension registration is closed"))
    return nothing
end

function register_case_extension!(builder::CaseExtensionBuilder, slot, name,
        callback; contract=:purelocal, version=1)
    _require_case_extension_registration_open(builder)
    entry = CaseExtensionEntry(slot, name, callback; contract, version)
    any(existing -> existing.name === entry.name, builder.entries) &&
        throw(ArgumentError("case extension $(entry.name) is already registered"))
    slot === :setup && any(existing -> existing.slot === :setup, builder.entries) &&
        throw(ArgumentError("case extension setup slot is already registered"))
    push!(builder.entries, entry)
    return builder
end

function register_case_boundary!(builder::CaseExtensionBuilder, provider)
    _require_case_extension_registration_open(builder)
    provider === nothing && throw(ArgumentError("case boundary requires a provider"))
    builder.boundary === nothing || throw(ArgumentError(
        "case boundary provider is already registered"))
    # BCContext and its adapters live in the selected numerical runtime. The
    # runtime validates this opaque provider before its first invocation.
    builder.boundary = provider
    return builder
end

function freeze_case_extensions!(builder::CaseExtensionBuilder)
    _require_case_extension_registration_open(builder)
    names = Set{Symbol}()
    setup_present = false
    for entry in builder.entries
        _validate_case_extension_slot(entry.slot, entry.contract)
        _case_extension_name(entry.name)
        _case_extension_version(entry.version)
        entry.callback === nothing && throw(ArgumentError(
            "case extension requires a callback"))
        entry.name in names && throw(ArgumentError(
            "case extension $(entry.name) is already registered"))
        push!(names, entry.name)
        if entry.slot === :setup
            setup_present && throw(ArgumentError(
                "case extension setup slot is already registered"))
            setup_present = true
        end
    end
    # Order is part of the registration contract: never sort additive source
    # or observation callbacks by their names while preparing the tuple.
    prepared = PreparedCaseExtensions(Tuple(builder.entries), builder.boundary)
    builder.closed = true
    return prepared
end

register_case_extension!(prepared::PreparedCaseExtensions, args...; kwargs...) =
    throw(ArgumentError("prepared case extensions are immutable; registration is closed"))
register_case_boundary!(prepared::PreparedCaseExtensions, args...; kwargs...) =
    throw(ArgumentError("prepared case extensions are immutable; registration is closed"))
freeze_case_extensions!(prepared::PreparedCaseExtensions; kwargs...) =
    throw(ArgumentError("case extensions are already prepared"))

"""
    FrozenCaseCallbacks(callbacks)

An owned immutable tuple of Symbol => Function bindings. Numerical assembly
can keep its mutable dictionaries; graphs consume this read-only snapshot.
Callable captures are shared and are not deep frozen. Mutation APIs reject
before executing user-provided defaults, combiners or predicates.
"""
struct FrozenCaseCallbacks{E<:Tuple} <: AbstractDict{Symbol,Function}
    entries::E
    function FrozenCaseCallbacks(entries::E) where {E<:Tuple}
        names = Set{Symbol}()
        for entry in entries
            entry isa Pair && first(entry) isa Symbol && last(entry) isa Function ||
                throw(ArgumentError("frozen callbacks require Symbol => Function bindings"))
            first(entry) in names && throw(ArgumentError(
                "callback $(first(entry)) is duplicated"))
            push!(names, first(entry))
        end
        return new{E}(entries)
    end
end

function FrozenCaseCallbacks(callbacks::AbstractDict)
    entries = collect(pairs(callbacks))
    all(entry -> first(entry) isa Symbol && last(entry) isa Function, entries) ||
        throw(ArgumentError("frozen callbacks require Symbol => Function bindings"))
    sort!(entries; by=entry -> String(first(entry)))
    return FrozenCaseCallbacks(Tuple(entries))
end

Base.length(callbacks::FrozenCaseCallbacks) = length(callbacks.entries)
Base.haskey(callbacks::FrozenCaseCallbacks, key) =
    any(entry -> isequal(first(entry), key), callbacks.entries)
Base.get(callbacks::FrozenCaseCallbacks, key, default) =
    haskey(callbacks,key) ? callbacks[key] : default

function Base.getindex(callbacks::FrozenCaseCallbacks, key)
    for entry in callbacks.entries
        isequal(first(entry), key) && return last(entry)
    end
    throw(KeyError(key))
end

function Base.iterate(callbacks::FrozenCaseCallbacks, position::Int=1)
    position > length(callbacks.entries) && return nothing
    return (callbacks.entries[position], position + 1)
end

_reject_frozen_case_callback_mutation() = throw(ArgumentError(
    "case callback bindings are frozen; use registered case extension slots"))

Base.setindex!(callbacks::FrozenCaseCallbacks, value, key) =
    _reject_frozen_case_callback_mutation()
Base.empty!(callbacks::FrozenCaseCallbacks) = _reject_frozen_case_callback_mutation()
Base.delete!(callbacks::FrozenCaseCallbacks, key) = _reject_frozen_case_callback_mutation()
Base.merge!(callbacks::FrozenCaseCallbacks, others::AbstractDict...) =
    _reject_frozen_case_callback_mutation()
Base.merge!(combine::Function, callbacks::FrozenCaseCallbacks, others::AbstractDict...) =
    _reject_frozen_case_callback_mutation()
Base.get!(callbacks::FrozenCaseCallbacks, key, default) =
    _reject_frozen_case_callback_mutation()
Base.get!(default::Union{Function,Type}, callbacks::FrozenCaseCallbacks, key) =
    _reject_frozen_case_callback_mutation()
Base.pop!(callbacks::FrozenCaseCallbacks, key) = _reject_frozen_case_callback_mutation()
Base.pop!(callbacks::FrozenCaseCallbacks, key, default) = _reject_frozen_case_callback_mutation()
Base.push!(callbacks::FrozenCaseCallbacks, entry::Pair) = _reject_frozen_case_callback_mutation()
Base.push!(callbacks::FrozenCaseCallbacks, first::Pair, second::Pair, remaining::Pair...) =
    _reject_frozen_case_callback_mutation()
Base.filter!(predicate, callbacks::FrozenCaseCallbacks) = _reject_frozen_case_callback_mutation()
Base.sizehint!(callbacks::FrozenCaseCallbacks, size::Integer; kwargs...) =
    _reject_frozen_case_callback_mutation()
