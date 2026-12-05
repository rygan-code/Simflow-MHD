# Public, host-side registration for the cell initialization slot. These
# contracts select an initializer; they do not change conversion, CT bootstrap,
# boundary synchronization or acceptance of the initialized numerical state.

if !@isdefined(_runtime_invoke)
    Base.include(@__MODULE__, joinpath(@__DIR__, "runtime_bridge.jl"))
end

const _INITIALIZATION_MESH_TYPES = (:structured, :unstructured)
const _INITIALIZATION_EQUATIONS = (:NS, :compressible, :MHD, :RMHD)
const _INITIALIZATION_DEVICES = (:cpu, :cuda, :rocm)
const _INITIALIZATION_REPRESENTATIONS = (
    :primitive_point, :legacy_point, :quadrature6, :direct_cell_average,
)

function _initialization_name(value, description)
    value isa Union{Symbol,AbstractString} || throw(ArgumentError(
        "$description must be a Symbol or string"))
    name = Symbol(value)
    isempty(strip(String(name))) && throw(ArgumentError("$description cannot be empty"))
    return name
end

function _initialization_choices(values, allowed, description)
    values isa Union{Tuple,AbstractVector} || throw(ArgumentError(
        "$description must be a tuple or vector of Symbols"))
    choices = Tuple(values)
    isempty(choices) && throw(ArgumentError("$description cannot be empty"))
    all(value -> value isa Symbol && value in allowed, choices) ||
        throw(ArgumentError("unsupported $description: $choices"))
    length(unique(choices)) == length(choices) || throw(ArgumentError(
        "$description contains duplicate choices"))
    return choices
end

function _initialization_version(version)
    version isa Integer && !(version isa Bool) && version > 0 && version <= typemax(Int) ||
        throw(ArgumentError("initialization declaration version must be a positive Int"))
    return Int(version)
end

"""
    CellRegion(name; scope=:owned, predicate=nothing, version=1)

A named cell selection. `:ghost` is the local cell set minus the owned set;
`:all_local` includes both. A predicate receives the physical coordinate tuple
returned by the context's `coordinate(index)` and must return `Bool`. A region
does not infer a physical role from a block ID or initialize unselected cells.
"""
struct CellRegion{P}
    name::Symbol
    scope::Symbol
    predicate::P
    version::Int
end

function CellRegion(name; scope=:owned, predicate=nothing, version=1)
    scope in (:owned, :ghost, :all_local) || throw(ArgumentError(
        "cell region scope must be owned, ghost or all_local"))
    return CellRegion(_initialization_name(name, "region name"), scope, predicate,
        _initialization_version(version))
end

"""
    CellInitializer(name, callback; mesh_types=(:structured,),
        equations=(:NS,:MHD), devices=(:cpu,), representation=:primitive_point,
        contract=:purelocal, version=1, origin=:registered)

One initializer for the local cell slot. `callback(context)` is invoked once per
slot invocation and is responsible for valid primitive data over `all_local`;
it can use named regions for individual assignments. The callback must not
communicate, retain pending requests or submit conservative/CT state. Explicit
support metadata is checked at preparation. Legacy adapters can declare their
existing representation and devices; this declaration does not verify them.
"""
struct CellInitializer{F,M,E,D}
    name::Symbol
    callback::F
    mesh_types::M
    equations::E
    devices::D
    representation::Symbol
    contract::Symbol
    version::Int
    origin::Symbol
end

function CellInitializer(name, callback; mesh_types=(:structured,),
        equations=(:NS, :MHD), devices=(:cpu,), representation=:primitive_point,
        contract=:purelocal, version=1, origin=:registered)
    mesh = _initialization_choices(mesh_types, _INITIALIZATION_MESH_TYPES, "mesh types")
    physics = _initialization_choices(equations, _INITIALIZATION_EQUATIONS, "equations")
    backend = _initialization_choices(devices, _INITIALIZATION_DEVICES, "devices")
    representation in _INITIALIZATION_REPRESENTATIONS || throw(ArgumentError(
        "unsupported cell initialization representation: $representation"))
    contract === :purelocal || throw(ArgumentError(
        "cell initializer requires :purelocal; collective block-subset initialization is unsupported"))
    declared_version = _initialization_version(version)
    origin in (:registered, :builtin, :legacy) || throw(ArgumentError(
        "initializer origin must be registered, builtin or legacy"))
    callback === nothing && throw(ArgumentError("cell initializer requires a callback"))
    return CellInitializer(_initialization_name(name, "initializer name"), callback,
        mesh, physics, backend, representation, contract, declared_version, origin)
end

"""A case-owned mutable registration builder; register only before freezing."""
mutable struct InitializationRegistry
    regions::Vector{CellRegion}
    initializer::Union{Nothing,CellInitializer}
    frozen::Bool
end

InitializationRegistry() = InitializationRegistry(CellRegion[], nothing, false)

function _require_initialization_registration_open(registry::InitializationRegistry)
    registry.frozen && throw(ArgumentError("initialization registry is already frozen"))
    return nothing
end

function register_region!(registry::InitializationRegistry, region::CellRegion)
    _require_initialization_registration_open(registry)
    any(existing -> existing.name === region.name, registry.regions) &&
        throw(ArgumentError("cell region $(region.name) is already registered"))
    push!(registry.regions, region)
    return registry
end

register_region!(registry::InitializationRegistry, name; kwargs...) =
    register_region!(registry, CellRegion(name; kwargs...))

function register_initializer!(registry::InitializationRegistry, initializer::CellInitializer)
    _require_initialization_registration_open(registry)
    registry.initializer === nothing || throw(ArgumentError(
        "cell initializer slot is already registered as $(registry.initializer.name)"))
    registry.initializer = initializer
    return registry
end

register_initializer!(registry::InitializationRegistry, name, callback; kwargs...) =
    register_initializer!(registry, CellInitializer(name, callback; kwargs...))

"""
Prepared registration and actual selected capability. The regions are an owned
immutable tuple, independent of the builder's container. Callable references
are preserved; arbitrary mutable state captured by a closure is not deep frozen.
"""
struct PreparedInitializationRegistry{R,I}
    regions::R
    initializer::I
    mesh_type::Symbol
    equations::Symbol
    device::Symbol
    representation::Symbol
end

register_region!(registry::PreparedInitializationRegistry, args...; kwargs...) =
    throw(ArgumentError("prepared initialization registry is immutable; region registration is closed"))

register_initializer!(registry::PreparedInitializationRegistry, args...; kwargs...) =
    throw(ArgumentError("prepared initialization registry is immutable; initializer registration is closed"))

freeze_initialization_registry!(registry::PreparedInitializationRegistry; kwargs...) =
    throw(ArgumentError("initialization registry is already prepared"))

function freeze_initialization_registry!(registry::InitializationRegistry;
        mesh_type, equations, device, representation)
    _require_initialization_registration_open(registry)
    initializer = registry.initializer
    initializer === nothing && throw(ArgumentError("cell initializer slot is not registered"))
    mesh_type in _INITIALIZATION_MESH_TYPES || throw(ArgumentError("unknown mesh type $mesh_type"))
    equations in _INITIALIZATION_EQUATIONS || throw(ArgumentError("unknown equations $equations"))
    device in _INITIALIZATION_DEVICES || throw(ArgumentError("unknown device $device"))
    representation in _INITIALIZATION_REPRESENTATIONS ||
        throw(ArgumentError("unknown initialization representation $representation"))
    mesh_type in initializer.mesh_types || throw(ArgumentError(
        "initializer $(initializer.name) does not support mesh type $mesh_type"))
    equations in initializer.equations || throw(ArgumentError(
        "initializer $(initializer.name) does not support equations $equations"))
    device in initializer.devices || throw(ArgumentError(
        "initializer $(initializer.name) does not support device $device"))
    representation === initializer.representation || throw(ArgumentError(
        "initializer $(initializer.name) represents $(initializer.representation), not $representation"))
    regions = Tuple(sort(copy(registry.regions); by=region -> String(region.name)))
    prepared = PreparedInitializationRegistry(regions, initializer, mesh_type,
        equations, device, representation)
    registry.frozen = true
    return prepared
end

"""
    InitializerContext(; primitive, geometry, owned, all_local, coordinate,
        topology, registry)

A short-lived borrowing context. The initializer may write provisional cell
primitive values; geometry, index domains and topology are inputs. Conservative
U, CT face/edge state and stage submission are deliberately absent. `coordinate`
maps a native cell index to its physical coordinate tuple. Borrowed arrays are
not copied, and this interface does not enforce a Julia memory sandbox.
"""
struct InitializerContext{Q,G,O,L,C,T,R}
    primitive::Q
    geometry::G
    owned::O
    all_local::L
    coordinate::C
    topology::T
    registry::R
    function InitializerContext(primitive::Q, geometry::G, owned::O,
            all_local::L, coordinate::C, topology::T,
            registry::R) where {Q,G,O,L,C,T,R<:PreparedInitializationRegistry}
        native_ranges = (owned isa CartesianIndices && all_local isa CartesianIndices) ||
            (owned isa AbstractUnitRange{<:Integer} && all_local isa AbstractUnitRange{<:Integer})
        native_ranges || throw(ArgumentError(
            "initializer cell domains must both be CartesianIndices or integer unit ranges"))
        if owned isa CartesianIndices
            all(axis -> axis isa AbstractUnitRange, owned.indices) &&
                all(axis -> axis isa AbstractUnitRange, all_local.indices) ||
                throw(ArgumentError("initializer Cartesian cell axes must be unit ranges"))
        end
        eltype(owned) === eltype(all_local) || throw(ArgumentError(
            "initializer owned and all_local domains must use the same native index type"))
        contained = if owned isa CartesianIndices
            length(owned.indices) == length(all_local.indices) &&
                all(zip(owned.indices, all_local.indices)) do (inner, outer)
                    isempty(inner) || (!isempty(outer) && first(inner) >= first(outer) && last(inner) <= last(outer))
                end
        else
            isempty(owned) || (!isempty(all_local) && first(owned) >= first(all_local) && last(owned) <= last(all_local))
        end
        contained || throw(ArgumentError("initializer owned cells must be a subset of all_local"))
        return new{Q,G,O,L,C,T,R}(primitive, geometry, owned, all_local,
            coordinate, topology, registry)
    end
end

function InitializerContext(; primitive, geometry, owned, all_local, coordinate,
        topology, registry::PreparedInitializationRegistry)
    return InitializerContext(primitive, geometry, owned, all_local, coordinate, topology, registry)
end

function select_region(context::InitializerContext, name)
    key = _initialization_name(name, "region name")
    position = findfirst(region -> region.name === key, context.registry.regions)
    position === nothing && throw(ArgumentError("unknown cell region $key"))
    region = context.registry.regions[position]
    indices = region.scope === :owned ? context.owned : context.all_local
    selected = Vector{eltype(context.all_local)}()
    for index in indices
        region.scope === :ghost && index in context.owned && continue
        if region.predicate !== nothing
            coordinate = _runtime_invoke(context.coordinate, index)
            coordinate isa Tuple || throw(ArgumentError(
                "initializer coordinate(index) must return a physical coordinate tuple"))
            accepted = _runtime_invoke(region.predicate, coordinate)
            accepted isa Bool || throw(ArgumentError(
                "cell region $(region.name) predicate must return Bool"))
            accepted || continue
        end
        push!(selected, index)
    end
    return selected
end

"""Invoke the selected callback once for this slot, with no legacy fallback."""
function invoke_cell_initializer!(registry::PreparedInitializationRegistry,
        context::InitializerContext)
    context.registry === registry || throw(ArgumentError(
        "initializer context must borrow the selected prepared registry"))
    return _runtime_invoke(registry.initializer.callback, context)
end

function _initialization_region_manifest(region::CellRegion)
    return (name=String(region.name), scope=String(region.scope), version=region.version,
        predicate=region.predicate !== nothing)
end

function _initialization_initializer_manifest(initializer::CellInitializer)
    return (name=String(initializer.name), version=initializer.version,
        origin=String(initializer.origin), contract=String(initializer.contract),
        mesh_types=Tuple(sort!(collect(String.(initializer.mesh_types)))),
        equations=Tuple(sort!(collect(String.(initializer.equations)))),
        devices=Tuple(sort!(collect(String.(initializer.devices)))),
        representation=String(initializer.representation))
end

"""Deterministic data-only description; callable identity/state is not a checksum."""
function initialization_manifest(registry::InitializationRegistry)
    regions = sort(copy(registry.regions); by=region -> String(region.name))
    return (schema=1,
        regions=Tuple(_initialization_region_manifest(region) for region in regions),
        initializer=registry.initializer === nothing ? nothing :
            _initialization_initializer_manifest(registry.initializer))
end

function initialization_manifest(registry::PreparedInitializationRegistry)
    return (schema=1,
        regions=Tuple(_initialization_region_manifest(region) for region in registry.regions),
        initializer=_initialization_initializer_manifest(registry.initializer),
        selected=(mesh_type=String(registry.mesh_type), equations=String(registry.equations),
            device=String(registry.device), representation=String(registry.representation)))
end

initialization_registration_manifest(registry::InitializationRegistry) = initialization_manifest(registry)
initialization_registry_manifest(registry::PreparedInitializationRegistry) = initialization_manifest(registry)
