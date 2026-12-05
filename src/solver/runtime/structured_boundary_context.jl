# Private configured-runtime boundary borrows. These are not a Simflow registry.
# Providers may perform the declared local boundary writes only; halo transport,
# completion, recovery, publication and resource ownership stay with the caller.

const _STRUCTURED_BC_PHASES = (
    :ghost, :ghost_filtered, :ct_face_halo, :rk, :resistive, :implicit,
    :initialization, :post, :restart,
)
const _STRUCTURED_BC_OPERATIONS = (
    :fluid, :fluid_after, :point6_fluid_refresh, :ct_physical_before,
    :face_b, :face_b_after, :edge_emf,
)

function _structured_boundary_integer(value, label; positive=false)
    value isa Integer && !(value isa Bool) || throw(ArgumentError(
        "$label must be an integer, not Bool",
    ))
    (positive ? value > 0 : value >= 0) || throw(ArgumentError(
        "$label must be $(positive ? "positive" : "nonnegative")",
    ))
    typemin(Int) <= value <= typemax(Int) || throw(ArgumentError(
        "$label is outside the runtime integer range",
    ))
    return Int(value)
end

function _structured_boundary_tuple(value, count, label)
    value isa Tuple && length(value) == count || throw(ArgumentError(
        "$label must be a tuple of length $count",
    ))
    return value
end

"""
    StructuredBoundaryFaces(types, parameters, rank_coords, rank_dims;
                            interblock_type=BC_INTERBLOCK,
                            periodic_type=BC_PERIODIC)

Six logical faces, ordered x-low/x-high/y-low/y-high/z-low/z-high. Coordinates
are zero based. A face is physical only at the corresponding rank endpoint,
and neither an interblock nor periodic face is physical. The six parameter
values are shallow borrows; already resolved values, including `nothing`, are
preserved without interpreting missing configuration a second time.
"""
struct StructuredBoundaryFaces{P}
    types::NTuple{6,Int32}
    parameters::P
    rank_coords::NTuple{3,Int}
    rank_dims::NTuple{3,Int}
    physical::NTuple{6,Bool}
    type_present::NTuple{6,Bool}
    parameter_present::NTuple{6,Bool}

    function StructuredBoundaryFaces(types, parameters, rank_coords, rank_dims;
        interblock_type=BC_INTERBLOCK, periodic_type=BC_PERIODIC,
        type_present=ntuple(_ -> true, 6), parameter_present=ntuple(_ -> true, 6),
    )
        _structured_boundary_tuple(types, 6, "Boundary types")
        _structured_boundary_tuple(parameters, 6, "Boundary parameters")
        _structured_boundary_tuple(rank_coords, 3, "Rank coordinates")
        _structured_boundary_tuple(rank_dims, 3, "Rank dimensions")
        for presence in (type_present, parameter_present)
            presence isa NTuple{6,Bool} || throw(ArgumentError(
                "Boundary table presence must be six Bool values",
            ))
        end
        frozen_types = ntuple(6) do face
            value = types[face]
            value isa Integer && !(value isa Bool) &&
                typemin(Int32) <= value <= typemax(Int32) || throw(ArgumentError(
                    "Boundary type for face $face must fit Int32",
                ))
            Int32(value)
        end
        coordinates = ntuple(d -> _structured_boundary_integer(
            rank_coords[d], "Rank coordinate $d",
        ), 3)
        dimensions = ntuple(d -> _structured_boundary_integer(
            rank_dims[d], "Rank dimension $d"; positive=true,
        ), 3)
        all(d -> coordinates[d] < dimensions[d], 1:3) || throw(ArgumentError(
            "Rank coordinates must lie inside the rank dimensions",
        ))
        physical = ntuple(6) do face
            direction = fld(face + 1, 2)
            endpoint = isodd(face) ? 0 : dimensions[direction] - 1
            frozen_types[face] != interblock_type &&
                frozen_types[face] != periodic_type &&
                coordinates[direction] == endpoint
        end
        return new{typeof(parameters)}(
            frozen_types, parameters, coordinates, dimensions, physical,
            type_present, parameter_present,
        )
    end
end

function _require_structured_boundary_fields(fields, names, operation)
    for name in names
        hasproperty(fields, name) && getproperty(fields, name) isa AbstractArray ||
            throw(ArgumentError("Boundary operation $operation requires active field $name"))
    end
    return nothing
end

function _validate_structured_boundary_metadata(fields, geometry, faces,
    block, step, stage, time, dt, phase, operation, bootstrap,
)
    fields isa NamedTuple || throw(ArgumentError("Boundary fields must be a NamedTuple"))
    geometry isa NamedTuple || throw(ArgumentError("Boundary geometry must be a NamedTuple"))
    isempty(intersect(keys(fields), keys(geometry))) || throw(ArgumentError(
        "Boundary fields must not shadow geometry or ownership metadata",
    ))
    faces isa StructuredBoundaryFaces || throw(ArgumentError(
        "Boundary faces must be StructuredBoundaryFaces",
    ))
    _structured_boundary_integer(block, "Boundary block")
    _structured_boundary_integer(step, "Boundary step")
    _structured_boundary_integer(stage, "Boundary stage")
    time isa Real && !(time isa Bool) && isfinite(time) || throw(ArgumentError(
        "Boundary time must be finite",
    ))
    dt isa Real && !(dt isa Bool) && isfinite(dt) && dt >= zero(dt) ||
        throw(ArgumentError("Boundary dt must be finite and nonnegative"))
    phase isa Symbol && phase in _STRUCTURED_BC_PHASES || throw(ArgumentError(
        "Unsupported boundary phase $phase",
    ))
    operation isa Symbol && operation in _STRUCTURED_BC_OPERATIONS || throw(ArgumentError(
        "Unsupported boundary operation $operation",
    ))
    bootstrap isa Bool || throw(ArgumentError("Boundary bootstrap must be Bool"))
    for name in (:Nx, :Ny, :Nz)
        hasproperty(geometry, name) || throw(ArgumentError("Boundary geometry requires $name"))
        _structured_boundary_integer(getproperty(geometry, name), "Boundary $name"; positive=true)
    end
    for (direction, name) in enumerate((:rx, :ry, :rz))
        hasproperty(geometry, name) || continue
        coordinate = _structured_boundary_integer(
            getproperty(geometry, name), "Boundary geometry $name",
        )
        coordinate == faces.rank_coords[direction] || throw(ArgumentError(
            "Boundary geometry $name disagrees with explicit face ownership",
        ))
    end
    if operation in (:fluid, :fluid_after, :point6_fluid_refresh, :ct_physical_before)
        _require_structured_boundary_fields(fields, (:U, :Q), operation)
    elseif operation in (:face_b, :face_b_after)
        _require_structured_boundary_fields(fields, (:Bx_face, :By_face, :Bz_face), operation)
    else
        _require_structured_boundary_fields(fields, (:Ex_edge, :Ey_edge, :Ez_edge), operation)
    end
    return nothing
end

"""
    BCContext(; fields, geometry, faces, block, step, stage, time, dt,
                phase, operation, bootstrap=false)

Immutable, short-lived local boundary invocation with shallow array borrows.
`operation` names a responsibility, not necessarily its write target:
`:ct_physical_before` re-applies the fluid physical ghosts. Face arrays carry
the existing authoritative magnetic flux and edge arrays the existing EMF
representation. No cell/face/edge shape equivalence is inferred here. The
caller supplies physical time and bootstrap independently of stage or phase.
This context never acquires, copies, completes or commits a resource.
"""
struct BCContext{F,G,B,T,D}
    fields::F
    geometry::G
    faces::B
    block::Int
    step::Int
    stage::Int
    time::T
    dt::D
    phase::Symbol
    operation::Symbol
    bootstrap::Bool

    function BCContext(; fields, geometry, faces, block, step, stage, time, dt,
        phase, operation, bootstrap=false,
    )
        _validate_structured_boundary_metadata(fields, geometry, faces,
            block, step, stage, time, dt, phase, operation, bootstrap)
        return new{typeof(fields),typeof(geometry),typeof(faces),typeof(time),typeof(dt)}(
            fields, geometry, faces, Int(block), Int(step), Int(stage), time, dt,
            phase, operation, bootstrap,
        )
    end
end

# NamedTuple compatibility borrow for unchanged numerical leaves. Its values
# retain the original arrays; this does not grant the provider a whole Block.
boundary_block_borrow(context::BCContext) = merge(context.geometry, context.fields)

struct StructuredBoundaryTypeTable
    block::Int
    values::NTuple{6,Int32}
    present::NTuple{6,Bool}
end

struct StructuredBoundaryParameterTable{P}
    block::Int
    values::P
    present::NTuple{6,Bool}
end

function _structured_boundary_table_face(table, key)
    key isa Tuple{Integer,Integer} || return nothing
    key[1] == table.block && 1 <= key[2] <= 6 || return nothing
    return Int(key[2])
end

function Base.get(table::Union{StructuredBoundaryTypeTable,StructuredBoundaryParameterTable},
    key, default,
)
    face = _structured_boundary_table_face(table, key)
    return face === nothing || !table.present[face] ? default : table.values[face]
end

function Base.getindex(table::Union{StructuredBoundaryTypeTable,StructuredBoundaryParameterTable}, key)
    face = _structured_boundary_table_face(table, key)
    (face === nothing || !table.present[face]) && throw(KeyError(key))
    return table.values[face]
end

function Base.haskey(table::Union{StructuredBoundaryTypeTable,StructuredBoundaryParameterTable}, key)
    face = _structured_boundary_table_face(table, key)
    return face !== nothing && table.present[face]
end

boundary_type_table(context::BCContext) = StructuredBoundaryTypeTable(
    context.block, context.faces.types, context.faces.type_present,
)
boundary_parameter_table(context::BCContext) = StructuredBoundaryParameterTable(
    context.block, context.faces.parameters, context.faces.parameter_present,
)

"""
    StructuredBoundaryProvider(; name=:builtin, contract=:purelocal,
        fluid_after=nothing, ct_physical_before=nothing, face_b_after=nothing,
        bootstrap_q_exchange=false, fluid_transactions=(:ghost,:ghost_filtered))

Private local hooks, each called with one BCContext. `:purelocal` declares no
collective, halo, retained borrow or owned-state commit in a hook. Existing
local device completion inside a legacy numerical adapter remains allowed;
the caller is responsible for honoring that declaration. The bootstrap Q
exchange flag is consumed by the halo layer, not performed by this provider.
Only fluid-after hooks are selected by `fluid_transactions`. The provider
does not replace the caller's builtin fluid/face/edge numerical operation.
"""
struct StructuredBoundaryProvider{F,C,B,P}
    name::Symbol
    contract::Symbol
    fluid_after::F
    ct_physical_before::C
    face_b_after::B
    bootstrap_q_exchange::Bool
    fluid_transactions::P

    function StructuredBoundaryProvider(; name=:builtin, contract=:purelocal,
        fluid_after=nothing, ct_physical_before=nothing, face_b_after=nothing,
        bootstrap_q_exchange=false, fluid_transactions=(:ghost, :ghost_filtered),
    )
        name isa Symbol || throw(ArgumentError("Boundary provider name must be Symbol"))
        contract === :purelocal || throw(ArgumentError(
            "Boundary provider hooks require the :purelocal contract",
        ))
        bootstrap_q_exchange isa Bool || throw(ArgumentError(
            "Boundary bootstrap Q exchange flag must be Bool",
        ))
        fluid_transactions isa Tuple &&
            all(phase -> phase isa Symbol && phase in (:ghost, :ghost_filtered), fluid_transactions) &&
            length(unique(fluid_transactions)) == length(fluid_transactions) ||
            throw(ArgumentError("Fluid transactions must be unique ghost phases"))
        return new{typeof(fluid_after),typeof(ct_physical_before),typeof(face_b_after),
            typeof(fluid_transactions)}(
            name, contract, fluid_after, ct_physical_before, face_b_after,
            bootstrap_q_exchange, fluid_transactions,
        )
    end
end

function apply_structured_boundary_hook!(provider::StructuredBoundaryProvider,
    context::BCContext,
)
    _validate_structured_boundary_metadata(context.fields, context.geometry,
        context.faces, context.block, context.step, context.stage, context.time,
        context.dt, context.phase, context.operation, context.bootstrap)
    hook = if context.operation === :fluid_after &&
              context.phase in provider.fluid_transactions
        provider.fluid_after
    elseif context.operation === :ct_physical_before
        provider.ct_physical_before
    elseif context.operation === :face_b_after
        provider.face_b_after
    else
        nothing
    end
    hook === nothing && return nothing
    applicable(hook, context) || throw(ArgumentError(
        "Boundary hook $(context.operation) must accept one BCContext",
    ))
    hook(context)
    return nothing
end
