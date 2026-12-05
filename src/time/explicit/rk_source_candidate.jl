# Shared, backend-agnostic private source contexts and copy/verify helpers.
# These types live in the configured solver runtime, not the Simflow module.
# An immutable context does not make its borrowed arrays deeply read-only:
# providers may write candidate/energy/internal only. The integrator owns
# seeding, weighting, carrier publication and every evolution-state commit.

"""Reject shared storage without inspecting array contents or moving devices."""
function require_private_source_buffer(candidate, reference, label)
    candidate === nothing && reference !== nothing && error(
        "Private source candidate is missing for $label",
    )
    candidate === nothing && return nothing
    reference === nothing && return candidate
    (candidate === reference || Base.mightalias(candidate, reference)) && error(
        "Private source candidate aliases its reference for $label",
    )
    return candidate
end

function _require_private_source_outputs!(candidate, energy, internal, conservative, primitive)
    for (buffer, name) in ((candidate, "U"), (energy, "energy"), (internal, "internal"))
        buffer === nothing && continue
        require_private_source_buffer(buffer, conservative, "$name/conservative")
        require_private_source_buffer(buffer, primitive, "$name/primitive")
    end
    require_private_source_buffer(candidate, energy, "U/energy")
    require_private_source_buffer(candidate, internal, "U/internal")
    energy === nothing || require_private_source_buffer(energy, internal, "energy/internal")
    return nothing
end

"""
    SourceContext(candidate, conservative; primitive, geometry, interval,
                  time, stage, weight, block, phase=:rk, form=:rate,
                  energy=nothing, internal=nothing)

Short-lived source invocation. Conservative/primitive/geometry are borrowed
read-only by contract; only the private candidate and optional energy/internal
buffers are writable. `:rate` and `:increment` describe RK producer output
before transport weighting. `:integrated_map` describes a split operator's
complete candidate values, including complete carrier values. The context
records the integrator's interval/time/weight without applying them itself.
Array-valued RK intervals are borrowed LTS fields and are never read on host.
"""
struct SourceContext{C,R,P,G,D,T,W,E,I}
    candidate::C
    conservative::R
    primitive::P
    geometry::G
    interval::D
    time::T
    stage::Int
    weight::W
    block::Int
    phase::Symbol
    form::Symbol
    energy::E
    internal::I

    function SourceContext(candidate, conservative;
        primitive, geometry, interval, time, stage::Integer, weight,
        block::Integer, phase::Symbol=:rk, form::Symbol=:rate,
        energy=nothing, internal=nothing,
    )
        if phase == :rk
            stage in 1:3 || throw(ArgumentError("RK source stage must be in 1:3"))
            form in (:rate, :increment) || throw(ArgumentError(
                "RK source form must be :rate or :increment",
            ))
        elseif phase == :split
            stage == 0 || throw(ArgumentError("Split source stage must be 0"))
            form == :integrated_map || throw(ArgumentError(
                "Split source form must be :integrated_map",
            ))
            interval isa Real || throw(ArgumentError("Split source interval must be scalar"))
        else
            throw(ArgumentError("Source phase must be :rk or :split"))
        end
        if interval isa Real
            isfinite(interval) && interval >= zero(interval) || throw(ArgumentError(
                "Source interval must be finite and nonnegative",
            ))
        elseif !(interval isa AbstractArray) || phase != :rk
            throw(ArgumentError("RK source interval must be scalar or an array"))
        end
        time isa Real && isfinite(time) || throw(ArgumentError("Source time must be finite"))
        weight isa Real && isfinite(weight) && zero(weight) <= weight <= one(weight) ||
            throw(ArgumentError("Source weight must be finite and in [0,1]"))
        block >= 0 || throw(ArgumentError("Source block must be nonnegative"))
        candidate === nothing && error("Private source candidate is missing for block $block")
        size(candidate) == size(conservative) || error(
            "RK source scratch shape changed for block $block",
        )
        ndims(candidate) == 4 || throw(ArgumentError("Source candidate must be a 4D cell state"))
        cell_shape = size(candidate)[1:3]
        if interval isa AbstractArray
            ndims(interval) == 3 && size(interval) == cell_shape || throw(ArgumentError(
                "RK local source interval must match the candidate cell shape",
            ))
        end
        for (buffer,name) in ((energy,"energy"),(internal,"internal"))
            buffer === nothing && continue
            ndims(buffer) == 3 && size(buffer) == cell_shape || throw(ArgumentError(
                "Source $name buffer must match the candidate cell shape",
            ))
        end
        _require_private_source_outputs!(candidate, energy, internal, conservative, primitive)
        return new{typeof(candidate),typeof(conservative),typeof(primitive),typeof(geometry),
            typeof(interval),typeof(time),typeof(weight),typeof(energy),typeof(internal)}(
            candidate, conservative, primitive, geometry, interval, time, Int(stage),
            weight, Int(block), phase, form, energy, internal,
        )
    end
end

# Minimal copy/verify helpers for the in-stage RK
# source term, used verbatim by both the production callbacks in
# structured_solver.jl and by the CPU ownership unit test.
#
# These helpers intentionally do NOT own the candidate buffer or its lifecycle
# (no Dict, no get!/get, no allocation).  The production `rk_source` /
# `rk_divergence` callbacks keep their existing `get!`/`get` and allocation
# order; they only delegate the shape-check + `copyto!` step here.  That keeps
# the helpers minimal while sharing the real copy and validation semantics
# between the runtime and the test:
#
#   * `seed_source_candidate!`   — the write role (inside `rk_source`): copy the
#     committed `U` into the candidate.  It never writes the committed `U`.
#   * `publish_source_candidate!`— the publish role (inside `rk_divergence`):
#     copy the candidate back into the committed `U`, explicitly guarding against
#     a missing (`nothing`) candidate.  This is the only production path that
#     copies the in-stage candidate into the committed state.
#
# Both operate on generic arrays via `copyto!` and `size`, so they run unchanged
# on CPU and GPU buffers.  `label` is a caller-supplied context string (the
# production passes `"block $bid"`) used only to make the error messages loud.

# Keep this predicate aligned with the body/bulk/trip/fringe and HIT branches
# of rk_source. In particular, HIT sources do not depend on flow_forcing, and
# CEBL precursor-only forcing (`cebl_forcing == true`) applies zero Deschamps
# forcing on main blocks (`block_id < cebl_main_blocks`).
function structured_rk_source_enabled(
    test_case, flow_forcing, forcing_mode, rotation_active, cebl_forcing;
    fringe_active=false,
    trip_forcing=false,
    block_id=nothing,
    cebl_main_blocks::Integer=5,
)
    deschamps_active = (forcing_mode in (3, 4) || cebl_forcing) &&
        !(cebl_forcing && block_id !== nothing && block_id < cebl_main_blocks)
    return fringe_active || trip_forcing || rotation_active || test_case in ("HIT", "MHDHIT") ||
        (flow_forcing && (forcing_mode in (1, 2) || deschamps_active))
end

"""
    seed_source_candidate!(candidate, committed, label)

Seed the RK source `candidate` with a copy of the committed state `committed`
(`copyto!(candidate, committed)`), after verifying their shapes match by `size`.
Returns the candidate.  The single *writer* role of the in-stage source term;
it never writes the committed state itself.

`label` is a caller context string (e.g. `"block 3"`) used in the error message.
"""
function seed_source_candidate!(candidate, committed, label)
    size(candidate) == size(committed) || error(
        "RK source scratch shape changed for $label",
    )
    require_private_source_buffer(candidate, committed, label)
    copyto!(candidate, committed)
    return candidate
end

"""
    publish_source_candidate!(committed, candidate, label)

Copy the finished RK source `candidate` back into the committed state `committed`
(`copyto!(committed, candidate)`), after verifying the candidate is present and
its shape matches `committed` by `size`.  Errors loudly if `candidate === nothing`
(i.e. the candidate was never seeded before the divergence step).  Returns
`committed`.  The single *publisher* role back into the committed `U`.

`label` is a caller context string (e.g. `"block 3"`) used in the error message.
"""
function publish_source_candidate!(committed, candidate, label)
    candidate === nothing && error(
        "RK source candidate is missing for $label before divergence",
    )
    size(candidate) == size(committed) || error(
        "RK source scratch shape changed for $label",
    )
    require_private_source_buffer(candidate, committed, label)
    copyto!(committed, candidate)
    return committed
end
