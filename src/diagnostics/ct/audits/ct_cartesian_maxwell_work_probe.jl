# D1.2C — forward Maxwell-work input contract for the Cartesian audit.
#
# This reference layer consumes an already assembled conservative increment of
# the electromagnetic momentum equation. It does not reconstruct that
# increment from U5, a cell residual, or a guessed face energy flux. The caller
# remains responsible for supplying the production Maxwell face-flux sum with
# its orientation and RK stage weight applied.

if !@isdefined(ct_maxwell_kinetic_work)
    include(joinpath(@__DIR__, "..", "..", "..", "numerics", "ct", "energy", "ct_hodge_adjoint_power.jl"))
end

struct CTMaxwellWorkConnected end

"""Return the exact discrete kinetic work rate for a supplied EM increment.

`delta_m_em` is the conservative electromagnetic increment over `dt`, usually
`-dt * inv_volume * oriented_face_sum(F_maxwell)`. The result is a power rate;
the accompanying increment is retained for the stage ledger.
"""
function ct_maxwell_work_rate(
    kinetic_before::AbstractVector{T},
    kinetic_after::AbstractVector{T},
    delta_m_em::AbstractVector{T},
    dt::T,
) where {T<:AbstractFloat}
    isfinite(dt) && dt > zero(T) || throw(ArgumentError(
        "time increment must be finite and positive",
    ))
    length(kinetic_before) == 4 && length(kinetic_after) == 4 ||
        throw(DimensionMismatch("kinetic states must be [rho,mx,my,mz]"))
    length(delta_m_em) == 4 || throw(DimensionMismatch(
        "electromagnetic increment must be [drho,dmx,dmy,dmz]",
    ))
    work_increment = ct_maxwell_kinetic_work(
        kinetic_before, kinetic_after, delta_m_em,
    )
    return (
        status=CTMaxwellWorkConnected(),
        work_increment=work_increment,
        work_rate=work_increment/dt,
    )
end

"""Assemble a cell EM momentum increment from oriented face flux totals.

Each tuple entry is an outward-positive momentum flux vector for one physical
face. The sum is performed once per cell; no second momentum update is made.
"""
function ct_maxwell_momentum_increment(
    outward_face_fluxes::AbstractVector{<:AbstractVector{T}},
    dt::T,
    inv_volume::T,
) where {T<:AbstractFloat}
    length(outward_face_fluxes) > 0 || throw(ArgumentError(
        "at least one face flux is required",
    ))
    isfinite(dt) && dt > zero(T) || throw(ArgumentError(
        "time increment must be finite and positive",
    ))
    isfinite(inv_volume) && inv_volume > zero(T) || throw(ArgumentError(
        "inverse volume must be finite and positive",
    ))
    total = zeros(T, 4)
    for flux in outward_face_fluxes
        length(flux) == 4 || throw(DimensionMismatch(
            "each face flux must be [mass,mx,my,mz]",
        ))
        total .+= flux
    end
    # The ideal electromagnetic momentum flux has zero mass component. Keep
    # the general four-component form for auditability and split extensions.
    return -dt*inv_volume .* total
end
