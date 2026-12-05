# Pure reference contract for a shared-face electromagnetic power ledger.
# It deliberately does not construct Poynting fluxes from a guessed local
# formula.  It validates the only admissible storage/ownership semantics that
# the later Cartesian Hodge factorization must satisfy.

struct CTSharedPowerFace{T}
    id::Int
    owner::Int
    left_cell::Int
    right_cell::Int
    owner_to_left::Int8
    power::T

    function CTSharedPowerFace(id, owner, left_cell, right_cell,
                               owner_to_left, power::T) where {T}
        left_cell != right_cell || throw(ArgumentError(
            "shared power face must connect two distinct cells",
        ))
        owner_to_left in (-1, 1) || throw(ArgumentError(
            "shared power-face orientation must be -1 or +1",
        ))
        new{T}(Int(id), Int(owner), Int(left_cell), Int(right_cell),
               Int8(owner_to_left), power)
    end
end

function ct_validate_shared_power_faces(faces)
    seen = Dict{Int,CTSharedPowerFace}()
    for face in faces
        haskey(seen, face.id) && throw(ArgumentError(
            "duplicate physical power face id $(face.id)",
        ))
        isfinite(face.power) || throw(ArgumentError(
            "non-finite shared power on face $(face.id)",
        ))
        seen[face.id] = face
    end
    return seen
end

"""Return outward power for a cell; internal faces are automatically opposite."""
function ct_shared_power_divergence(
    faces, cell::Integer, volume::T,
) where {T<:AbstractFloat}
    isfinite(volume) && volume > zero(T) || throw(ArgumentError(
        "cell volume must be finite and positive",
    ))
    total = zero(T)
    for face in faces
        if face.left_cell == cell
            total += face.owner_to_left * face.power
        elseif face.right_cell == cell
            total -= face.owner_to_left * face.power
        end
    end
    return total / volume
end

function ct_shared_power_closure(
    faces, delta_magnetic::AbstractVector{T},
    maxwell_work::AbstractVector{T}, dt::T,
    volumes::AbstractVector{T},
) where {T<:AbstractFloat}
    length(delta_magnetic) == length(maxwell_work) == length(volumes) ||
        throw(DimensionMismatch("cell ledger vectors must have equal length"))
    isfinite(dt) && dt > zero(T) || throw(ArgumentError(
        "time increment must be finite and positive",
    ))
    ct_validate_shared_power_faces(faces)
    residual = similar(delta_magnetic)
    for cell in eachindex(delta_magnetic)
        residual[cell] = delta_magnetic[cell] + dt*maxwell_work[cell] +
            dt*ct_shared_power_divergence(faces, cell, volumes[cell])
    end
    return residual
end

"""Volume-weighted divergence telescopes exactly across internal faces."""
function ct_shared_power_global_balance(
    faces, volumes::AbstractVector{T},
) where {T<:AbstractFloat}
    ct_validate_shared_power_faces(faces)
    total = zero(T)
    for cell in eachindex(volumes)
        total += volumes[cell] *
            ct_shared_power_divergence(faces, cell, volumes[cell])
    end
    return total
end
