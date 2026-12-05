# ============================================================================
# Prescribed external magnetic-field initialization
#
# V1 semantics: the field is supplied as a divergence-free vector potential
# during CT initialization, then released to the self-consistent CT-MHD
# evolution. This is an initial background field, not a continuously powered
# coil model.
# ============================================================================

struct AxisymmetricMagneticNozzleField{T<:AbstractFloat}
    B0::T
    x0::T
    length::T
    expansion_ratio::T
end

# Exact vacuum-field model used by Sheth et al. (2025). The solver axis is
# x; y-z form the cylindrical cross-section. Keeping this separate preserves
# the existing finite-solenoid and tanh models.
struct BesselMagneticNozzleField{T<:AbstractFloat}
    B0::T
    x0::T
    length::T
    alpha::T
end

# Finite-length solenoid model used by the Lorzel-Mikellides benchmark.
# The field is normalized to B0 at the coil center, while the geometry is
# retained in SI length units. The circular Biot-Savart integral is evaluated
# in a local meridional plane so rotational covariance is exact on every mesh.
const FINITE_SOLENOID_AZIMUTHAL_SEGMENTS = Int32(128)

struct FiniteSolenoidMagneticField{T<:AbstractFloat}
    B0::T
    x_center::T
    coil_radius::T
    coil_length::T
    turns::Int32
    function FiniteSolenoidMagneticField{T}(
        B0::T, x_center::T, coil_radius::T, coil_length::T, turns::Integer,
    ) where {T<:AbstractFloat}
        isfinite(B0) || throw(ArgumentError("B0 must be finite"))
        isfinite(x_center) || throw(ArgumentError("x_center must be finite"))
        isfinite(coil_radius) && coil_radius > zero(T) || throw(ArgumentError(
            "coil radius must be finite and positive",
        ))
        isfinite(coil_length) && coil_length > zero(T) || throw(ArgumentError(
            "coil length must be finite and positive",
        ))
        0 < turns <= typemax(Int32) || throw(ArgumentError(
            "turns must be positive and fit in Int32",
        ))
        return new{T}(B0, x_center, coil_radius, coil_length, Int32(turns))
    end
end

function FiniteSolenoidMagneticField(
    B0::T, x_center::T, coil_radius::T, coil_length::T, turns::Integer,
) where {T<:AbstractFloat}
    return FiniteSolenoidMagneticField{T}(
        B0, x_center, coil_radius, coil_length, turns,
    )
end

function FiniteSolenoidMagneticField(
    B0::Real, x_center::Real, coil_radius::Real, coil_length::Real,
    turns::Integer,
)
    values = promote(
        float(B0), float(x_center), float(coil_radius), float(coil_length),
    )
    return FiniteSolenoidMagneticField(values..., turns)
end

@inline function _finite_solenoid_center_field_per_current(
    coil_radius::T, coil_length::T, turns::Int32,
) where {T}
    value = zero(T)
    half_length = coil_length / 2
    for turn in Int32(0):(turns - Int32(1))
        x_turn = -half_length + (T(turn) + T(0.5)) * coil_length / T(turns)
        value += coil_radius^2 /
            (T(2) * (coil_radius^2 + x_turn^2)^(T(1.5)))
    end
    return value
end


@inline function finite_solenoid_external_field_components(
    B0::T, x_center::T, coil_radius::T, coil_length::T, turns::Int32,
    x, y, z,
) where {T}
    current_scale = B0 / _finite_solenoid_center_field_per_current(
        coil_radius, coil_length, turns,
    )
    nseg = FINITE_SOLENOID_AZIMUTHAL_SEGMENTS
    dphi = T(2) * T(pi) / T(nseg)
    value_type = promote_type(T, typeof(x), typeof(y), typeof(z))
    bx = zero(value_type)
    br = zero(value_type)
    radius = sqrt(y*y + z*z)
    half_length = coil_length / 2
    for turn in Int32(0):(turns - Int32(1))
        x_turn = x_center - half_length +
            (T(turn) + T(0.5)) * coil_length / T(turns)
        for segment in Int32(0):(nseg - Int32(1))
            phi = (T(segment) + T(0.5)) * dphi
            source_y = coil_radius * cos(phi)
            source_z = coil_radius * sin(phi)
            dx = x - x_turn
            dy = radius - source_y
            dz = -source_z
            r2 = dx*dx + dy*dy + dz*dz + T(1.0e-18)
            inv_r3 = inv(r2 * sqrt(r2))
            dl_y = -coil_radius * sin(phi) * dphi
            dl_z = coil_radius * cos(phi) * dphi
            bx += (dl_y*dz - dl_z*dy) * inv_r3
            br += dl_z * dx * inv_r3
        end
    end
    coefficient = current_scale / (T(4) * T(pi))
    radial_scale = radius > zero(radius) ? coefficient*br/radius : zero(value_type)
    return coefficient*bx, radial_scale*y, radial_scale*z
end

@inline function modified_bessel_i0_small(x)
    T = typeof(x)
    isfinite(x) || return T(NaN)
    ax = abs(x)
    if ax <= T(20)
        q = ax * ax / T(4)
        term = one(T)
        value = term
        for m in 1:64
            mm = T(m)
            term *= q / (mm * mm)
            value += term
            abs(term) <= eps(T) * abs(value) && break
        end
        return value
    end
    # Hankel large-argument asymptotic expansion (convergent to machine precision for ax > 20).
    inv_8x = inv(T(8) * ax)
    term = one(T)
    series = one(T)
    for k in 1:12
        t = T(2 * k - 1)
        term *= (t * t) * inv_8x / T(k)
        series += term
    end
    return exp(ax) / sqrt(T(2) * T(pi) * ax) * series
end

@inline function modified_bessel_i1_small(x)
    T = typeof(x)
    isfinite(x) || return T(NaN)
    ax = abs(x)
    sign_x = x < zero(T) ? -one(T) : one(T)
    if ax <= T(20)
        q = ax * ax / T(4)
        term = ax / T(2)
        value = term
        for m in 1:64
            mm = T(m)
            term *= q / (mm * (mm + one(T)))
            value += term
            abs(term) <= eps(T) * abs(value) && break
        end
        return sign_x * value
    end
    inv_8x = inv(T(8) * ax)
    term = one(T)
    series = one(T)
    for k in 1:12
        t = T(2 * k - 1)
        term *= (t * t - T(4)) * inv_8x / T(k)
        series += term
    end
    return sign_x * (exp(ax) / sqrt(T(2) * T(pi) * ax) * series)
end

@inline function bessel_magnetic_nozzle_field_components(
    B0, x0, length, alpha, x, y, z,
)
    radius = sqrt(y*y + z*z)
    wavenumber = typeof(x)(2) * typeof(x)(pi) / length
    phase = wavenumber * (x - x0)
    argument = wavenumber * radius
    i0 = modified_bessel_i0_small(argument)
    i1 = modified_bessel_i1_small(argument)
    bx = B0 * (one(B0) - alpha*cos(phase)*i0)
    br = -B0 * alpha*sin(phase)*i1
    if radius > zero(radius)
        by = br * y / radius
        bz = br * z / radius
    else
        by = zero(br)
        bz = zero(br)
    end
    return bx, by, bz
end

@inline function bessel_magnetic_nozzle_vector_potential(
    B0, x0, length, alpha, x, y, z,
)
    radius = sqrt(y*y + z*z)
    wavenumber = typeof(x)(2) * typeof(x)(pi) / length
    phase = wavenumber * (x - x0)
    i1 = modified_bessel_i1_small(wavenumber * radius)
    aphi = B0 / typeof(x)(2) * (
        radius - alpha * length / typeof(x)(pi) * cos(phase) * i1
    )
    if radius > zero(radius)
        ay = -aphi * z / radius
        az = aphi * y / radius
    else
        ay = zero(aphi)
        az = zero(aphi)
    end
    return SVector{3,typeof(aphi)}(zero(aphi), ay, az)
end
@inline function finite_solenoid_external_vector_potential(
    B0::T, x_center::T, coil_radius::T, coil_length::T, turns::Int32,
    x, y, z,
) where {T}
    current_scale = B0 / _finite_solenoid_center_field_per_current(
        coil_radius, coil_length, turns,
    )
    nseg = FINITE_SOLENOID_AZIMUTHAL_SEGMENTS
    dphi = T(2) * T(pi) / T(nseg)
    value_type = promote_type(T, typeof(x), typeof(y), typeof(z))
    a_phi = zero(value_type)
    radius = sqrt(y*y + z*z)
    half_length = coil_length / 2
    for turn in Int32(0):(turns - Int32(1))
        x_turn = x_center - half_length +
            (T(turn) + T(0.5)) * coil_length / T(turns)
        for segment in Int32(0):(nseg - Int32(1))
            phi = (T(segment) + T(0.5)) * dphi
            source_y = coil_radius * cos(phi)
            source_z = coil_radius * sin(phi)
            dx = x - x_turn
            dy = radius - source_y
            dz = -source_z
            inv_r = inv(sqrt(dx*dx + dy*dy + dz*dz + T(1.0e-18)))
            dl_z = coil_radius * cos(phi) * dphi
            a_phi += dl_z * inv_r
        end
    end
    coefficient = current_scale / (T(4) * T(pi))
    azimuthal_scale = radius > zero(radius) ?
        coefficient*a_phi/radius : zero(value_type)
    return SVector{3,typeof(azimuthal_scale)}(
        zero(azimuthal_scale), -azimuthal_scale*z, azimuthal_scale*y,
    )
end


@inline function magnetic_nozzle_field(
    field::FiniteSolenoidMagneticField, x, y, z, time=zero(field.B0),
)
    return SVector{3}(
        finite_solenoid_external_field_components(
            field.B0, field.x_center, field.coil_radius, field.coil_length,
            field.turns, x, y, z,
        )..., 
    )
end

@inline function magnetic_nozzle_vector_potential(
    field::FiniteSolenoidMagneticField, x, y, z,
    time=zero(field.B0),
)
    return finite_solenoid_external_vector_potential(
        field.B0, field.x_center, field.coil_radius, field.coil_length,
        field.turns, x, y, z,
    )
end

@inline function (field::FiniteSolenoidMagneticField)(x, y, z, time=zero(field.B0))
    return magnetic_nozzle_vector_potential(field, x, y, z, time)
end

function AxisymmetricMagneticNozzleField(
    B0::T, x0::T, length::T, expansion_ratio::T,
) where {T<:AbstractFloat}
    isfinite(B0) || throw(ArgumentError("B0 must be finite"))
    isfinite(x0) || throw(ArgumentError("x0 must be finite"))
    isfinite(length) && length > zero(T) || throw(ArgumentError(
        "magnetic nozzle length must be finite and positive",
    ))
    isfinite(expansion_ratio) && expansion_ratio >= one(T) || throw(ArgumentError(
        "magnetic nozzle expansion_ratio must be finite and at least one",
    ))
    return AxisymmetricMagneticNozzleField{T}(
        B0, x0, length, expansion_ratio,
    )
end

function AxisymmetricMagneticNozzleField(
    B0::Real, x0::Real, length::Real, expansion_ratio::Real,
)
    values = promote(float(B0), float(x0), float(length), float(expansion_ratio))
    return AxisymmetricMagneticNozzleField(values...)
end

function BesselMagneticNozzleField(
    B0::T, x0::T, length::T, alpha::T,
) where {T<:AbstractFloat}
    isfinite(B0) || throw(ArgumentError("B0 must be finite"))
    isfinite(x0) || throw(ArgumentError("x0 must be finite"))
    isfinite(length) && length > zero(T) || throw(ArgumentError(
        "magnetic nozzle length must be finite and positive",
    ))
    isfinite(alpha) && zero(T) <= alpha <= one(T) || throw(ArgumentError(
        "Bessel nozzle alpha must be in [0, 1]",
    ))
    return BesselMagneticNozzleField{T}(B0, x0, length, alpha)
end

function BesselMagneticNozzleField(
    B0::Real, x0::Real, length::Real, alpha::Real,
)
    values = promote(float(B0), float(x0), float(length), float(alpha))
    return BesselMagneticNozzleField(values...)
end

@inline function magnetic_nozzle_profile(field::AxisymmetricMagneticNozzleField, x)
    ξ = (x - field.x0) / field.length
    downstream_fraction = inv(field.expansion_ratio)
    transition = (one(ξ) + tanh(ξ)) / 2
    profile = one(ξ) - (one(ξ) - downstream_fraction) * transition
    derivative = -(one(ξ) - downstream_fraction) *
        (one(ξ) - tanh(ξ)^2) / (2 * field.length)
    return profile, derivative
end

"""Return the divergence-free Cartesian magnetic field of the nozzle model."""
@inline function magnetic_nozzle_field(
    field::AxisymmetricMagneticNozzleField, x, y, z, time=zero(field.B0),
)
    profile, derivative = magnetic_nozzle_profile(field, x)
    scale = field.B0
    return SVector{3,typeof(scale * profile)}(
        scale * profile,
        -scale * derivative * y / 2,
        -scale * derivative * z / 2,
    )
end

@inline function magnetic_nozzle_field(
    field::BesselMagneticNozzleField, x, y, z, time=zero(field.B0),
)
    return SVector{3}(
        bessel_magnetic_nozzle_field_components(
            field.B0, field.x0, field.length, field.alpha, x, y, z,
        )...,
    )
end

"""
Return an axisymmetric vector potential whose curl is
`magnetic_nozzle_field(field, x, y, z, time)`.

The potential is regular on the nozzle axis and therefore avoids the
coordinate singularity of an explicit azimuthal `A_phi` expression.
"""
@inline function magnetic_nozzle_vector_potential(
    field::AxisymmetricMagneticNozzleField, x, y, z,
    time=zero(field.B0),
)
    profile, _ = magnetic_nozzle_profile(field, x)
    scale = field.B0 * profile / 2
    return SVector{3,typeof(scale * y)}(
        zero(scale),
        -scale * z,
        scale * y,
    )
end

@inline function magnetic_nozzle_vector_potential(
    field::BesselMagneticNozzleField, x, y, z,
    time=zero(field.B0),
)
    return bessel_magnetic_nozzle_vector_potential(
        field.B0, field.x0, field.length, field.alpha, x, y, z,
    )
end

@inline function (field::AxisymmetricMagneticNozzleField)(
    x, y, z, time=zero(field.B0),
)
    return magnetic_nozzle_vector_potential(field, x, y, z, time)
end

@inline function (field::BesselMagneticNozzleField)(
    x, y, z, time=zero(field.B0),
)
    return magnetic_nozzle_vector_potential(field, x, y, z, time)
end

