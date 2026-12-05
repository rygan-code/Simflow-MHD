using StaticArrays

if !@isdefined(POSITIVITY_POLICY_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "positivity_policy.jl"))
end

@inline _euler_flux_density_valid(density) =
    isfinite(density) && density > zero(density) && density >= density_floor

@inline function euler_primitive_to_conservative(
    state::SVector{5,T}, gamma::T,
) where {T<:AbstractFloat}
    rho, u, v, w, pressure = state
    energy = pressure / (gamma - one(T)) +
        T(0.5) * rho * (u*u + v*v + w*w)
    return SVector{5,T}(rho, rho*u, rho*v, rho*w, energy)
end

@inline function euler_rusanov_flux(
    left::SVector{5,T}, right::SVector{5,T},
    nx::T, ny::T, nz::T, gamma::T,
) where {T<:AbstractFloat}
    if !all(isfinite, left) || !all(isfinite, right)
        return SVector{5,T}(ntuple(_ -> T(NaN), Val(5)))
    end
    if !_euler_flux_density_valid(left[1]) || !_euler_flux_density_valid(right[1])
        return SVector{5,T}(ntuple(_ -> T(NaN), Val(5)))
    end
    rho_left = left[1]
    rho_right = right[1]
    inv_rho_left = inv(rho_left)
    inv_rho_right = inv(rho_right)

    u_left = left[2] * inv_rho_left
    v_left = left[3] * inv_rho_left
    w_left = left[4] * inv_rho_left
    u_right = right[2] * inv_rho_right
    v_right = right[3] * inv_rho_right
    w_right = right[4] * inv_rho_right

    E_kin_left = T(0.5) * rho_left * (u_left*u_left + v_left*v_left + w_left*w_left)
    raw_p_left = (gamma - one(T)) * (left[5] - E_kin_left)
    E_kin_right = T(0.5) * rho_right * (u_right*u_right + v_right*v_right + w_right*w_right)
    raw_p_right = (gamma - one(T)) * (right[5] - E_kin_right)

    if positivity_is_invalid(rho_left, raw_p_left) ||
       positivity_is_invalid(rho_right, raw_p_right)
        return SVector{5,T}(ntuple(_ -> T(NaN), Val(5)))
    end
    pressure_left = raw_p_left
    pressure_right = raw_p_right
    E_left_eff = left[5]
    E_right_eff = right[5]

    normal_velocity_left = u_left*nx + v_left*ny + w_left*nz
    normal_velocity_right = u_right*nx + v_right*ny + w_right*nz
    sound_speed_left = sqrt(gamma * pressure_left * inv_rho_left)
    sound_speed_right = sqrt(gamma * pressure_right * inv_rho_right)
    max_speed = max(
        abs(normal_velocity_left) + sound_speed_left,
        abs(normal_velocity_right) + sound_speed_right,
    )

    flux_left = SVector{5,T}(
        rho_left * normal_velocity_left,
        rho_left*u_left*normal_velocity_left + pressure_left*nx,
        rho_left*v_left*normal_velocity_left + pressure_left*ny,
        rho_left*w_left*normal_velocity_left + pressure_left*nz,
        (E_left_eff + pressure_left) * normal_velocity_left,
    )
    flux_right = SVector{5,T}(
        rho_right * normal_velocity_right,
        rho_right*u_right*normal_velocity_right + pressure_right*nx,
        rho_right*v_right*normal_velocity_right + pressure_right*ny,
        rho_right*w_right*normal_velocity_right + pressure_right*nz,
        (E_right_eff + pressure_right) * normal_velocity_right,
    )
    left_eff = SVector{5,T}(left[1], left[2], left[3], left[4], E_left_eff)
    right_eff = SVector{5,T}(right[1], right[2], right[3], right[4], E_right_eff)
    return T(0.5) * (flux_left + flux_right) -
        T(0.5) * max_speed * (right_eff - left_eff)
end
