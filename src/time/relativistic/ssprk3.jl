function _rk_combination(base, base_weight, stage, stage_weight, derivative, derivative_weight)
    return base_weight .* base .+ stage_weight .* stage .+ derivative_weight .* derivative
end

function ssprk3_step(initial, dt::T, rhs; combine=_rk_combination) where {T<:AbstractFloat}
    first_rhs = rhs(initial, 1)
    first_stage = combine(initial,one(T),initial,zero(T),first_rhs.derivative,dt)
    second_rhs = rhs(first_stage, 2)
    second_stage = combine(initial,T(3)/T(4),first_stage,T(1)/T(4),second_rhs.derivative,dt/T(4))
    third_rhs = rhs(second_stage, 3)
    final_state = combine(initial,T(1)/T(3),second_stage,T(2)/T(3),third_rhs.derivative,T(2)*dt/T(3))
    boundary_exchange = dt * (first_rhs.boundary_rate/T(6) +
        second_rhs.boundary_rate/T(6) + T(2)*third_rhs.boundary_rate/T(3))
    return (; state=final_state, boundary_exchange)
end
