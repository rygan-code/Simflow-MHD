struct MagneticStepFailure <: Exception
    stage::Int
    cell::Int
    reason::String
end

function Base.showerror(stream::IO, failure::MagneticStepFailure)
    print(stream,"RMHD stage $(failure.stage), cell $(failure.cell): $(failure.reason)")
end

function _recover_magnetic_stage(model, conservative, stage)
    primitive = similar(conservative)
    for cell in eachindex(conservative)
        result = recover_primitive(model,conservative[cell])
        result.status == RecoverySuccess || throw(MagneticStepFailure(stage,cell,
            "$(result.status), residual=$(result.residual), pressure_roundoff=$(result.pressure_roundoff)"))
        primitive[cell] = result.primitive
    end
    return primitive
end

function _rmhd_reference_step(model, initial, initial_operator, dt::T, dx::T,
    cfl::T, boundary, spatial_order, time_integrator;
    riemann::Symbol=:hll, velocity_reconstruction::Symbol=:velocity) where {T}
    function rhs(conservative, stage)
        operator = stage == 1 ? initial_operator : _reference_spatial_operator(
            model, _recover_magnetic_stage(model, conservative, stage),
            dx, boundary, spatial_order; riemann, velocity_reconstruction, conservative,
        )
        dt * operator.max_speed <= cfl * dx * (one(T) + T(64) * eps(T)) ||
            throw(MagneticStepFailure(stage, 0, "stage wave speed exceeds CFL"))
        return operator
    end
    advanced = if time_integrator == :ssprk3
        ssprk3_step(initial,dt,rhs;combine=_rmhd_1d_combination)
    else
        operator = rhs(initial,1)
        (state=_rmhd_1d_combination(initial,one(T),initial,zero(T),operator.derivative,dt),
            boundary_exchange=dt*operator.boundary_rate)
    end
    primitive = _recover_magnetic_stage(model,advanced.state,4)
    return (; advanced.state,advanced.boundary_exchange,primitive)
end
