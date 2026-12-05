struct ReferenceStepFailure <: Exception
    stage::Int
    cell::Int
    reason::String
end

function Base.showerror(stream::IO, failure::ReferenceStepFailure)
    print(stream,"SRHD stage $(failure.stage), cell $(failure.cell): $(failure.reason)")
end

function _recover_reference_stage(model, conservative, stage)
    primitive = similar(conservative)
    for cell in eachindex(conservative)
        recovered = recover_primitive(model,conservative[cell])
        recovered.status == RecoverySuccess ||
            throw(ReferenceStepFailure(stage,cell,"primitive recovery $(recovered.status)"))
        primitive[cell] = recovered.primitive
    end
    return primitive
end

function _reference_step(model::GammaLawSRHD{T}, initial, initial_operator, dt::T,
    dx::T, cfl::T, boundary, spatial_order, time_integrator) where {T}
    function rhs(conservative, stage)
        operator = if stage == 1
            initial_operator
        else
            primitive = _recover_reference_stage(model,conservative,stage)
            _reference_spatial_operator(model,primitive,dx,boundary,spatial_order)
        end
        dt*operator.max_speed <= cfl*dx*(one(T)+T(64)*eps(T)) ||
            throw(ReferenceStepFailure(stage,0,"stage wave speed exceeds CFL"))
        return operator
    end
    advanced = if time_integrator == :ssprk3
        ssprk3_step(initial,dt,rhs)
    else
        operator = rhs(initial,1)
        (state=initial .+ dt .* operator.derivative, boundary_exchange=dt*operator.boundary_rate)
    end
    primitive = _recover_reference_stage(model,advanced.state,4)
    return (; advanced.state, advanced.boundary_exchange, primitive)
end
