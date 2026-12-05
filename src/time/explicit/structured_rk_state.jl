# The hydro and conditioned-energy carriers must share the same RK base,
# including after an operator-split pre-step has changed the active state.
# Copies include allocated ghosts and publish no accepted step or face base.
function snapshot_structured_rk_base!(block)
    copyto!(block.Un, block.U)
    block.E_pert_n === nothing || copyto!(block.E_pert_n, block.E_pert)
    if hasproperty(block, :rho_e_aux_n) && block.rho_e_aux_n !== nothing
        copyto!(block.rho_e_aux_n, block.rho_e_aux)
    end
    return nothing
end

"""Time at which SSP-RK3 stage `stage` evaluates its RHS."""
function structured_rk_source_time(time, dt, stage::Integer)
    stage == 1 && return time
    stage == 2 && return time + dt
    stage == 3 && return time + dt / 2
    throw(ArgumentError("SSP-RK3 has exactly three stages, got $stage"))
end

function structured_rk_weight(::Type{T}, stage::Integer) where {T<:AbstractFloat}
    stage == 1 && return one(T)
    stage == 2 && return T(0.25)
    stage == 3 && return T(2)/T(3)
    throw(ArgumentError("SSP-RK3 has exactly three stages, got $stage"))
end

"""Time represented by the state committed at the end of an SSP-RK3 stage."""
function structured_rk_output_time(time, dt, stage::Integer)
    stage in (1, 2, 3) ||
        throw(ArgumentError("SSP-RK3 has exactly three stages, got $stage"))
    return time + (stage == 2 ? dt / 2 : dt)
end

# A derived scalar value, not another clock or dt owner. Materialize only
# after prepare has selected current_dt, and borrow a fresh value at an
# operation boundary. It owns no arrays and does not publish a physical step.
struct StructuredRKStepParameters{T<:AbstractFloat}
    step::Int
    time::T
    dt::T
end

function structured_rk_step_parameters(state)
    return StructuredRKStepParameters(
        Int(state[:tt]), state[:active_time], state[:current_dt],
    )
end

structured_rk_source_time(parameters::StructuredRKStepParameters, stage::Integer) =
    structured_rk_source_time(parameters.time, parameters.dt, stage)
structured_rk_output_time(parameters::StructuredRKStepParameters, stage::Integer) =
    structured_rk_output_time(parameters.time, parameters.dt, stage)

"""Physical SSP-RK3 stage scalars; LTS callers retain their pseudo-time branch."""
function structured_rk_stage_parameters(parameters::StructuredRKStepParameters{T},
                                        stage::Integer) where {T}
    return (; step=parameters.step, stage=Int(stage), dt=parameters.dt,
        rhs_time=structured_rk_source_time(parameters.time, parameters.dt, stage),
        output_time=structured_rk_output_time(parameters.time, parameters.dt, stage),
        weight=structured_rk_weight(T, stage))
end
