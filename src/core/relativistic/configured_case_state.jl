mutable struct RMHDConfiguredRunState{T<:AbstractFloat,M,W}
    model::M
    wave::W
    geometry::RMHDStructuredStageGeometry{T}
    state::RMHDStructuredStageState{T}
    workspace::RMHDStageWorkspace{T}
    spacing::NTuple{3,T}
    initial_integral::SVector{8,T}
    time::T
    steps::Int
    maximum_iterations::Int
    last_dt::T
    checkpoint::Any
    services::Any
end

# Retain the original initialization signature; no accepted interval is recorded
# until advance_rmhd_configured_state! successfully accepts a step.
function RMHDConfiguredRunState(model, wave, geometry, state, workspace, spacing,
                                initial_integral, time, steps, maximum_iterations)
    return RMHDConfiguredRunState(model, wave, geometry, state, workspace, spacing,
        initial_integral, time, steps, maximum_iterations, zero(time), nothing, nothing)
end
