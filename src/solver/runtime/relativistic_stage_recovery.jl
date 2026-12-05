struct RMHDStageRecoveryFailure{T} <: Exception
    stage::Int
    cell::CartesianIndex{3}
    recovery::RelativisticHydro.MagneticPrimitiveRecovery{T}
    conservative::SVector{8,T}
end

function Base.showerror(output::IO,failure::RMHDStageRecoveryFailure)
    print(output,"RMHD stage ",failure.stage," cell ",Tuple(failure.cell),
        " recovery failed: ",failure.recovery.status,"; iterations=",failure.recovery.iterations,
        "; residual=",failure.recovery.residual,"; roundtrip=",failure.recovery.roundtrip_error)
end

function _rmhd_recover_stage!(state::RMHDStructuredStageState{T},model,
    geometry,stage;rtol::T,max_iterations::Int,recovery_cells=CartesianIndices(geometry.dimensions)) where {T}
    maximum_iterations = 0
    for cell in recovery_cells
        index = cell+CartesianIndex(NG,NG,NG)
        conservative = _rmhd_stage_conservative(state,geometry,index)
        recovery = RelativisticHydro.recover_primitive(model,conservative;rtol,max_iterations)
        recovery.status == RelativisticHydro.RecoverySuccess ||
            throw(RMHDStageRecoveryFailure(stage,cell,recovery,conservative))
        for component in 1:8
            state.primitive[index,component] = recovery.primitive[component]
        end
        maximum_iterations = max(maximum_iterations,recovery.iterations)
    end
    return maximum_iterations
end

function _rmhd_validate_initial_state(state::RMHDStructuredStageState{T},model,geometry,rtol) where {T}
    for cell in CartesianIndices(geometry.dimensions)
        index = cell+CartesianIndex(NG,NG,NG)
        primitive = SVector{8,T}(ntuple(component -> state.primitive[index,component],8))
        reconstructed = RelativisticHydro.primitive_to_conservative(model,primitive)
        magnetic = _rmhd_stage_cell_magnetic(state,geometry,index)
        actual = SVector{8,T}(ntuple(component -> component <= 5 ? state.U[index,component] : magnetic[component-5],8))
        all(isfinite,actual) && maximum(abs,reconstructed-actual) <= T(8)*rtol*maximum(abs,actual) ||
            throw(ArgumentError("initial RMHD U, primitive and authoritative CT faces disagree at $cell"))
    end
    return nothing
end
