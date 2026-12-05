Base.@noinline function _rmhd_stage_cell_magnetic_general(state,geometry,index)
    area_vectors = ntuple(Val(6)) do face
        axis = (face+1)÷2
        location = isodd(face) ? index : index+CartesianIndex(ntuple(direction -> direction == axis ? 1 : 0,3))
        offset = 4(axis-1)
        return geometry.metrics[offset+1][location]*
            SVector(ntuple(component -> geometry.metrics[offset+component+1][location],3))
    end
    fluxes = ntuple(Val(6)) do face
        axis = (face+1)÷2
        location = isodd(face) ? index : index+CartesianIndex(ntuple(direction -> direction == axis ? 1 : 0,3))
        return state.faces[axis][location]
    end
    return ct_recover_cell_b(area_vectors...,fluxes...)
end

@inline function _rmhd_stage_cell_magnetic(state,geometry,index)
    m = geometry.metrics
    T = eltype(state.U)
    z = zero(T)
    u = one(T)
    ip1 = index + CartesianIndex(1, 0, 0)
    jp1 = index + CartesianIndex(0, 1, 0)
    kp1 = index + CartesianIndex(0, 0, 1)
    @inbounds begin
        axis_aligned =
            m[2][index] == u && m[3][index] == z && m[4][index] == z &&
            m[2][ip1]   == u && m[3][ip1]   == z && m[4][ip1]   == z &&
            m[6][index] == z && m[7][index] == u && m[8][index] == z &&
            m[6][jp1]   == z && m[7][jp1]   == u && m[8][jp1]   == z &&
            m[10][index] == z && m[11][index] == z && m[12][index] == u &&
            m[10][kp1]   == z && m[11][kp1]   == z && m[12][kp1]   == u
        if axis_aligned
            ax_lo = m[1][index]; ax_hi = m[1][ip1]
            ay_lo = m[5][index]; ay_hi = m[5][jp1]
            az_lo = m[9][index]; az_hi = m[9][kp1]
            ax = ax_lo + ax_hi
            ay = ay_lo + ay_hi
            az = az_lo + az_hi
            if ax_lo > z && ax_hi > z && isfinite(ax) &&
               ay_lo > z && ay_hi > z && isfinite(ay) &&
               az_lo > z && az_hi > z && isfinite(az)
                bx = state.faces[1][index] / ax + state.faces[1][ip1] / ax
                by = state.faces[2][index] / ay + state.faces[2][jp1] / ay
                bz = state.faces[3][index] / az + state.faces[3][kp1] / az
                if isfinite(bx) && isfinite(by) && isfinite(bz)
                    return SVector{3,T}(bx, by, bz)
                end
            end
        end
    end
    return _rmhd_stage_cell_magnetic_general(state, geometry, index)
end

@inline function _rmhd_stage_conservative(state,geometry,index)
    magnetic=_rmhd_stage_cell_magnetic(state,geometry,index)
    return SVector(ntuple(c -> c<=5 ? state.U[index,c] : magnetic[c-5],Val(8)))
end
