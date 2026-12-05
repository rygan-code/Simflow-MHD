function rmhd_cartesian_spacing(config,::Type{T}) where {T<:AbstractFloat}
    spacing=ntuple(axis -> T((config.mesh.upper[axis]-config.mesh.lower[axis])/config.mesh.cells[axis]),3)
    volume=prod(spacing)
    all(value -> isfinite(value) && value>0,spacing) && isfinite(volume) && volume>0 &&
        isfinite(inv(volume)) || throw(ArgumentError("RMHD Cartesian metric is not representable in the selected precision"))
    all(axis -> isfinite(T(config.mesh.lower[axis])) && isfinite(T(config.mesh.upper[axis])) &&
        T(config.mesh.lower[axis])+spacing[axis]>T(config.mesh.lower[axis]),1:3) ||
        throw(ArgumentError("RMHD Cartesian coordinates lose cell spacing in the selected precision"))
    return spacing
end

function rmhd_cartesian_stage_geometry(config,::Type{T}) where {T<:AbstractFloat}
    return rmhd_cartesian_stage_geometry(config.mesh.cells,rmhd_cartesian_spacing(config,T))
end

function rmhd_cartesian_stage_geometry(dimensions::NTuple{3,Int},spacing::NTuple{3,T}) where {T<:AbstractFloat}
    volume=prod(spacing)
    areas=ntuple(axis -> volume/spacing[axis],3)
    all(area -> isfinite(area) && area > 0,areas) ||
        throw(ArgumentError("RMHD Cartesian face areas are not representable in the selected precision"))
    cells=dimensions .+ 2NG
    metrics=ntuple(12) do component
        axis=(component-1)÷4+1
        local_component=(component-1)%4
        value=local_component==0 ? areas[axis] : T(local_component==axis)
        return fill(value,(cells .+ 1)...)
    end
    return RMHDStructuredStageGeometry(dimensions,fill(inv(volume),cells...),metrics)
end
