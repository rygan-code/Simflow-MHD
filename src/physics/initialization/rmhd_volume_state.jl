"""Initialize detached RMHD authority on a nondegenerate periodic Cartesian block.

`conserved` stores five cell means. Each flux array stores one area-integrated
low face per cell, oriented in the positive logical direction. The periodic
high-side face is a copy of the unique low-side seam face.
"""
function initialize_rmhd_volume_state(config, model::RelativisticHydro.GammaLawRMHD{T},
    conserved::AbstractArray{T,4}, fluxes::NTuple{3,AbstractArray{T,3}}) where {T}
    cells = config.mesh.cells
    config.mesh.kind === :cartesian && all(>=(2),cells) ||
        throw(ArgumentError("volume RMHD requires nondegenerate Cartesian geometry on all three axes"))
    NG >= 1 && NG == config.structured.ghost_width &&
        all(==(:periodic),config.mesh.boundaries) && all(config.structured.periodic) ||
        throw(ArgumentError("volume RMHD initialization requires periodic boundaries and the configured ghost width"))
    _rmhd_validate_volume_initial(conserved,fluxes,cells)
    geometry = rmhd_cartesian_stage_geometry(config,T)
    state = RMHDStructuredStageState(geometry)
    _install_rmhd_volume_initial!(state,geometry,model,conserved,fluxes)
    return (;state,geometry)
end

function _rmhd_validate_volume_initial(conserved::AbstractArray{T,4},fluxes,cells) where {T}
    periodic_fluxes = all(phi -> size(phi)==cells,fluxes)
    full_fluxes = all(a -> size(fluxes[a])==_rmhd_stage_face_dimensions(cells,a),1:3)
    size(conserved) == (cells...,5) && (periodic_fluxes || full_fluxes) ||
        throw(DimensionMismatch("expected five cell means and three volume face-flux arrays"))
    all(isfinite,conserved) && all(phi -> all(isfinite,phi),fluxes) ||
        throw(ArgumentError("nonfinite volume RMHD authority"))

    for cell in CartesianIndices(cells)
        low = ntuple(a -> fluxes[a][cell],3)
        high = ntuple(3) do axis
            face = CartesianIndex(ntuple(d -> d==axis ? (periodic_fluxes ? mod1(cell[d]+1,cells[d]) : cell[d]+1) : cell[d],3))
            fluxes[axis][face]
        end
        imbalance = sum(high .- low)
        scale = max(maximum(abs,low),maximum(abs,high))
        abs(imbalance) <= T(512)*eps(T)*scale ||
            throw(ArgumentError("volume RMHD face fluxes violate discrete divergence at $cell"))
    end
    return nothing
end

function _install_rmhd_volume_initial!(state::RMHDStructuredStageState{T},geometry,model,conserved,fluxes;
    boundary=nothing) where {T}
    cells = geometry.dimensions
    periodic_fluxes = all(phi -> size(phi)==cells,fluxes)
    owned = ntuple(d -> NG+1:NG+cells[d],3)
    view(state.U,owned...,:) .= conserved
    offset = CartesianIndex(NG,NG,NG)
    for axis in 1:3, face in CartesianIndices(_rmhd_stage_face_dimensions(cells,axis))
        source = CartesianIndex(ntuple(d -> if periodic_fluxes
            mod1(face[d],cells[d])
        elseif d==axis && boundary!==nothing && boundary.periodic[axis] && face[d]==cells[d]+1
            1
        else
            face[d]
        end,3))
        state.faces[axis][face+offset] = fluxes[axis][source]
    end
    rtol = T(32)*eps(T)
    if boundary === nothing
        rmhd_cartesian_periodic_stage_ghosts!(state,geometry,0,zero(T),:faces)
        iterations = _rmhd_recover_stage!(state,model,geometry,0;rtol,max_iterations=160)
        rmhd_cartesian_periodic_stage_ghosts!(state,geometry,0,zero(T),:primitive)
    else
        rmhd_stage_boundary_ghosts!(state,geometry,0,zero(T),:faces,boundary,model)
        iterations = _rmhd_recover_stage!(state,model,geometry,0;rtol,max_iterations=160,
            recovery_cells=_rmhd_boundary_recovery_cells(geometry,boundary))
        rmhd_stage_boundary_ghosts!(state,geometry,0,zero(T),:primitive,boundary,model)
    end
    _rmhd_validate_initial_state(state,model,geometry,rtol)
    return iterations
end
