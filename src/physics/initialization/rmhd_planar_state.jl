"""
Build a detached periodic Cartesian `(Nx, Ny, 1)` RMHD stage state.

`conserved` holds physical cell averages of `(D, Sx, Sy, Sz, tau)`.
The three `fluxes` matrices hold the unique low-side face fluxes in positive
logical orientation, already integrated over the physical face areas. The
periodic terminal faces are replicas, including both faces of the z extrusion.
"""
function initialize_rmhd_planar_state(config, model::RelativisticHydro.GammaLawRMHD{T},
                                      conserved::AbstractArray{T,3},
                                      fluxes::NTuple{3,AbstractMatrix{T}}) where {T}
    nx, ny, nz = config.mesh.cells
    config.mesh.kind === :cartesian && nx >= 2 && ny >= 2 && nz == 1 ||
        throw(ArgumentError("planar RMHD requires a nondegenerate Cartesian (Nx, Ny, 1) mesh"))
    NG >= 1 && NG == config.structured.ghost_width &&
        all(==(:periodic), config.mesh.boundaries) && all(config.structured.periodic) ||
        throw(ArgumentError("planar RMHD initialization requires periodic boundaries and the configured ghost width"))
    geometry = rmhd_cartesian_stage_geometry(config, T)
    state = RMHDStructuredStageState(geometry)
    _install_rmhd_planar_initial!(state, geometry, model, conserved, fluxes)
    return (; state, geometry)
end

function _install_rmhd_planar_initial!(state::RMHDStructuredStageState{T}, geometry,
    model, conserved, fluxes; boundary=nothing) where {T}
    nx, ny, _ = geometry.dimensions
    periodic_fluxes = size(fluxes[1]) == (nx, ny) && size(fluxes[2]) == (nx, ny) && size(fluxes[3]) == (nx, ny)
    full_fluxes = size(fluxes[1]) == (nx + 1, ny) && size(fluxes[2]) == (nx, ny + 1) && size(fluxes[3]) == (nx, ny)
    size(conserved) == (nx, ny, 5) && (periodic_fluxes || full_fluxes) ||
        throw(DimensionMismatch("expected five cell means and three planar face-flux arrays"))
    all(isfinite, conserved) && all(flux -> all(isfinite, flux), fluxes) ||
        throw(ArgumentError("nonfinite planar RMHD authority"))

    offset = CartesianIndex(NG, NG, NG)
    for cell in CartesianIndices(geometry.dimensions)
        i, j = cell[1], cell[2]
        x_lo = fluxes[1][i, j]
        x_hi = periodic_fluxes ? fluxes[1][mod1(i + 1, nx), j] : fluxes[1][i + 1, j]
        y_lo = fluxes[2][i, j]
        y_hi = periodic_fluxes ? fluxes[2][i, mod1(j + 1, ny)] : fluxes[2][i, j + 1]
        imbalance = (x_hi - x_lo) + (y_hi - y_lo)
        scale = max(abs(x_lo), abs(x_hi), abs(y_lo), abs(y_hi))
        abs(imbalance) <= T(512)*eps(T)*scale ||
            throw(ArgumentError("planar RMHD face fluxes violate discrete divergence at $cell"))
        for component in 1:5
            state.U[cell + offset, component] = conserved[i,j,component]
        end
    end
    for axis in 1:3, face in CartesianIndices(_rmhd_stage_face_dimensions(geometry.dimensions, axis))
        state.faces[axis][face + offset] = if periodic_fluxes
            fluxes[axis][mod1(face[1], nx), mod1(face[2], ny)]
        else
            i_f = (axis == 1 || boundary === nothing || !boundary.periodic[1]) ? face[1] : mod1(face[1], nx)
            j_f = (axis == 2 || boundary === nothing || !boundary.periodic[2]) ? face[2] : mod1(face[2], ny)
            axis == 1 && boundary !== nothing && boundary.periodic[1] && face[1] == nx + 1 && (i_f = 1)
            axis == 2 && boundary !== nothing && boundary.periodic[2] && face[2] == ny + 1 && (j_f = 1)
            fluxes[axis][i_f, j_f]
        end
    end
    rtol = T(32)*eps(T)
    if boundary === nothing
        rmhd_planar_periodic_stage_ghosts!(state, geometry, 0, zero(T), :faces)
        iterations = _rmhd_recover_stage!(state, model, geometry, 0; rtol, max_iterations=160)
        rmhd_planar_periodic_stage_ghosts!(state, geometry, 0, zero(T), :primitive)
    else
        rmhd_stage_boundary_ghosts!(state, geometry, 0, zero(T), :faces, boundary, model)
        iterations = _rmhd_recover_stage!(state, model, geometry, 0; rtol, max_iterations=160,
            recovery_cells=_rmhd_boundary_recovery_cells(geometry, boundary))
        rmhd_stage_boundary_ghosts!(state, geometry, 0, zero(T), :primitive, boundary, model)
    end
    _rmhd_validate_initial_state(state, model, geometry, rtol)
    return iterations
end
