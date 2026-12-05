@inline function ct_project_face_flux_to_edge_emf(
    flux_bx, flux_by, flux_bz,
    normal_x, normal_y, normal_z,
    tangent_x, tangent_y, tangent_z,
    face_area, face_normal_emf,
)
    cross_x = normal_y * tangent_z - normal_z * tangent_y
    cross_y = normal_z * tangent_x - normal_x * tangent_z
    cross_z = normal_x * tangent_y - normal_y * tangent_x
    normal_tangent = normal_x * tangent_x +
                     normal_y * tangent_y +
                     normal_z * tangent_z
    tangential_emf = (
        cross_x * flux_bx + cross_y * flux_by + cross_z * flux_bz
    ) / face_area
    return tangential_emf + normal_tangent * face_normal_emf
end

@inline function ct_constrain_face_flux(
    magnetic_x, magnetic_y, magnetic_z,
    area, normal_x, normal_y, normal_z, face_flux,
)
    iszero(area) && iszero(face_flux) && return (magnetic_x, magnetic_y, magnetic_z)
    projected_field = magnetic_x*normal_x + magnetic_y*normal_y + magnetic_z*normal_z
    normal_field = face_flux / area
    if normal_field == projected_field
        return (magnetic_x, magnetic_y, magnetic_z)
    end
    normal_sq = normal_x*normal_x + normal_y*normal_y + normal_z*normal_z
    correction = (normal_field - projected_field) / normal_sq
    return (
        magnetic_x + correction*normal_x,
        magnetic_y + correction*normal_y,
        magnetic_z + correction*normal_z,
    )
end

const CT_FACE_FLUX_GEOMETRY_LOADED = true
