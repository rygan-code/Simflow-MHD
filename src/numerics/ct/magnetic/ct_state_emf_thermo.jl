# Pure CT state invariants shared by reconstruction and strict diagnostics.

if !@isdefined(POSITIVITY_POLICY_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "..", "core", "config", "positivity_policy.jl"))
end

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "state", "mhd_units.jl"))
end

# CT background-field split helper.  The evolved staggered field stores the
# perturbation flux Phi_b; a `nothing` background is the zero-cost legacy path.
# Keeping this as two methods lets GPU compilation specialize away the branch
# in ordinary CT, compressible, and GLM runs.
@inline _ct_total_face_flux(Bface, ::Nothing, i, j, k) =
    @inbounds Bface[i, j, k]

@inline _ct_total_face_flux(Bface, B0face, i, j, k) =
    @inbounds Bface[i, j, k] + B0face[i, j, k]

@inline _ct_background_face_flux(::Nothing, i, j, k) = zero(FT)

@inline _ct_background_face_flux(B0face, i, j, k) =
    @inbounds B0face[i, j, k]

@inline ct_face_index(::Val{6}, cell_i::Integer, cell_j::Integer, cell_k::Integer) =
    (cell_i + one(cell_i), cell_j, cell_k)
@inline ct_face_index(::Val{7}, cell_i::Integer, cell_j::Integer, cell_k::Integer) =
    (cell_i, cell_j + one(cell_j), cell_k)
@inline ct_face_index(::Val{8}, cell_i::Integer, cell_j::Integer, cell_k::Integer) =
    (cell_i, cell_j, cell_k + one(cell_k))

@inline function ct_emf_weight_density(rho)
    return rho
end

@inline function ct_emf_weight_from_density_sum(
    density_flux, density_sum, spacing, dt,
)
    half = one(density_flux) / 2
    v_over_c = oftype(density_flux, 1024.0) * dt * density_flux /
               (spacing * density_sum)
    return half + max(-half, min(half, v_over_c))
end

@inline ct_emf_weight(density_flux, rho_left, rho_right, spacing, dt) =
    ct_emf_weight_from_density_sum(
        density_flux, rho_left + rho_right, spacing, dt,
    )

@inline ct_cell_centered_emf(
    ::Val{1}, rho, momentum_x, momentum_y, momentum_z,
    magnetic_x, magnetic_y, magnetic_z,
) = (momentum_z * magnetic_y - momentum_y * magnetic_z) / rho

@inline ct_cell_centered_emf(
    ::Val{2}, rho, momentum_x, momentum_y, momentum_z,
    magnetic_x, magnetic_y, magnetic_z,
) = (momentum_x * magnetic_z - momentum_z * magnetic_x) / rho

@inline ct_cell_centered_emf(
    ::Val{3}, rho, momentum_x, momentum_y, momentum_z,
    magnetic_x, magnetic_y, magnetic_z,
) = (momentum_y * magnetic_x - momentum_x * magnetic_y) / rho

@inline function ct_cell_centered_emf_from_state(U, component, i, j, k)
    @inbounds return ct_cell_centered_emf(
        component,
        ct_emf_weight_density(U[i, j, k, 1]),
        U[i, j, k, 2], U[i, j, k, 3], U[i, j, k, 4],
        U[i, j, k, 6], U[i, j, k, 7], U[i, j, k, 8],
    )
end

@inline function ct_cell_centered_emf_from_state(U, Q, component, i, j, k)
    @inbounds begin
        rho = ct_emf_weight_density(U[i, j, k, 1])
        momentum_x = U[i, j, k, 2]
        momentum_y = U[i, j, k, 3]
        momentum_z = U[i, j, k, 4]
        @static if @isdefined(ct_mode) && ct_mode
            magnetic_x = Q[i, j, k, QBX]
            magnetic_y = Q[i, j, k, QBY]
            magnetic_z = Q[i, j, k, QBZ]
        else
            magnetic_x = U[i, j, k, UBX]
            magnetic_y = U[i, j, k, UBY]
            magnetic_z = U[i, j, k, UBZ]
        end
    end
    return ct_cell_centered_emf(
        component, rho, momentum_x, momentum_y, momentum_z,
        magnetic_x, magnetic_y, magnetic_z,
    )
end

@inline function ct_cell_centered_emf_vector_from_state(U, i, j, k)
    @inbounds begin
        rho = ct_emf_weight_density(U[i, j, k, 1])
        momentum_x = U[i, j, k, 2]
        momentum_y = U[i, j, k, 3]
        momentum_z = U[i, j, k, 4]
        magnetic_x = U[i, j, k, 6]
        magnetic_y = U[i, j, k, 7]
        magnetic_z = U[i, j, k, 8]
    end
    return SVector(
        ct_cell_centered_emf(
            Val(1), rho, momentum_x, momentum_y, momentum_z,
            magnetic_x, magnetic_y, magnetic_z,
        ),
        ct_cell_centered_emf(
            Val(2), rho, momentum_x, momentum_y, momentum_z,
            magnetic_x, magnetic_y, magnetic_z,
        ),
        ct_cell_centered_emf(
            Val(3), rho, momentum_x, momentum_y, momentum_z,
            magnetic_x, magnetic_y, magnetic_z,
        ),
    )
end

@inline function ct_cell_centered_emf_vector_from_state(U, Q, i, j, k)
    @inbounds begin
        rho = ct_emf_weight_density(U[i, j, k, 1])
        momentum_x = U[i, j, k, 2]
        momentum_y = U[i, j, k, 3]
        momentum_z = U[i, j, k, 4]
        @static if @isdefined(ct_mode) && ct_mode
            magnetic_x = Q[i, j, k, QBX]
            magnetic_y = Q[i, j, k, QBY]
            magnetic_z = Q[i, j, k, QBZ]
        else
            magnetic_x = U[i, j, k, UBX]
            magnetic_y = U[i, j, k, UBY]
            magnetic_z = U[i, j, k, UBZ]
        end
    end
    return SVector(
        ct_cell_centered_emf(
            Val(1), rho, momentum_x, momentum_y, momentum_z,
            magnetic_x, magnetic_y, magnetic_z,
        ),
        ct_cell_centered_emf(
            Val(2), rho, momentum_x, momentum_y, momentum_z,
            magnetic_x, magnetic_y, magnetic_z,
        ),
        ct_cell_centered_emf(
            Val(3), rho, momentum_x, momentum_y, momentum_z,
            magnetic_x, magnetic_y, magnetic_z,
        ),
    )
end

@inline function ct_cell_centered_edge_emf_from_state(
    U, i, j, k, tangent_x, tangent_y, tangent_z,
)
    emf = ct_cell_centered_emf_vector_from_state(U, i, j, k)
    return ct_project_cell_emf_to_edge(
        emf, tangent_x, tangent_y, tangent_z,
    )
end

@inline function ct_cell_centered_edge_emf_from_state(
    U, Q, i, j, k, tangent_x, tangent_y, tangent_z,
)
    emf = ct_cell_centered_emf_vector_from_state(U, Q, i, j, k)
    return ct_project_cell_emf_to_edge(
        emf, tangent_x, tangent_y, tangent_z,
    )
end

@inline function ct_face_normal_emf_from_state_pair(
    U,
    left_i, left_j, left_k,
    right_i, right_j, right_k,
    normal_x, normal_y, normal_z,
)
    emf_left = ct_cell_centered_emf_vector_from_state(
        U, left_i, left_j, left_k,
    )
    emf_right = ct_cell_centered_emf_vector_from_state(
        U, right_i, right_j, right_k,
    )
    half = one(normal_x) / 2
    return half * (
        (emf_left[1] + emf_right[1]) * normal_x +
        (emf_left[2] + emf_right[2]) * normal_y +
        (emf_left[3] + emf_right[3]) * normal_z
    )
end

@inline function ct_face_normal_emf_from_state_pair(
    U, Q,
    left_i, left_j, left_k,
    right_i, right_j, right_k,
    normal_x, normal_y, normal_z,
)
    emf_left = ct_cell_centered_emf_vector_from_state(
        U, Q, left_i, left_j, left_k,
    )
    emf_right = ct_cell_centered_emf_vector_from_state(
        U, Q, right_i, right_j, right_k,
    )
    half = one(normal_x) / 2
    return half * (
        (emf_left[1] + emf_right[1]) * normal_x +
        (emf_left[2] + emf_right[2]) * normal_y +
        (emf_left[3] + emf_right[3]) * normal_z
    )
end

@inline function ct_edge_geometry(edge_x, edge_y, edge_z)
    edge_length = sqrt(edge_x^2 + edge_y^2 + edge_z^2)
    return (
        edge_x / edge_length,
        edge_y / edge_length,
        edge_z / edge_length,
        edge_length,
    )
end

if !@isdefined(CT_FACE_FLUX_GEOMETRY_LOADED)
    include(joinpath(@__DIR__, "ct_face_flux_geometry.jl"))
end

@inline function ct_project_resistive_face_flux_to_edge_emf(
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
    # The diffusive arrays store Fv_B = eta*(J x n)*A = -n x E_eta*A.
    tangential_emf = -(
        cross_x * flux_bx + cross_y * flux_by + cross_z * flux_bz
    ) / face_area
    return tangential_emf + normal_tangent * face_normal_emf
end

@inline function ct_cached_edge_emf(
    emf_x, emf_y, emf_z, i, j, k,
    tangent_x, tangent_y, tangent_z,
)
    @inbounds return emf_x[i,j,k]*tangent_x +
                     emf_y[i,j,k]*tangent_y +
                     emf_z[i,j,k]*tangent_z
end

@inline function ct_face_normal_cached_emf(
    emf_x, emf_y, emf_z,
    left_i, left_j, left_k,
    right_i, right_j, right_k,
    normal_x, normal_y, normal_z,
)
    half = one(normal_x)/2
    @inbounds return half * (
        (emf_x[left_i,left_j,left_k] + emf_x[right_i,right_j,right_k])*normal_x +
        (emf_y[left_i,left_j,left_k] + emf_y[right_i,right_j,right_k])*normal_y +
        (emf_z[left_i,left_j,left_k] + emf_z[right_i,right_j,right_k])*normal_z
    )
end

@inline function _ct_resistive_b_component(
    Q, background_cell, i, j, k, q_component, background_component,
)
    @inbounds value = Q[i,j,k,q_component]
    if background_cell !== nothing
        @inbounds value -= background_cell[i,j,k,background_component]
    end
    return value
end

@inline function ct_green_gauss_curl_b(
    Q,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    inverse_volume, i, j, k, background_cell=nothing,
)
    T = eltype(Q)
    half = T(0.5)
    @inbounds begin
        bx = _ct_resistive_b_component(Q,background_cell,i,j,k,7,1)
        by = _ct_resistive_b_component(Q,background_cell,i,j,k,8,2)
        bz = _ct_resistive_b_component(Q,background_cell,i,j,k,9,3)

        bx_il = half*(_ct_resistive_b_component(Q,background_cell,i-1,j,k,7,1) + bx)
        bx_ir = half*(bx + _ct_resistive_b_component(Q,background_cell,i+1,j,k,7,1))
        bx_jl = half*(_ct_resistive_b_component(Q,background_cell,i,j-1,k,7,1) + bx)
        bx_jr = half*(bx + _ct_resistive_b_component(Q,background_cell,i,j+1,k,7,1))
        bx_kl = half*(_ct_resistive_b_component(Q,background_cell,i,j,k-1,7,1) + bx)
        bx_kr = half*(bx + _ct_resistive_b_component(Q,background_cell,i,j,k+1,7,1))
        by_il = half*(_ct_resistive_b_component(Q,background_cell,i-1,j,k,8,2) + by)
        by_ir = half*(by + _ct_resistive_b_component(Q,background_cell,i+1,j,k,8,2))
        by_jl = half*(_ct_resistive_b_component(Q,background_cell,i,j-1,k,8,2) + by)
        by_jr = half*(by + _ct_resistive_b_component(Q,background_cell,i,j+1,k,8,2))
        by_kl = half*(_ct_resistive_b_component(Q,background_cell,i,j,k-1,8,2) + by)
        by_kr = half*(by + _ct_resistive_b_component(Q,background_cell,i,j,k+1,8,2))
        bz_il = half*(_ct_resistive_b_component(Q,background_cell,i-1,j,k,9,3) + bz)
        bz_ir = half*(bz + _ct_resistive_b_component(Q,background_cell,i+1,j,k,9,3))
        bz_jl = half*(_ct_resistive_b_component(Q,background_cell,i,j-1,k,9,3) + bz)
        bz_jr = half*(bz + _ct_resistive_b_component(Q,background_cell,i,j+1,k,9,3))
        bz_kl = half*(_ct_resistive_b_component(Q,background_cell,i,j,k-1,9,3) + bz)
        bz_kr = half*(bz + _ct_resistive_b_component(Q,background_cell,i,j,k+1,9,3))

        ai_l = Areai[i,j,k]; ai_r = Areai[i+1,j,k]
        aj_l = Areaj[i,j,k]; aj_r = Areaj[i,j+1,k]
        ak_l = Areak[i,j,k]; ak_r = Areak[i,j,k+1]

        dbx_dy = inverse_volume * (
            bx_ir*ai_r*nyi[i+1,j,k] - bx_il*ai_l*nyi[i,j,k] +
            bx_jr*aj_r*nyj[i,j+1,k] - bx_jl*aj_l*nyj[i,j,k] +
            bx_kr*ak_r*nyk[i,j,k+1] - bx_kl*ak_l*nyk[i,j,k]
        )
        dbx_dz = inverse_volume * (
            bx_ir*ai_r*nzi[i+1,j,k] - bx_il*ai_l*nzi[i,j,k] +
            bx_jr*aj_r*nzj[i,j+1,k] - bx_jl*aj_l*nzj[i,j,k] +
            bx_kr*ak_r*nzk[i,j,k+1] - bx_kl*ak_l*nzk[i,j,k]
        )
        dby_dx = inverse_volume * (
            by_ir*ai_r*nxi[i+1,j,k] - by_il*ai_l*nxi[i,j,k] +
            by_jr*aj_r*nxj[i,j+1,k] - by_jl*aj_l*nxj[i,j,k] +
            by_kr*ak_r*nxk[i,j,k+1] - by_kl*ak_l*nxk[i,j,k]
        )
        dby_dz = inverse_volume * (
            by_ir*ai_r*nzi[i+1,j,k] - by_il*ai_l*nzi[i,j,k] +
            by_jr*aj_r*nzj[i,j+1,k] - by_jl*aj_l*nzj[i,j,k] +
            by_kr*ak_r*nzk[i,j,k+1] - by_kl*ak_l*nzk[i,j,k]
        )
        dbz_dx = inverse_volume * (
            bz_ir*ai_r*nxi[i+1,j,k] - bz_il*ai_l*nxi[i,j,k] +
            bz_jr*aj_r*nxj[i,j+1,k] - bz_jl*aj_l*nxj[i,j,k] +
            bz_kr*ak_r*nxk[i,j,k+1] - bz_kl*ak_l*nxk[i,j,k]
        )
        dbz_dy = inverse_volume * (
            bz_ir*ai_r*nyi[i+1,j,k] - bz_il*ai_l*nyi[i,j,k] +
            bz_jr*aj_r*nyj[i,j+1,k] - bz_jl*aj_l*nyj[i,j,k] +
            bz_kr*ak_r*nyk[i,j,k+1] - bz_kl*ak_l*nyk[i,j,k]
        )
    end
    return SVector{3,T}(
        dbz_dy - dby_dz,
        dbx_dz - dbz_dx,
        dby_dx - dbx_dy,
    )
end

@inline ct_project_cell_emf_to_edge(emf, tangent_x, tangent_y, tangent_z) =
    emf[1] * tangent_x + emf[2] * tangent_y + emf[3] * tangent_z

# Vol stores inverse physical cell volume. The symmetric face-normal width is
# the average of the two adjacent cell volumes divided by the face area.
@inline function ct_face_normal_spacing(inv_volume_left, inv_volume_right, face_area)
    half = one(inv_volume_left) / 2
    return half * (one(inv_volume_left) / inv_volume_left +
                   one(inv_volume_right) / inv_volume_right) / face_area
end

@inline function ct_xface_geometry_indices(
    face_i, cell_j, cell_k, ng, tangential_halo=Int32(1),
)
    return (
        face_i + ng,
        cell_j + ng - tangential_halo,
        cell_k + ng - tangential_halo,
    )
end

@inline function ct_yface_geometry_indices(
    cell_i, face_j, cell_k, ng, tangential_halo=Int32(1),
)
    return (
        cell_i + ng - tangential_halo,
        face_j + ng,
        cell_k + ng - tangential_halo,
    )
end

@inline function ct_zface_geometry_indices(
    cell_i, cell_j, face_k, ng, tangential_halo=Int32(1),
)
    return (
        cell_i + ng - tangential_halo,
        cell_j + ng - tangential_halo,
        face_k + ng,
    )
end

@inline function ct_resistive_edge_poynting_flux(
    line_a, line_b,
    tangent_ax, tangent_ay, tangent_az,
    tangent_bx, tangent_by, tangent_bz,
    area_x, area_y, area_z,
    magnetic_x, magnetic_y, magnetic_z,
)
    gram_aa = tangent_ax*tangent_ax + tangent_ay*tangent_ay +
              tangent_az*tangent_az
    gram_ab = tangent_ax*tangent_bx + tangent_ay*tangent_by +
              tangent_az*tangent_bz
    gram_bb = tangent_bx*tangent_bx + tangent_by*tangent_by +
              tangent_bz*tangent_bz
    determinant = gram_aa*gram_bb - gram_ab*gram_ab
    determinant > eps(FT)*gram_aa*gram_bb || return FT(NaN)

    # w = A x B lies in the face tangent plane. Expressing w in the two
    # logical tangent vectors lets the line-integrated edge EMFs evaluate E.w.
    wx = area_y*magnetic_z - area_z*magnetic_y
    wy = area_z*magnetic_x - area_x*magnetic_z
    wz = area_x*magnetic_y - area_y*magnetic_x
    rhs_a = tangent_ax*wx + tangent_ay*wy + tangent_az*wz
    rhs_b = tangent_bx*wx + tangent_by*wy + tangent_bz*wz
    coefficient_a = (rhs_a*gram_bb - rhs_b*gram_ab)/determinant
    coefficient_b = (rhs_b*gram_aa - rhs_a*gram_ab)/determinant
    # The edge values represent the resistive electric field E_eta.  In SI
    # units the associated Poynting energy flux is (E_eta x B)/mu0.
    return INV_MU0_SI * (coefficient_a*line_a + coefficient_b*line_b)
end

@inline function ct_periodic_face_source_index(index, ncell, ng, is_normal)
    # A normal face range contains both periodic copies (0 and N), so its
    # ghost range starts one index later than a tangential cell range. Both
    # directions still have physical period N, not N+1.
    high_ghost_start = ncell + ng + (is_normal ? Int32(2) : Int32(1))
    if index <= ng || index >= high_ghost_start
        # Map every ghost directly to the low-side physical representative.
        # A single +/- ncell shift is insufficient when ncell < ng (the
        # Mishra slab has Nz=2 and NG=4): it leaves the outer layers pointing
        # at other ghosts and creates an in-place GPU copy race.
        physical_low = ng + Int32(1)
        return physical_low + mod(index - physical_low, ncell)
    end
    return index
end

@inline function ct_zerograd_face_source_index(index, ncell, ng, is_normal)
    physical_low = ng + one(index)
    physical_high = ng + ncell + (is_normal ? one(index) : zero(index))
    if index < physical_low
        return physical_low
    elseif index > physical_high
        return physical_high
    end
    return index
end

@inline function ct_periodic_edge_source_index(index, ncell, periodic, duplicated)
    if periodic && duplicated && index == ncell + one(index)
        return one(index)
    end
    return index
end

@inline function ct_sg07_edge_emf(
    emf_b_cm, emf_b_c, emf_c_bm, emf_c_b,
    cc_cm_bm, cc_cm_b, cc_c_bm, cc_c_b,
    weight_b_cm, weight_b_c, weight_c_bm, weight_c_b,
)
    one_emf = one(emf_b_cm)
    delta_lc = (one_emf - weight_b_cm) * (emf_c_b - cc_cm_b) +
               weight_b_cm * (emf_c_bm - cc_cm_bm)
    delta_rc = (one_emf - weight_b_c) * (emf_c_b - cc_c_b) +
               weight_b_c * (emf_c_bm - cc_c_bm)
    delta_lb = (one_emf - weight_c_bm) * (emf_b_c - cc_c_bm) +
               weight_c_bm * (emf_b_cm - cc_cm_bm)
    delta_rb = (one_emf - weight_c_b) * (emf_b_c - cc_c_b) +
               weight_c_b * (emf_b_cm - cc_cm_b)
    return (delta_lc + delta_rc + delta_lb + delta_rb +
            emf_b_cm + emf_b_c + emf_c_bm + emf_c_b) / 4
end

# A shock-adjacent SG07 candidate is a local replacement for the already
# validated WENO7 line integral.  If its cell-centered support is non-finite,
# retain that finite high-order value; do not overwrite the authoritative CT
# edge with NaN.  This is a candidate-order fallback, not a state repair.
@inline function ct_select_sg07_edge_line(weno7_line, sg07_line)
    return isfinite(sg07_line) ? sg07_line : weno7_line
end

"""
    ct_generalized_junction_emf(cell_emf, face_emf, face_weight,
                                negative_sector, positive_sector,
                                sector_faces)

Generalized SG07 UCT value for a cyclic multi-block edge junction. All EMFs
must already use one canonical edge tangent, and each face weight must use the
corresponding canonical face normal. `sector_faces[s]` contains the two
physical-face indices bounding sector `s`.
"""
function ct_generalized_junction_emf(
    cell_emf, face_emf, face_weight,
    negative_sector, positive_sector, sector_faces,
    sector_angle=nothing,
)
    nfaces = length(face_emf)
    nfaces >= 3 || throw(ArgumentError(
        "generalized CT junction requires at least three physical faces",
    ))
    length(cell_emf) == nfaces || throw(DimensionMismatch(
        "junction sector and face counts must match",
    ))
    length(face_weight) == nfaces || throw(DimensionMismatch(
        "junction face EMF and weight counts must match",
    ))
    length(negative_sector) == nfaces || throw(DimensionMismatch(
        "junction negative-sector map has the wrong size",
    ))
    length(positive_sector) == nfaces || throw(DimensionMismatch(
        "junction positive-sector map has the wrong size",
    ))
    length(sector_faces) == nfaces || throw(DimensionMismatch(
        "junction sector-face incidence has the wrong size",
    ))

    T = eltype(face_emf)
    if sector_angle === nothing
        face_quadrature_weight = fill(inv(T(nfaces)), nfaces)
    else
        length(sector_angle) == nfaces || throw(DimensionMismatch(
            "junction sector-angle count has the wrong size",
        ))
        all(angle -> isfinite(angle) && angle > zero(T), sector_angle) ||
            throw(ArgumentError(
                "generalized CT junction sector angles must be finite and positive",
            ))
        angle_sum = sum(sector_angle)
        face_quadrature_weight = [
            (sector_angle[negative_sector[face]] +
             sector_angle[positive_sector[face]]) / (T(2)*angle_sum)
            for face in eachindex(face_emf)
        ]
    end

    total = zero(T)
    for face in eachindex(face_emf)
        negative = negative_sector[face]
        positive = positive_sector[face]
        negative_other = _ct_junction_other_face(
            sector_faces[negative], face,
        )
        positive_other = _ct_junction_other_face(
            sector_faces[positive], face,
        )
        weight = face_weight[face]
        correction =
            weight * (
                face_emf[negative_other] - cell_emf[negative]
            ) +
            (one(weight) - weight) * (
                face_emf[positive_other] - cell_emf[positive]
            )
        total += face_quadrature_weight[face] * (
            face_emf[face] + correction
        )
    end
    return total
end

@inline function _ct_junction_other_face(pair, face)
    first_face, second_face = pair
    if first_face == face
        return second_face
    elseif second_face == face
        return first_face
    end
    throw(ArgumentError("face $face is not incident to junction sector $pair"))
end

# Select the two face EMFs that meet at an edge without periodic wrap.  SG07
# midpoint buffers use one tangential halo; POINT6 face-average buffers use two.
@inline function ct_ez_face_flux_indices(
    edge_i, edge_j, cell_k, tangential_halo,
)
    one_i = one(edge_i)
    one_j = one(edge_j)
    halo = oftype(edge_i, tangential_halo)
    return (
        ((edge_i, edge_j + halo - one_j, cell_k + halo),
         (edge_i, edge_j + halo, cell_k + halo)),
        ((edge_i + halo - one_i, edge_j, cell_k + halo),
         (edge_i + halo, edge_j, cell_k + halo)),
    )
end
@inline ct_ez_face_flux_indices(edge_i, edge_j, cell_k) =
    ct_ez_face_flux_indices(edge_i, edge_j, cell_k, one(edge_i))

@inline function ct_ey_face_flux_indices(
    edge_i, cell_j, edge_k, tangential_halo,
)
    one_i = one(edge_i)
    one_k = one(edge_k)
    halo = oftype(edge_i, tangential_halo)
    return (
        ((edge_i, cell_j + halo, edge_k + halo - one_k),
         (edge_i, cell_j + halo, edge_k + halo)),
        ((edge_i + halo - one_i, cell_j + halo, edge_k),
         (edge_i + halo, cell_j + halo, edge_k)),
    )
end
@inline ct_ey_face_flux_indices(edge_i, cell_j, edge_k) =
    ct_ey_face_flux_indices(edge_i, cell_j, edge_k, one(edge_i))

@inline function ct_ex_face_flux_indices(
    cell_i, edge_j, edge_k, tangential_halo,
)
    one_j = one(edge_j)
    one_k = one(edge_k)
    halo = oftype(edge_j, tangential_halo)
    return (
        ((cell_i + halo, edge_j, edge_k + halo - one_k),
         (cell_i + halo, edge_j, edge_k + halo)),
        ((cell_i + halo, edge_j + halo - one_j, edge_k),
         (cell_i + halo, edge_j + halo, edge_k)),
    )
end
@inline ct_ex_face_flux_indices(cell_i, edge_j, edge_k) =
    ct_ex_face_flux_indices(cell_i, edge_j, edge_k, one(edge_j))

@inline function mhd_raw_thermo_components(
    rho, momentum_x, momentum_y, momentum_z, energy,
    magnetic_x, magnetic_y, magnetic_z, gamma,
)
    half = one(rho) / 2
    if !(isfinite(rho) && rho > zero(rho))
        bad = oftype(rho, NaN)
        return (rho, bad, bad, bad, bad)
    end

    momentum2 = momentum_x^2 + momentum_y^2 + momentum_z^2
    kinetic = half * momentum2 / rho
    magnetic = half * (magnetic_x^2 + magnetic_y^2 + magnetic_z^2) * INV_MU0_SI
    internal = energy - kinetic - magnetic
    pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
    return (rho, kinetic, magnetic, internal, pressure)
end

# Split-field adiabatic recovery.  `bg_x,bg_y,bg_z` are the frozen analytic
# background field B0 at the cell; `magnetic_*` are the TOTAL field B0+b that
# the cell carries (recovered from CT faces).  The background magnetic energy
# |B0|^2/2mu0 is subtracted analytically, so the thermal pressure is not a
# catastrophic cancellation of two O(|B0|^2) terms near a strong background.
@inline function mhd_raw_thermo_components_split(
    rho, momentum_x, momentum_y, momentum_z, energy,
    magnetic_x, magnetic_y, magnetic_z,
    bg_x, bg_y, bg_z, gamma,
)
    half = one(rho) / 2
    inv = INV_MU0_SI
    if !(isfinite(rho) && rho > zero(rho))
        bad = oftype(rho, NaN)
        return (rho, bad, bad, bad, bad)
    end

    momentum2 = momentum_x^2 + momentum_y^2 + momentum_z^2
    kinetic = half * momentum2 / rho
    bx = magnetic_x - bg_x
    by = magnetic_y - bg_y
    bz = magnetic_z - bg_z
    b2 = bx*bx + by*by + bz*bz
    bg2 = bg_x*bg_x + bg_y*bg_y + bg_z*bg_z
    bg_dot_b = bg_x*bx + bg_y*by + bg_z*bz
    magnetic = half * b2 * inv                 # induced magnetic energy (diag)
    internal = energy - kinetic - (half*bg2 + bg_dot_b + half*b2) * inv
    pressure = mhd_thermodynamic_pressure(rho, internal, gamma)
    return (rho, kinetic, magnetic, internal, pressure)
end

@inline function mhd_raw_thermo(U, gamma)
    return mhd_raw_thermo_components(
        U[1], U[2], U[3], U[4], U[5], U[6], U[7], U[8], gamma,
    )
end

@inline function ct_impose_face_b_preserve_p(
    U::SVector{N,T}, ::Val{BI}, bface::T,
) where {N,T,BI}
    bold = U[BI]
    energy = U[5] + T(0.5) * INV_MU0_SI * (bface * bface - bold * bold)
    return setindex(setindex(U, energy, 5), bface, BI)
end

@inline function ct_replace_normal_component(
    magnetic_x, magnetic_y, magnetic_z,
    normal_x, normal_y, normal_z, face_bn,
)
    old_bn = magnetic_x * normal_x + magnetic_y * normal_y +
             magnetic_z * normal_z
    delta_bn = face_bn - old_bn
    return (
        magnetic_x + delta_bn * normal_x,
        magnetic_y + delta_bn * normal_y,
        magnetic_z + delta_bn * normal_z,
    )
end

@inline function ct_impose_face_bn_preserve_p(
    U::SVector{N,T}, normal_x::T, normal_y::T, normal_z::T, face_bn::T,
) where {N,T}
    magnetic_x, magnetic_y, magnetic_z = ct_replace_normal_component(
        U[6], U[7], U[8], normal_x, normal_y, normal_z, face_bn,
    )
    old_magnetic2 = U[6]^2 + U[7]^2 + U[8]^2
    new_magnetic2 = magnetic_x^2 + magnetic_y^2 + magnetic_z^2
    energy = U[5] + T(0.5) * INV_MU0_SI * (new_magnetic2 - old_magnetic2)
    return SVector{N,T}(
        ntuple(Val(N)) do n
            n == 5 ? energy :
            n == 6 ? magnetic_x :
            n == 7 ? magnetic_y :
            n == 8 ? magnetic_z : U[n]
        end,
    )
end

@inline function ct_impose_magnetic_preserve_p(
    U::SVector{N,T}, magnetic::SVector{3,T},
) where {N,T}
    old_magnetic2 = U[6]^2 + U[7]^2 + U[8]^2
    new_magnetic2 = sum(abs2, magnetic)
    energy = U[5] + T(0.5)*INV_MU0_SI*(new_magnetic2-old_magnetic2)
    return SVector{N,T}(
        ntuple(Val(N)) do n
            n == 5 ? energy :
            n == 6 ? magnetic[1] :
            n == 7 ? magnetic[2] :
            n == 8 ? magnetic[3] : U[n]
        end,
    )
end

if !@isdefined(MHDFluxResult)
    include(joinpath(@__DIR__, "..", "..", "fluxes", "mhd_flux_contract.jl"))
end

"""Unified, authoritative background split-field flux correction.

Single formula source for every structured flow flux site. Removes the
frozen, analytically force-free background ``B0`` Maxwell stress from the
momentum fluxes (components 2-4) while preserving the full electromagnetic
Poynting flux in the energy equation (component 5). Because both ``U5 = E_total``
and ``E_pert = U5 - |B0|^2/(2 mu0)`` retain the ``B0·b/mu0`` cross-energy term
and ``∂_t |B0|^2 ≡ 0``, the evolved total energy obeys the exact total-energy
Poynting flux; subtracting ``|B0|^2 (u·n) - (B0·n)(B0·u)`` from energy would
inject a spurious ``-∇·S0`` source even for uniform ``B0``. It is a no-op
when ``B0 == 0`` (bit-identical to the unsplit flux).

Momentum (per component c, sign: SUBTRACT the pure-background Maxwell stress):
    f_c -> f_c - [ |B0|^2/(2 mu0) n_c - (B0.n) B0_c / mu0 ]

Energy (component 5): unchanged (``energy_central`` correction is zero).
"""
@inline function apply_background_split_flux_correction!(
    flux::SVector{N,T}, background::SVector{3,T},
    normal_x::T, normal_y::T, normal_z::T,
    velocity::SVector{3,T},
) where {N,T}
    correction = mhd_background_split_em_correction(
        background, SVector{3,T}(normal_x, normal_y, normal_z), velocity,
    )
    stress_x, stress_y, stress_z = correction.momentum_central
    energy_bg = correction.energy_central
    return SVector{N,T}(
        ntuple(Val(N)) do n
            n == 2 ? flux[n]-stress_x :
            n == 3 ? flux[n]-stress_y :
            n == 4 ? flux[n]-stress_z :
            n == 5 ? flux[n]-energy_bg : flux[n]
        end,
    )
end

# Thin backward-compatible wrapper calling the unified helper with zero velocity
# (energy correction reduced to the zero-velocity case). Kept ONLY for any caller
# not yet migrated; the authoritative formula source is
# apply_background_split_flux_correction!.
@inline function ct_remove_background_maxwell_stress(
    flux::SVector{N,T}, background::SVector{3,T},
    normal_x::T, normal_y::T, normal_z::T,
) where {N,T}
    return apply_background_split_flux_correction!(
        flux, background, normal_x, normal_y, normal_z,
        SVector{3,T}(zero(T), zero(T), zero(T)),
    )
end

