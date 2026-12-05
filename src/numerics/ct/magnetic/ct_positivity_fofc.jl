@inline function _ct_fofc_candidate_i_face(
    face_b, face_b_base, edge_y, edge_z, face_i, cell_j, cell_k,
    dt, rk_a,
)
    ng = Int32(NG)
    ii, jj, kk = face_i+ng, cell_j+ng, cell_k+ng
    euler = ct_stokes_update_i(
        @inbounds(face_b[ii,jj,kk]),
        @inbounds(edge_y[face_i,cell_j,cell_k]),
        @inbounds(edge_y[face_i,cell_j,cell_k+Int32(1)]),
        @inbounds(edge_z[face_i,cell_j,cell_k]),
        @inbounds(edge_z[face_i,cell_j+Int32(1),cell_k]),
        dt,
    )
    base = @inbounds face_b_base[ii,jj,kk]
    return base + rk_a*(euler-base)
end

@inline function _ct_fofc_candidate_j_face(
    face_b, face_b_base, edge_x, edge_z, cell_i, face_j, cell_k,
    dt, rk_a,
)
    ng = Int32(NG)
    ii, jj, kk = cell_i+ng, face_j+ng, cell_k+ng
    euler = ct_stokes_update_j(
        @inbounds(face_b[ii,jj,kk]),
        @inbounds(edge_x[cell_i,face_j,cell_k]),
        @inbounds(edge_x[cell_i,face_j,cell_k+Int32(1)]),
        @inbounds(edge_z[cell_i,face_j,cell_k]),
        @inbounds(edge_z[cell_i+Int32(1),face_j,cell_k]),
        dt,
    )
    base = @inbounds face_b_base[ii,jj,kk]
    return base + rk_a*(euler-base)
end

@inline function _ct_fofc_candidate_k_face(
    face_b, face_b_base, edge_x, edge_y, cell_i, cell_j, face_k,
    dt, rk_a,
)
    ng = Int32(NG)
    ii, jj, kk = cell_i+ng, cell_j+ng, face_k+ng
    euler = ct_stokes_update_k(
        @inbounds(face_b[ii,jj,kk]),
        @inbounds(edge_x[cell_i,cell_j,face_k]),
        @inbounds(edge_x[cell_i,cell_j+Int32(1),face_k]),
        @inbounds(edge_y[cell_i,cell_j,face_k]),
        @inbounds(edge_y[cell_i+Int32(1),cell_j,face_k]),
        dt,
    )
    base = @inbounds face_b_base[ii,jj,kk]
    return base + rk_a*(euler-base)
end

@inline _ct_fofc_add_background(value, ::Nothing, i, j, k) = value
@inline _ct_fofc_add_background(value, background, i, j, k) =
    value + @inbounds(background[i,j,k])

@inline function _ct_fofc_anchor_face(face_b, face_b_base, i, j, k, rk_a)
    @inbounds begin
        base = face_b_base[i,j,k]
        return base+rk_a*(face_b[i,j,k]-base)
    end
end

@inline function _ct_fofc_topology_scale(flags, i, j, k)
    scale = one(FT)
    for dk in Int32(-1):Int32(1),
        dj in Int32(-1):Int32(1), di in Int32(-1):Int32(1)
        # A cell shares a face or an edge, but not only a vertex, with the
        # target when at most two offsets are nonzero.
        nonzero_offsets = Int32(di != 0)+Int32(dj != 0)+Int32(dk != 0)
        nonzero_offsets <= Int32(2) || continue
        @inbounds value =
            flags[i+di,j+dj,k+dk,CT_FOFC_COMMITTED_CHANNEL]
        ct_fofc_flag_is_active(value) || continue
        scale = min(scale,ct_fofc_flag_scale(value))
    end
    return scale
end

# FOFC's candidate probe owns only the six candidate face fluxes surrounding
# one cell.  That tuple supplies a compact LSQ2 *temporal increment*.  For a
# POINT6 carrier the absolute magnetic state remains the committed POINT6
# point value and only this candidate-minus-anchor increment is applied.  This
# avoids reinterpreting a curved POINT6 field as an LSQ2 point state while
# still exposing a non-finite or over-energetic CT candidate to the convex
# a-posteriori check.
@inline function ct_recover_fofc_candidate_b_production(
    area_i_lo, area_i_hi, area_j_lo, area_j_hi, area_k_lo, area_k_hi,
    phi_i_lo, phi_i_hi, phi_j_lo, phi_j_hi, phi_k_lo, phi_k_hi,
)
    return ct_recover_cell_b(
        area_i_lo, area_i_hi, area_j_lo, area_j_hi,
        area_k_lo, area_k_hi,
        phi_i_lo, phi_i_hi, phi_j_lo, phi_j_hi, phi_k_lo, phi_k_hi,
    )
end

@inline function ct_fofc_point6_magnetic_pair(
    point6_anchor::SVector{3,T}, compact_candidate::SVector{3,T},
    compact_anchor::SVector{3,T},
) where {T}
    # The compact six-face recovery is used only for the CT time increment.
    # POINT6 owns the absolute point value that the committed Q cache and the
    # post-stage strict check consume.  Keeping both probes in that same
    # representation prevents the FOFC detector from accepting a candidate
    # that the committed-carrier check will reject immediately afterwards.
    candidate = point6_anchor+(compact_candidate-compact_anchor)
    return candidate,point6_anchor
end

@inline function ct_fofc_point6_average_energy_state(
    hydro::SVector{6,T}, anchor_hydro::SVector{6,T},
    anchor_magnetic::SVector{3,T}, anchor_internal_average::T,
) where {T}
    anchor_density = anchor_hydro[1]
    anchor_kinetic = anchor_density > zero(T) ? T(0.5)*(
        anchor_hydro[2]^2 + anchor_hydro[3]^2 + anchor_hydro[4]^2
    )/anchor_density : T(NaN)
    anchor_magnetic_energy = T(0.5)*INV_MU0_SI*dot(
        anchor_magnetic,anchor_magnetic,
    )
    # `hydro[5]` is a finite-volume cell average.  Its POINT6 admissibility
    # probe therefore needs a cell-average thermodynamic anchor, not the
    # magnetic energy of the reconstructed center point.  Preserve the exact
    # RK energy increment while assembling the no-transport reference from the
    # sixth-order pressure average and the compact six-face magnetic mean.
    # The constant representation offset cancels along the convex FOFC path;
    # no conservative state or prescribed primitive value is modified here.
    effective_energy = anchor_internal_average + anchor_kinetic +
        anchor_magnetic_energy + (hydro[5]-anchor_hydro[5])
    return SVector{6,T}(
        hydro[1],hydro[2],hydro[3],hydro[4],effective_energy,hydro[6],
    )
end

@inline function ct_fofc_point6_internal_anchor(
    internal_average::T, point_pressure::T, compact_internal::T,
    gamma::T, minimum_pressure::T,
) where {T}
    @static if @isdefined(isothermal_mhd) && isothermal_mhd
        return zero(T)
    end
    gamma > one(T) || return T(NaN)
    required_internal = minimum_pressure/(gamma-one(T))
    if isfinite(internal_average) && internal_average > zero(T) &&
       internal_average >= required_internal
        return internal_average
    end
    # A two-cell periodic/slender direction can leave the wide tensor-product
    # pressure average unavailable at a local FOFC support cell.  Fall back to
    # the already validated committed POINT6 pressure at that cell.  Returning
    # an invalid point pressure triggers the final compact conservative probe;
    # this is an order fallback for the detector, not a pressure floor or state
    # repair.
    point_internal = point_pressure/(gamma-one(T))
    if isfinite(point_internal) && point_internal > zero(T) &&
       point_internal >= required_internal
        return point_internal
    end
    return compact_internal
end

@inline function ct_fofc_compact_internal(
    hydro::SVector{6,T}, magnetic::SVector{3,T},
) where {T}
    rho = hydro[1]
    rho > zero(T) || return T(NaN)
    kinetic = T(0.5)*(
        hydro[2]^2+hydro[3]^2+hydro[4]^2
    )/rho
    magnetic_energy = T(0.5)*INV_MU0_SI*dot(magnetic,magnetic)
    return hydro[5]-kinetic-magnetic_energy
end

@inline function ct_fofc_lowbeta_internal_anchor(
    current_epert::T, base_epert::T, rk_a::T,
    anchor_hydro::SVector{6,T}, anchor_magnetic::SVector{3,T},
    background::SVector{3,T},
) where {T}
    rho = anchor_hydro[1]
    rho > zero(T) || return T(NaN)
    anchor_epert = base_epert+rk_a*(current_epert-base_epert)
    kinetic = T(0.5)*(
        anchor_hydro[2]^2+anchor_hydro[3]^2+anchor_hydro[4]^2
    )/rho
    induced = anchor_magnetic-background
    split_magnetic = INV_MU0_SI*(
        dot(background,induced)+T(0.5)*dot(induced,induced)
    )
    return anchor_epert-kinetic-split_magnetic
end

function ct_mark_fofc_candidate_kernel!(
    flags, fallback_meta, fallback_values,
    U, Un, Q, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z, Vol,
    Bx_face, By_face, Bz_face,
    Bx_face_base, By_face_base, Bz_face_base,
    B0x_face, B0y_face, B0z_face,
    Ex_edge, Ey_edge, Ez_edge,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    dt, rk_a, gamma, minimum_density, minimum_pressure,
    nxp, nyp, nzp,
    E_pert=nothing, E_pert_n=nothing, B0_cell=nothing,
    em_x=nothing, em_y=nothing, em_z=nothing,
    emc_x=nothing, emd_x=nothing,
    emc_y=nothing, emd_y=nothing,
    emc_z=nothing, emd_z=nothing,
    rho_e_aux=nothing, rho_e_aux_n=nothing,
)
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return

    ng = Int32(NG)
    ii, jj, kk = i+ng, j+ng, k+ng
    @inbounds old_flag = flags[ii,jj,kk,CT_FOFC_COMMITTED_CHANNEL]
    @inbounds flags[ii,jj,kk,CT_FOFC_PROPOSAL_CHANNEL] = -one(FT)
    tangent = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    volume_scaled_dt = @inbounds Vol[ii,jj,kk]*dt
    hydro = MVector{6,FT}(zero(FT),zero(FT),zero(FT),zero(FT),zero(FT),zero(FT))
    anchor_hydro = MVector{6,FT}(
        zero(FT),zero(FT),zero(FT),zero(FT),zero(FT),zero(FT),
    )
    energy_flux_increment = zero(FT)
    for variable in 1:5
        inviscid =
            @inbounds(Fx[i,j+tangent,k+tangent,variable]) -
            @inbounds(Fx[i+Int32(1),j+tangent,k+tangent,variable]) +
            @inbounds(Fy[i+tangent,j,k+tangent,variable]) -
            @inbounds(Fy[i+tangent,j+Int32(1),k+tangent,variable]) +
            @inbounds(Fz[i+tangent,j+tangent,k,variable]) -
            @inbounds(Fz[i+tangent,j+tangent,k+Int32(1),variable])
        @static if CT_FOFC_DIFFUSIVE_ACTIVE
            diffusive =
                @inbounds(Fv_x[i,j+tangent,k+tangent,variable]) -
                @inbounds(Fv_x[i+Int32(1),j+tangent,k+tangent,variable]) +
                @inbounds(Fv_y[i+tangent,j,k+tangent,variable]) -
                @inbounds(Fv_y[i+tangent,j+Int32(1),k+tangent,variable]) +
                @inbounds(Fv_z[i+tangent,j+tangent,k,variable]) -
                @inbounds(Fv_z[i+tangent,j+tangent,k+Int32(1),variable])
        else
            diffusive = zero(FT)
        end
        increment = (inviscid - diffusive) * volume_scaled_dt
        variable == 5 && (energy_flux_increment = increment)
        euler = @inbounds(U[ii,jj,kk,variable]) + increment
        hydro[variable] = @inbounds(Un[ii,jj,kk,variable]) +
            rk_a*(euler-@inbounds(Un[ii,jj,kk,variable]))
        anchor_hydro[variable] = @inbounds(Un[ii,jj,kk,variable]) +
            rk_a*(@inbounds(U[ii,jj,kk,variable])-@inbounds(Un[ii,jj,kk,variable]))
    end

    phi_i_lo = _ct_fofc_candidate_i_face(
        Bx_face,Bx_face_base,Ey_edge,Ez_edge,i,j,k,dt,rk_a,
    )
    phi_i_hi = _ct_fofc_candidate_i_face(
        Bx_face,Bx_face_base,Ey_edge,Ez_edge,i+Int32(1),j,k,dt,rk_a,
    )
    phi_j_lo = _ct_fofc_candidate_j_face(
        By_face,By_face_base,Ex_edge,Ez_edge,i,j,k,dt,rk_a,
    )
    phi_j_hi = _ct_fofc_candidate_j_face(
        By_face,By_face_base,Ex_edge,Ez_edge,i,j+Int32(1),k,dt,rk_a,
    )
    phi_k_lo = _ct_fofc_candidate_k_face(
        Bz_face,Bz_face_base,Ex_edge,Ey_edge,i,j,k,dt,rk_a,
    )
    phi_k_hi = _ct_fofc_candidate_k_face(
        Bz_face,Bz_face_base,Ex_edge,Ey_edge,i,j,k+Int32(1),dt,rk_a,
    )
    phi_i_lo = _ct_fofc_add_background(phi_i_lo,B0x_face,ii,jj,kk)
    phi_i_hi = _ct_fofc_add_background(phi_i_hi,B0x_face,ii+Int32(1),jj,kk)
    phi_j_lo = _ct_fofc_add_background(phi_j_lo,B0y_face,ii,jj,kk)
    phi_j_hi = _ct_fofc_add_background(phi_j_hi,B0y_face,ii,jj+Int32(1),kk)
    phi_k_lo = _ct_fofc_add_background(phi_k_lo,B0z_face,ii,jj,kk)
    phi_k_hi = _ct_fofc_add_background(phi_k_hi,B0z_face,ii,jj,kk+Int32(1))

    @inbounds begin
        area_i_lo = SVector{3,FT}(
            Areai[ii,jj,kk]*nxi[ii,jj,kk],
            Areai[ii,jj,kk]*nyi[ii,jj,kk],
            Areai[ii,jj,kk]*nzi[ii,jj,kk],
        )
        area_i_hi = SVector{3,FT}(
            Areai[ii+Int32(1),jj,kk]*nxi[ii+Int32(1),jj,kk],
            Areai[ii+Int32(1),jj,kk]*nyi[ii+Int32(1),jj,kk],
            Areai[ii+Int32(1),jj,kk]*nzi[ii+Int32(1),jj,kk],
        )
        area_j_lo = SVector{3,FT}(
            Areaj[ii,jj,kk]*nxj[ii,jj,kk],
            Areaj[ii,jj,kk]*nyj[ii,jj,kk],
            Areaj[ii,jj,kk]*nzj[ii,jj,kk],
        )
        area_j_hi = SVector{3,FT}(
            Areaj[ii,jj+Int32(1),kk]*nxj[ii,jj+Int32(1),kk],
            Areaj[ii,jj+Int32(1),kk]*nyj[ii,jj+Int32(1),kk],
            Areaj[ii,jj+Int32(1),kk]*nzj[ii,jj+Int32(1),kk],
        )
        area_k_lo = SVector{3,FT}(
            Areak[ii,jj,kk]*nxk[ii,jj,kk],
            Areak[ii,jj,kk]*nyk[ii,jj,kk],
            Areak[ii,jj,kk]*nzk[ii,jj,kk],
        )
        area_k_hi = SVector{3,FT}(
            Areak[ii,jj,kk+Int32(1)]*nxk[ii,jj,kk+Int32(1)],
            Areak[ii,jj,kk+Int32(1)]*nyk[ii,jj,kk+Int32(1)],
            Areak[ii,jj,kk+Int32(1)]*nzk[ii,jj,kk+Int32(1)],
        )
    end
    magnetic = ct_recover_fofc_candidate_b_production(
        area_i_lo,area_i_hi,area_j_lo,area_j_hi,area_k_lo,area_k_hi,
        phi_i_lo,phi_i_hi,phi_j_lo,phi_j_hi,phi_k_lo,phi_k_hi,
    )
    anchor_phi_i_lo = _ct_fofc_anchor_face(
        Bx_face,Bx_face_base,ii,jj,kk,rk_a,
    )
    anchor_phi_i_hi = _ct_fofc_anchor_face(
        Bx_face,Bx_face_base,ii+Int32(1),jj,kk,rk_a,
    )
    anchor_phi_j_lo = _ct_fofc_anchor_face(
        By_face,By_face_base,ii,jj,kk,rk_a,
    )
    anchor_phi_j_hi = _ct_fofc_anchor_face(
        By_face,By_face_base,ii,jj+Int32(1),kk,rk_a,
    )
    anchor_phi_k_lo = _ct_fofc_anchor_face(
        Bz_face,Bz_face_base,ii,jj,kk,rk_a,
    )
    anchor_phi_k_hi = _ct_fofc_anchor_face(
        Bz_face,Bz_face_base,ii,jj,kk+Int32(1),rk_a,
    )
    anchor_phi_i_lo = _ct_fofc_add_background(
        anchor_phi_i_lo,B0x_face,ii,jj,kk,
    )
    anchor_phi_i_hi = _ct_fofc_add_background(
        anchor_phi_i_hi,B0x_face,ii+Int32(1),jj,kk,
    )
    anchor_phi_j_lo = _ct_fofc_add_background(
        anchor_phi_j_lo,B0y_face,ii,jj,kk,
    )
    anchor_phi_j_hi = _ct_fofc_add_background(
        anchor_phi_j_hi,B0y_face,ii,jj+Int32(1),kk,
    )
    anchor_phi_k_lo = _ct_fofc_add_background(
        anchor_phi_k_lo,B0z_face,ii,jj,kk,
    )
    anchor_phi_k_hi = _ct_fofc_add_background(
        anchor_phi_k_hi,B0z_face,ii,jj,kk+Int32(1),
    )
    anchor_magnetic = ct_recover_fofc_candidate_b_production(
        area_i_lo,area_i_hi,area_j_lo,area_j_hi,area_k_lo,area_k_hi,
        anchor_phi_i_lo,anchor_phi_i_hi,anchor_phi_j_lo,anchor_phi_j_hi,
        anchor_phi_k_lo,anchor_phi_k_hi,
    )
    split_candidate_correction = zero(FT)
    split_anchor_correction = zero(FT)
    @static if @isdefined(CT_SPLIT_ENERGY_CLOSURE) && CT_SPLIT_ENERGY_CLOSURE
        captures_available = em_x !== nothing && em_y !== nothing &&
            em_z !== nothing && emc_x !== nothing && emd_x !== nothing &&
            emc_y !== nothing && emd_y !== nothing && emc_z !== nothing &&
            emd_z !== nothing
        if captures_available
            before_phi_i_lo = _ct_fofc_add_background(
                @inbounds(Bx_face[ii,jj,kk]),B0x_face,ii,jj,kk,
            )
            before_phi_i_hi = _ct_fofc_add_background(
                @inbounds(Bx_face[ii+Int32(1),jj,kk]),
                B0x_face,ii+Int32(1),jj,kk,
            )
            before_phi_j_lo = _ct_fofc_add_background(
                @inbounds(By_face[ii,jj,kk]),B0y_face,ii,jj,kk,
            )
            before_phi_j_hi = _ct_fofc_add_background(
                @inbounds(By_face[ii,jj+Int32(1),kk]),
                B0y_face,ii,jj+Int32(1),kk,
            )
            before_phi_k_lo = _ct_fofc_add_background(
                @inbounds(Bz_face[ii,jj,kk]),B0z_face,ii,jj,kk,
            )
            before_phi_k_hi = _ct_fofc_add_background(
                @inbounds(Bz_face[ii,jj,kk+Int32(1)]),
                B0z_face,ii,jj,kk+Int32(1),
            )
            base_phi_i_lo = _ct_fofc_add_background(
                @inbounds(Bx_face_base[ii,jj,kk]),B0x_face,ii,jj,kk,
            )
            base_phi_i_hi = _ct_fofc_add_background(
                @inbounds(Bx_face_base[ii+Int32(1),jj,kk]),
                B0x_face,ii+Int32(1),jj,kk,
            )
            base_phi_j_lo = _ct_fofc_add_background(
                @inbounds(By_face_base[ii,jj,kk]),B0y_face,ii,jj,kk,
            )
            base_phi_j_hi = _ct_fofc_add_background(
                @inbounds(By_face_base[ii,jj+Int32(1),kk]),
                B0y_face,ii,jj+Int32(1),kk,
            )
            base_phi_k_lo = _ct_fofc_add_background(
                @inbounds(Bz_face_base[ii,jj,kk]),B0z_face,ii,jj,kk,
            )
            base_phi_k_hi = _ct_fofc_add_background(
                @inbounds(Bz_face_base[ii,jj,kk+Int32(1)]),
                B0z_face,ii,jj,kk+Int32(1),
            )
            before_magnetic = ct_recover_fofc_candidate_b_production(
                area_i_lo,area_i_hi,area_j_lo,area_j_hi,
                area_k_lo,area_k_hi,
                before_phi_i_lo,before_phi_i_hi,
                before_phi_j_lo,before_phi_j_hi,
                before_phi_k_lo,before_phi_k_hi,
            )
            base_magnetic = ct_recover_fofc_candidate_b_production(
                area_i_lo,area_i_hi,area_j_lo,area_j_hi,
                area_k_lo,area_k_hi,
                base_phi_i_lo,base_phi_i_hi,
                base_phi_j_lo,base_phi_j_hi,
                base_phi_k_lo,base_phi_k_hi,
            )
            g = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
            em_div =
                @inbounds(em_x[i,j+g,k+g])-@inbounds(em_x[i+Int32(1),j+g,k+g])+
                @inbounds(em_y[i+g,j,k+g])-@inbounds(em_y[i+g,j+Int32(1),k+g])+
                @inbounds(em_z[i+g,j+g,k])-@inbounds(em_z[i+g,j+g,k+Int32(1)])
            em_momentum_div = ntuple(Val(3)) do component
                n = component + 1
                (@inbounds(emc_x[i,j+g,k+g,n])+@inbounds(emd_x[i,j+g,k+g,n]))-
                (@inbounds(emc_x[i+Int32(1),j+g,k+g,n])+
                 @inbounds(emd_x[i+Int32(1),j+g,k+g,n]))+
                (@inbounds(emc_y[i+g,j,k+g,n])+@inbounds(emd_y[i+g,j,k+g,n]))-
                (@inbounds(emc_y[i+g,j+Int32(1),k+g,n])+
                 @inbounds(emd_y[i+g,j+Int32(1),k+g,n]))+
                (@inbounds(emc_z[i+g,j+g,k,n])+@inbounds(emd_z[i+g,j+g,k,n]))-
                (@inbounds(emc_z[i+g,j+g,k+Int32(1),n])+
                 @inbounds(emd_z[i+g,j+g,k+Int32(1),n]))
            end
            stage_scale = rk_a * volume_scaled_dt
            split_inputs_finite = all(isfinite,before_magnetic) &&
                all(isfinite,base_magnetic) && all(isfinite,magnetic) &&
                all(isfinite,anchor_magnetic) && isfinite(em_div) &&
                all(isfinite,em_momentum_div) &&
                isfinite(hydro[1]) && hydro[1] > zero(FT) &&
                isfinite(hydro[2]) && isfinite(hydro[3]) && isfinite(hydro[4]) &&
                isfinite(volume_scaled_dt) &&
                isfinite(rk_a) && rk_a >= zero(FT) &&
                isfinite(stage_scale) &&
                isfinite(stage_scale * em_momentum_div[1]) &&
                isfinite(stage_scale * em_momentum_div[2]) &&
                isfinite(stage_scale * em_momentum_div[3])
            if split_inputs_finite
                corrections = _ct_split_fofc_candidate_corrections_nothrow(
                    before_magnetic,magnetic,anchor_magnetic,base_magnetic,
                    SVector{6,FT}(hydro),SVector{6,FT}(anchor_hydro),
                    em_div,SVector{3,FT}(em_momentum_div),
                    volume_scaled_dt,rk_a,
                )
                split_candidate_correction = corrections[1]
                split_anchor_correction = corrections[2]
                hydro[5] += split_candidate_correction
                anchor_hydro[5] += split_anchor_correction
            end
        end
    end
    hydro_state = SVector{6,FT}(hydro)
    anchor_hydro_state = SVector{6,FT}(anchor_hydro)
    # Keep the compact six-face anchor before any POINT6 overwrite below.
    compact_anchor_magnetic = anchor_magnetic
    @static if @isdefined(ct_cell_b_recovery)
        @static if ct_cell_b_recovery == CT_CELL_B_POINT6
            # Keep the compact six-face anchor for the finite-volume E_pert
            # thermodynamic balance below.  Q[B] is a reconstructed center
            # point and must only define the absolute POINT6 probe; using it
            # with the cell-average E_pert creates an O(B0*dB/mu0) false
            # internal-energy defect in low-beta cells.
            @inbounds point6_anchor_magnetic = SVector{3,FT}(
                Q[ii,jj,kk,QBX],Q[ii,jj,kk,QBY],Q[ii,jj,kk,QBZ],
            )
            magnetic,anchor_magnetic = ct_fofc_point6_magnetic_pair(
                point6_anchor_magnetic,magnetic,anchor_magnetic,
            )
            @static if !(@isdefined(isothermal_mhd) && isothermal_mhd)
                anchor_internal_average = ct_point6_primitive_internal_to_average(
                    Q,ii,jj,kk,gamma,
                )
                if E_pert !== nothing && E_pert_n !== nothing && B0_cell !== nothing
                    @inbounds background = SVector{3,FT}(
                        B0_cell[ii,jj,kk,1],
                        B0_cell[ii,jj,kk,2],
                        B0_cell[ii,jj,kk,3],
                    )
                    @inbounds conditioned_internal =
                        ct_fofc_lowbeta_internal_anchor(
                            E_pert[ii,jj,kk],E_pert_n[ii,jj,kk],rk_a,
                            anchor_hydro_state,compact_anchor_magnetic,background,
                        ) + split_anchor_correction
                    # E_pert is a finite-volume average of a different integrand
                    # from U5; its raw cell value is not itself a POINT6 center
                    # state.  Use this compact average probe when admissible, but
                    # retain the inverse-closed Q-pressure average otherwise.
                    required_internal = minimum_pressure/(gamma-one(FT))
                    if isfinite(conditioned_internal) &&
                       conditioned_internal > zero(FT) &&
                       conditioned_internal >= required_internal
                        anchor_internal_average = conditioned_internal
                    end
                end
                @inbounds anchor_internal_average = ct_fofc_point6_internal_anchor(
                    anchor_internal_average,Q[ii,jj,kk,5],
                    ct_fofc_compact_internal(
                        anchor_hydro_state,compact_anchor_magnetic,
                    ),gamma,minimum_pressure,
                )
                hydro_state = ct_fofc_point6_average_energy_state(
                    hydro_state,anchor_hydro_state,anchor_magnetic,
                    anchor_internal_average,
                )
                anchor_hydro_state = ct_fofc_point6_average_energy_state(
                    anchor_hydro_state,anchor_hydro_state,anchor_magnetic,
                    anchor_internal_average,
                )
            end
        end
    end
    lowbeta_cond_active = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && E_pert_n !== nothing && B0_cell !== nothing
    else
        false
    end
    lowbeta_background = nothing
    cand_epert_stage = zero(FT)
    anchor_epert_stage = zero(FT)
    if lowbeta_cond_active
        @inbounds begin
            lowbeta_background = SVector{3,FT}(
                B0_cell[ii,jj,kk,1], B0_cell[ii,jj,kk,2], B0_cell[ii,jj,kk,3],
            )
            epert_curr = E_pert[ii,jj,kk]
            epert_prev = E_pert_n[ii,jj,kk]
            cand_epert_stage = epert_prev +
                rk_a*((epert_curr + energy_flux_increment) - epert_prev) +
                split_candidate_correction
            anchor_epert_stage = epert_prev +
                rk_a*(epert_curr - epert_prev) + split_anchor_correction
        end
    end
    dual_energy_applied = false
    point6_energy_rewritten = @static if @isdefined(ct_cell_b_recovery) &&
                                         ct_cell_b_recovery == CT_CELL_B_POINT6 &&
                                         !(@isdefined(isothermal_mhd) && isothermal_mhd)
        true
    else
        false
    end
    # Same-source dual-energy provenance for the FOFC verdict below. These are
    # declared OUTSIDE the `@static if` so the site-11 store always has a
    # defined value: if dual energy is compiled out, or the carrier buffers are
    # absent, the branch reads NO_CARRIER instead of a silent UNRECORDED.
    anchor_raw_ei_primary = FT(NaN)
    anchor_carrier_q = FT(NaN)
    anchor_carrier_usable = FT(NaN)
    anchor_carrier_branch = CT_POS_BRANCH_NO_CARRIER
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing && rho_e_aux_n !== nothing
            kinetic = FT(0.5)*(hydro_state[2]^2+hydro_state[3]^2+hydro_state[4]^2)/hydro_state[1]
            magnetic_energy = FT(0.5)*INV_MU0_SI*sum(abs2,magnetic)
            anchor_kinetic = FT(0.5)*(anchor_hydro_state[2]^2+anchor_hydro_state[3]^2+anchor_hydro_state[4]^2)/anchor_hydro_state[1]
            anchor_magnetic_energy = FT(0.5)*INV_MU0_SI*sum(abs2,anchor_magnetic)
            if B0_cell !== nothing
                @inbounds background = SVector{3,FT}(
                    B0_cell[ii,jj,kk,1],
                    B0_cell[ii,jj,kk,2],
                    B0_cell[ii,jj,kk,3],
                )
                primary_hydro_internal = if lowbeta_cond_active && !point6_energy_rewritten
                    cand_epert_stage - kinetic -
                        _ct_point6_magnetic_energy(magnetic, background)
                else
                    _, _, _, e_int_c, _ = mhd_raw_thermo_components_split(
                        hydro_state[1], hydro_state[2], hydro_state[3], hydro_state[4], hydro_state[5],
                        magnetic[1], magnetic[2], magnetic[3],
                        background[1], background[2], background[3], gamma,
                    )
                    e_int_c
                end
                anchor_primary_internal = if lowbeta_cond_active
                    @inbounds ct_fofc_lowbeta_internal_anchor(
                        E_pert[ii,jj,kk], E_pert_n[ii,jj,kk], rk_a,
                        anchor_hydro_state, compact_anchor_magnetic, background,
                    ) + split_anchor_correction
                else
                    _, _, _, e_int_a, _ = mhd_raw_thermo_components_split(
                        anchor_hydro_state[1], anchor_hydro_state[2], anchor_hydro_state[3], anchor_hydro_state[4], anchor_hydro_state[5],
                        anchor_magnetic[1], anchor_magnetic[2], anchor_magnetic[3],
                        background[1], background[2], background[3], gamma,
                    )
                    e_int_a
                end
            else
                primary_hydro_internal = hydro_state[5]-kinetic-magnetic_energy
                anchor_primary_internal = anchor_hydro_state[5]-anchor_kinetic-anchor_magnetic_energy
            end
            cand_energy_finite = isfinite(hydro_state[5]) &&
                (!lowbeta_cond_active || isfinite(cand_epert_stage))
            if cand_energy_finite && isfinite(primary_hydro_internal) &&
               primary_hydro_internal <
               CT_DUAL_E_CONDITION_ENTER*max(kinetic+magnetic_energy,eps(FT))
                # FOFC precedes sources. Predict the same source-free thermal
                # transport as the later RK publisher, without changing state.
                thermal_q = ct_internal_energy_rk_value(
                    rho_e_aux,rho_e_aux_n,Q,Vol,
                    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
                    nothing,dt,rk_a,ii,jj,kk,
                    Fx,Fy,Fz,i,j,k)
                # Route BOTH representations through the same usability guard
                # the production positivity path uses.
                thermal = ct_carrier_pressure_candidate(
                    thermal_q, hydro_state[1], gamma, primary_hydro_internal)
                anchor_carrier_q =
                    rho_e_aux_n[ii,jj,kk]+
                    rk_a*(rho_e_aux[ii,jj,kk]-rho_e_aux_n[ii,jj,kk])
                anchor_thermal = ct_carrier_pressure_candidate(
                    anchor_carrier_q, anchor_hydro_state[1], gamma,
                    anchor_primary_internal)
                if cand_energy_finite && all(isfinite,magnetic)
                    anchor_carrier_usable = (
                        isfinite(anchor_hydro_state[1]) &&
                        anchor_hydro_state[1] > zero(FT) &&
                        ct_carrier_trusted(
                            anchor_carrier_q, anchor_hydro_state[1],
                            gamma, anchor_primary_internal,
                        )
                    ) ? FT(1) : FT(0)
                    anchor_carrier_branch = anchor_carrier_usable == FT(1) ?
                        CT_POS_BRANCH_CARRIER : CT_POS_BRANCH_PRIMARY
                    anchor_raw_ei_primary = anchor_primary_internal
                    hydro_state = setindex(hydro_state,kinetic+thermal,5)
                    anchor_hydro_state = setindex(anchor_hydro_state,anchor_kinetic+anchor_thermal,5)
                    magnetic = zero(magnetic)
                    anchor_magnetic = zero(anchor_magnetic)
                    dual_energy_applied = true
                end
            end
        end
    end
    cand_carriers_finite = isfinite(hydro_state[5]) && (!lowbeta_cond_active || isfinite(cand_epert_stage))
    anchor_carriers_finite = isfinite(anchor_hydro_state[5]) && (!lowbeta_cond_active || isfinite(anchor_epert_stage))
    check_cond_bg = (lowbeta_cond_active && !dual_energy_applied && !point6_energy_rewritten) ?
        lowbeta_background : nothing
    if check_cond_bg !== nothing
        hydro_state = setindex(hydro_state, cand_epert_stage, 5)
        anchor_hydro_state = setindex(anchor_hydro_state, anchor_epert_stage, 5)
    end
    cand_carriers_finite || (hydro_state = setindex(hydro_state, FT(NaN), 5))
    anchor_carriers_finite || (anchor_hydro_state = setindex(anchor_hydro_state, FT(NaN), 5))
    admissible = ct_point6_state_is_admissible(
        hydro_state,magnetic,gamma,minimum_density,minimum_pressure,
        check_cond_bg,
    )
    if !admissible
        was_flagged = ct_fofc_flag_is_active(old_flag)
        ct_record_fallback!(fallback_meta,CT_POS_FOFC_BAD_CELL_COUNT)
        if !was_flagged
            @inbounds flags[ii,jj,kk,CT_FOFC_PROPOSAL_CHANNEL] = one(FT)
            ct_record_fallback!(fallback_meta,CT_POS_FOFC_CELL_COUNT)
            ct_record_fallback!(fallback_meta,CT_POS_FOFC_NEW_CELL_COUNT)
        else
            _,_,theta,recoverable = ct_point6_convex_limit(
                hydro_state,magnetic,anchor_hydro_state,anchor_magnetic,
                gamma,minimum_density,minimum_pressure,
                check_cond_bg,check_cond_bg,
            )
            if recoverable
                topology_scale = _ct_fofc_topology_scale(flags,ii,jj,kk)
                new_scale = min(
                    ct_fofc_flag_scale(old_flag),
                    FT(ct_fofc_theta_safety)*theta*topology_scale,
                )
                new_scale = clamp(new_scale,zero(FT),one(FT))
                if new_scale < old_flag
                    @inbounds flags[ii,jj,kk,CT_FOFC_PROPOSAL_CHANNEL] =
                        new_scale
                    ct_record_fallback!(fallback_meta,CT_POS_FOFC_LIMIT_COUNT)
                    ct_record_fallback!(
                        fallback_meta,CT_POS_FOFC_REDUCED_CELL_COUNT,
                    )
                else
                    ct_record_fallback!(
                        fallback_meta,CT_POS_FOFC_UNRECOVERABLE_COUNT,
                    )
                end
            else
                ct_record_fallback!(
                    fallback_meta,CT_POS_FOFC_UNRECOVERABLE_COUNT,
                )
                # Report the exact representation tested by the POINT6
                # detector.  `anchor_hydro` is the compact conservative
                # carrier and can legitimately have a different energy
                # representation; logging it here used to make a valid
                # pressure/average anchor look spuriously negative.
                anchor_state = SVector{9,FT}(
                    anchor_hydro_state[1],anchor_hydro_state[2],
                    anchor_hydro_state[3],anchor_hydro_state[4],
                    anchor_hydro_state[5],anchor_magnetic[1],
                    anchor_magnetic[2],anchor_magnetic[3],zero(FT),
                )
                anchor_rho,anchor_kinetic,anchor_magnetic_energy,
                    anchor_internal,anchor_pressure = check_cond_bg !== nothing ?
                    ct_split_raw_thermo_from_epert(
                        anchor_hydro_state[1],anchor_hydro_state[2],
                        anchor_hydro_state[3],anchor_hydro_state[4],
                        anchor_hydro_state[5],
                        anchor_magnetic[1]-check_cond_bg[1],
                        anchor_magnetic[2]-check_cond_bg[2],
                        anchor_magnetic[3]-check_cond_bg[3],
                        check_cond_bg[1],check_cond_bg[2],check_cond_bg[3],gamma,
                    ) : mhd_raw_thermo(anchor_state,gamma)
                _ct_store_failure!(
                    fallback_meta,fallback_values,CT_POS_SITE_FOFC_ANCHOR,
                    Int32(0),Int32(0),ii,jj,kk,anchor_state,FT(NaN),
                    anchor_rho,anchor_kinetic,anchor_magnetic_energy,
                    anchor_internal,anchor_pressure,
                    ; raw_ei_primary=anchor_raw_ei_primary,
                      carrier_q=anchor_carrier_q,
                      carrier_usable=anchor_carrier_usable,
                      branch=anchor_carrier_branch,
                )
            end
        end
        # Report the exact POINT6 representation used by the admissibility
        # test above.  The raw finite-volume carrier can have a different
        # energy offset in low-beta mode and is not the closure verdict.
        state = SVector{9,FT}(
            hydro_state[1],hydro_state[2],hydro_state[3],hydro_state[4],
            hydro_state[5],
            magnetic[1],magnetic[2],magnetic[3],zero(FT),
        )
        rho,kinetic,magnetic_energy,internal,pressure = check_cond_bg !== nothing ?
            ct_split_raw_thermo_from_epert(
                hydro_state[1],hydro_state[2],hydro_state[3],hydro_state[4],
                hydro_state[5],
                magnetic[1]-check_cond_bg[1],
                magnetic[2]-check_cond_bg[2],
                magnetic[3]-check_cond_bg[3],
                check_cond_bg[1],check_cond_bg[2],check_cond_bg[3],gamma,
            ) : mhd_raw_thermo(state,gamma)
        _ct_store_failure!(
            fallback_meta,fallback_values,CT_POS_SITE_FOFC_CLOSURE,
            Int32(0),Int32(0),ii,jj,kk,state,FT(NaN),rho,kinetic,
            magnetic_energy,internal,pressure,
        )
    end
    return
end

function ct_commit_fofc_candidate_kernel!(
    flags, fallback_meta, nxp, nyp, nzp, force_commit::Bool=false,
)
    # A clean detection pass has already certified the committed transport.
    # Dilating its support would change the fluxes after that certification,
    # while iteration_finalize would still exit with bad_cells == 0. Preserve
    # the tested flags unless caller forces global boundary commit.
    (!force_commit && @inbounds(fallback_meta[CT_POS_FOFC_BAD_CELL_COUNT]) == 0) && return
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i > nxp || j > nyp || k > nzp) && return

    ii, jj, kk = i+Int32(NG), j+Int32(NG), k+Int32(NG)
    @inbounds proposal = flags[ii,jj,kk,CT_FOFC_PROPOSAL_CHANNEL]
    if ct_fofc_flag_is_active(proposal)
        @inbounds flags[ii,jj,kk,CT_FOFC_COMMITTED_CHANNEL] = proposal
        return
    end
    @inbounds old_committed = flags[ii,jj,kk,CT_FOFC_COMMITTED_CHANNEL]
    if ct_fofc_flag_is_active(old_committed)
        # Preserve previously committed regions (including prior support halos)
        # without re-dilating around already-admissible neighbors.
        return
    end

    # Add a one-layer face/edge buffer around every proposed troubled cell.
    # Flux correction is shared by adjacent cells; without this support halo,
    # changing one face can make its previously unmarked neighbour fail only
    # on the next pass, producing an unbounded one-cell-at-a-time cascade.
    for dk in Int32(-1):Int32(1),
        dj in Int32(-1):Int32(1), di in Int32(-1):Int32(1)
        nonzero_offsets = Int32(di != 0)+Int32(dj != 0)+Int32(dk != 0)
        (zero(Int32) < nonzero_offsets <= Int32(2)) || continue
        @inbounds neighbour =
            flags[ii+di,jj+dj,kk+dk,CT_FOFC_PROPOSAL_CHANNEL]
        if ct_fofc_flag_is_active(neighbour)
            @inbounds flags[ii,jj,kk,CT_FOFC_COMMITTED_CHANNEL] = one(FT)
            return
        end
    end
    return
end


