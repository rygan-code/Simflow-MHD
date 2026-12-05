# First-order flux correction and transport scaling.

@inline function _ct_fofc_face_cell_indices(
    fi, fj, fk, ::Val{DIRECTION},
) where {DIRECTION}
    ng = Int32(NG)
    tangent = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    if DIRECTION == 1
        left = (fi+ng-Int32(1),fj+ng-tangent,fk+ng-tangent)
        right = (left[1]+Int32(1),left[2],left[3])
        geometry = (fi+ng,left[2],left[3])
    elseif DIRECTION == 2
        left = (fi+ng-tangent,fj+ng-Int32(1),fk+ng-tangent)
        right = (left[1],left[2]+Int32(1),left[3])
        geometry = (left[1],fj+ng,left[3])
    else
        left = (fi+ng-tangent,fj+ng-tangent,fk+ng-Int32(1))
        right = (left[1],left[2],left[3]+Int32(1))
        geometry = (left[1],left[2],fk+ng)
    end
    return left,right,geometry
end

@inline function _ct_fofc_face_activity(flags, left, right)
    @inbounds begin
        left_value = flags[left...,1]
        right_value = flags[right...,1]
    end
    left_active = ct_fofc_flag_is_active(left_value)
    right_active = ct_fofc_flag_is_active(right_value)
    active = left_active || right_active
    scale = min(
        left_active ? ct_fofc_flag_scale(left_value) : one(FT),
        right_active ? ct_fofc_flag_scale(right_value) : one(FT),
    )
    return active,scale
end

@inline function _ct_fofc_cell_magnetic(
    Bx_face,By_face,Bz_face,
    B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    cell,
)
    @static if @isdefined(ct_canonical_recover_cell_b)
        # CANONICAL_RECOVERY canonical: R_p(Phi_total, mode) with the SAME mode the Q[B]
        # cache uses; B0 faces folded (FOFC recovers total or background
        # depending on which face arrays the caller passes).
        return ct_canonical_recover_cell_b(
            Bx_face,By_face,Bz_face,
            Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
            ct_cell_b_recovery,cell...;
            B0x_face=B0x_face, B0y_face=B0y_face, B0z_face=B0z_face,
        )
    else
        return _ct_recover_cell_b_from_face_fluxes(
            Bx_face,By_face,Bz_face,
            Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
            CT_CELL_B_LSQ2,cell...,B0x_face,B0y_face,B0z_face,
        )
    end
end

@inline function _ct_fofc_cell_state(U,magnetic,cell)
    @inbounds return SVector{9,FT}(
        U[cell...,1],U[cell...,2],U[cell...,3],U[cell...,4],U[cell...,5],
        magnetic[1],magnetic[2],magnetic[3],zero(FT),
    )
end

@inline function _ct_fofc_point6_cell_state(Q,magnetic,cell,gamma)
    @inbounds begin
        rho = Q[cell...,1]
        velocity_x = Q[cell...,2]
        velocity_y = Q[cell...,3]
        velocity_z = Q[cell...,4]
        pressure = Q[cell...,5]
        psi = Q[cell...,QPSI]
    end
    kinetic = FT(0.5)*rho*(
        velocity_x^2+velocity_y^2+velocity_z^2
    )
    magnetic_energy = FT(0.5)*INV_MU0_SI*dot(magnetic,magnetic)
    energy = isothermal_mhd ? kinetic+magnetic_energy+pressure :
        pressure/(gamma-one(FT))+kinetic+magnetic_energy
    return SVector{9,FT}(
        rho,rho*velocity_x,rho*velocity_y,rho*velocity_z,energy,
        magnetic[1],magnetic[2],magnetic[3],psi,
    )
end

@inline function _ct_fofc_cell_state(U,Q,magnetic,cell)
    @static if @isdefined(ct_cell_b_recovery) &&
               ct_cell_b_recovery == CT_CELL_B_POINT6
        if Q !== nothing
            # The high-order carrier stores a cell-average U5.  Pairing it
            # directly with a compact face-derived B can create a negative
            # pressure before HLLE is even evaluated.  The local first-order
            # fallback instead assembles its face state from the committed,
            # already-admissible POINT6 primitive and the same compact B used
            # by this fallback.  The resulting shared flux remains fully
            # conservative; U, Q, and the CT faces are not modified.
            return _ct_fofc_point6_cell_state(Q,magnetic,cell,FT(γ))
        end
    end
    return _ct_fofc_cell_state(U,magnetic,cell)
end

@inline function _ct_fofc_background_interface(
    ::Nothing,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    area,nx,ny,nz,left,right,geometry,
)
    return nothing,nothing,nothing
end

@inline function _ct_fofc_background_interface(
    B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    area,nx,ny,nz,left,right,geometry,
)
    left_background = _ct_fofc_cell_magnetic(
        B0x_face,B0y_face,B0z_face,nothing,nothing,nothing,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,left,
    )
    right_background = _ct_fofc_cell_magnetic(
        B0x_face,B0y_face,B0z_face,nothing,nothing,nothing,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,right,
    )
    midpoint = FT(0.5)*(left_background+right_background)
    gi,gj,gk = geometry
    @inbounds begin
        face_area = area[gi,gj,gk]
        normal_x,normal_y,normal_z = nx[gi,gj,gk],ny[gi,gj,gk],nz[gi,gj,gk]
        background_face = if geometry[1] != left[1]
            B0x_face
        elseif geometry[2] != left[2]
            B0y_face
        else
            B0z_face
        end
        background_bn = background_face[gi,gj,gk]/face_area
    end
    background = SVector{3,FT}(ct_replace_normal_component(
        midpoint[1],midpoint[2],midpoint[3],
        normal_x,normal_y,normal_z,background_bn,
    ))
    return background,left_background,right_background
end

# Preserve the pre-EM audit call shape where the final two arguments were
# `(direction, audit_result)` and no capture buffer was present.  This more
# specific overload prevents `Val(true)` from being mistaken for `em_capture`.
@inline function _ct_fofc_replace_face_flux!(
    flux,rho_sum,flags,U,
    Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    fi,fj,fk,ch_glm,fallback_meta,record_face::Bool,
    direction::Val{DIRECTION},audit_result::Val{AUDIT},
) where {DIRECTION,AUDIT}
    return _ct_fofc_replace_face_flux!(
        flux,rho_sum,flags,U,
        Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
        fi,fj,fk,ch_glm,fallback_meta,record_face,
        direction,nothing,audit_result,
    )
end

@inline function _ct_fofc_replace_face_flux!(
    flux,rho_sum,flags,U,
    Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    fi, fj, fk, ch_glm, fallback_meta, record_face::Bool,
    direction::Val{DIRECTION}, em_capture=nothing,
    audit_result::Val{AUDIT}=Val(false), producer_flux_capture=nothing, Q=nothing,
) where {DIRECTION,AUDIT}
    left,right,geometry = _ct_fofc_face_cell_indices(
        fi,fj,fk,direction,
    )
    active,_ = _ct_fofc_face_activity(flags,left,right)
    active || return AUDIT ? nothing : false

    face_b = DIRECTION == 1 ? Bx_face : (DIRECTION == 2 ? By_face : Bz_face)
    background_face = DIRECTION == 1 ? B0x_face :
        (DIRECTION == 2 ? B0y_face : B0z_face)
    area_array = DIRECTION == 1 ? Areai : (DIRECTION == 2 ? Areaj : Areak)
    nx_array = DIRECTION == 1 ? nxi : (DIRECTION == 2 ? nxj : nxk)
    ny_array = DIRECTION == 1 ? nyi : (DIRECTION == 2 ? nyj : nyk)
    nz_array = DIRECTION == 1 ? nzi : (DIRECTION == 2 ? nzj : nzk)
    gi,gj,gk = geometry
    @inbounds begin
        area = area_array[gi,gj,gk]
        nx,ny,nz = nx_array[gi,gj,gk],ny_array[gi,gj,gk],nz_array[gi,gj,gk]
        face_bn = (
            face_b[gi,gj,gk] +
            _structured_optional_face_value(
                background_face,gi,gj,gk,eltype(area_array),
            )
        )/area
    end
    left_magnetic = _ct_fofc_cell_magnetic(
        Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,left,
    )
    right_magnetic = _ct_fofc_cell_magnetic(
        Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,right,
    )
    left_state = _ct_fofc_cell_state(U,Q,left_magnetic,left)
    right_state = _ct_fofc_cell_state(U,Q,right_magnetic,right)
    background,left_background,right_background =
        _ct_fofc_background_interface(
            B0x_face,B0y_face,B0z_face,
            Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
            area_array,nx_array,ny_array,nz_array,left,right,geometry,
        )
    if background !== nothing
        left_interface_magnetic = background+(left_magnetic-left_background)
        right_interface_magnetic = background+(right_magnetic-right_background)
        left_state = ct_impose_magnetic_preserve_p(
            left_state,left_interface_magnetic,
        )
        right_state = ct_impose_magnetic_preserve_p(
            right_state,right_interface_magnetic,
        )
    end
    left_state = ct_impose_face_bn_preserve_p(
        left_state,nx,ny,nz,face_bn,
    )
    right_state = ct_impose_face_bn_preserve_p(
        right_state,nx,ny,nz,face_bn,
    )
    prescribed_pressures = if !isothermal_mhd && Q !== nothing
        @inbounds pL = Q[left..., 5]
        @inbounds pR = Q[right..., 5]
        (isfinite(pL) && pL > zero(FT) && isfinite(pR) && pR > zero(FT)) ?
            (pL, pR) : nothing
    else
        nothing
    end
    low_order_flux = MHD_HLLE_Flux(
        left_state,right_state,nx,ny,nz,ch_glm,background,audit_result,
        prescribed_pressures,
    )
    if background !== nothing
        low_order_flux = apply_background_split_flux_correction!(
            low_order_flux,background,nx,ny,nz,
            _ct_face_velocity(left_state,right_state),
        )
    end
    low_order_finite = true
    for variable in 1:9
        flux_value = AUDIT ? low_order_flux.total[variable] :
            low_order_flux[variable]
        low_order_finite &= isfinite(flux_value)
    end
    # A failed low-order Riemann candidate must never overwrite the finite
    # high-order face flux that FOFC is trying to limit.  Keeping the existing
    # shared flux allows the following convex transport-scale iteration to
    # reduce it; storing NaN here would make every later coefficient useless
    # because NaN*theta remains NaN.  This is candidate rejection only.
    low_order_finite || return AUDIT ? nothing : false
    @inbounds begin
        rho_sum[fi,fj,fk] = left_state[1]+right_state[1]
        for variable in 1:9
            flux_value = AUDIT ? low_order_flux.total[variable] :
                low_order_flux[variable]
            flux[fi,fj,fk,variable] = flux_value*area
        end
        @static if CT_EM_FLUX_CAPTURE
            if em_capture !== nothing
                _ct_em_capture_write!(
                    em_capture, fi, fj, fk,
                    (low_order_flux.em.energy_central +
                     low_order_flux.em.energy_diss) * area,
                    low_order_flux.em.energy_central * area,
                    low_order_flux.em.energy_diss * area,
                )
                # EM correction-AFTER snapshot: the low-order FOFC-replaced
                # value (pre-transport-scale).  Only active faces reach here,
                # so this records exactly the FOFC replacement applied.
                _ct_em_capture_write_after!(
                    em_capture, fi, fj, fk,
                    (low_order_flux.em.energy_central +
                     low_order_flux.em.energy_diss) * area,
                    low_order_flux.em.energy_central * area,
                    low_order_flux.em.energy_diss * area,
                )
            end
        end
        @static if CT_PRODUCER_FLUX_CAPTURE
            producer_flux_capture === nothing || _ct_producer_flux_capture_write!(
                producer_flux_capture, fi, fj, fk, low_order_flux, area,
            )
        end
    end
    record_face &&
        ct_record_fallback!(fallback_meta,CT_POS_FOFC_FACE_COUNT)
    return AUDIT ? mhd_scale_flux_result(low_order_flux, area) : true
end

@inline function _ct_fofc_replace_face_flux_kernel_impl!(
    flux,rho_sum,flags,U,
    Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    nxp,nyp,nzp,ch_glm,fallback_meta,record_face::Bool,
    em_capture,
    ::Val{DIRECTION}, producer_flux_capture=nothing, Q=nothing,
) where {DIRECTION}
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    tangent = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    ni = DIRECTION == 1 ? nxp+Int32(1) : nxp+Int32(2)*tangent
    nj = DIRECTION == 2 ? nyp+Int32(1) : nyp+Int32(2)*tangent
    nk = DIRECTION == 3 ? nzp+Int32(1) : nzp+Int32(2)*tangent
    (i > ni || j > nj || k > nk) && return
    @static if CT_EM_FLUX_CAPTURE
        _ct_fofc_replace_face_flux!(
            flux,rho_sum,flags,U,
            Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
            Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
            i,j,k,ch_glm,fallback_meta,record_face,Val(DIRECTION),em_capture,
            Val(true),producer_flux_capture,Q,
        )
    else
        # Numerically transparent audit-result switch: with the producer capture
        # enabled the replace must materialize the full MHDFluxResult{9} so the
        # producer_flux capture write consumes the SAME object that feeds the flux write
        # (`flux_value = low_order_flux.total[variable]`); the totals are
        # bit-identical to the plain SVector path (same arithmetic), so the
        # capture-off legacy path below is unchanged.
        _ct_fofc_replace_face_flux!(
        flux,rho_sum,flags,U,
        Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
        i,j,k,ch_glm,fallback_meta,record_face,Val(DIRECTION),nothing,
        Val(CT_PRODUCER_FLUX_CAPTURE),producer_flux_capture,Q,
        )
    end
    return
end

# Backward-compatible capture-off entry point.  Before EM, callers passed no
# `em_capture` buffer; preserve that launch contract while routing both forms
# through the identical indexed implementation above.
function ct_fofc_replace_face_flux_kernel!(
    flux,rho_sum,flags,U,
    Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    nxp,nyp,nzp,ch_glm,fallback_meta,record_face::Bool,
    ::Val{DIRECTION},
) where {DIRECTION}
    return _ct_fofc_replace_face_flux_kernel_impl!(
        flux,rho_sum,flags,U,
        Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
        nxp,nyp,nzp,ch_glm,fallback_meta,record_face,nothing,
        Val(DIRECTION),nothing,nothing,
    )
end

function ct_fofc_replace_face_flux_kernel!(
    flux,rho_sum,flags,U,
    Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
    Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
    nxp,nyp,nzp,ch_glm,fallback_meta,record_face::Bool,
    em_capture,::Val{DIRECTION},producer_flux_capture=nothing,Q=nothing,
) where {DIRECTION}
    return _ct_fofc_replace_face_flux_kernel_impl!(
        flux,rho_sum,flags,U,
        Bx_face,By_face,Bz_face,B0x_face,B0y_face,B0z_face,
        Areai,nxi,nyi,nzi,Areaj,nxj,nyj,nzj,Areak,nxk,nyk,nzk,
        nxp,nyp,nzp,ch_glm,fallback_meta,record_face,em_capture,
        Val(DIRECTION),producer_flux_capture,Q,
    )
end


@inline function _ct_fofc_scale_face_flux!(
    flux,diffusive_flux,em_capture,producer_flux_capture,flags,fi,fj,fk,direction::Val{DIRECTION},
) where {DIRECTION}
    left,right,_ = _ct_fofc_face_cell_indices(fi,fj,fk,direction)
    active,scale = _ct_fofc_face_activity(flags,left,right)
    active || return false
    @inbounds for variable in 1:9
        flux[fi,fj,fk,variable] *= scale
        diffusive_flux[fi,fj,fk,variable] *= scale
    end
    @static if CT_EM_FLUX_CAPTURE
        em_capture === nothing || _ct_em_capture_scale!(
            em_capture, fi, fj, fk, scale,
        )
    end
    @static if CT_PRODUCER_FLUX_CAPTURE
        producer_flux_capture === nothing || _ct_producer_flux_capture_scale!(producer_flux_capture, fi, fj, fk, scale)
    end
    return true
end

@inline function _ct_fofc_scale_face_flux_kernel_impl!(
    flux,diffusive_flux,em_capture,producer_flux_capture,flags,nxp,nyp,nzp,::Val{DIRECTION},
) where {DIRECTION}
    i = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j = (blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k = (blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    tangent = Int32(STRUCTURED_FLUX_TANGENTIAL_HALO)
    ni = DIRECTION == 1 ? nxp+Int32(1) : nxp+Int32(2)*tangent
    nj = DIRECTION == 2 ? nyp+Int32(1) : nyp+Int32(2)*tangent
    nk = DIRECTION == 3 ? nzp+Int32(1) : nzp+Int32(2)*tangent
    (i > ni || j > nj || k > nk) && return
    _ct_fofc_scale_face_flux!(
        flux,diffusive_flux,em_capture,producer_flux_capture,flags,i,j,k,Val(DIRECTION),
    )
    return
end

# Keep the pre-EM capture-off kernel contract source-compatible.  A number of
# standalone FOFC/CT tests (and downstream case scripts) launch this kernel
# with only `(flux, diffusive_flux, flags, nx, ny, nz, direction)`.  The
# compatibility entry point passes `nothing`, so the compile-time capture gate
# removes all capture code and the default path retains its prior behavior.
function ct_fofc_scale_face_flux_kernel!(
    flux,diffusive_flux,flags,nxp,nyp,nzp,::Val{DIRECTION},
) where {DIRECTION}
    return _ct_fofc_scale_face_flux_kernel_impl!(
        flux,diffusive_flux,nothing,nothing,flags,nxp,nyp,nzp,Val(DIRECTION),
    )
end

function ct_fofc_scale_face_flux_kernel!(
    flux,diffusive_flux,em_capture,flags,nxp,nyp,nzp,::Val{DIRECTION},producer_flux_capture=nothing,
) where {DIRECTION}
    return _ct_fofc_scale_face_flux_kernel_impl!(
        flux,diffusive_flux,em_capture,producer_flux_capture,flags,nxp,nyp,nzp,Val(DIRECTION),
    )
end
