# unstructured_reconstruction.jl — Face reconstruction and flux for unstructured FVM
# Part of the second-order unstructured FVM branch
#
# Shared infrastructure (must be included BEFORE this file):
#   gpu_backend.jl, case-module physics constants, euler_flux.jl / mhd_flux.jl, unstructured_mesh.jl
#
# Kernels:
#   unstruct_flux_kernel!     — 1st-order: UL=Q[L], UR=Q[R], call HLLC_Flux
#   unstruct_flux_muscl_kernel! — 2nd-order: MUSCL reconstruction with gradient + limiter
#
# The flux is stored as F_faces[f, n] = HLLC_Flux(...) * face_area[f]
# (area included, so div kernel only does signed summation)

using StaticArrays

if !@isdefined(POSITIVITY_POLICY_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "positivity_policy.jl"))
end

# ═════════════════════════════════════════════════════════════
# Self-contained compressible five-variable HLLC flux for unstructured faces.
# ═════════════════════════════════════════════════════════════
@inline function HLLC_Flux_unstruct(UL, UR, nx, ny, nz)::SVector{5, FT}
    for component in 1:5
        if !isfinite(UL[component]) || !isfinite(UR[component])
            return SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
        end
    end
    if !_euler_flux_density_valid(UL[1]) || !_euler_flux_density_valid(UR[1])
        return SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
    end

    ρL = UL[1]; inv_ρL = one(FT) / ρL
    uL = UL[2] * inv_ρL; vL = UL[3] * inv_ρL; wL = UL[4] * inv_ρL
    EL = UL[5]
    E_kinL = FT(0.5) * ρL * (uL^2 + vL^2 + wL^2)
    raw_pL = (γ - one(FT)) * (EL - E_kinL)

    ρR = UR[1]; inv_ρR = one(FT) / ρR
    uR = UR[2] * inv_ρR; vR = UR[3] * inv_ρR; wR = UR[4] * inv_ρR
    ER = UR[5]
    E_kinR = FT(0.5) * ρR * (uR^2 + vR^2 + wR^2)
    raw_pR = (γ - one(FT)) * (ER - E_kinR)

    if positivity_is_invalid(ρL, raw_pL) || positivity_is_invalid(ρR, raw_pR)
        return SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
    end
    pL = raw_pL
    pR = raw_pR
    EL_eff = EL
    ER_eff = ER

    cL = sqrt(γ * pL * inv_ρL)
    qL = uL * nx + vL * ny + wL * nz
    cR = sqrt(γ * pR * inv_ρR)
    qR = uR * nx + vR * ny + wR * nz

    sqρL = sqrt(ρL); sqρR = sqrt(ρR)
    inv_sqρ = one(FT) / (sqρL + sqρR)
    u_roe = (sqρL * uL + sqρR * uR) * inv_sqρ
    v_roe = (sqρL * vL + sqρR * vR) * inv_sqρ
    w_roe = (sqρL * wL + sqρR * wR) * inv_sqρ
    q_roe = u_roe * nx + v_roe * ny + w_roe * nz
    HL = (EL_eff + pL) * inv_ρL; HR = (ER_eff + pR) * inv_ρR
    H_roe = (sqρL * HL + sqρR * HR) * inv_sqρ
    v2_roe = u_roe^2 + v_roe^2 + w_roe^2
    c_roe = sqrt(max(zero(FT), (γ - one(FT)) * (H_roe - FT(0.5) * v2_roe)))

    SL = min(qL - cL, q_roe - c_roe)
    SR = max(qR + cR, q_roe + c_roe)

    UL_eff = SVector{5, FT}(UL[1], UL[2], UL[3], UL[4], EL_eff)
    UR_eff = SVector{5, FT}(UR[1], UR[2], UR[3], UR[4], ER_eff)

    if SL >= 0
        return SVector{5, FT}(ρL*qL, ρL*uL*qL+pL*nx, ρL*vL*qL+pL*ny, ρL*wL*qL+pL*nz, (EL_eff+pL)*qL)
    elseif SR <= 0
        return SVector{5, FT}(ρR*qR, ρR*uR*qR+pR*nx, ρR*vR*qR+pR*ny, ρR*wR*qR+pR*nz, (ER_eff+pR)*qR)
    end

    contact_denominator = ρL * (SL - qL) - ρR * (SR - qR)
    if !isfinite(contact_denominator) || iszero(contact_denominator)
        return Rusanov_Flux(UL_eff, UR_eff, nx, ny, nz)
    end
    S_star = (pR - pL + ρL * qL * (SL - qL) - ρR * qR * (SR - qR)) /
             contact_denominator
    if !isfinite(S_star)
        return Rusanov_Flux(UL_eff, UR_eff, nx, ny, nz)
    elseif S_star >= 0
        FL = SVector{5, FT}(ρL*qL, ρL*uL*qL+pL*nx, ρL*vL*qL+pL*ny, ρL*wL*qL+pL*nz, (EL_eff+pL)*qL)
        star_denominator = SL - S_star
        pressure_denominator = ρL * (SL - qL)
        if iszero(star_denominator) || iszero(pressure_denominator)
            return Rusanov_Flux(UL_eff, UR_eff, nx, ny, nz)
        end
        factor = pressure_denominator / star_denominator
        Us = SVector{5, FT}(factor, factor*(uL+(S_star-qL)*nx), factor*(vL+(S_star-qL)*ny),
                           factor*(wL+(S_star-qL)*nz),
                           factor*(EL_eff*inv_ρL+(S_star-qL)*(S_star+pL/pressure_denominator)))
        flux = FL + SL * (Us - UL_eff)
        return all(isfinite, flux) ? flux : Rusanov_Flux(UL_eff, UR_eff, nx, ny, nz)
    else
        FR = SVector{5, FT}(ρR*qR, ρR*uR*qR+pR*nx, ρR*vR*qR+pR*ny, ρR*wR*qR+pR*nz, (ER_eff+pR)*qR)
        star_denominator = SR - S_star
        pressure_denominator = ρR * (SR - qR)
        if iszero(star_denominator) || iszero(pressure_denominator)
            return Rusanov_Flux(UL_eff, UR_eff, nx, ny, nz)
        end
        factor = pressure_denominator / star_denominator
        Us = SVector{5, FT}(factor, factor*(uR+(S_star-qR)*nx), factor*(vR+(S_star-qR)*ny),
                           factor*(wR+(S_star-qR)*nz),
                           factor*(ER_eff*inv_ρR+(S_star-qR)*(S_star+pR/pressure_denominator)))
        flux = FR + SR * (Us - UR_eff)
        return all(isfinite, flux) ? flux : Rusanov_Flux(UL_eff, UR_eff, nx, ny, nz)
    end
end

# ═════════════════════════════════════════════════════════════
# Inline helper: primitive → conservative (scalar, for single cell)
# ═════════════════════════════════════════════════════════════
@inline function prim2cons_scalar(Q_cell)::SVector{Ncons, FT}
    @static if equation_type == :MHD
        return mhd_primitive_to_conservative(
            SVector{10,FT}(
                Q_cell[1], Q_cell[2], Q_cell[3], Q_cell[4], Q_cell[5],
                Q_cell[6], Q_cell[7], Q_cell[8], Q_cell[9], Q_cell[10],
            ), FT(γ),
        )
    else
        return euler_primitive_to_conservative(
            SVector{5,FT}(Q_cell[1], Q_cell[2], Q_cell[3], Q_cell[4], Q_cell[5]),
            FT(γ),
        )
    end
end

# ═════════════════════════════════════════════════════════════
# Rusanov (Lax-Friedrichs) flux — most robust, no carbuncle
# F = 0.5*(FL + FR) - 0.5*smax*(UR - UL)
# where smax = max(|V·n| + c) over L and R
# ═════════════════════════════════════════════════════════════
@inline function Rusanov_Flux(UL, UR, nx, ny, nz, ch_glm=zero(FT))::SVector{Ncons, FT}
    @static if equation_type == :MHD
        return mhd_glm_rusanov_flux(
            SVector{9,FT}(UL), SVector{9,FT}(UR),
            FT(nx), FT(ny), FT(nz), FT(γ), FT(ch_glm),
        )
    else
        return euler_rusanov_flux(
            SVector{5,FT}(UL), SVector{5,FT}(UR),
            FT(nx), FT(ny), FT(nz), FT(γ),
        )
    end
end

# ═════════════════════════════════════════════════════════════
# 1st-order flux kernel
# ═════════════════════════════════════════════════════════════
# Each thread processes one face. UL = U[face_L], UR = U[face_R].
# Reads directly from conservative variables U (no Q→U conversion).
# Flux already includes × face_area.

function unstruct_flux_kernel!(F_faces, Q,
                                face_L, face_R,
                                face_nx, face_ny, face_nz, face_area,
                                nface, splitMethodID_::Int32, ch_glm::FT,
                                face_bc_id=nothing, face_bc_params=nothing)
    f = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if f > nface
        return
    end

    @inbounds L = face_L[f]
    @inbounds R = face_R[f]

    # Read primitive states and convert to conservative
    @static if equation_type == :MHD
        @inbounds UL = prim2cons_scalar(SVector{10,FT}(
            Q[L,1], Q[L,2], Q[L,3], Q[L,4], Q[L,5],
            Q[L,6], Q[L,7], Q[L,8], Q[L,9], Q[L,10],
        ))
        @inbounds UR = prim2cons_scalar(SVector{10,FT}(
            Q[R,1], Q[R,2], Q[R,3], Q[R,4], Q[R,5],
            Q[R,6], Q[R,7], Q[R,8], Q[R,9], Q[R,10],
        ))
    else
        @inbounds primitive_left = SVector{5,FT}(
            Q[L,1], Q[L,2], Q[L,3], Q[L,4], Q[L,5],
        )
        @inbounds primitive_right = SVector{5,FT}(
            Q[R,1], Q[R,2], Q[R,3], Q[R,4], Q[R,5],
        )
        if face_bc_id !== nothing
            @inbounds boundary_id = face_bc_id[f]
            if boundary_id != 0 && boundary_id != Int(BC_PERIODIC) &&
               boundary_id != Int(BC_INTERBLOCK)
                @inbounds primitive_right = unstruct_boundary_primitive(
                    primitive_left,boundary_id,face_bc_params,f,
                    face_nx[f],face_ny[f],face_nz[f],false)
            end
        end
        UL = prim2cons_scalar(primitive_left)
        UR = prim2cons_scalar(primitive_right)
    end

    # Normal
    @inbounds nx = face_nx[f]
    @inbounds ny = face_ny[f]
    @inbounds nz = face_nz[f]
    @inbounds area = face_area[f]

    # Call Riemann solver directly (1st order = pure upwind, no blending)
    # splitMethodID: 0=Rusanov (most robust), 1=HLLC, 2=SW, 3=VL, 4=Roe
    @static if equation_type == :MHD
        flux = Rusanov_Flux(UL, UR, nx, ny, nz, ch_glm)
    else
        flux = if splitMethodID_ == Int32(0)
            Rusanov_Flux(UL, UR, nx, ny, nz)
        elseif splitMethodID_ == Int32(1)
            HLLC_Flux_unstruct(UL, UR, nx, ny, nz)
        else
            SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
        end
    end

    # Store flux × area
    @inbounds for n in 1:Ncons
        F_faces[f, n] = flux[n] * area
    end
    return
end

# ═════════════════════════════════════════════════════════════
# 2nd-order MUSCL flux kernel
# ═════════════════════════════════════════════════════════════
# UL = Q[L] + 0.5 * psi_L * (grad[L] · Δr_L)
# UR = Q[R] + 0.5 * psi_R * (grad[R] · Δr_R)
# where Δr = face_center - cell_center

function unstruct_flux_muscl_kernel!(F_faces, Q, grad, limiter,
                                      face_L, face_R,
                                      face_nx, face_ny, face_nz, face_area,
                                      face_cx, face_cy, face_cz,
                                      cell_cx, cell_cy, cell_cz,
                                      nface, splitMethodID_::Int32,
                                      face_bc_id=nothing, face_bc_params=nothing)
    f = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if f > nface
        return
    end

    @inbounds L = face_L[f]
    @inbounds R = face_R[f]

    @inbounds nx = face_nx[f]
    @inbounds ny = face_ny[f]
    @inbounds nz = face_nz[f]
    @inbounds area = face_area[f]
    @inbounds fcx = face_cx[f]; @inbounds fcy = face_cy[f]; @inbounds fcz = face_cz[f]

    # Δr from cell center to face center
    dxL = fcx - cell_cx[L]; dyL = fcy - cell_cy[L]; dzL = fcz - cell_cz[L]
    dxR = fcx - cell_cx[R]; dyR = fcy - cell_cy[R]; dzR = fcz - cell_cz[R]

    # MUSCL reconstruction in primitive variable space (5 vars: ρ,u,v,w,p)
    # T is derived, not reconstructed
    @inbounds UL_prim = SVector{5, FT}(
        Q[L, 1] + limiter[L, 1] * (grad[L, 1, 1]*dxL + grad[L, 1, 2]*dyL + grad[L, 1, 3]*dzL),
        Q[L, 2] + limiter[L, 2] * (grad[L, 2, 1]*dxL + grad[L, 2, 2]*dyL + grad[L, 2, 3]*dzL),
        Q[L, 3] + limiter[L, 3] * (grad[L, 3, 1]*dxL + grad[L, 3, 2]*dyL + grad[L, 3, 3]*dzL),
        Q[L, 4] + limiter[L, 4] * (grad[L, 4, 1]*dxL + grad[L, 4, 2]*dyL + grad[L, 4, 3]*dzL),
        Q[L, 5] + limiter[L, 5] * (grad[L, 5, 1]*dxL + grad[L, 5, 2]*dyL + grad[L, 5, 3]*dzL)
    )
    if !all(isfinite, UL_prim)
        UL_prim = SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
    elseif !(UL_prim[1] > zero(FT) && UL_prim[1] >= density_floor &&
             UL_prim[5] > zero(FT) && UL_prim[5] >= pressure_floor)
        @inbounds UL_prim = SVector{5, FT}(Q[L, 1], Q[L, 2], Q[L, 3], Q[L, 4], Q[L, 5])
    end

    @inbounds UR_prim = SVector{5, FT}(
        Q[R, 1] + limiter[R, 1] * (grad[R, 1, 1]*dxR + grad[R, 1, 2]*dyR + grad[R, 1, 3]*dzR),
        Q[R, 2] + limiter[R, 2] * (grad[R, 2, 1]*dxR + grad[R, 2, 2]*dyR + grad[R, 2, 3]*dzR),
        Q[R, 3] + limiter[R, 3] * (grad[R, 3, 1]*dxR + grad[R, 3, 2]*dyR + grad[R, 3, 3]*dzR),
        Q[R, 4] + limiter[R, 4] * (grad[R, 4, 1]*dxR + grad[R, 4, 2]*dyR + grad[R, 4, 3]*dzR),
        Q[R, 5] + limiter[R, 5] * (grad[R, 5, 1]*dxR + grad[R, 5, 2]*dyR + grad[R, 5, 3]*dzR)
    )
    if !all(isfinite, UR_prim)
        UR_prim = SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
    elseif !(UR_prim[1] > zero(FT) && UR_prim[1] >= density_floor &&
             UR_prim[5] > zero(FT) && UR_prim[5] >= pressure_floor)
        @inbounds UR_prim = SVector{5, FT}(Q[R, 1], Q[R, 2], Q[R, 3], Q[R, 4], Q[R, 5])
    end

    if face_bc_id !== nothing
        @inbounds boundary_id = face_bc_id[f]
        if boundary_id != 0 && boundary_id != Int(BC_PERIODIC) &&
           boundary_id != Int(BC_INTERBLOCK)
            UR_prim = unstruct_boundary_primitive(
                UL_prim,boundary_id,face_bc_params,f,nx,ny,nz,false)
        end
    end

    UL = prim2cons_scalar(UL_prim)
    UR = prim2cons_scalar(UR_prim)

    flux = if splitMethodID_ == Int32(0)
        Rusanov_Flux(UL, UR, nx, ny, nz)
    elseif splitMethodID_ == Int32(1)
        HLLC_Flux_unstruct(UL, UR, nx, ny, nz)
    else
        SVector{5, FT}(ntuple(_ -> FT(NaN), Val(5)))
    end

    @inbounds for n in 1:Ncons
        F_faces[f, n] = flux[n] * area
    end
    return
end

@inline function _unstruct_reconstruct_primitive(
    Q,grad,limiter,cell,variable,dx,dy,dz,second_order,
)
    @inbounds value=Q[cell,variable]
    if second_order
        @inbounds value+=limiter[cell,variable]*(
            grad[cell,variable,1]*dx+grad[cell,variable,2]*dy+
            grad[cell,variable,3]*dz)
    end
    return value
end

function unstruct_mhd_flux_kernel!(
    F_faces,Q,grad,limiter,phi_faces,
    face_L,face_R,face_nx,face_ny,face_nz,face_area,
    face_cx,face_cy,face_cz,cell_cx,cell_cy,cell_cz,
    nface::Int,ch_glm::FT,second_order::Bool,use_ct::Bool,
    face_bc_id=nothing,
)
    face=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    face>nface && return
    @inbounds left=face_L[face]
    @inbounds right=face_R[face]
    @inbounds nx=face_nx[face];ny=face_ny[face];nz=face_nz[face]
    @inbounds area=face_area[face]
    @inbounds face_x=face_cx[face];face_y=face_cy[face];face_z=face_cz[face]
    @inbounds dx_left=face_x-cell_cx[left]
    @inbounds dy_left=face_y-cell_cy[left]
    @inbounds dz_left=face_z-cell_cz[left]
    @inbounds dx_right=face_x-cell_cx[right]
    @inbounds dy_right=face_y-cell_cy[right]
    @inbounds dz_right=face_z-cell_cz[right]

    density_left=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,1,dx_left,dy_left,dz_left,second_order)
    velocity_left_x=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,2,dx_left,dy_left,dz_left,second_order)
    velocity_left_y=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,3,dx_left,dy_left,dz_left,second_order)
    velocity_left_z=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,4,dx_left,dy_left,dz_left,second_order)
    pressure_left=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,5,dx_left,dy_left,dz_left,second_order)
    magnetic_left_x=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,7,dx_left,dy_left,dz_left,second_order)
    magnetic_left_y=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,8,dx_left,dy_left,dz_left,second_order)
    magnetic_left_z=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,9,dx_left,dy_left,dz_left,second_order)
    cleaning_left=_unstruct_reconstruct_primitive(
        Q,grad,limiter,left,10,dx_left,dy_left,dz_left,second_order)
    left_finite = isfinite(density_left) &&
        isfinite(velocity_left_x) && isfinite(velocity_left_y) && isfinite(velocity_left_z) &&
        isfinite(pressure_left) &&
        isfinite(magnetic_left_x) && isfinite(magnetic_left_y) && isfinite(magnetic_left_z) &&
        isfinite(cleaning_left)
    if !left_finite
        density_left = FT(NaN); velocity_left_x = FT(NaN); velocity_left_y = FT(NaN)
        velocity_left_z = FT(NaN); pressure_left = FT(NaN)
        magnetic_left_x = FT(NaN); magnetic_left_y = FT(NaN); magnetic_left_z = FT(NaN)
        cleaning_left = FT(NaN)
    elseif !(density_left > zero(FT) && density_left >= density_floor &&
             pressure_left > zero(FT) && pressure_left >= pressure_floor)
        @inbounds begin
            density_left=Q[left,1]; velocity_left_x=Q[left,2]; velocity_left_y=Q[left,3]
            velocity_left_z=Q[left,4]; pressure_left=Q[left,5]
            magnetic_left_x=Q[left,7]; magnetic_left_y=Q[left,8]; magnetic_left_z=Q[left,9]
            cleaning_left=Q[left,10]
        end
    end

    density_right=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,1,dx_right,dy_right,dz_right,second_order)
    velocity_right_x=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,2,dx_right,dy_right,dz_right,second_order)
    velocity_right_y=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,3,dx_right,dy_right,dz_right,second_order)
    velocity_right_z=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,4,dx_right,dy_right,dz_right,second_order)
    pressure_right=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,5,dx_right,dy_right,dz_right,second_order)
    magnetic_right_x=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,7,dx_right,dy_right,dz_right,second_order)
    magnetic_right_y=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,8,dx_right,dy_right,dz_right,second_order)
    magnetic_right_z=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,9,dx_right,dy_right,dz_right,second_order)
    cleaning_right=_unstruct_reconstruct_primitive(
        Q,grad,limiter,right,10,dx_right,dy_right,dz_right,second_order)
    right_finite = isfinite(density_right) &&
        isfinite(velocity_right_x) && isfinite(velocity_right_y) && isfinite(velocity_right_z) &&
        isfinite(pressure_right) &&
        isfinite(magnetic_right_x) && isfinite(magnetic_right_y) && isfinite(magnetic_right_z) &&
        isfinite(cleaning_right)
    if !right_finite
        density_right = FT(NaN); velocity_right_x = FT(NaN); velocity_right_y = FT(NaN)
        velocity_right_z = FT(NaN); pressure_right = FT(NaN)
        magnetic_right_x = FT(NaN); magnetic_right_y = FT(NaN); magnetic_right_z = FT(NaN)
        cleaning_right = FT(NaN)
    elseif !(density_right > zero(FT) && density_right >= density_floor &&
             pressure_right > zero(FT) && pressure_right >= pressure_floor)
        @inbounds begin
            density_right=Q[right,1]; velocity_right_x=Q[right,2]; velocity_right_y=Q[right,3]
            velocity_right_z=Q[right,4]; pressure_right=Q[right,5]
            magnetic_right_x=Q[right,7]; magnetic_right_y=Q[right,8]; magnetic_right_z=Q[right,9]
            cleaning_right=Q[right,10]
        end
    end

    if face_bc_id !== nothing
        @inbounds boundary_id = face_bc_id[face]
        if boundary_id != 0 && boundary_id != Int(BC_PERIODIC) &&
           boundary_id != Int(BC_INTERBLOCK)
            density_right = density_left
            velocity_right_x = velocity_left_x
            velocity_right_y = velocity_left_y
            velocity_right_z = velocity_left_z
            pressure_right = pressure_left
            magnetic_right_x = magnetic_left_x
            magnetic_right_y = magnetic_left_y
            magnetic_right_z = magnetic_left_z
            cleaning_right = cleaning_left
        end
    end

    if use_ct
        @inbounds face_normal_field=phi_faces[face]/area
        left_normal=magnetic_left_x*nx+magnetic_left_y*ny+magnetic_left_z*nz
        right_normal=magnetic_right_x*nx+magnetic_right_y*ny+magnetic_right_z*nz
        magnetic_left_x+=(face_normal_field-left_normal)*nx
        magnetic_left_y+=(face_normal_field-left_normal)*ny
        magnetic_left_z+=(face_normal_field-left_normal)*nz
        magnetic_right_x+=(face_normal_field-right_normal)*nx
        magnetic_right_y+=(face_normal_field-right_normal)*ny
        magnetic_right_z+=(face_normal_field-right_normal)*nz
        cleaning_left=zero(FT)
        cleaning_right=zero(FT)
    end
    primitive_left=SVector{10,FT}(
        density_left,velocity_left_x,velocity_left_y,velocity_left_z,pressure_left,
        pressure_left/(density_left*Rg),
        magnetic_left_x,magnetic_left_y,magnetic_left_z,cleaning_left)
    primitive_right=SVector{10,FT}(
        density_right,velocity_right_x,velocity_right_y,velocity_right_z,pressure_right,
        pressure_right/(density_right*Rg),
        magnetic_right_x,magnetic_right_y,magnetic_right_z,cleaning_right)
    conservative_left=mhd_primitive_to_conservative(primitive_left,FT(γ))
    conservative_right=mhd_primitive_to_conservative(primitive_right,FT(γ))
    flux=mhd_glm_rusanov_flux(
        conservative_left,conservative_right,nx,ny,nz,FT(γ),ch_glm)
    @inbounds for variable in 1:Ncons
        F_faces[face,variable]=flux[variable]*area
    end
    return
end

# ═════════════════════════════════════════════════════════════
# Wrapper: launch flux kernel
# ═════════════════════════════════════════════════════════════

"""Compute face fluxes for unstructured block. order=1 → 1st-order upwind, order=2 → MUSCL."""
function compute_unstruct_flux!(block::UnstructBlock, order::Int,
                                splitMethodID_::Int32, ch_glm::FT=zero(FT))
    return _compute_unstruct_face_flux_arrays!(block, block.Q, block.grad,
        block.reconstruction_limiter, block.F_faces, block.nface,
        order, splitMethodID_, ch_glm)
end

# Legacy callers provide the original CT owner; stage callers additionally
# provide its already borrowed fields. Resolve phi only after both original
# MHD guards, so unsupported Riemann selection retains the first failure.
function _compute_unstruct_face_flux_arrays!(geometry, primitive, gradient, limiter,
                                            flux, nface::Int, order::Int,
                                            splitMethodID_::Int32, ch_glm::FT;
                                            magnetic_fields=nothing)
    @static if equation_type == :MHD
        splitMethodID_ == Int32(0) || throw(ArgumentError(
            "unstructured GLM-MHD currently supports Rusanov flux only"))
        @static if ct_mode
            geometry.ct === nothing && error("unstructured CT has not been initialized")
            phi_faces=magnetic_fields === nothing ? geometry.ct.phi_faces :
                magnetic_fields.face_flux.values
        else
            phi_faces=geometry.face_area
        end
        @gpu_launch threads=geometry.nthreads_face blocks=geometry.nb_face unstruct_mhd_flux_kernel!(
            flux,primitive,gradient,limiter,phi_faces,
            geometry.face_L,geometry.face_R,
            geometry.face_nx,geometry.face_ny,geometry.face_nz,geometry.face_area,
            geometry.face_cx,geometry.face_cy,geometry.face_cz,
            geometry.cell_cx,geometry.cell_cy,geometry.cell_cz,
            nface,ch_glm,order==2,ct_mode,geometry.face_bc_id)
        return
    end
    (splitMethodID_ == Int32(0) || splitMethodID_ == Int32(1)) || throw(ArgumentError(
        "unstructured compressible flux supports splitMethodID 0 (Rusanov) or 1 (HLLC), got $(splitMethodID_)",
    ))
    if order == 1
        @gpu_launch threads=geometry.nthreads_face blocks=geometry.nb_face unstruct_flux_kernel!(
            flux, primitive,
            geometry.face_L, geometry.face_R,
            geometry.face_nx, geometry.face_ny, geometry.face_nz, geometry.face_area,
            nface, splitMethodID_, ch_glm,geometry.face_bc_id,geometry.face_bc_params)
    else
        @gpu_launch threads=geometry.nthreads_face blocks=geometry.nb_face unstruct_flux_muscl_kernel!(
            flux, primitive, gradient, limiter,
            geometry.face_L, geometry.face_R,
            geometry.face_nx, geometry.face_ny, geometry.face_nz, geometry.face_area,
            geometry.face_cx, geometry.face_cy, geometry.face_cz,
            geometry.cell_cx, geometry.cell_cy, geometry.cell_cz,
            nface, splitMethodID_,geometry.face_bc_id,geometry.face_bc_params)
    end
    return
end
