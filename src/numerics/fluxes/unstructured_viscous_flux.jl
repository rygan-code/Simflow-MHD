# Viscous face fluxes for the unstructured compressible Navier-Stokes backend.

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end

if !@isdefined(viscous)
    const viscous = false
end
if !@isdefined(resistive)
    const resistive = false
end
if !@isdefined(η_mhd)
    const η_mhd = zero(FT)
end

@inline function unstruct_viscosity(temperature::FT)
    if !(isfinite(temperature) && temperature > zero(FT))
        return FT(NaN)
    end
    return C_s * temperature * sqrt(temperature) /
        (temperature + T_s)
end

function unstruct_resistive_flux_kernel!(
    Fv_faces,Q,grad,face_L,face_R,face_bc_id,
    face_nx,face_ny,face_nz,face_area,cell_cx,cell_cy,cell_cz,
    nface::Int,resistivity::FT,
)
    face=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    face>nface && return
    @inbounds left=face_L[face]
    @inbounds right=face_R[face]
    @inbounds use_right = face_bc_id[face] == 0 || face_bc_id[face] == Int(BC_PERIODIC) ||
                          face_bc_id[face] == Int(BC_INTERBLOCK)
    @inbounds begin
        dx=cell_cx[right]-cell_cx[left]
        dy=cell_cy[right]-cell_cy[left]
        dz=cell_cz[right]-cell_cz[left]
        dBxdx,dBxdy,dBxdz=corrected_face_gradient(
            grad[left,7,1],grad[left,7,2],grad[left,7,3],
            grad[right,7,1],grad[right,7,2],grad[right,7,3],
            Q[left,7],Q[right,7],dx,dy,dz,use_right)
        dBydx,dBydy,dBydz=corrected_face_gradient(
            grad[left,8,1],grad[left,8,2],grad[left,8,3],
            grad[right,8,1],grad[right,8,2],grad[right,8,3],
            Q[left,8],Q[right,8],dx,dy,dz,use_right)
        dBzdx,dBzdy,dBzdz=corrected_face_gradient(
            grad[left,9,1],grad[left,9,2],grad[left,9,3],
            grad[right,9,1],grad[right,9,2],grad[right,9,3],
            Q[left,9],Q[right,9],dx,dy,dz,use_right)
        current_x=dBzdy-dBydz
        current_y=dBxdz-dBzdx
        current_z=dBydx-dBxdy
        nx=face_nx[face];ny=face_ny[face];nz=face_nz[face]
        diffusive_bx=resistivity*(current_y*nz-current_z*ny)
        diffusive_by=resistivity*(current_z*nx-current_x*nz)
        diffusive_bz=resistivity*(current_x*ny-current_y*nx)
        magnetic_x=FT(0.5)*(Q[left,7]+Q[right,7])
        magnetic_y=FT(0.5)*(Q[left,8]+Q[right,8])
        magnetic_z=FT(0.5)*(Q[left,9]+Q[right,9])
        area=face_area[face]
        Fv_faces[face,5]+=INV_MU0_SI*(
            diffusive_bx*magnetic_x+diffusive_by*magnetic_y+
            diffusive_bz*magnetic_z)*area
        Fv_faces[face,6]=diffusive_bx*area
        Fv_faces[face,7]=diffusive_by*area
        Fv_faces[face,8]=diffusive_bz*area
        Fv_faces[face,9]=zero(FT)
    end
    return
end

@inline function corrected_face_gradient(
    grad_l_x, grad_l_y, grad_l_z,
    grad_r_x, grad_r_y, grad_r_z,
    value_l, value_r, dx, dy, dz, use_right_gradient,
)
    weight_r = use_right_gradient ? FT(0.5) : zero(FT)
    weight_l = one(FT) - weight_r
    gx = weight_l*grad_l_x + weight_r*grad_r_x
    gy = weight_l*grad_l_y + weight_r*grad_r_y
    gz = weight_l*grad_l_z + weight_r*grad_r_z

    distance_scale = max(abs(dx),abs(dy),abs(dz))
    if distance_scale > zero(FT)
        scaled_x = dx/distance_scale
        scaled_y = dy/distance_scale
        scaled_z = dz/distance_scale
        inverse_scaled_distance = inv(sqrt(scaled_x^2 + scaled_y^2 + scaled_z^2))
        ex = scaled_x*inverse_scaled_distance
        ey = scaled_y*inverse_scaled_distance
        ez = scaled_z*inverse_scaled_distance
        projected_gradient = gx*ex + gy*ey + gz*ez
        two_point_gradient = ((value_r - value_l)/distance_scale)*inverse_scaled_distance
        correction = two_point_gradient - projected_gradient
        gx += correction*ex
        gy += correction*ey
        gz += correction*ez
    end
    return gx, gy, gz
end

function unstruct_viscous_flux_kernel!(
    Fv_faces, Q, grad,
    face_L, face_R, face_bc_id,
    face_nx, face_ny, face_nz, face_area,
    cell_cx, cell_cy, cell_cz,
    nface::Int,
    face_bc_params=nothing,
)
    face = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    face > nface && return

    @inbounds left = face_L[face]
    @inbounds right = face_R[face]
    @inbounds bc_id = face_bc_id[face]
    use_right_gradient = bc_id == 0 || bc_id == Int(BC_PERIODIC) || bc_id == Int(BC_INTERBLOCK)
    bcp_tw = @static if @isdefined(BCP_TW)
        BCP_TW
    else
        1
    end
    tw_face = if face_bc_params !== nothing && size(face_bc_params, 2) >= bcp_tw
        @inbounds tw_p = face_bc_params[face, bcp_tw]
        tw_p > zero(FT) ? tw_p : Tw
    else
        Tw
    end
    no_slip_wall = bc_id == Int(BC_ISOTHERMAL_WALL) || bc_id == Int(BC_ADIABATIC_WALL)
    isothermal_wall = bc_id == Int(BC_ISOTHERMAL_WALL) && tw_face > zero(FT)
    zero_heat_flux = bc_id == Int(BC_ADIABATIC_WALL) ||
        bc_id == Int(BC_SYMMETRY) || bc_id == Int(BC_SLIP_WALL)

    @inbounds dx = cell_cx[right] - cell_cx[left]
    @inbounds dy = cell_cy[right] - cell_cy[left]
    @inbounds dz = cell_cz[right] - cell_cz[left]

    @inbounds dudx, dudy, dudz = corrected_face_gradient(
        grad[left,2,1], grad[left,2,2], grad[left,2,3],
        grad[right,2,1], grad[right,2,2], grad[right,2,3],
        Q[left,2], Q[right,2], dx, dy, dz, use_right_gradient,
    )
    @inbounds dvdx, dvdy, dvdz = corrected_face_gradient(
        grad[left,3,1], grad[left,3,2], grad[left,3,3],
        grad[right,3,1], grad[right,3,2], grad[right,3,3],
        Q[left,3], Q[right,3], dx, dy, dz, use_right_gradient,
    )
    @inbounds dwdx, dwdy, dwdz = corrected_face_gradient(
        grad[left,4,1], grad[left,4,2], grad[left,4,3],
        grad[right,4,1], grad[right,4,2], grad[right,4,3],
        Q[left,4], Q[right,4], dx, dy, dz, use_right_gradient,
    )
    @inbounds temp_right = isothermal_wall ? (FT(2)*tw_face - Q[left,6]) : Q[right,6]
    @inbounds dTdx, dTdy, dTdz = corrected_face_gradient(
        grad[left,6,1], grad[left,6,2], grad[left,6,3],
        grad[right,6,1], grad[right,6,2], grad[right,6,3],
        Q[left,6], temp_right, dx, dy, dz, use_right_gradient,
    )

    @inbounds temperature = isothermal_wall ? tw_face : FT(0.5)*(Q[left,6] + Q[right,6])
    dynamic_viscosity = unstruct_viscosity(temperature)
    thermal_conductivity = dynamic_viscosity*Cp/Pr
    divergence_velocity = dudx + dvdy + dwdz

    tau_xx = dynamic_viscosity*(FT(2)*dudx - FT(2)/FT(3)*divergence_velocity)
    tau_yy = dynamic_viscosity*(FT(2)*dvdy - FT(2)/FT(3)*divergence_velocity)
    tau_zz = dynamic_viscosity*(FT(2)*dwdz - FT(2)/FT(3)*divergence_velocity)
    tau_xy = dynamic_viscosity*(dudy + dvdx)
    tau_xz = dynamic_viscosity*(dudz + dwdx)
    tau_yz = dynamic_viscosity*(dvdz + dwdy)

    @inbounds nx = face_nx[face]
    @inbounds ny = face_ny[face]
    @inbounds nz = face_nz[face]
    @inbounds area = face_area[face]
    viscous_momentum_x = tau_xx*nx + tau_xy*ny + tau_xz*nz
    viscous_momentum_y = tau_xy*nx + tau_yy*ny + tau_yz*nz
    viscous_momentum_z = tau_xz*nx + tau_yz*ny + tau_zz*nz

    @inbounds velocity_x = no_slip_wall ? zero(FT) : FT(0.5)*(Q[left,2] + Q[right,2])
    @inbounds velocity_y = no_slip_wall ? zero(FT) : FT(0.5)*(Q[left,3] + Q[right,3])
    @inbounds velocity_z = no_slip_wall ? zero(FT) : FT(0.5)*(Q[left,4] + Q[right,4])
    heat_flux_normal = @static if equation_type == :MHD && @isdefined(isothermal_mhd) && isothermal_mhd
        zero(FT)
    else
        zero_heat_flux ? zero(FT) : -thermal_conductivity*(dTdx*nx + dTdy*ny + dTdz*nz)
    end
    viscous_energy = viscous_momentum_x*velocity_x +
        viscous_momentum_y*velocity_y + viscous_momentum_z*velocity_z -
        heat_flux_normal

    @inbounds Fv_faces[face,1] = zero(FT)
    @inbounds Fv_faces[face,2] = viscous_momentum_x*area
    @inbounds Fv_faces[face,3] = viscous_momentum_y*area
    @inbounds Fv_faces[face,4] = viscous_momentum_z*area
    @inbounds Fv_faces[face,5] = viscous_energy*area
    @inbounds for variable in 6:Ncons
        Fv_faces[face,variable] = zero(FT)
    end
    return
end

function compute_unstruct_viscous_flux!(block::UnstructBlock)
    return _compute_unstruct_dissipative_flux_arrays!(block, block.Q, block.grad,
        block.Fv_faces, block.nface)
end

function _compute_unstruct_dissipative_flux_arrays!(geometry, primitive, gradient,
                                                  flux, nface::Int)
    @static if !viscous && equation_type == :MHD && resistive
        fill!(flux, zero(FT))
    end
    @static if viscous
        wall_params = hasproperty(geometry, :face_bc_params) ? geometry.face_bc_params : nothing
        @gpu_launch threads=geometry.nthreads_face blocks=geometry.nb_face unstruct_viscous_flux_kernel!(
            flux, primitive, gradient,
            geometry.face_L, geometry.face_R, geometry.face_bc_id,
            geometry.face_nx, geometry.face_ny, geometry.face_nz, geometry.face_area,
            geometry.cell_cx, geometry.cell_cy, geometry.cell_cz,
            nface, wall_params,
        )
    end
    @static if equation_type == :MHD && resistive
        @gpu_launch threads=geometry.nthreads_face blocks=geometry.nb_face unstruct_resistive_flux_kernel!(
            flux,primitive,gradient,
            geometry.face_L,geometry.face_R,geometry.face_bc_id,
            geometry.face_nx,geometry.face_ny,geometry.face_nz,geometry.face_area,
            geometry.cell_cx,geometry.cell_cy,geometry.cell_cz,
            nface,FT(η_mhd))
    end
    return
end
