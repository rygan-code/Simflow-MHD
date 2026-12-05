# =============================================================================
# Unified BC helper — supports all 3 directions
# dir: 1=ξ, 2=η, 3=ζ   side: 0=lo, 1=hi
# =============================================================================
function _apply_bc!(Q, U, i, j, k, bc_type, dir, side,
                    n_x, n_y, n_z, Area, Vol, dt_bc, x, y, z,
                    nxp, nyp, nzp, bcp, tt, dsrfg_params,
                    external_field_cache, clamp_opposite::Bool=false)

    bc_type = _structured_boundary_value(bc_type)
    if bc_type == Int32(BC_INTERBLOCK) || bc_type == Int32(BC_PERIODIC)
        return
    end
    farfield_outflow = false

    # ── Helper indices: boundary cell and mirror interior cell ──
    # idx_bnd: boundary cell index (first interior cell)
    # idx_int: mirror interior cell for ghost reflection
    if dir == Int32(1) # ξ
        if side == Int32(0)
            idx_bnd = NG + 1
            idx_int = 2*NG + 1 - i
        else
            idx_bnd = nxp + NG
            idx_int = 2*(nxp+NG) + 1 - i
        end
    elseif dir == Int32(2) # η
        if side == Int32(0)
            idx_bnd = NG + 1
            idx_int = 2*NG + 1 - j
        else
            idx_bnd = nyp + NG
            idx_int = 2*(nyp+NG) + 1 - j
        end
    else # ζ
        if side == Int32(0)
            idx_bnd = NG + 1
            idx_int = 2*NG + 1 - k
        else
            idx_bnd = nzp + NG
            idx_int = 2*(nzp+NG) + 1 - k
        end
    end

    if clamp_opposite
        if dir == Int32(1)
            idx_int = clamp(idx_int, NG + 1, nxp + NG)
        elseif dir == Int32(2)
            idx_int = clamp(idx_int, NG + 1, nyp + NG)
        else
            idx_int = clamp(idx_int, NG + 1, nzp + NG)
        end
    end

    # idx_wall: face node index for normals (1-based, node-indexed)
    if dir == Int32(1)
        idx_wall = side == Int32(0) ? (1 + NG) : (nxp + NG + 1)
    elseif dir == Int32(2)
        idx_wall = side == Int32(0) ? (1 + NG) : (nyp + NG + 1)
    else
        idx_wall = side == Int32(0) ? (1 + NG) : (nzp + NG + 1)
    end

    # ── Macros: read Q/U from boundary cell or mirror cell by direction ──
    # _Q_bnd(n): Q at boundary cell
    # _Q_int(n): Q at mirror interior cell
    # _U_bnd(n): U at boundary cell
    # _U_int(n): U at mirror interior cell

    # ── Magnetic-nozzle external field boundary ──
    if bc_type == Int32(BC_MHD_EXTERNAL_FIELD)
        # The fluid sees a no-slip outer boundary. The MHD extension below
        # replaces the ghost magnetic field with the prescribed coil field.
        if dir == Int32(1)
            @inbounds begin
                rho=Q[idx_int,j,k,1]; u=-Q[idx_int,j,k,2]; v=-Q[idx_int,j,k,3]; w=-Q[idx_int,j,k,4]
                p=Q[idx_int,j,k,5]; T=Q[idx_int,j,k,6]
                Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=rho; U[i,j,k,2]=rho*u; U[i,j,k,3]=rho*v; U[i,j,k,4]=rho*w
                U[i,j,k,5]=boundary_split_energy_density(rho,u,v,w,p, Q, i, j, k)
            end
        elseif dir == Int32(2)
            @inbounds begin
                rho=Q[i,idx_int,k,1]; u=-Q[i,idx_int,k,2]; v=-Q[i,idx_int,k,3]; w=-Q[i,idx_int,k,4]
                p=Q[i,idx_int,k,5]; T=Q[i,idx_int,k,6]
                Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=rho; U[i,j,k,2]=rho*u; U[i,j,k,3]=rho*v; U[i,j,k,4]=rho*w
                U[i,j,k,5]=boundary_split_energy_density(rho,u,v,w,p, Q, i, j, k)
            end
        else
            @inbounds begin
                rho=Q[i,j,idx_int,1]; u=-Q[i,j,idx_int,2]; v=-Q[i,j,idx_int,3]; w=-Q[i,j,idx_int,4]
                p=Q[i,j,idx_int,5]; T=Q[i,j,idx_int,6]
                Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=rho; U[i,j,k,2]=rho*u; U[i,j,k,3]=rho*v; U[i,j,k,4]=rho*w
                U[i,j,k,5]=boundary_split_energy_density(rho,u,v,w,p, Q, i, j, k)
            end
        end

    # ── Magnetic-nozzle reservoir inlet ──
    elseif bc_type == Int32(BC_MHD_AXIS_INLET_DIELECTRIC)
        # One axial face carrying the paper's two distinct patches:
        #   r <= RB  -> fixed-state jet inflow (rho, T, axial u = V0, v=w=0)
        #   r >  RB  -> slip (dielectric) wall (reflect normal velocity,
        #               zero-gradient p,T); B handled by the CT split-field
        #               path (fixed background + preserved perturbation).
        # The radial coordinate is indexed by the η cell (y,z depend only on
        # j,k here), so the face radius is read from the current ghost cell.
        center = structured_cell_center_coordinates(x, y, z, i, j, k)
        r_face = hypot(center[2], center[3])
        if r_face <= bcp[BCP_MN_RIN]
            rho = bcp[BCP_MN_RHO0]; T = bcp[BCP_MN_T0]; p = rho * Rg * T
            u = bcp[BCP_MN_V0]
            @inbounds begin
                Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=zero(FT); Q[i,j,k,4]=zero(FT)
                Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=rho; U[i,j,k,2]=rho*u; U[i,j,k,3]=zero(FT); U[i,j,k,4]=zero(FT)
                U[i,j,k,5]=boundary_split_energy_density(rho,u,zero(FT),zero(FT),p, Q, i, j, k)
            end
        else
            # The conventional `slip` interpretation is an impermeable wall
            # and reflects the normal velocity.  The paper also prints
            # dU/dn=0; retain that distinct literal interpretation as an
            # explicit A/B mode because it is compatible with a uniform
            # streamwise initial state but no longer represents a wall.
            if dir == Int32(1)
                @static if AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY
                    @inbounds begin
                        for n in 1:Nboundary_prim
                            Q[i,j,k,n]=Q[idx_int,j,k,n]
                        end
                        for n in 1:Ncell_cons
                            U[i,j,k,n]=U[idx_int,j,k,n]
                        end
                    end
                else
                    @inbounds begin
                        nx=n_x[idx_wall,j,k]; ny=n_y[idx_wall,j,k]; nz=n_z[idx_wall,j,k]
                        ρ=Q[idx_int,j,k,1]; u=Q[idx_int,j,k,2]; v=Q[idx_int,j,k,3]
                        w=Q[idx_int,j,k,4]; p=Q[idx_int,j,k,5]; T=Q[idx_int,j,k,6]
                        vn=u*nx+v*ny+w*nz
                        u_g=u-FT(2.0)*vn*nx; v_g=v-FT(2.0)*vn*ny; w_g=w-FT(2.0)*vn*nz
                        Q[i,j,k,1]=ρ; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                        ρa=U[idx_int,j,k,1]; mx=U[idx_int,j,k,2]
                        my=U[idx_int,j,k,3]; mz=U[idx_int,j,k,4]
                        mn=mx*nx+my*ny+mz*nz
                        U[i,j,k,1]=ρa
                        U[i,j,k,2]=mx-FT(2.0)*mn*nx
                        U[i,j,k,3]=my-FT(2.0)*mn*ny
                        U[i,j,k,4]=mz-FT(2.0)*mn*nz
                        # U is a finite-volume carrier in POINT6 mode.  Reflect
                        # its cell averages independently of the point primitive
                        # cache; the CT physical-energy pass closes U5 after the
                        # final ghost magnetic field is available.
                        U[i,j,k,5]=U[idx_int,j,k,5]
                    end
                end
            elseif dir == Int32(2)
                @static if AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY
                    @inbounds begin
                        for n in 1:Nboundary_prim
                            Q[i,j,k,n]=Q[i,idx_int,k,n]
                        end
                        for n in 1:Ncell_cons
                            U[i,j,k,n]=U[i,idx_int,k,n]
                        end
                    end
                else
                    @inbounds begin
                        nx=n_x[i,idx_wall,k]; ny=n_y[i,idx_wall,k]; nz=n_z[i,idx_wall,k]
                        ρ=Q[i,idx_int,k,1]; u=Q[i,idx_int,k,2]; v=Q[i,idx_int,k,3]
                        w=Q[i,idx_int,k,4]; p=Q[i,idx_int,k,5]; T=Q[i,idx_int,k,6]
                        vn=u*nx+v*ny+w*nz
                        u_g=u-FT(2.0)*vn*nx; v_g=v-FT(2.0)*vn*ny; w_g=w-FT(2.0)*vn*nz
                        Q[i,j,k,1]=ρ; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                        ρa=U[i,idx_int,k,1]; mx=U[i,idx_int,k,2]
                        my=U[i,idx_int,k,3]; mz=U[i,idx_int,k,4]
                        mn=mx*nx+my*ny+mz*nz
                        U[i,j,k,1]=ρa
                        U[i,j,k,2]=mx-FT(2.0)*mn*nx
                        U[i,j,k,3]=my-FT(2.0)*mn*ny
                        U[i,j,k,4]=mz-FT(2.0)*mn*nz
                        U[i,j,k,5]=U[i,idx_int,k,5]
                    end
                end
            else
                @static if AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY
                    @inbounds begin
                        for n in 1:Nboundary_prim
                            Q[i,j,k,n]=Q[i,j,idx_int,n]
                        end
                        for n in 1:Ncell_cons
                            U[i,j,k,n]=U[i,j,idx_int,n]
                        end
                    end
                else
                    @inbounds begin
                        nx=n_x[i,j,idx_wall]; ny=n_y[i,j,idx_wall]; nz=n_z[i,j,idx_wall]
                        ρ=Q[i,j,idx_int,1]; u=Q[i,j,idx_int,2]; v=Q[i,j,idx_int,3]
                        w=Q[i,j,idx_int,4]; p=Q[i,j,idx_int,5]; T=Q[i,j,idx_int,6]
                        vn=u*nx+v*ny+w*nz
                        u_g=u-FT(2.0)*vn*nx; v_g=v-FT(2.0)*vn*ny; w_g=w-FT(2.0)*vn*nz
                        Q[i,j,k,1]=ρ; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                        ρa=U[i,j,idx_int,1]; mx=U[i,j,idx_int,2]
                        my=U[i,j,idx_int,3]; mz=U[i,j,idx_int,4]
                        mn=mx*nx+my*ny+mz*nz
                        U[i,j,k,1]=ρa
                        U[i,j,k,2]=mx-FT(2.0)*mn*nx
                        U[i,j,k,3]=my-FT(2.0)*mn*ny
                        U[i,j,k,4]=mz-FT(2.0)*mn*nz
                        U[i,j,k,5]=U[i,j,idx_int,5]
                    end
                end
            end
        end

    # ── Magnetic-nozzle reservoir inlet ──
    elseif bc_type == Int32(BC_MHD_PROFILED_INFLOW)
        @inbounds begin
            rho0 = bcp[BCP_MN_RHO0]
            T = bcp[BCP_MN_T0]
            a = bcp[BCP_MN_RB]
            kappa = bcp[BCP_MN_KAPPA]
            if !(isfinite(rho0) && rho0 > zero(FT) &&
                 isfinite(T) && T > zero(FT) &&
                 isfinite(a) && a > zero(FT) &&
                 isfinite(kappa))
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
                radius = sheth_magnetic_nozzle_inlet_cell_radius(
                    x, y, z, i, j, k,
                )
                # Sheth et al.: sech^2[kappa^2 (r/a)^2], with characteristic
                # injection radius a/kappa.
                profile = sheth_magnetic_nozzle_inlet_profile(radius, a, kappa)
                rho = rho0 * (one(FT) + FT(20.0)*profile)
                p = rho * Rg * T
                c_s = sqrt(isothermal_mhd ? Rg * T : γ * Rg * T)
                u = bcp[BCP_MN_V0] * c_s * profile
                v = zero(FT); w = zero(FT)
                Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=rho; U[i,j,k,2]=rho*u; U[i,j,k,3]=zero(FT); U[i,j,k,4]=zero(FT)
                U[i,j,k,5]=boundary_split_energy_density(rho, u, v, w, p, Q, i, j, k)
            end
        end

    elseif bc_type == Int32(BC_MHD_RESERVOIR_INFLOW)
        @inbounds begin
            rho=bcp[BCP_MN_RHO0]; T=bcp[BCP_MN_T0]; p=rho*Rg*T
            if dir == Int32(1)
                u=Q[idx_bnd,j,k,2]; v=Q[idx_bnd,j,k,3]; w=Q[idx_bnd,j,k,4]
            elseif dir == Int32(2)
                u=Q[i,idx_bnd,k,2]; v=Q[i,idx_bnd,k,3]; w=Q[i,idx_bnd,k,4]
            else
                u=Q[i,j,idx_bnd,2]; v=Q[i,j,idx_bnd,3]; w=Q[i,j,idx_bnd,4]
            end
            Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
            U[i,j,k,1]=rho; U[i,j,k,2]=rho*u; U[i,j,k,3]=rho*v; U[i,j,k,4]=rho*w
            U[i,j,k,5]=boundary_split_energy_density(rho,u,v,w,p, Q, i, j, k)
        end

    # ── Isothermal Wall / Differential Rotation Wall ──
    elseif bc_type == Int32(BC_MHD_FIXED_EXTERNAL_FIELD)
        @inbounds begin
            rho=bcp[BCP_MN_RHO0]; T=bcp[BCP_MN_T0]; p=rho*Rg*T
            u=zero(FT); v=zero(FT); w=zero(FT)
            Q[i,j,k,1]=rho; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
            U[i,j,k,1]=rho; U[i,j,k,2]=zero(FT); U[i,j,k,3]=zero(FT); U[i,j,k,4]=zero(FT)
            U[i,j,k,5]=boundary_split_energy_density(rho, u, v, w, p, Q, i, j, k)
        end

    elseif bc_type == Int32(BC_MHD_OUTFLOW_EXTERNAL_FIELD)
        if dir == Int32(1)
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[idx_bnd,j,k,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[idx_bnd,j,k,n]; end
        elseif dir == Int32(2)
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[i,idx_bnd,k,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[i,idx_bnd,k,n]; end
        else
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[i,j,idx_bnd,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[i,j,idx_bnd,n]; end
        end

    elseif bc_type == Int32(BC_ISOTHERMAL_WALL) || bc_type == Int32(BC_MHD_INSULATING_WALL) || bc_type == Int32(BC_DIFFROT_WALL)
        Tw_val = bcp[1]  # BCP_TW
        if Tw_val <= zero(FT); Tw_val = Tw; end
        wall_pert_enabled = @isdefined(wall_perturbation) && wall_perturbation
        if bc_type == Int32(BC_DIFFROT_WALL) || wall_pert_enabled
            face_i = Int32(dir == Int32(1) ? idx_wall : i)
            face_j = Int32(dir == Int32(2) ? idx_wall : j)
            face_k = Int32(dir == Int32(3) ? idx_wall : k)
            x_face = boundary_face_center_coordinate(x, face_i, face_j, face_k, dir)
            y_face = boundary_face_center_coordinate(y, face_i, face_j, face_k, dir)
            z_face = boundary_face_center_coordinate(z, face_i, face_j, face_k, dir)
        else
            x_face = zero(FT); y_face = zero(FT); z_face = zero(FT)
        end
        if bc_type == Int32(BC_DIFFROT_WALL)
            Omega_w = get_wall_rotation(x_face)
            u_rot = zero(FT); v_rot = -Omega_w*z_face; w_rot = Omega_w*y_face
        else
            u_rot = zero(FT); v_rot = zero(FT); w_rot = zero(FT)
        end
        u_turb, v_turb, w_turb = _wall_perturbation(x_face, y_face, z_face, tt)
        @inbounds begin
            ii_w = Int32(dir == Int32(1) ? idx_int : i)
            jj_w = Int32(dir == Int32(2) ? idx_int : j)
            kk_w = Int32(dir == Int32(3) ? idx_int : k)
            u = -Q[ii_w, jj_w, kk_w, 2] + FT(2.0)*(u_turb + u_rot)
            v = -Q[ii_w, jj_w, kk_w, 3] + FT(2.0)*(v_turb + v_rot)
            w = -Q[ii_w, jj_w, kk_w, 4] + FT(2.0)*(w_turb + w_rot)
            p = Q[ii_w, jj_w, kk_w, 5]
            T_int = Q[ii_w, jj_w, kk_w, 6]
            @static if @isdefined(isothermal_mhd) && isothermal_mhd
                T = isothermal_temperature
            else
                T = (isfinite(Tw_val) && Tw_val > zero(FT)) ?
                    max(FT(2.0)*Tw_val - T_int, FT(0.1)*Tw_val) :
                    T_int
            end
            if !(isfinite(p) && p > zero(FT) && isfinite(T) && T > zero(FT) &&
                 isfinite(u) && isfinite(v) && isfinite(w))
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
                ρ = p/(Rg*T)
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=ρ; U[i,j,k,2]=ρ*u; U[i,j,k,3]=ρ*v; U[i,j,k,4]=ρ*w
                U[i,j,k,5]=boundary_split_energy_density(ρ,u,v,w,p, Q, i, j, k)
            end
        end

    # ── Adiabatic Wall ──
    elseif bc_type == Int32(BC_ADIABATIC_WALL) || bc_type == Int32(BC_MHD_WALL)
        if dir == Int32(1)
            @inbounds begin
                u = -Q[idx_int, j, k, 2]; v = -Q[idx_int, j, k, 3]; w = -Q[idx_int, j, k, 4]
                T = Q[idx_int, j, k, 6]; p = Q[idx_int, j, k, 5]; ρ = p/(Rg*T)
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=ρ; U[i,j,k,2]=ρ*u; U[i,j,k,3]=ρ*v; U[i,j,k,4]=ρ*w
                U[i,j,k,5]=boundary_split_energy_density(ρ,u,v,w,p, Q, i, j, k)
            end
        elseif dir == Int32(2)
            @inbounds begin
                u = -Q[i, idx_int, k, 2]; v = -Q[i, idx_int, k, 3]; w = -Q[i, idx_int, k, 4]
                T = Q[i, idx_int, k, 6]; p = Q[i, idx_int, k, 5]; ρ = p/(Rg*T)
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=ρ; U[i,j,k,2]=ρ*u; U[i,j,k,3]=ρ*v; U[i,j,k,4]=ρ*w
                U[i,j,k,5]=boundary_split_energy_density(ρ,u,v,w,p, Q, i, j, k)
            end
        else
            @inbounds begin
                u = -Q[i, j, idx_int, 2]; v = -Q[i, j, idx_int, 3]; w = -Q[i, j, idx_int, 4]
                T = Q[i, j, idx_int, 6]; p = Q[i, j, idx_int, 5]; ρ = p/(Rg*T)
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                U[i,j,k,1]=ρ; U[i,j,k,2]=ρ*u; U[i,j,k,3]=ρ*v; U[i,j,k,4]=ρ*w
                U[i,j,k,5]=boundary_split_energy_density(ρ,u,v,w,p, Q, i, j, k)
            end
        end

    # ── Slip Wall / Symmetry — reflect normal velocity using face normals ──
    elseif bc_type == Int32(BC_SLIP_WALL) || bc_type == Int32(BC_SYMMETRY)
        if dir == Int32(1)
            @inbounds begin
                nx = n_x[idx_wall, j, k]; ny = n_y[idx_wall, j, k]; nz = n_z[idx_wall, j, k]
                ρ = Q[idx_int, j, k, 1]; u = Q[idx_int, j, k, 2]; v = Q[idx_int, j, k, 3]
                w = Q[idx_int, j, k, 4]; p = Q[idx_int, j, k, 5]; T = Q[idx_int, j, k, 6]
                vn = u*nx + v*ny + w*nz
                u_g = u - FT(2.0)*vn*nx; v_g = v - FT(2.0)*vn*ny; w_g = w - FT(2.0)*vn*nz
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                ρa=U[idx_int,j,k,1]; mx=U[idx_int,j,k,2]
                my=U[idx_int,j,k,3]; mz=U[idx_int,j,k,4]
                mn=mx*nx+my*ny+mz*nz
                U[i,j,k,1]=ρa
                U[i,j,k,2]=mx-FT(2.0)*mn*nx
                U[i,j,k,3]=my-FT(2.0)*mn*ny
                U[i,j,k,4]=mz-FT(2.0)*mn*nz
                U[i,j,k,5]=U[idx_int,j,k,5]
            end
        elseif dir == Int32(2)
            @inbounds begin
                nx = n_x[i, idx_wall, k]; ny = n_y[i, idx_wall, k]; nz = n_z[i, idx_wall, k]
                ρ = Q[i, idx_int, k, 1]; u = Q[i, idx_int, k, 2]; v = Q[i, idx_int, k, 3]
                w = Q[i, idx_int, k, 4]; p = Q[i, idx_int, k, 5]; T = Q[i, idx_int, k, 6]
                vn = u*nx + v*ny + w*nz
                u_g = u - FT(2.0)*vn*nx; v_g = v - FT(2.0)*vn*ny; w_g = w - FT(2.0)*vn*nz
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                ρa=U[i,idx_int,k,1]; mx=U[i,idx_int,k,2]
                my=U[i,idx_int,k,3]; mz=U[i,idx_int,k,4]
                mn=mx*nx+my*ny+mz*nz
                U[i,j,k,1]=ρa
                U[i,j,k,2]=mx-FT(2.0)*mn*nx
                U[i,j,k,3]=my-FT(2.0)*mn*ny
                U[i,j,k,4]=mz-FT(2.0)*mn*nz
                U[i,j,k,5]=U[i,idx_int,k,5]
            end
        else
            @inbounds begin
                nx = n_x[i, j, idx_wall]; ny = n_y[i, j, idx_wall]; nz = n_z[i, j, idx_wall]
                ρ = Q[i, j, idx_int, 1]; u = Q[i, j, idx_int, 2]; v = Q[i, j, idx_int, 3]
                w = Q[i, j, idx_int, 4]; p = Q[i, j, idx_int, 5]; T = Q[i, j, idx_int, 6]
                vn = u*nx + v*ny + w*nz
                u_g = u - FT(2.0)*vn*nx; v_g = v - FT(2.0)*vn*ny; w_g = w - FT(2.0)*vn*nz
                Q[i,j,k,1]=ρ; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p; Q[i,j,k,6]=T
                ρa=U[i,j,idx_int,1]; mx=U[i,j,idx_int,2]
                my=U[i,j,idx_int,3]; mz=U[i,j,idx_int,4]
                mn=mx*nx+my*ny+mz*nz
                U[i,j,k,1]=ρa
                U[i,j,k,2]=mx-FT(2.0)*mn*nx
                U[i,j,k,3]=my-FT(2.0)*mn*ny
                U[i,j,k,4]=mz-FT(2.0)*mn*nz
                U[i,j,k,5]=U[i,j,idx_int,5]
            end
        end

    # ── Supersonic Inflow — all variables fixed ──
    elseif bc_type == Int32(BC_SUPERSONIC_INFLOW) || bc_type == Int32(BC_MHD_INFLOW)
        @inbounds begin
            p1 = bcp[BCP_P_INF]
            ρ1 = bcp[BCP_RHO_INF]
            u1 = bcp[BCP_U_INF]
            v1 = bcp[BCP_V_INF]
            w1 = bcp[BCP_W_INF]
            
            @static if @isdefined(isothermal_mhd) && isothermal_mhd
                T1 = FT(isothermal_temperature)
                p1 = ρ1 * Rg * T1
            else
                T1 = p1 / (Rg * ρ1)
            end
            Q[i,j,k,1]=ρ1; Q[i,j,k,2]=u1; Q[i,j,k,3]=v1; Q[i,j,k,4]=w1; Q[i,j,k,5]=p1; Q[i,j,k,6]=T1
            U[i,j,k,1]=ρ1; U[i,j,k,2]=ρ1*u1; U[i,j,k,3]=ρ1*v1; U[i,j,k,4]=ρ1*w1
            U[i,j,k,5]=boundary_split_energy_density(ρ1,u1,v1,w1,p1, Q, i, j, k)
        end

    # ── CEBL Dynamic Inflow ──
    elseif bc_type == Int32(BC_CEBL_INFLOW)
        # Directly return since ghost cells are pre-populated by GPU direct memory copy
        return

    # ── Transition Inflow — Spatially and temporally varying inflow ──
    elseif bc_type == Int32(BC_TRANSITION_INFLOW)
        @inbounds begin
            # Extrapolate pressure from interior (subsonic characteristic)
            if dir == Int32(1)
                p_ext = Q[idx_bnd,j,k,5]
            elseif dir == Int32(2)
                p_ext = Q[i,idx_bnd,k,5]
            else
                p_ext = Q[i,j,idx_bnd,5]
            end
            
            # Base Flow (1/7 power law for turbulent profile)
            xi, yi, zi = structured_cell_center_coordinates(x, y, z, i, j, k)
            r2 = yi*yi + zi*zi
            r2_norm = r2 / (R0*R0)
            
            c_wall = sqrt(γ * Rg * Tw)
            u_bulk = Ma_target * c_wall
            
            # 1/7 power law base profile: u_cl = 60/49 * u_bulk
            u_cl = (FT(60.0)/FT(49.0)) * u_bulk
            u_base = u_cl * (max(one(FT) - sqrt(r2_norm), zero(FT))^(one(FT)/FT(7.0)))
            
            # Base temperature profile with viscous heating
            Ma2 = Ma_target * Ma_target
            β = FT(0.5) * Pr * (γ - one(FT)) * Ma2
            T_base = Tw * (one(FT) + β * max(one(FT) - r2_norm*r2_norm, zero(FT)))
            
            # Fluctuations
            if dsrfg_params.enabled
                u_pr, v_pr, w_pr = dsrfg_fluctuation(xi, yi, zi, FT(tt), dsrfg_params)
                
                # Strong Reynolds Analogy (SRA) for temperature fluctuation:
                # T' = - C_sra * ((γ-1)/(γ*Rg)) * u_base * u_pr
                T_pr = - dsrfg_params.C_sra * ((γ - one(FT)) / (γ * Rg)) * u_base * u_pr
            else
                # Fallback to the original deterministic multi-mode perturbations
                envelope = max(one(FT) - r2_norm, zero(FT))
                tt_f = FT(tt)
                amp = FT(0.05e0) * u_bulk  # 5% turbulence intensity at inlet
                θ = atan(zi, yi)
                ω_0 = FT(2.0) * FT(π) * u_bulk / R0  # characteristic frequency
                
                u_pr = amp * envelope * (sin(FT(2.0)*θ - FT(0.5)*ω_0*tt_f) + cos(FT(3.0)*θ - FT(1.2)*ω_0*tt_f))
                v_pr = amp * envelope * (sin(FT(4.0)*θ - FT(0.8)*ω_0*tt_f) + cos(FT(1.0)*θ - FT(1.5)*ω_0*tt_f))
                w_pr = amp * envelope * (cos(FT(2.0)*θ - FT(0.9)*ω_0*tt_f) + sin(FT(5.0)*θ - FT(1.1)*ω_0*tt_f))
                
                T_pr = zero(FT)
            end
            
            u1 = u_base + u_pr
            v1 = v_pr
            w1 = w_pr
            
            T1 = max(T_base + T_pr, FT(0.1) * Tw)  # clamp to prevent negative temperature relative to Tw
            
            ρ1 = p_ext / (Rg * T1)
            
            Q[i,j,k,1]=ρ1; Q[i,j,k,2]=u1; Q[i,j,k,3]=v1; Q[i,j,k,4]=w1; Q[i,j,k,5]=p_ext; Q[i,j,k,6]=T1
            U[i,j,k,1]=ρ1; U[i,j,k,2]=ρ1*u1; U[i,j,k,3]=ρ1*v1; U[i,j,k,4]=ρ1*w1
            U[i,j,k,5]=boundary_split_energy_density(ρ1,u1,v1,w1,p_ext, Q, i, j, k)
        end

    # ── Wave Inflow — Deterministic wave injection ──
    elseif bc_type == Int32(BC_WAVE_INFLOW)
        @inbounds begin
            # Extrapolate pressure from interior (subsonic characteristic)
            if dir == Int32(1)
                p_ext = Q[idx_bnd,j,k,5]
            elseif dir == Int32(2)
                p_ext = Q[i,idx_bnd,k,5]
            else
                p_ext = Q[i,j,idx_bnd,5]
            end
            
            # Base Flow (1/7 power law for turbulent profile)
            xi, yi, zi = structured_cell_center_coordinates(x, y, z, i, j, k)
            r2 = yi*yi + zi*zi
            r2_norm = r2 / (R0*R0)
            
            c_wall = sqrt(γ * Rg * Tw)
            u_bulk = Ma_target * c_wall
            
            # Read wave parameters from boundary parameters
            amp     = bcp[1] # BCP_WAVE_AMP
            omega   = bcp[2] # BCP_WAVE_OMEGA
            m_mode  = bcp[3] # BCP_WAVE_M
            
            is_visc = (isdefined((@__MODULE__), :viscous) ? (@__MODULE__).viscous : true)
            if is_visc
                # 1/7 power law base profile
                u_cl = (FT(60.0)/FT(49.0)) * u_bulk
                u_base = u_cl * (max(one(FT) - sqrt(r2_norm), zero(FT))^(one(FT)/FT(7.0)))
                
                # Base temperature profile with viscous heating
                Ma2 = Ma_target * Ma_target
                β = FT(0.5) * Pr * (γ - one(FT)) * Ma2
                T_base = Tw * (one(FT) + β * max(one(FT) - r2_norm*r2_norm, zero(FT)))
            else
                u_base = u_bulk
                T_base = Tw
            end
            
            # Deterministic wave structure
            envelope = max(one(FT) - r2_norm, zero(FT))
            θ = atan(zi, yi)
            tt_f = FT(tt)
            
            # Phase: m * theta - omega * t
            phase = m_mode * θ - omega * tt_f
            
            u_pr = amp * envelope * cos(phase)
            v_pr = amp * envelope * cos(phase + θ)
            w_pr = amp * envelope * sin(phase + θ)
            
            u1 = u_base + u_pr
            v1 = v_pr
            w1 = w_pr
            
            T1 = max(T_base, FT(0.1) * Tw)
            ρ1 = p_ext / (Rg * T1)
            
            Q[i,j,k,1]=ρ1; Q[i,j,k,2]=u1; Q[i,j,k,3]=v1; Q[i,j,k,4]=w1; Q[i,j,k,5]=p_ext; Q[i,j,k,6]=T1
            U[i,j,k,1]=ρ1; U[i,j,k,2]=ρ1*u1; U[i,j,k,3]=ρ1*v1; U[i,j,k,4]=ρ1*w1
            U[i,j,k,5]=boundary_split_energy_density(ρ1,u1,v1,w1,p_ext, Q, i, j, k)
        end

    # ── Supersonic Outflow — zero gradient (copy from boundary cell) ──
    elseif bc_type == Int32(BC_SUPERSONIC_OUTFLOW) || bc_type == Int32(BC_MHD_OUTFLOW)
        if dir == Int32(1)
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[idx_bnd,j,k,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[idx_bnd,j,k,n]; end
        elseif dir == Int32(2)
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[i,idx_bnd,k,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[i,idx_bnd,k,n]; end
        else
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[i,j,idx_bnd,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[i,j,idx_bnd,n]; end
        end

    # ── Zero Gradient (Neumann) — copy from boundary cell ──
    elseif bc_type == Int32(BC_ZERO_GRADIENT)
        if dir == Int32(1)
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[idx_bnd,j,k,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[idx_bnd,j,k,n]; end
        elseif dir == Int32(2)
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[i,idx_bnd,k,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[i,idx_bnd,k,n]; end
        else
            for n = 1:Nboundary_prim; @inbounds Q[i,j,k,n] = Q[i,j,idx_bnd,n]; end
            for n = 1:Ncell_cons; @inbounds U[i,j,k,n] = U[i,j,idx_bnd,n]; end
        end

    # ── Subsonic Inflow — total pressure + total temperature + direction ──
    elseif bc_type == Int32(BC_SUBSONIC_INFLOW)
        @inbounds begin
            P0 = bcp[10]; T0 = bcp[11]
            dx = bcp[12]; dy = bcp[13]; dz = bcp[14]
            if dir == Int32(1)
                p_ext = Q[idx_bnd,j,k,5]
            elseif dir == Int32(2)
                p_ext = Q[i,idx_bnd,k,5]
            else
                p_ext = Q[i,j,idx_bnd,5]
            end
            if !(isfinite(p_ext) && p_ext > zero(FT) &&
                 isfinite(P0) && P0 > zero(FT) &&
                 isfinite(T0) && T0 > zero(FT) &&
                 isfinite(dx) && isfinite(dy) && isfinite(dz))
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
                @static if isothermal_mhd
                    T_local = isothermal_temperature
                    ρ_local = p_ext / (Rg * T_local)
                    V_mag = sqrt(FT(2)*Rg*T_local*max(log(P0)-log(p_ext),zero(FT)))
                else
                    T_local = T0 * (p_ext/P0)^((γ-one(FT))/γ)
                    ρ_local = p_ext / (Rg * T_local)
                    c_local = sqrt(γ * Rg * T_local)
                    Ma_local = sqrt(max(FT(2.0)/(γ-one(FT))*((T0/T_local)-one(FT)), zero(FT)))
                    V_mag = Ma_local * c_local
                end
                Q[i,j,k,1]=ρ_local; Q[i,j,k,2]=V_mag*dx; Q[i,j,k,3]=V_mag*dy; Q[i,j,k,4]=V_mag*dz
                Q[i,j,k,5]=p_ext; Q[i,j,k,6]=T_local
                U[i,j,k,1]=ρ_local; U[i,j,k,2]=ρ_local*V_mag*dx; U[i,j,k,3]=ρ_local*V_mag*dy; U[i,j,k,4]=ρ_local*V_mag*dz
                U[i,j,k,5]=boundary_split_energy_density(
                    ρ_local, V_mag*dx, V_mag*dy, V_mag*dz, p_ext,
                    Q, i, j, k,
                )
            end
        end

    # ── Subsonic Outflow — back pressure specified ──
    elseif bc_type == Int32(BC_SUBSONIC_OUTFLOW)
        @inbounds begin
            p_back = bcp[2]  # BCP_P_TARGET
            if dir == Int32(1)
                ρ = Q[idx_bnd,j,k,1]; u = Q[idx_bnd,j,k,2]; v = Q[idx_bnd,j,k,3]; w = Q[idx_bnd,j,k,4]
            elseif dir == Int32(2)
                ρ = Q[i,idx_bnd,k,1]; u = Q[i,idx_bnd,k,2]; v = Q[i,idx_bnd,k,3]; w = Q[i,idx_bnd,k,4]
            else
                ρ = Q[i,j,idx_bnd,1]; u = Q[i,j,idx_bnd,2]; v = Q[i,j,idx_bnd,3]; w = Q[i,j,idx_bnd,4]
            end
            if !(isfinite(ρ) && ρ > zero(FT) &&
                 isfinite(u) && isfinite(v) && isfinite(w) &&
                 isfinite(p_back) && p_back > zero(FT))
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
                @static if @isdefined(isothermal_mhd) && isothermal_mhd
                    T_out = isothermal_temperature
                    ρ_out = p_back / (Rg * T_out)
                else
                    ρ_out = ρ
                    T_out = p_back / (ρ_out * Rg)
                end
                Q[i,j,k,1]=ρ_out; Q[i,j,k,2]=u; Q[i,j,k,3]=v; Q[i,j,k,4]=w; Q[i,j,k,5]=p_back; Q[i,j,k,6]=T_out
                U[i,j,k,1]=ρ_out; U[i,j,k,2]=ρ_out*u; U[i,j,k,3]=ρ_out*v; U[i,j,k,4]=ρ_out*w
                U[i,j,k,5]=boundary_split_energy_density(ρ_out,u,v,w,p_back, Q, i, j, k)
            end
        end

    # ── NSCBC Outflow — metric-aligned, dt-scaled LODI with local weak anchor ──
    # Outgoing waves: computed from physical-normal gradients (one-sided 2nd order)
    # Incoming wave L1: weak relaxation toward block outlet area-averaged p (p_anchor,
    #   bcp[BCP_OUTLET_PAVG]=[15]) — NOT a fixed inlet/back-pressure. When p_anchor<=0
    #   (uninitialized) we fall back to pure non-reflecting (L1=0).
    # Supersonic outflow (Ma_n>=1): all characteristics exit → zero gradient.
    # Backflow (u_n<=0): soft inflow — strengthened L1 anchor toward p_anchor, tangential
    #   relaxed to boundary value (NOT a reflective zero-gradient wall).
    elseif bc_type == Int32(BC_NSCBC_OUTFLOW)
        @inbounds begin
            # Read boundary cell primitives and face geometry for this direction.
            if dir == Int32(1)
                ρ_b=Q[idx_bnd,j,k,1]; u_b=Q[idx_bnd,j,k,2]; v_b=Q[idx_bnd,j,k,3]; w_b=Q[idx_bnd,j,k,4]; p_b=Q[idx_bnd,j,k,5]
                nx0=n_x[idx_wall,j,k]; ny0=n_y[idx_wall,j,k]; nz0=n_z[idx_wall,j,k]
                A_b=Area[idx_wall,j,k]; J_b=Vol[idx_bnd,j,k]
            elseif dir == Int32(2)
                ρ_b=Q[i,idx_bnd,k,1]; u_b=Q[i,idx_bnd,k,2]; v_b=Q[i,idx_bnd,k,3]; w_b=Q[i,idx_bnd,k,4]; p_b=Q[i,idx_bnd,k,5]
                nx0=n_x[i,idx_wall,k]; ny0=n_y[i,idx_wall,k]; nz0=n_z[i,idx_wall,k]
                A_b=Area[i,idx_wall,k]; J_b=Vol[i,idx_bnd,k]
            else
                ρ_b=Q[i,j,idx_bnd,1]; u_b=Q[i,j,idx_bnd,2]; v_b=Q[i,j,idx_bnd,3]; w_b=Q[i,j,idx_bnd,4]; p_b=Q[i,j,idx_bnd,5]
                nx0=n_x[i,j,idx_wall]; ny0=n_y[i,j,idx_wall]; nz0=n_z[i,j,idx_wall]
                A_b=Area[i,j,idx_wall]; J_b=Vol[i,j,idx_bnd]
            end

            # Outward normal: metric normals point along +computational direction.
            s_out = side == Int32(1) ? one(FT) : -one(FT)
            nx = s_out*nx0; ny = s_out*ny0; nz = s_out*nz0
            nmag = sqrt(nx*nx + ny*ny + nz*nz + FT(1.0e-30))
            nx /= nmag; ny /= nmag; nz /= nmag

            if !(isfinite(ρ_b) && ρ_b > zero(FT) && isfinite(p_b) && p_b > zero(FT) &&
                 isfinite(u_b) && isfinite(v_b) && isfinite(w_b))
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
            c = @static if @isdefined(isothermal_mhd) && isothermal_mhd
                sqrt(Rg * isothermal_temperature)
            elseif @isdefined(mhd_sound_speed_squared)
                sqrt(mhd_sound_speed_squared(ρ_b, p_b, γ))
            else
                sqrt(γ * p_b / ρ_b)
            end
            u_n = u_b*nx + v_b*ny + w_b*nz
            Ma_n = abs(u_n) / (c + FT(1.0e-30))

            # Supersonic outflow: all characteristics exit → zero gradient.
            if (Ma_n >= one(FT)) && (u_n > zero(FT))
                if dir == Int32(1)
                    for n = 1:Nboundary_prim; Q[i,j,k,n] = Q[idx_bnd,j,k,n]; end
                    for n = 1:Ncell_cons; U[i,j,k,n] = U[idx_bnd,j,k,n]; end
                elseif dir == Int32(2)
                    for n = 1:Nboundary_prim; Q[i,j,k,n] = Q[i,idx_bnd,k,n]; end
                    for n = 1:Ncell_cons; U[i,j,k,n] = U[i,idx_bnd,k,n]; end
                else
                    for n = 1:Nboundary_prim; Q[i,j,k,n] = Q[i,j,idx_bnd,n]; end
                    for n = 1:Ncell_cons; U[i,j,k,n] = U[i,j,idx_bnd,n]; end
                end
            else
                # ── Subsonic / backflow: metric-aligned LODI with dt scaling ──
                # Build orthonormal tangential basis (l, m) from outward normal.
                ax = abs(nx) < FT(0.9) ? one(FT) : zero(FT)
                ay = abs(nx) < FT(0.9) ? zero(FT) : one(FT)
                az = zero(FT)
                lx = ay*nz - az*ny; ly = az*nx - ax*nz; lz = ax*ny - ay*nx
                lmag = sqrt(lx*lx + ly*ly + lz*lz + FT(1.0e-30))
                lx /= lmag; ly /= lmag; lz /= lmag
                mx = ny*lz - nz*ly; my = nz*lx - nx*lz; mz = nx*ly - ny*lx

                u_l = u_b*lx + v_b*ly + w_b*lz
                u_m = u_b*mx + v_b*my + w_b*mz

                # One-sided derivatives in index space, guarding thin blocks against opposite-ghost reads.
                if dir == Int32(1)
                    if nxp >= Int32(3)
                        if side == Int32(1); i1 = idx_bnd-1; i2 = idx_bnd-2; s_der = one(FT)
                        else;                 i1 = idx_bnd+1; i2 = idx_bnd+2; s_der = -one(FT); end
                        dρ = s_der*(FT(1.5)*ρ_b - FT(2.0)*Q[i1,j,k,1] + FT(0.5)*Q[i2,j,k,1])
                        du = s_der*(FT(1.5)*u_b - FT(2.0)*Q[i1,j,k,2] + FT(0.5)*Q[i2,j,k,2])
                        dv = s_der*(FT(1.5)*v_b - FT(2.0)*Q[i1,j,k,3] + FT(0.5)*Q[i2,j,k,3])
                        dw = s_der*(FT(1.5)*w_b - FT(2.0)*Q[i1,j,k,4] + FT(0.5)*Q[i2,j,k,4])
                        dp = s_der*(FT(1.5)*p_b - FT(2.0)*Q[i1,j,k,5] + FT(0.5)*Q[i2,j,k,5])
                    elseif nxp == Int32(2)
                        i1 = side == Int32(1) ? idx_bnd - Int32(1) : idx_bnd + Int32(1)
                        s_der = side == Int32(1) ? one(FT) : -one(FT)
                        dρ = s_der*(ρ_b - Q[i1,j,k,1])
                        du = s_der*(u_b - Q[i1,j,k,2])
                        dv = s_der*(v_b - Q[i1,j,k,3])
                        dw = s_der*(w_b - Q[i1,j,k,4])
                        dp = s_der*(p_b - Q[i1,j,k,5])
                    else
                        dρ = zero(FT); du = zero(FT); dv = zero(FT); dw = zero(FT); dp = zero(FT)
                    end
                elseif dir == Int32(2)
                    if nyp >= Int32(3)
                        if side == Int32(1); j1 = idx_bnd-1; j2 = idx_bnd-2; s_der = one(FT)
                        else;                 j1 = idx_bnd+1; j2 = idx_bnd+2; s_der = -one(FT); end
                        dρ = s_der*(FT(1.5)*ρ_b - FT(2.0)*Q[i,j1,k,1] + FT(0.5)*Q[i,j2,k,1])
                        du = s_der*(FT(1.5)*u_b - FT(2.0)*Q[i,j1,k,2] + FT(0.5)*Q[i,j2,k,2])
                        dv = s_der*(FT(1.5)*v_b - FT(2.0)*Q[i,j1,k,3] + FT(0.5)*Q[i,j2,k,3])
                        dw = s_der*(FT(1.5)*w_b - FT(2.0)*Q[i,j1,k,4] + FT(0.5)*Q[i,j2,k,4])
                        dp = s_der*(FT(1.5)*p_b - FT(2.0)*Q[i,j1,k,5] + FT(0.5)*Q[i,j2,k,5])
                    elseif nyp == Int32(2)
                        j1 = side == Int32(1) ? idx_bnd - Int32(1) : idx_bnd + Int32(1)
                        s_der = side == Int32(1) ? one(FT) : -one(FT)
                        dρ = s_der*(ρ_b - Q[i,j1,k,1])
                        du = s_der*(u_b - Q[i,j1,k,2])
                        dv = s_der*(v_b - Q[i,j1,k,3])
                        dw = s_der*(w_b - Q[i,j1,k,4])
                        dp = s_der*(p_b - Q[i,j1,k,5])
                    else
                        dρ = zero(FT); du = zero(FT); dv = zero(FT); dw = zero(FT); dp = zero(FT)
                    end
                else
                    if nzp >= Int32(3)
                        if side == Int32(1); k1 = idx_bnd-1; k2 = idx_bnd-2; s_der = one(FT)
                        else;                 k1 = idx_bnd+1; k2 = idx_bnd+2; s_der = -one(FT); end
                        dρ = s_der*(FT(1.5)*ρ_b - FT(2.0)*Q[i,j,k1,1] + FT(0.5)*Q[i,j,k2,1])
                        du = s_der*(FT(1.5)*u_b - FT(2.0)*Q[i,j,k1,2] + FT(0.5)*Q[i,j,k2,2])
                        dv = s_der*(FT(1.5)*v_b - FT(2.0)*Q[i,j,k1,3] + FT(0.5)*Q[i,j,k2,3])
                        dw = s_der*(FT(1.5)*w_b - FT(2.0)*Q[i,j,k1,4] + FT(0.5)*Q[i,j,k2,4])
                        dp = s_der*(FT(1.5)*p_b - FT(2.0)*Q[i,j,k1,5] + FT(0.5)*Q[i,j,k2,5])
                    elseif nzp == Int32(2)
                        k1 = side == Int32(1) ? idx_bnd - Int32(1) : idx_bnd + Int32(1)
                        s_der = side == Int32(1) ? one(FT) : -one(FT)
                        dρ = s_der*(ρ_b - Q[i,j,k1,1])
                        du = s_der*(u_b - Q[i,j,k1,2])
                        dv = s_der*(v_b - Q[i,j,k1,3])
                        dw = s_der*(w_b - Q[i,j,k1,4])
                        dp = s_der*(p_b - Q[i,j,k1,5])
                    else
                        dρ = zero(FT); du = zero(FT); dv = zero(FT); dw = zero(FT); dp = zero(FT)
                    end
                end

                # Physical normal derivatives. Vol stores J = 1/cell_volume.
                Δn = one(FT) / (max(J_b, FT(1.0e-30)) * max(A_b, FT(1.0e-30)))
                inv_Δn = one(FT) / max(Δn, FT(1.0e-30))
                outward_derivative_scale = s_out * inv_Δn
                dρdn = dρ * outward_derivative_scale
                dudn = du * outward_derivative_scale
                dvdn = dv * outward_derivative_scale
                dwdn = dw * outward_derivative_scale
                dpdn = dp * outward_derivative_scale
                du_ndn = dudn*nx + dvdn*ny + dwdn*nz
                du_ldn = dudn*lx + dvdn*ly + dwdn*lz
                du_mdn = dudn*mx + dvdn*my + dwdn*mz

                sigma = bcp[8]; L_ref = bcp[9]
                if sigma <= zero(FT); sigma = FT(0.3); end
                if L_ref <= zero(FT); L_ref = Δn; end  # reference length, not inverse cell length

                L5 = (u_n + c) * (dpdn + ρ_b * c * du_ndn)   # outgoing acoustic
                L2 = @static if @isdefined(isothermal_mhd) && isothermal_mhd
                    zero(FT)
                else
                    u_n * (c*c * dρdn - dpdn)               # entropy
                end
                L3 = u_n * du_ldn                            # shear (l)
                L4 = u_n * du_mdn                            # shear (m)

                # L1: incoming acoustic. Weak anchor toward block outlet area-averaged
                # p_anchor (bcp[BCP_OUTLET_PAVG]=[15]). When p_anchor<=0 (uninitialized),
                # pure non-reflecting L1=0. Backflow (u_n<=0) strengthens the anchor.
                p_anchor = bcp[BCP_OUTLET_PAVG]
                if p_anchor > zero(FT)
                    backflow = u_n <= zero(FT)
                    if backflow
                        # HEURISTIC soft inflow (NOT derived from LODI):
                        # Poinsot-Lele §III.D gives a strictly LODI-consistent backflow treatment
                        # via the L5 incoming acoustic wave (u_n+c<0 reverses roles). Here we use a
                        # practical engineering approximation instead — strengthen the L1 pressure
                        # anchor (no (1-Ma²) damping) and damp the tangential wave amplitudes —
                        # which empirically pushes the flow back toward outflow without letting
                        # disturbance reflect as a hard wall zero-gradient would.
                        L1 = FT(1.0) * c / L_ref * (p_b - p_anchor)
                        # damp tangential perturbations to suppress reflective feedback
                        L3 = zero(FT)
                        L4 = zero(FT)
                    else
                        L1 = sigma * c * (one(FT) - Ma_n*Ma_n) / L_ref * (p_b - p_anchor)
                    end
                else
                    L1 = zero(FT)
                end

                # LODI primitive rates (time derivatives)
                ρ_rate = -(L2 + FT(0.5)*(L5 + L1)) / (c*c + FT(1.0e-30))
                un_rate = -FT(0.5)*(L5 - L1) / (ρ_b*c + FT(1.0e-30))
                ul_rate = -L3
                um_rate = -L4
                p_rate = -FT(0.5)*(L5 + L1)

                if !(isfinite(ρ_b) && ρ_b > zero(FT) && isfinite(p_b) && p_b > zero(FT) &&
                     isfinite(u_b) && isfinite(v_b) && isfinite(w_b) && isfinite(c))
                    Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                    Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                    U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                    U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
                else
                    # Limit single ghost update for robustness.
                    rel_lim = FT(0.20); vel_lim = FT(0.25) * c
                    dρ_step = max(-rel_lim*ρ_b, min(rel_lim*ρ_b, dt_bc*ρ_rate))
                    dp_step = max(-rel_lim*p_b, min(rel_lim*p_b, dt_bc*p_rate))
                    dun_step = max(-vel_lim, min(vel_lim, dt_bc*un_rate))
                    dul_step = max(-vel_lim, min(vel_lim, dt_bc*ul_rate))
                    dum_step = max(-vel_lim, min(vel_lim, dt_bc*um_rate))

                    ρ_g = ρ_b + dρ_step
                    @static if @isdefined(isothermal_mhd) && isothermal_mhd
                        T_g = isothermal_temperature
                        p_g = ρ_g * Rg * T_g
                    else
                        p_g = p_b + dp_step
                        T_g = p_g / (ρ_g * Rg)
                    end
                    if !(isfinite(ρ_g) && ρ_g > zero(FT) && isfinite(p_g) && p_g > zero(FT) && isfinite(T_g) && T_g > zero(FT))
                        Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                        Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                        U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                        U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
                    else
                        un_g = u_n + dun_step
                        ul_g = u_l + dul_step
                        um_g = u_m + dum_step

                        u_g = un_g*nx + ul_g*lx + um_g*mx
                        v_g = un_g*ny + ul_g*ly + um_g*my
                        w_g = un_g*nz + ul_g*lz + um_g*mz

                        Q[i,j,k,1]=ρ_g; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p_g; Q[i,j,k,6]=T_g
                        U[i,j,k,1]=ρ_g; U[i,j,k,2]=ρ_g*u_g; U[i,j,k,3]=ρ_g*v_g; U[i,j,k,4]=ρ_g*w_g
                        U[i,j,k,5]=boundary_split_energy_density(ρ_g,u_g,v_g,w_g,p_g, Q, i, j, k)
                    end
                end
            end
            end
        end

    # ── Riemann invariant outflow (self-consistent with internal Riemann solver) ──
    # Ghost state is reconstructed from extrapated Riemann invariants R±, entropy S,
    # and tangential ul,um. Because the ghost is built FROM invariants the internal
    # WENO/Riemann solver naturally re-derives the same wave structure on the boundary
    # face — no double characteristic decomposition mismatch (the slow-drift root cause
    # of the ghost-cell NSCBC + internal Riemann solver combination).
    #
    # First version (this branch): pure extrapolation, R⁻ also extrapolated (fully
    # non-reflecting, NO back-pressure anchor). The optional α slot BCP_RIEMANN_ALPHA
    # may later relax R⁻ toward an outlet-area-averaged target — but defaults to 0.
    elseif bc_type == Int32(BC_RIEMANN_OUTFLOW)
        @inbounds begin
            # Read boundary cell primitives and outward face normal.
            if dir == Int32(1)
                ρ_b=Q[idx_bnd,j,k,1]; u_b=Q[idx_bnd,j,k,2]; v_b=Q[idx_bnd,j,k,3]; w_b=Q[idx_bnd,j,k,4]; p_b=Q[idx_bnd,j,k,5]
                nx0=n_x[idx_wall,j,k]; ny0=n_y[idx_wall,j,k]; nz0=n_z[idx_wall,j,k]
            elseif dir == Int32(2)
                ρ_b=Q[i,idx_bnd,k,1]; u_b=Q[i,idx_bnd,k,2]; v_b=Q[i,idx_bnd,k,3]; w_b=Q[i,idx_bnd,k,4]; p_b=Q[i,idx_bnd,k,5]
                nx0=n_x[i,idx_wall,k]; ny0=n_y[i,idx_wall,k]; nz0=n_z[i,idx_wall,k]
            else
                ρ_b=Q[i,j,idx_bnd,1]; u_b=Q[i,j,idx_bnd,2]; v_b=Q[i,j,idx_bnd,3]; w_b=Q[i,j,idx_bnd,4]; p_b=Q[i,j,idx_bnd,5]
                nx0=n_x[i,j,idx_wall]; ny0=n_y[i,j,idx_wall]; nz0=n_z[i,j,idx_wall]
            end

            # Outward normal (mirror convention of NSCBC branch).
            s_out = side == Int32(1) ? one(FT) : -one(FT)
            nx = s_out*nx0; ny = s_out*ny0; nz = s_out*nz0
            nmag = sqrt(nx*nx + ny*ny + nz*nz + FT(1.0e-30))
            nx /= nmag; ny /= nmag; nz /= nmag

            # Orthonormal tangential basis (l, m) from outward normal.
            ax = abs(nx) < FT(0.9) ? one(FT) : zero(FT)
            ay = abs(nx) < FT(0.9) ? zero(FT) : one(FT)
            az = zero(FT)
            lx = ay*nz - az*ny; ly = az*nx - ax*nz; lz = ax*ny - ay*nx
            lmag = sqrt(lx*lx + ly*ly + lz*lz + FT(1.0e-30))
            lx /= lmag; ly /= lmag; lz /= lmag
            mx = ny*lz - nz*ly; my = nz*lx - nx*lz; mz = nx*ly - ny*lx

            if !(isfinite(ρ_b) && ρ_b > zero(FT) &&
                 isfinite(u_b) && isfinite(v_b) && isfinite(w_b) &&
                 isfinite(p_b) && p_b > zero(FT))
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
                valid_ghost = true
                @static if isothermal_mhd
                    sound_speed_squared = Rg * isothermal_temperature
                    sound_speed = sqrt(sound_speed_squared)
                    normal_velocity = u_b*nx + v_b*ny + w_b*nz
                    ρ_g = ρ_b
                    normal_increment = zero(FT)
                    anchor_weight = bcp[BCP_RIEMANN_ALPHA]
                    anchor_pressure = bcp[BCP_OUTLET_PAVG]
                    if anchor_weight > zero(FT) && anchor_pressure > zero(FT) &&
                       normal_velocity < sound_speed
                        density_log_increment = FT(0.5)*anchor_weight*(
                            log(anchor_pressure)-log(sound_speed_squared*ρ_b))
                        ρ_g = ρ_b*exp(density_log_increment)
                        normal_increment = -sound_speed*density_log_increment
                    end
                    u_g = u_b + normal_increment*nx
                    v_g = v_b + normal_increment*ny
                    w_g = w_b + normal_increment*nz
                    p_g = sound_speed_squared*ρ_g
                    T_g = isothermal_temperature
                    valid_ghost = isfinite(ρ_g) && ρ_g > zero(FT) &&
                                  isfinite(p_g) && p_g > zero(FT) &&
                                  isfinite(u_g) && isfinite(v_g) && isfinite(w_g)
                else
                    c_b = sqrt(γ * p_b / ρ_b)
                    u_n = u_b*nx + v_b*ny + w_b*nz
                    u_l = u_b*lx + v_b*ly + w_b*lz
                    u_m = u_b*mx + v_b*my + w_b*mz
                    Kgm = γ - one(FT)
                    inv_Kgm = one(FT) / Kgm
                    S_b = p_b / (ρ_b^γ)            # entropy S = p/ρ^γ
                    Rp_b = u_n + FT(2.0)*c_b*inv_Kgm    # outgoing acoustic invariant
                    Rm_b = u_n - FT(2.0)*c_b*inv_Kgm    # incoming acoustic invariant

                    # Ghost invariants. First version: pure extrapolation (no anchor).
                    Rp_g = Rp_b
                    S_g = S_b
                    ul_g = u_l
                    um_g = u_m

                    # Optional soft R⁻ anchor (disabled by default; α=0 passes through).
                    # Only apply to subsonic outflow (u_n < c_b); supersonic outflow uses
                    # pure characteristic extrapolation Rm_g = Rm_b.
                    alpha = bcp[BCP_RIEMANN_ALPHA]
                    if alpha > zero(FT) && u_n < c_b
                        p_anchor = bcp[BCP_OUTLET_PAVG]
                        if p_anchor > zero(FT) && isfinite(p_anchor) &&
                           isfinite(S_g) && S_g > zero(FT)
                            ρ_target = exp((log(p_anchor) - log(S_g)) / γ)
                            c_target = sqrt(γ * p_anchor / ρ_target)
                            Rm_target = u_n - FT(2.0)*c_target*inv_Kgm
                            Rm_g = (one(FT) - alpha) * Rm_b + alpha * Rm_target
                        else
                            Rm_g = Rm_b
                        end
                    else
                        Rm_g = Rm_b
                    end

                    # Reconstruct primitive ghost state from invariants.
                    u_n_g = FT(0.5) * (Rp_g + Rm_g)
                    c_g = FT(0.25) * (Rp_g - Rm_g) * Kgm
                    if !(isfinite(c_g) && c_g > zero(FT) && isfinite(S_g) && S_g > zero(FT))
                        valid_ghost = false
                    else
                        c2_over_γS = (c_g * c_g) / (γ * S_g)
                        ρ_g = exp(log(c2_over_γS) * inv_Kgm)
                        p_g = ρ_g * c_g * c_g / γ

                        # Tangential stays extrapolated. Reconstruct Cartesian velocity.
                        u_g = u_n_g*nx + ul_g*lx + um_g*mx
                        v_g = u_n_g*ny + ul_g*ly + um_g*my
                        w_g = u_n_g*nz + ul_g*lz + um_g*mz
                        T_g = p_g / (ρ_g * Rg)
                        valid_ghost = isfinite(ρ_g) && ρ_g > zero(FT) &&
                                      isfinite(p_g) && p_g > zero(FT) &&
                                      isfinite(T_g) &&
                                      isfinite(u_g) && isfinite(v_g) && isfinite(w_g)
                    end
                end

                if valid_ghost
                    Q[i,j,k,1]=ρ_g; Q[i,j,k,2]=u_g; Q[i,j,k,3]=v_g; Q[i,j,k,4]=w_g; Q[i,j,k,5]=p_g; Q[i,j,k,6]=T_g
                    U[i,j,k,1]=ρ_g; U[i,j,k,2]=ρ_g*u_g; U[i,j,k,3]=ρ_g*v_g; U[i,j,k,4]=ρ_g*w_g
                    U[i,j,k,5]=boundary_split_energy_density(ρ_g,u_g,v_g,w_g,p_g, Q, i, j, k)
                else
                    Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                    Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                    U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                    U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
                end
            end
        end

    # ── Farfield — 1D normal Riemann invariant based ──
    elseif bc_type == Int32(BC_FARFIELD)
        @inbounds begin
            ρ_inf = bcp[3]; u_inf = bcp[4]; v_inf = bcp[5]; w_inf = bcp[6]; p_inf = bcp[7]
            if dir == Int32(1)
                ρ_i = Q[idx_bnd,j,k,1]; u_i = Q[idx_bnd,j,k,2]; v_i = Q[idx_bnd,j,k,3]; w_i = Q[idx_bnd,j,k,4]; p_i = Q[idx_bnd,j,k,5]
                nx0=n_x[idx_wall,j,k]; ny0=n_y[idx_wall,j,k]; nz0=n_z[idx_wall,j,k]
            elseif dir == Int32(2)
                ρ_i = Q[i,idx_bnd,k,1]; u_i = Q[i,idx_bnd,k,2]; v_i = Q[i,idx_bnd,k,3]; w_i = Q[i,idx_bnd,k,4]; p_i = Q[i,idx_bnd,k,5]
                nx0=n_x[i,idx_wall,k]; ny0=n_y[i,idx_wall,k]; nz0=n_z[i,idx_wall,k]
            else
                ρ_i = Q[i,j,idx_bnd,1]; u_i = Q[i,j,idx_bnd,2]; v_i = Q[i,j,idx_bnd,3]; w_i = Q[i,j,idx_bnd,4]; p_i = Q[i,j,idx_bnd,5]
                nx0=n_x[i,j,idx_wall]; ny0=n_y[i,j,idx_wall]; nz0=n_z[i,j,idx_wall]
            end
            outflow_sign = side == Int32(1) ? one(FT) : -one(FT)
            nx_raw = outflow_sign * nx0
            ny_raw = outflow_sign * ny0
            nz_raw = outflow_sign * nz0
            nmag = sqrt(nx_raw*nx_raw + ny_raw*ny_raw + nz_raw*nz_raw)
            valid_inputs = isfinite(ρ_i) && ρ_i > zero(FT) &&
                isfinite(p_i) && p_i > zero(FT) &&
                isfinite(u_i) && isfinite(v_i) && isfinite(w_i) &&
                isfinite(ρ_inf) && ρ_inf > zero(FT) &&
                isfinite(p_inf) && p_inf > zero(FT) &&
                isfinite(u_inf) && isfinite(v_inf) && isfinite(w_inf) &&
                isfinite(nmag) && nmag > zero(FT)
            if !valid_inputs
                farfield_outflow = false
                Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
            else
                nx_o = nx_raw / nmag
                ny_o = ny_raw / nmag
                nz_o = nz_raw / nmag
                un_i = u_i*nx_o + v_i*ny_o + w_i*nz_o
                un_inf = u_inf*nx_o + v_inf*ny_o + w_inf*nz_o
                valid_ghost = true
                ρg = zero(FT); ug = zero(FT); vg = zero(FT); wg = zero(FT); pg = zero(FT); Tg = zero(FT)
                @static if @isdefined(isothermal_mhd) && isothermal_mhd
                    c0 = sqrt(FT(Rg) * FT(isothermal_temperature))
                    if un_i >= c0
                        ρg = ρ_i; ug = u_i; vg = v_i; wg = w_i
                        farfield_outflow = true
                    elseif un_i <= -c0
                        ρg = ρ_inf; ug = u_inf; vg = v_inf; wg = w_inf
                        farfield_outflow = false
                    else
                        Rp = un_i + c0 * log(ρ_i)
                        Rm = un_inf - c0 * log(ρ_inf)
                        un_g = FT(0.5) * (Rp + Rm)
                        ρg = exp(FT(0.5) * (Rp - Rm) / c0)
                        farfield_outflow = un_g >= zero(FT)
                        if farfield_outflow
                            ut_x = u_i - un_i*nx_o; ut_y = v_i - un_i*ny_o; ut_z = w_i - un_i*nz_o
                        else
                            ut_x = u_inf - un_inf*nx_o; ut_y = v_inf - un_inf*ny_o; ut_z = w_inf - un_inf*nz_o
                        end
                        ug = ut_x + un_g * nx_o
                        vg = ut_y + un_g * ny_o
                        wg = ut_z + un_g * nz_o
                    end
                    pg = c0 * c0 * ρg
                    Tg = FT(isothermal_temperature)
                else
                    g = FT(γ)
                    c_i = sqrt(g * p_i / ρ_i)
                    c_inf = sqrt(g * p_inf / ρ_inf)
                    if un_i >= c_i
                        ρg = ρ_i; ug = u_i; vg = v_i; wg = w_i; pg = p_i
                        farfield_outflow = true
                    elseif un_i <= -c_i
                        ρg = ρ_inf; ug = u_inf; vg = v_inf; wg = w_inf; pg = p_inf
                        farfield_outflow = false
                    else
                        Kgm = g - one(FT)
                        inv_Kgm = one(FT) / Kgm
                        Rp = un_i + FT(2.0) * c_i * inv_Kgm
                        Rm = un_inf - FT(2.0) * c_inf * inv_Kgm
                        un_g = FT(0.5) * (Rp + Rm)
                        c_g = FT(0.25) * Kgm * (Rp - Rm)
                        farfield_outflow = un_g >= zero(FT)
                        if farfield_outflow
                            S_g = p_i / (ρ_i^g)
                            ut_x = u_i - un_i*nx_o; ut_y = v_i - un_i*ny_o; ut_z = w_i - un_i*nz_o
                        else
                            S_g = p_inf / (ρ_inf^g)
                            ut_x = u_inf - un_inf*nx_o; ut_y = v_inf - un_inf*ny_o; ut_z = w_inf - un_inf*nz_o
                        end
                        if !(isfinite(c_g) && c_g > zero(FT) && isfinite(S_g) && S_g > zero(FT))
                            valid_ghost = false
                        else
                            ρg = exp(log((c_g * c_g) / (g * S_g)) * inv_Kgm)
                            pg = ρg * c_g * c_g / g
                            ug = ut_x + un_g * nx_o
                            vg = ut_y + un_g * ny_o
                            wg = ut_z + un_g * nz_o
                        end
                    end
                    Tg = valid_ghost ? pg / (ρg * FT(Rg)) : FT(NaN)
                end
                valid_ghost = valid_ghost &&
                    isfinite(ρg) && ρg > zero(FT) &&
                    isfinite(pg) && pg > zero(FT) &&
                    isfinite(Tg) &&
                    isfinite(ug) && isfinite(vg) && isfinite(wg)
                if valid_ghost
                    Q[i,j,k,1]=ρg; Q[i,j,k,2]=ug; Q[i,j,k,3]=vg; Q[i,j,k,4]=wg; Q[i,j,k,5]=pg; Q[i,j,k,6]=Tg
                    U[i,j,k,1]=ρg; U[i,j,k,2]=ρg*ug; U[i,j,k,3]=ρg*vg; U[i,j,k,4]=ρg*wg
                    U[i,j,k,5]=boundary_split_energy_density(ρg,ug,vg,wg,pg, Q, i, j, k)
                else
                    farfield_outflow = false
                    Q[i,j,k,1]=FT(NaN); Q[i,j,k,2]=FT(NaN); Q[i,j,k,3]=FT(NaN)
                    Q[i,j,k,4]=FT(NaN); Q[i,j,k,5]=FT(NaN); Q[i,j,k,6]=FT(NaN)
                    U[i,j,k,1]=FT(NaN); U[i,j,k,2]=FT(NaN); U[i,j,k,3]=FT(NaN)
                    U[i,j,k,4]=FT(NaN); U[i,j,k,5]=FT(NaN)
                end
            end
        end

    end

    # ── MHD extension: set B-field and ψ for ghost cells ──
    # Applied AFTER the hydrodynamic BC above has set ρ, u, v, w, p, T
    if equation_type == :MHD
        if ct_mode
            # Staggered face flux is the sole magnetic owner in CT. Leave
            # Q[B] untouched here; the CT state transaction restores it only
            # after all physical, rank, and inter-block face halos are final.
            @inbounds Q[i,j,k,QPSI] = zero(FT)
            return
        end
        if bc_type == Int32(BC_SUBSONIC_OUTFLOW) ||
           bc_type == Int32(BC_NSCBC_OUTFLOW) ||
           bc_type == Int32(BC_RIEMANN_OUTFLOW) || farfield_outflow
            # The hydro branch changes pressure but leaves magnetic variables
            # untouched. Copy the interior magnetic state before rebuilding
            # total energy so GLM ghosts have a consistent B/psi/U state.
            magnetic_source_index = idx_bnd
            if dir == Int32(1)
                @inbounds begin
                    for component in 7:10
                        Q[i,j,k,component] = Q[magnetic_source_index,j,k,component]
                    end
                    for component in 6:9
                        U[i,j,k,component] = U[magnetic_source_index,j,k,component]
                    end
                end
            elseif dir == Int32(2)
                @inbounds begin
                    for component in 7:10
                        Q[i,j,k,component] = Q[i,magnetic_source_index,k,component]
                    end
                    for component in 6:9
                        U[i,j,k,component] = U[i,magnetic_source_index,k,component]
                    end
                end
            else
                @inbounds begin
                    for component in 7:10
                        Q[i,j,k,component] = Q[i,j,magnetic_source_index,component]
                    end
                    for component in 6:9
                        U[i,j,k,component] = U[i,j,magnetic_source_index,component]
                    end
                end
            end
            @inbounds U[i,j,k,5] = mhd_energy_density_from_primitive(
                Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                Q[i,j,k,5], Q[i,j,k,7], Q[i,j,k,8], Q[i,j,k,9], γ,
            )
        elseif bc_type == Int32(BC_SUBSONIC_INFLOW) || bc_type == Int32(BC_FARFIELD) ||
               bc_type == Int32(BC_TRANSITION_INFLOW) || bc_type == Int32(BC_WAVE_INFLOW)
            @inbounds begin
                Bx_inf = bcp[BCP_BX_INF]
                By_inf = bcp[BCP_BY_INF]
                Bz_inf = bcp[BCP_BZ_INF]
                b_inf_prescribed = bcp[BCP_B_INF_SET] != zero(FT) ||
                                   Bx_inf != zero(FT) || By_inf != zero(FT) || Bz_inf != zero(FT)
                if b_inf_prescribed
                    Q[i,j,k,7] = Bx_inf; Q[i,j,k,8] = By_inf; Q[i,j,k,9] = Bz_inf; Q[i,j,k,10] = zero(FT)
                    U[i,j,k,6] = Bx_inf; U[i,j,k,7] = By_inf; U[i,j,k,8] = Bz_inf; U[i,j,k,9] = zero(FT)
                else
                    if dir == Int32(1)
                        for component in 7:10
                            Q[i,j,k,component] = Q[idx_bnd,j,k,component]
                        end
                        for component in 6:9
                            U[i,j,k,component] = U[idx_bnd,j,k,component]
                        end
                    elseif dir == Int32(2)
                        for component in 7:10
                            Q[i,j,k,component] = Q[i,idx_bnd,k,component]
                        end
                        for component in 6:9
                            U[i,j,k,component] = U[i,idx_bnd,k,component]
                        end
                    else
                        for component in 7:10
                            Q[i,j,k,component] = Q[i,j,idx_bnd,component]
                        end
                        for component in 6:9
                            U[i,j,k,component] = U[i,j,idx_bnd,component]
                        end
                    end
                end
                U[i,j,k,5] = mhd_energy_density_from_primitive(
                    Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                    Q[i,j,k,5], U[i,j,k,6], U[i,j,k,7], U[i,j,k,8], γ,
                )
            end
        elseif bc_type == Int32(BC_ISOTHERMAL_WALL) || bc_type == Int32(BC_ADIABATIC_WALL) || bc_type == Int32(BC_MHD_WALL) || bc_type == Int32(BC_SLIP_WALL) || bc_type == Int32(BC_SYMMETRY) || bc_type == Int32(BC_DIFFROT_WALL)
            # Perfectly conducting wall: Bn anti-symmetric, Bt symmetric.
            if dir == Int32(1)
                @inbounds begin
                    bx,by,bz=mhd_reflect_wall_field(
                        Q[idx_int,j,k,7],Q[idx_int,j,k,8],Q[idx_int,j,k,9],
                        n_x[idx_wall,j,k],n_y[idx_wall,j,k],n_z[idx_wall,j,k],false)
                    Q[i,j,k,7]=bx; Q[i,j,k,8]=by; Q[i,j,k,9]=bz
                    Q[i,j,k,10]=-Q[idx_int,j,k,10]
                end
            elseif dir == Int32(2)
                @inbounds begin
                    bx,by,bz=mhd_reflect_wall_field(
                        Q[i,idx_int,k,7],Q[i,idx_int,k,8],Q[i,idx_int,k,9],
                        n_x[i,idx_wall,k],n_y[i,idx_wall,k],n_z[i,idx_wall,k],false)
                    Q[i,j,k,7]=bx; Q[i,j,k,8]=by; Q[i,j,k,9]=bz
                    Q[i,j,k,10]=-Q[i,idx_int,k,10]
                end
            else
                @inbounds begin
                    bx,by,bz=mhd_reflect_wall_field(
                        Q[i,j,idx_int,7],Q[i,j,idx_int,8],Q[i,j,idx_int,9],
                        n_x[i,j,idx_wall],n_y[i,j,idx_wall],n_z[i,j,idx_wall],false)
                    Q[i,j,k,7]=bx; Q[i,j,k,8]=by; Q[i,j,k,9]=bz
                    Q[i,j,k,10]=-Q[i,j,idx_int,10]
                end
            end
            # Update conservative B and ψ, recompute energy with B²/(2*mu0)
            @inbounds begin
                Bx=Q[i,j,k,7]; By=Q[i,j,k,8]; Bz=Q[i,j,k,9]; ψv=Q[i,j,k,10]
                U[i,j,k,6]=Bx; U[i,j,k,7]=By; U[i,j,k,8]=Bz; U[i,j,k,9]=ψv
                U[i,j,k,5]=mhd_energy_density_from_primitive(
                    Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                    Q[i,j,k,5], Bx, By, Bz, γ,
                )
            end
        elseif bc_type == Int32(BC_MHD_INSULATING_WALL)
            # Local insulating model: Bt anti-symmetric, Bn symmetric.
            if dir == Int32(1)
                @inbounds begin
                    bx,by,bz=mhd_reflect_wall_field(
                        Q[idx_int,j,k,7],Q[idx_int,j,k,8],Q[idx_int,j,k,9],
                        n_x[idx_wall,j,k],n_y[idx_wall,j,k],n_z[idx_wall,j,k],true)
                    Q[i,j,k,7]=bx; Q[i,j,k,8]=by; Q[i,j,k,9]=bz
                    Q[i,j,k,10]=-Q[idx_int,j,k,10]
                end
            elseif dir == Int32(2)
                @inbounds begin
                    bx,by,bz=mhd_reflect_wall_field(
                        Q[i,idx_int,k,7],Q[i,idx_int,k,8],Q[i,idx_int,k,9],
                        n_x[i,idx_wall,k],n_y[i,idx_wall,k],n_z[i,idx_wall,k],true)
                    Q[i,j,k,7]=bx; Q[i,j,k,8]=by; Q[i,j,k,9]=bz
                    Q[i,j,k,10]=-Q[i,idx_int,k,10]
                end
            else
                @inbounds begin
                    bx,by,bz=mhd_reflect_wall_field(
                        Q[i,j,idx_int,7],Q[i,j,idx_int,8],Q[i,j,idx_int,9],
                        n_x[i,j,idx_wall],n_y[i,j,idx_wall],n_z[i,j,idx_wall],true)
                    Q[i,j,k,7]=bx; Q[i,j,k,8]=by; Q[i,j,k,9]=bz
                    Q[i,j,k,10]=-Q[i,j,idx_int,10]
                end
            end
            # Update conservative B and ψ, recompute energy with B²/(2*mu0)
            @inbounds begin
                Bx=Q[i,j,k,7]; By=Q[i,j,k,8]; Bz=Q[i,j,k,9]; ψv=Q[i,j,k,10]
                U[i,j,k,6]=Bx; U[i,j,k,7]=By; U[i,j,k,8]=Bz; U[i,j,k,9]=ψv
                U[i,j,k,5]=mhd_energy_density_from_primitive(
                    Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                    Q[i,j,k,5], Bx, By, Bz, γ,
                )
            end
        elseif bc_type == Int32(BC_SUPERSONIC_INFLOW) || bc_type == Int32(BC_MHD_INFLOW)
            # Fixed B-field from BC parameters
            @inbounds begin
                Bx_inf=bcp[BCP_BX_INF]; By_inf=bcp[BCP_BY_INF]; Bz_inf=bcp[BCP_BZ_INF]
                Q[i,j,k,7]=Bx_inf; Q[i,j,k,8]=By_inf; Q[i,j,k,9]=Bz_inf; Q[i,j,k,10]=zero(FT)
                U[i,j,k,6]=Bx_inf; U[i,j,k,7]=By_inf; U[i,j,k,8]=Bz_inf; U[i,j,k,9]=zero(FT)
                U[i,j,k,5]=mhd_energy_density_from_primitive(
                    Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                    Q[i,j,k,5], Bx_inf, By_inf, Bz_inf, γ,
                )
            end
        elseif bc_type == Int32(BC_MHD_EXTERNAL_FIELD) ||
               bc_type == Int32(BC_MHD_RESERVOIR_INFLOW) ||
               bc_type == Int32(BC_MHD_PROFILED_INFLOW) ||
               bc_type == Int32(BC_MHD_AXIS_INLET_DIELECTRIC) ||
               bc_type == Int32(BC_MHD_FIXED_EXTERNAL_FIELD) ||
               bc_type == Int32(BC_MHD_OUTFLOW_EXTERNAL_FIELD)
            @inbounds begin
                Bx, By, Bz = boundary_external_magnetic_field_components(
                    external_field_cache,
                    bcp,
                    x, y, z, i, j, k,
                )
                Q[i,j,k,7]=Bx; Q[i,j,k,8]=By; Q[i,j,k,9]=Bz; Q[i,j,k,10]=zero(FT)
                U[i,j,k,6]=Bx; U[i,j,k,7]=By; U[i,j,k,8]=Bz; U[i,j,k,9]=zero(FT)
                U[i,j,k,5]=mhd_energy_density_from_primitive(
                    Q[i,j,k,1], Q[i,j,k,2], Q[i,j,k,3], Q[i,j,k,4],
                    Q[i,j,k,5], Bx, By, Bz, γ,
                )
            end
        end
        # zero_gradient / supersonic_outflow / slip_wall / symmetry:
        # Already handled by the generic primitive/conservative copy loops.
    end

    return
end

