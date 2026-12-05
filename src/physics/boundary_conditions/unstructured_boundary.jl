# Physical ghost-cell boundary conditions for the unstructured backend.

function validate_unstruct_boundary_support(block::UnstructBlock)
    supported = @static if equation_type == :MHD
        Set((
            0,
            Int(BC_INTERBLOCK),
            Int(BC_PERIODIC),
            Int(BC_ZERO_GRADIENT),
            Int(BC_SUPERSONIC_OUTFLOW),
        ))
    else
        Set((
            0,
            Int(BC_INTERBLOCK),
            Int(BC_PERIODIC),
            Int(BC_SUPERSONIC_INFLOW),
            Int(BC_SUPERSONIC_OUTFLOW),
            Int(BC_FARFIELD),
            Int(BC_SYMMETRY),
            Int(BC_SLIP_WALL),
            Int(BC_ISOTHERMAL_WALL),
            Int(BC_ADIABATIC_WALL),
            Int(BC_ZERO_GRADIENT),
        ))
    end
    boundary_ids = Array(block.face_bc_id)
    unsupported = sort!(unique(filter(
        boundary_id -> !(boundary_id in supported), boundary_ids,
    )))
    isempty(unsupported) || throw(ArgumentError(
        "unsupported unstructured boundary IDs: $(join(unsupported, ", "))",
    ))
    @static if equation_type != :MHD
        isothermal_faces = findall(==(Int(BC_ISOTHERMAL_WALL)), boundary_ids)
        if !isempty(isothermal_faces)
            params = Array(block.face_bc_params)
            has_tw_col = size(params, 2) >= BCP_TW
            for f in isothermal_faces
                tw_param = has_tw_col ? params[f, BCP_TW] : zero(FT)
                (isfinite(tw_param) && tw_param >= zero(FT)) || throw(ArgumentError(
                    "unstructured BC_ISOTHERMAL_WALL face $f has invalid face_bc_params[:, BCP_TW]=$tw_param",
                ))
                tw_eff = tw_param > zero(FT) ? tw_param : Tw
                (isfinite(tw_eff) && tw_eff > zero(FT)) || throw(ArgumentError(
                    "unstructured BC_ISOTHERMAL_WALL face $f requires finite positive wall temperature (face param or Tw); got $tw_eff",
                ))
            end
        end
    end
    inflow_or_farfield = findall(
        id -> id == Int(BC_SUPERSONIC_INFLOW) || id == Int(BC_FARFIELD),
        boundary_ids,
    )
    if !isempty(inflow_or_farfield)
        params = Array(block.face_bc_params)
        size(params, 2) >= BCP_P_INF || throw(ArgumentError(
            "unstructured BC_SUPERSONIC_INFLOW/BC_FARFIELD requires at least $BCP_P_INF columns in face_bc_params",
        ))
        for f in inflow_or_farfield
            rho_inf = params[f, BCP_RHO_INF]
            p_inf = params[f, BCP_P_INF]
            u_inf = params[f, BCP_U_INF]
            v_inf = params[f, BCP_V_INF]
            w_inf = params[f, BCP_W_INF]
            (isfinite(rho_inf) && rho_inf > zero(FT) &&
             isfinite(p_inf) && p_inf > zero(FT) &&
             isfinite(u_inf) && isfinite(v_inf) && isfinite(w_inf)) ||
                throw(ArgumentError(
                    "unstructured BC_SUPERSONIC_INFLOW/BC_FARFIELD face $f requires finite positive " *
                    "rho_inf and p_inf and finite freestream velocity in face_bc_params; " *
                    "got rho_inf=$rho_inf, p_inf=$p_inf",
                ))
        end
    end
    periodic_face_count = count(==(Int(BC_PERIODIC)), boundary_ids)
    paired_face_count=2*length(block.periodic_face_primary)
    if block.partition===nothing
        periodic_face_count == paired_face_count || throw(ArgumentError(
            "periodic unstructured faces require an explicit paired-face map"))
    else
        paired_face_count<=periodic_face_count || throw(ArgumentError(
            "partitioned periodic paired-face count exceeds periodic face count"))
        periodic_face_count==length(block.periodic_ghost_cells) ||
            throw(ArgumentError(
                "every partitioned periodic face requires a ghost/source map"))
    end
    return
end

@inline function _unstruct_face_wall_temperature(parameters, face)
    if parameters !== nothing && size(parameters, 2) >= BCP_TW
        @inbounds tw_param = parameters[face, BCP_TW]
        if tw_param > zero(FT)
            return tw_param
        end
    end
    return Tw
end

@inline function unstruct_boundary_primitive(interior, boundary_id, parameters, face,
                                            nx, ny, nz, thermal_ghost=true)
    density, velocity_x, velocity_y, velocity_z, pressure = interior
    if boundary_id == Int(BC_SUPERSONIC_INFLOW)
        @inbounds return SVector{5,FT}(
            parameters[face,BCP_RHO_INF], parameters[face,BCP_U_INF],
            parameters[face,BCP_V_INF], parameters[face,BCP_W_INF],
            parameters[face,BCP_P_INF],
        )
    elseif boundary_id == Int(BC_FARFIELD)
        @inbounds rho_inf = parameters[face,BCP_RHO_INF]
        @inbounds u_inf = parameters[face,BCP_U_INF]
        @inbounds v_inf = parameters[face,BCP_V_INF]
        @inbounds w_inf = parameters[face,BCP_W_INF]
        @inbounds p_inf = parameters[face,BCP_P_INF]
        nmag = sqrt(nx*nx + ny*ny + nz*nz)
        valid_inputs = isfinite(density) && density > zero(FT) &&
            isfinite(pressure) && pressure > zero(FT) &&
            isfinite(velocity_x) && isfinite(velocity_y) && isfinite(velocity_z) &&
            isfinite(rho_inf) && rho_inf > zero(FT) &&
            isfinite(p_inf) && p_inf > zero(FT) &&
            isfinite(u_inf) && isfinite(v_inf) && isfinite(w_inf) &&
            isfinite(nmag) && nmag > zero(FT)
        valid_inputs || return SVector{5,FT}(FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN))
        nx_o = nx / nmag
        ny_o = ny / nmag
        nz_o = nz / nmag
        un_i = velocity_x*nx_o + velocity_y*ny_o + velocity_z*nz_o
        un_inf = u_inf*nx_o + v_inf*ny_o + w_inf*nz_o
        @static if @isdefined(isothermal_mhd) && isothermal_mhd
            c0 = sqrt(FT(Rg) * FT(isothermal_temperature))
            if un_i >= c0
                return SVector{5,FT}(density, velocity_x, velocity_y, velocity_z, c0*c0*density)
            elseif un_i <= -c0
                return SVector{5,FT}(rho_inf, u_inf, v_inf, w_inf, c0*c0*rho_inf)
            end
            Rp = un_i + c0 * log(density)
            Rm = un_inf - c0 * log(rho_inf)
            un_g = FT(0.5) * (Rp + Rm)
            rho_g = exp(FT(0.5) * (Rp - Rm) / c0)
            p_g = c0 * c0 * rho_g
            if un_g >= zero(FT)
                ut_x = velocity_x - un_i * nx_o
                ut_y = velocity_y - un_i * ny_o
                ut_z = velocity_z - un_i * nz_o
            else
                ut_x = u_inf - un_inf * nx_o
                ut_y = v_inf - un_inf * ny_o
                ut_z = w_inf - un_inf * nz_o
            end
            u_g = ut_x + un_g * nx_o
            v_g = ut_y + un_g * ny_o
            w_g = ut_z + un_g * nz_o
            if !(isfinite(rho_g) && rho_g > zero(FT) && isfinite(p_g) && p_g > zero(FT) &&
                 isfinite(u_g) && isfinite(v_g) && isfinite(w_g))
                return SVector{5,FT}(FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN))
            end
            return SVector{5,FT}(rho_g, u_g, v_g, w_g, p_g)
        else
            g = FT(γ)
            c_i = sqrt(g * pressure / density)
            c_inf = sqrt(g * p_inf / rho_inf)
            if un_i >= c_i
                return SVector{5,FT}(density, velocity_x, velocity_y, velocity_z, pressure)
            elseif un_i <= -c_i
                return SVector{5,FT}(rho_inf, u_inf, v_inf, w_inf, p_inf)
            end
            Kgm = g - one(FT)
            inv_Kgm = one(FT) / Kgm
            Rp = un_i + FT(2) * c_i * inv_Kgm
            Rm = un_inf - FT(2) * c_inf * inv_Kgm
            un_g = FT(0.5) * (Rp + Rm)
            c_g = FT(0.25) * Kgm * (Rp - Rm)
            if un_g >= zero(FT)
                S_g = pressure / (density^g)
                ut_x = velocity_x - un_i * nx_o
                ut_y = velocity_y - un_i * ny_o
                ut_z = velocity_z - un_i * nz_o
            else
                S_g = p_inf / (rho_inf^g)
                ut_x = u_inf - un_inf * nx_o
                ut_y = v_inf - un_inf * ny_o
                ut_z = w_inf - un_inf * nz_o
            end
            if !(isfinite(c_g) && c_g > zero(FT) && isfinite(S_g) && S_g > zero(FT))
                return SVector{5,FT}(FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN))
            end
            rho_g = exp(log((c_g * c_g) / (g * S_g)) * inv_Kgm)
            p_g = rho_g * c_g * c_g / g
            u_g = ut_x + un_g * nx_o
            v_g = ut_y + un_g * ny_o
            w_g = ut_z + un_g * nz_o
            if !(isfinite(rho_g) && rho_g > zero(FT) && isfinite(p_g) && p_g > zero(FT) &&
                 isfinite(u_g) && isfinite(v_g) && isfinite(w_g))
                return SVector{5,FT}(FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN))
            end
            return SVector{5,FT}(rho_g, u_g, v_g, w_g, p_g)
        end
    elseif boundary_id == Int(BC_SYMMETRY) || boundary_id == Int(BC_SLIP_WALL)
        normal_velocity = velocity_x*nx + velocity_y*ny + velocity_z*nz
        velocity_x -= FT(2)*normal_velocity*nx
        velocity_y -= FT(2)*normal_velocity*ny
        velocity_z -= FT(2)*normal_velocity*nz
    elseif boundary_id == Int(BC_ISOTHERMAL_WALL) || boundary_id == Int(BC_ADIABATIC_WALL)
        velocity_x = -velocity_x
        velocity_y = -velocity_y
        velocity_z = -velocity_z
        if thermal_ghost && boundary_id == Int(BC_ISOTHERMAL_WALL)
            interior_temperature = pressure/(density*Rg)
            tw_face = _unstruct_face_wall_temperature(parameters, face)
            if isfinite(interior_temperature) && interior_temperature > zero(FT) &&
               isfinite(tw_face) && tw_face > zero(FT)
                temperature = max(FT(2)*tw_face - interior_temperature, FT(0.1)*tw_face)
                density = pressure/(Rg*temperature)
            else
                density = FT(NaN)
            end
        end
    end
    return SVector{5,FT}(density, velocity_x, velocity_y, velocity_z, pressure)
end

function fill_unstruct_ghost_kernel!(
    Q, U, face_L, face_R,
    face_nx, face_ny, face_nz,
    face_bc_id, face_bc_params, nface::Int,
)
    face = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    face > nface && return
    @inbounds boundary_id = face_bc_id[face]
    if boundary_id == 0 || boundary_id == Int(BC_PERIODIC) ||
       boundary_id == Int(BC_INTERBLOCK)
        return
    end

    @inbounds left = face_L[face]
    @inbounds ghost = face_R[face]
    @inbounds density = Q[left,1]
    @inbounds velocity_x = Q[left,2]
    @inbounds velocity_y = Q[left,3]
    @inbounds velocity_z = Q[left,4]
    @inbounds pressure = Q[left,5]
    temperature = pressure/(density*Rg)

    @static if equation_type == :compressible
        interior = SVector{5,FT}(density, velocity_x, velocity_y, velocity_z, pressure)
        @inbounds density, velocity_x, velocity_y, velocity_z, pressure =
            unstruct_boundary_primitive(interior,boundary_id,face_bc_params,face,
                face_nx[face],face_ny[face],face_nz[face])
        temperature = pressure/(density*Rg)
        total_energy = pressure/(γ - one(FT)) + FT(0.5)*density*(
            velocity_x^2 + velocity_y^2 + velocity_z^2)
        @inbounds begin
            Q[ghost,1] = density
            Q[ghost,2] = velocity_x
            Q[ghost,3] = velocity_y
            Q[ghost,4] = velocity_z
            Q[ghost,5] = pressure
            Q[ghost,6] = temperature
            U[ghost,1] = density
            U[ghost,2] = density*velocity_x
            U[ghost,3] = density*velocity_y
            U[ghost,4] = density*velocity_z
            U[ghost,5] = total_energy
        end
    else
        @inbounds primitive = SVector{10,FT}(
            density, velocity_x, velocity_y, velocity_z, pressure,
            Q[left,6], Q[left,7], Q[left,8], Q[left,9], Q[left,10],
        )
        conservative = mhd_primitive_to_conservative(primitive, FT(γ))
        @inbounds for variable in 1:Nprim
            Q[ghost,variable] = primitive[variable]
        end
        @inbounds for variable in 1:Ncons
            U[ghost,variable] = conservative[variable]
        end
    end
    return
end

function fill_unstruct_ghost!(block::UnstructBlock)
    @gpu_launch threads=block.nthreads_face blocks=block.nb_face fill_unstruct_ghost_kernel!(
        block.Q, block.U, block.face_L, block.face_R,
        block.face_nx, block.face_ny, block.face_nz,
        block.face_bc_id, block.face_bc_params, block.nface,
    )
    fill_unstruct_periodic_state!(block)
    return
end

