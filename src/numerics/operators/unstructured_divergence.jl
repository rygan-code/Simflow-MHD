# Conservative residual, RK3 update, state conversion, and CFL kernels.

if !@isdefined(MHD_SI_UNITS_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end

if !@isdefined(POSITIVITY_POLICY_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "positivity_policy.jl"))
end

if !@isdefined(viscous)
    const viscous = false
end
if !@isdefined(resistive)
    const resistive = false
end
if !@isdefined(ct_mode)
    const ct_mode = false
end
if !@isdefined(η_mhd)
    const η_mhd = zero(FT)
end
const _UNSTRUCT_DISSIPATIVE_STATIC =
    (!@isdefined(ENABLE_VISCOUS_MODULE) || ENABLE_VISCOUS_MODULE) ||
    (!@isdefined(ENABLE_RESISTIVE_MODULE) || ENABLE_RESISTIVE_MODULE)

function unstruct_residual_kernel!(
    residual, F_faces, Fv_faces,
    cell_face_offset, cell_face_list, cell_face_sign,
    cell_vol, ncell::Int,
)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell && return
    @inbounds begin
        inverse_volume = inv(cell_vol[cell])
        first_face = cell_face_offset[cell]
        last_face = cell_face_offset[cell + 1] - Int32(1)
        for variable in 1:Ncons
            outward_flux = zero(FT)
            for entry in first_face:last_face
                face = cell_face_list[entry]
                face_flux = (_UNSTRUCT_DISSIPATIVE_STATIC && (viscous || resistive)) ?
                    (F_faces[face,variable] - Fv_faces[face,variable]) :
                    F_faces[face,variable]
                outward_flux += cell_face_sign[entry]*face_flux
            end
            residual[cell,variable] = -outward_flux*inverse_volume
        end
    end
    return
end

function _unstruct_rk_flux_update!(
    U, Un, F_faces, Fv_faces, cell_face_offset, cell_face_list,
    cell_face_sign, cell_vol, cell, time_step, rk_coefficient,
)
    @inbounds inverse_volume_time = time_step/cell_vol[cell]
    @inbounds first_face = cell_face_offset[cell]
    @inbounds last_face = cell_face_offset[cell + 1] - Int32(1)
    @inbounds for variable in 1:Ncons
        @static if equation_type == :MHD && ct_mode
            variable >= 6 && continue
        end
        outward_flux = zero(FT)
        for entry in first_face:last_face
            face = cell_face_list[entry]
            face_flux = (_UNSTRUCT_DISSIPATIVE_STATIC && (viscous || resistive)) ?
                (F_faces[face,variable] - Fv_faces[face,variable]) :
                F_faces[face,variable]
            outward_flux += cell_face_sign[entry]*face_flux
        end
        updated = U[cell,variable] - outward_flux*inverse_volume_time
        U[cell,variable] = Un[cell,variable] +
            rk_coefficient*(updated - Un[cell,variable])
    end
    return
end

function _unstruct_raw_thermodynamics(U, cell)
    @inbounds density = U[cell,1]
    valid_density = isfinite(density) && density > zero(FT)
    inverse_density = valid_density ? inv(density) : FT(NaN)
    @inbounds velocity_x = U[cell,2]*inverse_density
    @inbounds velocity_y = U[cell,3]*inverse_density
    @inbounds velocity_z = U[cell,4]*inverse_density
    kinetic = valid_density ? FT(0.5)*density*(
        velocity_x^2 + velocity_y^2 + velocity_z^2) : FT(NaN)
    @static if equation_type == :MHD
        @inbounds magnetic = FT(0.5)*INV_MU0_SI*(
            U[cell,6]^2 + U[cell,7]^2 + U[cell,8]^2)
    else
        magnetic = zero(FT)
    end
    @static if equation_type == :MHD && @isdefined(isothermal_mhd) && isothermal_mhd
        pressure = valid_density ?
            density*FT(Rg)*FT(isothermal_temperature) : FT(NaN)
        temperature = FT(isothermal_temperature)
    else
        @inbounds pressure = (γ - one(FT))*(U[cell,5] - kinetic - magnetic)
        temperature = pressure/(density*Rg)
    end
    return density, velocity_x, velocity_y, velocity_z, pressure, temperature, magnetic
end

function _store_unstruct_primitive!(Q, U, cell, state)
    density, velocity_x, velocity_y, velocity_z, pressure, temperature = state
    @inbounds begin
        Q[cell,1] = density
        Q[cell,2] = velocity_x
        Q[cell,3] = velocity_y
        Q[cell,4] = velocity_z
        Q[cell,5] = pressure
        Q[cell,6] = temperature
    end
    @static if equation_type == :MHD
        @inbounds begin
            Q[cell,7] = U[cell,6]
            Q[cell,8] = U[cell,7]
            Q[cell,9] = U[cell,8]
            Q[cell,10] = U[cell,9]
        end
    end
    return
end

function unstruct_div_rk_clip_prim_kernel!(
    U, Un, Q, F_faces, Fv_faces, cell_face_offset, cell_face_list,
    cell_face_sign, cell_vol, repair_count,
    time_step::FT, rk_coefficient::FT, ncell::Int,
)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell && return
    _unstruct_rk_flux_update!(
        U, Un, F_faces, Fv_faces, cell_face_offset, cell_face_list,
        cell_face_sign, cell_vol, cell, time_step, rk_coefficient,
    )
    raw = _unstruct_raw_thermodynamics(U, cell)
    density, velocity_x, velocity_y, velocity_z, pressure, temperature, _ = raw
    mhd_valid = @static if equation_type == :MHD
        @inbounds(isfinite(U[cell,6]) && isfinite(U[cell,7]) &&
                  isfinite(U[cell,8]) && isfinite(U[cell,9]))
    else
        true
    end
    if positivity_is_invalid(density, pressure) ||
       !(isfinite(velocity_x) && isfinite(velocity_y) && isfinite(velocity_z)) ||
       !mhd_valid
        gpu_atomic_add!(repair_count, 1, Int32(1))
        _store_unstruct_primitive!(Q, U, cell, (
            FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN),
        ))
        return
    end
    _store_unstruct_primitive!(Q, U, cell, (
        density, velocity_x, velocity_y, velocity_z, pressure, temperature,
    ))
    return
end

function unstruct_prim2c_kernel!(U, Q, ncell_tot::Int)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell_tot && return
    @static if equation_type == :MHD
        @inbounds primitive = SVector{10,FT}(
            Q[cell,1], Q[cell,2], Q[cell,3], Q[cell,4], Q[cell,5],
            Q[cell,6], Q[cell,7], Q[cell,8], Q[cell,9], Q[cell,10],
        )
        conservative = mhd_primitive_to_conservative(primitive, FT(γ))
        @inbounds for variable in 1:Ncons
            U[cell,variable] = conservative[variable]
        end
    else
        @inbounds begin
            density = Q[cell,1]
            velocity_x = Q[cell,2]
            velocity_y = Q[cell,3]
            velocity_z = Q[cell,4]
            pressure = Q[cell,5]
            U[cell,1] = density
            U[cell,2] = density*velocity_x
            U[cell,3] = density*velocity_y
            U[cell,4] = density*velocity_z
            U[cell,5] = pressure/(γ - one(FT)) + FT(0.5)*density*(
                velocity_x^2 + velocity_y^2 + velocity_z^2)
        end
    end
    return
end

function unstruct_c2prim_kernel!(Q, U, ncell_tot::Int, invalid_count=nothing)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell_tot && return
    @static if equation_type == :MHD && @isdefined(isothermal_mhd) && isothermal_mhd
        @inbounds density = U[cell,1]
        valid_density = isfinite(density) && density > zero(FT)
        inverse_density = valid_density ? inv(density) : FT(NaN)
        @inbounds velocity_x = U[cell,2]*inverse_density
        @inbounds velocity_y = U[cell,3]*inverse_density
        @inbounds velocity_z = U[cell,4]*inverse_density
        pressure = valid_density ?
            density*FT(Rg)*FT(isothermal_temperature) : FT(NaN)
        temperature = valid_density ? FT(isothermal_temperature) : FT(NaN)
    else
        density, velocity_x, velocity_y, velocity_z, pressure, temperature, _ =
            _unstruct_raw_thermodynamics(U, cell)
    end
    mhd_valid = @static if equation_type == :MHD
        @inbounds(isfinite(U[cell,6]) && isfinite(U[cell,7]) &&
                  isfinite(U[cell,8]) && isfinite(U[cell,9]))
    else
        true
    end
    if positivity_is_invalid(density, pressure) ||
       !(isfinite(velocity_x) && isfinite(velocity_y) && isfinite(velocity_z)) ||
       !mhd_valid
        invalid_count !== nothing && gpu_atomic_add!(invalid_count, 1, Int32(1))
        _store_unstruct_primitive!(Q, U, cell, (
            FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN), FT(NaN),
        ))
        return
    end
    _store_unstruct_primitive!(Q, U, cell, (
        density, velocity_x, velocity_y, velocity_z, pressure, temperature,
    ))
    return
end

function unstruct_compute_dt_kernel!(
    dt_arr, Q, cell_vol, cell_cx, cell_cy, cell_cz,
    face_area, face_nx, face_ny, face_nz, face_L, face_R,
    cell_face_offset, cell_face_list,
    ncell::Int, courant::FT, ch_glm::FT,
)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell && return
    @inbounds density = Q[cell,1]
    @inbounds pressure = Q[cell,5]
    @inbounds velocity_x = Q[cell,2]
    @inbounds velocity_y = Q[cell,3]
    @inbounds velocity_z = Q[cell,4]
    if positivity_is_invalid(density, pressure) ||
       !(isfinite(velocity_x) && isfinite(velocity_y) && isfinite(velocity_z))
        @inbounds dt_arr[cell] = FT(NaN)
        return
    end
    @static if equation_type == :MHD
        @inbounds bx = Q[cell,7]; @inbounds by = Q[cell,8]; @inbounds bz = Q[cell,9]
        magnetic_squared = bx*bx + by*by + bz*bz
        if !isfinite(magnetic_squared)
            @inbounds dt_arr[cell] = FT(NaN)
            return
        end
        sound_speed_squared = (@static if @isdefined(isothermal_mhd) && isothermal_mhd
            pressure/density
        else
            γ*pressure/density
        end)
        wave_speed = sqrt(sound_speed_squared + magnetic_squared*INV_MU0_SI/density)
    else
        wave_speed = sqrt(γ*pressure/density)
    end

    convective_radius = zero(FT)
    diffusive_radius = zero(FT)
    effective_diffusivity = zero(FT)
    @static if viscous
        @inbounds viscosity = unstruct_viscosity(Q[cell,6])
        if !isfinite(viscosity)
            @inbounds dt_arr[cell] = FT(NaN)
            return
        end
        effective_diffusivity = max(effective_diffusivity,
            (viscosity/density)*max(FT(4)/FT(3),γ/Pr))
    end
    @static if equation_type == :MHD && resistive
        effective_diffusivity = max(effective_diffusivity,FT(η_mhd))
    end
    @inbounds first_face = cell_face_offset[cell]
    @inbounds last_face = cell_face_offset[cell + 1] - Int32(1)
    @inbounds for entry in first_face:last_face
        face = cell_face_list[entry]
        normal_velocity = abs(
            velocity_x*face_nx[face] + velocity_y*face_ny[face] + velocity_z*face_nz[face])
        @static if equation_type == :MHD
            convective_radius += max(normal_velocity + wave_speed, ch_glm)*face_area[face]
        else
            convective_radius += (normal_velocity + wave_speed)*face_area[face]
        end
        @static if viscous || (equation_type == :MHD && resistive)
            other = face_L[face] == cell ? face_R[face] : face_L[face]
            dx = cell_cx[other] - cell_cx[cell]
            dy = cell_cy[other] - cell_cy[cell]
            dz = cell_cz[other] - cell_cz[cell]
            sd = max(abs(dx), max(abs(dy), abs(dz)))
            distance = sd > zero(FT) ?
                sd * sqrt((dx / sd)^2 + (dy / sd)^2 + (dz / sd)^2) : zero(FT)
            diffusive_radius += FT(2)*effective_diffusivity*face_area[face]/max(distance, eps(FT))
        end
    end
    @inbounds dt_arr[cell] = courant*cell_vol[cell]/
        max(convective_radius + diffusive_radius, eps(FT))
    return
end

function unstruct_compute_ch_kernel!(speed, Q, ncell::Int)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell && return
    @static if equation_type == :MHD
        @inbounds density = Q[cell,1]
        @inbounds pressure = Q[cell,5]
        @inbounds velocity_mag = sqrt(Q[cell,2]^2 + Q[cell,3]^2 + Q[cell,4]^2)
        @inbounds magnetic_squared = Q[cell,7]^2 + Q[cell,8]^2 + Q[cell,9]^2
        if positivity_is_invalid(density, pressure) ||
           !(isfinite(velocity_mag) && isfinite(magnetic_squared))
            @inbounds speed[cell] = FT(NaN)
            return
        end
        sound_speed_squared = (@static if @isdefined(isothermal_mhd) && isothermal_mhd
            pressure/density
        else
            γ*pressure/density
        end)
        @inbounds speed[cell] = velocity_mag + sqrt(
            sound_speed_squared + magnetic_squared*INV_MU0_SI/density,
        )
    else
        @inbounds speed[cell] = zero(FT)
    end
    return
end

function unstruct_glm_damping_kernel!(U, Q, time_step, ch, cr, ncell::Int)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell && return
    decay = exp(-time_step*ch/(cr + FT(1.0e-20)))
    @inbounds U[cell,9] *= decay
    @inbounds Q[cell,10] = U[cell,9]
    return
end

function unstruct_residual!(residual, block::UnstructBlock)
    return _unstruct_residual_arrays!(residual, block, block.F_faces, block.Fv_faces,
        block.cell_vol, block.ncell)
end

function _unstruct_residual_arrays!(residual, geometry, inviscid_flux, dissipative_flux,
                                   volume, ncell::Int)
    size(residual,1) >= ncell || throw(DimensionMismatch(
        "unstructured residual has too few cells"))
    size(residual,2) == Ncons || throw(DimensionMismatch(
        "unstructured residual must have Ncons=$Ncons columns"))
    blocks = cld(ncell, geometry.nthreads_cell)
    @gpu_launch threads=geometry.nthreads_cell blocks=blocks unstruct_residual_kernel!(
        residual, inviscid_flux, dissipative_flux,
        geometry.cell_face_offset, geometry.cell_face_list, geometry.cell_face_sign,
        volume, ncell,
    )
    return residual
end

function unstruct_div_rk_clip_prim!(block::UnstructBlock, time_step::FT,
                                    rk_coefficient::FT;
                                    step::Int=0, rk_stage::Int=0, comm=nothing)
    return _unstruct_div_rk_recovery_arrays!(block, block.U, block.Un, block.Q,
        block.F_faces, block.Fv_faces, block.cell_vol, block.ncell,
        time_step, rk_coefficient; step=step, rk_stage=rk_stage, comm=comm)
end

function _unstruct_div_rk_recovery_arrays!(geometry, conservative, rk_base, primitive,
                                          inviscid_flux, dissipative_flux, volume,
                                          ncell::Int, time_step::FT, rk_coefficient::FT;
                                          step::Int=0, rk_stage::Int=0, comm=nothing)
    repair_count = hasproperty(geometry, :positivity_count) ?
        geometry.positivity_count : gpu_zeros(Int32, 1)
    reset_positivity_diagnostics!(repair_count)
    if ncell > 0
        blocks = cld(ncell, geometry.nthreads_cell)
        @gpu_launch threads=geometry.nthreads_cell blocks=blocks unstruct_div_rk_clip_prim_kernel!(
            conservative, rk_base, primitive, inviscid_flux, dissipative_flux,
            geometry.cell_face_offset, geometry.cell_face_list, geometry.cell_face_sign,
            volume, repair_count,
            time_step, rk_coefficient, ncell,
        )
        gpu_sync()
    end
    return positivity_report_or_throw!(repair_count;
        context="unstructured block=$(geometry.id) step=$step RK=$rk_stage",
        comm=comm)
end

function unstruct_prim2c!(block::UnstructBlock)
    blocks = cld(block.ncell_tot, block.nthreads_cell)
    @gpu_launch threads=block.nthreads_cell blocks=blocks unstruct_prim2c_kernel!(
        block.U, block.Q, block.ncell_tot)
    return
end

function unstruct_c2prim!(block::UnstructBlock; owned_only::Bool=false, comm=nothing)
    count = owned_only ? block.ncell : block.ncell_tot
    blocks = cld(count, block.nthreads_cell)
    repair_count = hasproperty(block, :positivity_count) ?
        block.positivity_count : gpu_zeros(Int32, 1)
    reset_positivity_diagnostics!(repair_count)
    if count > 0
        @gpu_launch threads=block.nthreads_cell blocks=blocks unstruct_c2prim_kernel!(
            block.Q, block.U, count, repair_count)
        gpu_sync()
    end
    return positivity_report_or_throw!(repair_count;
        context="unstructured c2prim block=$(block.id)", comm=comm)
end

@inline function _unstruct_nan_min(a::T, b::T) where {T<:AbstractFloat}
    return ifelse(isnan(a) | isnan(b), T(NaN), ifelse(a < b, a, b))
end

@inline function _unstruct_nan_max(a::T, b::T) where {T<:AbstractFloat}
    return ifelse(isnan(a) | isnan(b), T(NaN), ifelse(a > b, a, b))
end

function unstruct_compute_dt!(block::UnstructBlock, courant::FT, ch_glm::FT=zero(FT))
    block.ncell <= 0 && return typemax(FT)
    blocks = cld(block.ncell, block.nthreads_cell)
    @gpu_launch threads=block.nthreads_cell blocks=blocks unstruct_compute_dt_kernel!(
        block.dt_arr, block.Q,
        block.cell_vol, block.cell_cx, block.cell_cy, block.cell_cz,
        block.face_area, block.face_nx, block.face_ny, block.face_nz,
        block.face_L, block.face_R,
        block.cell_face_offset, block.cell_face_list,
        block.ncell, courant, ch_glm,
    )
    return mapreduce(identity, _unstruct_nan_min, @view(block.dt_arr[1:block.ncell]);
                     init=typemax(FT))
end

function unstruct_compute_ch!(block::UnstructBlock)
    @static if equation_type == :MHD
        block.ncell <= 0 && return zero(FT)
        blocks = cld(block.ncell, block.nthreads_cell)
        @gpu_launch threads=block.nthreads_cell blocks=blocks unstruct_compute_ch_kernel!(
            block.dt_arr, block.Q, block.ncell)
        return mapreduce(identity, _unstruct_nan_max, @view(block.dt_arr[1:block.ncell]);
                         init=typemin(FT))
    else
        return zero(FT)
    end
end

function unstruct_apply_glm_damping!(block::UnstructBlock, time_step::FT, ch::FT)
    @static if equation_type == :MHD
        isfinite(cr_glm) && cr_glm > zero(FT) || throw(ArgumentError("cr_glm must be positive"))
        blocks = cld(block.ncell, block.nthreads_cell)
        @gpu_launch threads=block.nthreads_cell blocks=blocks unstruct_glm_damping_kernel!(
            block.U, block.Q, time_step, ch, cr_glm, block.ncell)
    end
    return
end
