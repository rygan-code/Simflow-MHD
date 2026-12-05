@inline function _ct_point6_lowbeta_anchor_hydro(
    hydro::SVector{6,T}, e_pert::T, background::SVector{3,T},
) where {T}
    _ = background
    # E_pert = U5 - M(B0) is stored directly in slot 5 for conditioned
    # recovery and subtracted using (B0·b + 0.5*|b|^2)/mu0 without ever
    # re-adding M(B0) in floating point.
    # Never mask a non-finite primary energy with a finite E_pert.
    slot5 = isfinite(hydro[5]) ? e_pert : hydro[5]
    return SVector{6,T}(
        hydro[1],hydro[2],hydro[3],hydro[4],slot5,hydro[6],
    )
end

@inline function _ct_troubled_preserve_point_pressure_hydro(
    hydro::SVector{6,T}, magnetic::SVector{3,T}, point_pressure::T,
    gamma::T, background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    # `hydro` is a finite-volume cell average while `magnetic` is the local
    # LSQ2 point field selected by the troubled-state fallback.  Combining the
    # two energies directly is not a valid point state and, at low beta, the
    # representation gap can be larger than the thermal energy.  Recompose the
    # temporary primitive anchor with the already accepted POINT6 pressure.
    # This writes Q only: the evolved conservative state and E_pert are not
    # changed, so this is an order/representation fallback rather than a floor.
    rho = hydro[1]
    if !(isfinite(rho) && rho > zero(T) && isfinite(hydro[5]) &&
         isfinite(point_pressure) && point_pressure > zero(T) &&
         isfinite(gamma) && gamma >= one(T) &&
         all(isfinite, magnetic) &&
         (background === nothing || all(isfinite, background)))
        return hydro
    end
    kinetic = T(0.5) * (
        hydro[2]^2 + hydro[3]^2 + hydro[4]^2
    ) / rho
    magnetic_energy = _ct_point6_magnetic_energy(magnetic, background)
    energy = @static if isothermal_mhd
        kinetic + magnetic_energy
    else
        gamma > one(T) || return hydro
        point_pressure / (gamma - one(T)) + kinetic + magnetic_energy
    end
    return SVector{6,T}(
        hydro[1], hydro[2], hydro[3], hydro[4], energy, hydro[6],
    )
end

@inline function _ct_select_troubled_point_state(
    level,ao_hydro,low_hydro,low_magnetic,gamma,
    ao_background::Union{Nothing,SVector{3,T}}=nothing,
    low_background::Union{Nothing,SVector{3,T}}=nothing,
) where {T}
    FT_loc=eltype(low_hydro)
    if level >= FT_loc(CT_TROUBLED_STRONG)
        return low_hydro,low_magnetic,zero(FT_loc),Int32(2)
    end
    if ct_point6_state_is_admissible(
        ao_hydro,low_magnetic,gamma,FT_loc(density_floor),FT_loc(pressure_floor),
        ao_background,
    )
        return ao_hydro,low_magnetic,one(FT_loc),Int32(1)
    end
    hydro,magnetic,theta,limited=ct_point6_convex_limit(
        ao_hydro,low_magnetic,low_hydro,low_magnetic,gamma,
        FT_loc(density_floor),FT_loc(pressure_floor),
        ao_background,low_background,
    )
    return hydro,magnetic,theta,limited ? Int32(2) : Int32(3)
end

@inline function _ct_store_troubled_q_local!(
    Q,U,E_pert,mask,inverse_volume,
    face_fluxes,background_fluxes,face_metrics,background_cell,
    positivity_meta,i,j,k,
    rho_e_aux=nothing,
)
    @inbounds level=mask[i,j,k]
    level >= eltype(mask)(CT_TROUBLED_RECOVERABLE) || return
    low_hydro=_ct_point6_cell_conservative(U,i,j,k)
    low_magnetic=_ct_recover_cell_b_from_face_fluxes(
        face_fluxes[1],face_fluxes[2],face_fluxes[3],
        face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
        CT_CELL_B_LSQ2,i,j,k,background_fluxes...,
    )
    low_background = background_cell === nothing ? nothing :
        _ct_recover_cell_b_from_face_fluxes(
            background_fluxes[1],background_fluxes[2],background_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_LSQ2,i,j,k,
        )
    low_conditioned = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && low_background !== nothing
    else
        false
    end
    low_cond_bg = low_conditioned ? low_background : nothing
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if low_conditioned
            @inbounds low_hydro = _ct_point6_lowbeta_anchor_hydro(
                low_hydro,E_pert[i,j,k],low_background,
            )
            @inbounds low_hydro =
                _ct_troubled_preserve_point_pressure_hydro(
                    low_hydro,low_magnetic,Q[i,j,k,5],FT(γ),low_cond_bg,
                )
        elseif E_pert === nothing && low_background !== nothing
            @inbounds low_hydro =
                _ct_troubled_preserve_point_pressure_hydro(
                    low_hydro,low_magnetic,Q[i,j,k,5],FT(γ),
                )
        end
    end
    if level >= eltype(mask)(CT_TROUBLED_STRONG)
        ao_hydro=low_hydro
    else
        x_ao,y_ao,z_ao,_,_,_=ct_point6_active_ao_coefficients(U,i,j,k)
        ao_hydro=_ct_local_lowbeta_ao_hydro(E_pert,low_background,
            U,inverse_volume,i,j,k,x_ao,y_ao,z_ao,
        )
    end
    hydro,magnetic,_,recovery_mode=_ct_select_troubled_point_state(
        level,ao_hydro,low_hydro,low_magnetic,FT(γ),low_cond_bg,low_cond_bg,
    )
    _ct_record_point6_recovery!(positivity_meta,recovery_mode)
    primitive=ct_mhd_point_conservative_to_primitive(
        hydro,magnetic,FT(γ),low_cond_bg,
    )
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing
            @inbounds q_carrier = rho_e_aux[i,j,k]
            min_p = @static if @isdefined(pressure_floor)
                FT(pressure_floor)
            else
                zero(FT)
            end
            primitive = _ct_point6_apply_dual_energy_pressure(
                primitive, q_carrier, FT(γ), min_p, recovery_mode,
            )
        end
    end
    if low_background !== nothing
        @inbounds begin
            background_cell[i,j,k,1]=low_background[1]
            background_cell[i,j,k,2]=low_background[2]
            background_cell[i,j,k,3]=low_background[3]
        end
    end
    temperature = (isfinite(primitive[1]) && primitive[1] > zero(FT)) ?
        primitive[5]/(primitive[1]*FT(Rg)) : FT(NaN)
    @inbounds begin
        Q[i,j,k,1]=primitive[1]; Q[i,j,k,2]=primitive[2]
        Q[i,j,k,3]=primitive[3]; Q[i,j,k,4]=primitive[4]
        Q[i,j,k,5]=primitive[5]; Q[i,j,k,6]=temperature
        Q[i,j,k,QBX]=primitive[6]; Q[i,j,k,QBY]=primitive[7]
        Q[i,j,k,QBZ]=primitive[8]; Q[i,j,k,QPSI]=primitive[9]
    end
    return
end

function ct_apply_troubled_q_kernel!(
    Q,U,E_pert,mask,inverse_volume,
    face_fluxes,background_fluxes,face_metrics,background_cell,
    positivity_meta,nxp,nyp,nzp,
    physical_faces::NTuple{6,Bool}=ntuple(_ -> true, Val(6)),
    rho_e_aux=nothing,
)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i>nxp || j>nyp || k>nzp) && return
    reach=Int32(2)
    touches_topology=
        (i<=reach && !physical_faces[1]) ||
        (i>nxp-reach && !physical_faces[2]) ||
        (j<=reach && !physical_faces[3]) ||
        (j>nyp-reach && !physical_faces[4]) ||
        (k<=reach && !physical_faces[5]) ||
        (k>nzp-reach && !physical_faces[6])
    touches_physical=
        (i<=reach && physical_faces[1]) ||
        (i>nxp-reach && physical_faces[2]) ||
        (j<=reach && physical_faces[3]) ||
        (j>nyp-reach && physical_faces[4]) ||
        (k<=reach && physical_faces[5]) ||
        (k>nzp-reach && physical_faces[6])
    (touches_topology && !touches_physical) && return
    _ct_store_troubled_q_local!(
        Q,U,E_pert,mask,inverse_volume,
        face_fluxes,background_fluxes,face_metrics,
        background_cell,positivity_meta,i+NG,j+NG,k+NG,
        rho_e_aux,
    )
    return
end

@inline function _ct_store_troubled_q_shell!(
    Q,U,E_pert,mask,background_cell,conservative_shell,
    inverse_volume,inverse_volume_shell,cell_layout,
    face_fluxes,face_shells,background_fluxes,background_shells,
    face_metrics,area_vector_shells,face_layout,positivity_meta,i,j,k,
    E_pert_shell=nothing,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
)
    @inbounds level=mask[i,j,k]
    level >= eltype(mask)(CT_TROUBLED_RECOVERABLE) || return
    low_hydro=ct_conservative_direct_shell(
        U,conservative_shell,cell_layout,i,j,k,
    )
    local_active = _ct_active_shell_offset(cell_layout,i,j,k) == 0
    low_magnetic = if local_active
        _ct_recover_cell_b_from_face_fluxes(
            face_fluxes[1],face_fluxes[2],face_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_LSQ2,i,j,k,background_fluxes...,
        )
    else
        ct_recover_cell_b_lsq2_shell(
            face_fluxes,face_shells,background_fluxes,background_shells,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
    end
    no_background = (nothing,nothing,nothing)
    low_background = background_cell === nothing ? nothing : if local_active
        _ct_recover_cell_b_from_face_fluxes(
            background_fluxes[1],background_fluxes[2],background_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_LSQ2,i,j,k,
        )
    else
        ct_recover_cell_b_lsq2_shell(
            background_fluxes,background_shells,
            no_background,no_background,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
    end
    low_conditioned = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && low_background !== nothing &&
            (E_pert_shell !== nothing || checkbounds(Bool, E_pert, i, j, k))
    else
        false
    end
    ao_conditioned = @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        E_pert !== nothing && low_background !== nothing &&
            (E_pert_shell !== nothing || _ct_shell_stencil_all_local(E_pert,cell_layout,i,j,k))
    else
        false
    end
    low_cond_bg = (low_conditioned && (level >= eltype(mask)(CT_TROUBLED_STRONG) || ao_conditioned)) ?
        low_background : nothing
    ao_cond_bg = (level >= eltype(mask)(CT_TROUBLED_STRONG) ? low_cond_bg : (ao_conditioned ? low_background : nothing))
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if low_conditioned
            low_e_pert = _ct_shell_scalar_value(
                E_pert,E_pert_shell,cell_layout,i,j,k,
            )
            if low_cond_bg === nothing
                # AO fallback lacked E_pert across its 5x5x5 stencil; align low_hydro to total energy.
                low_e_pert = low_e_pert + FT(0.5)*INV_MU0_SI*dot(low_background,low_background)
            end
            low_hydro = _ct_point6_lowbeta_anchor_hydro(
                low_hydro,low_e_pert,low_background,
            )
            @inbounds low_hydro =
                _ct_troubled_preserve_point_pressure_hydro(
                    low_hydro,low_magnetic,Q[i,j,k,5],FT(γ),low_cond_bg,
                )
        elseif background_cell !== nothing || low_background !== nothing
            @inbounds low_hydro =
                _ct_troubled_preserve_point_pressure_hydro(
                    low_hydro,low_magnetic,Q[i,j,k,5],FT(γ),
                )
        end
    end
    if level >= eltype(mask)(CT_TROUBLED_STRONG)
        ao_hydro=low_hydro
    else
        x_ao,y_ao,z_ao,_,_,_=ct_point6_shell_ao_coefficients(
            U,conservative_shell,cell_layout,i,j,k,
        )
        ao_hydro=_ct_shell_lowbeta_ao_hydro(E_pert,E_pert_shell,low_background,
            U,conservative_shell,inverse_volume,inverse_volume_shell,
            cell_layout,i,j,k,x_ao,y_ao,z_ao,
        )
    end
    hydro,magnetic,_,recovery_mode=_ct_select_troubled_point_state(
        level,ao_hydro,low_hydro,low_magnetic,FT(γ),ao_cond_bg,low_cond_bg,
    )
    _ct_record_point6_recovery!(positivity_meta,recovery_mode)
    primitive=ct_mhd_point_conservative_to_primitive(
        hydro,magnetic,FT(γ),ao_cond_bg,
    )
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing &&
           (rho_e_aux_shell !== nothing || checkbounds(Bool, rho_e_aux, i, j, k))
            q_carrier = _ct_shell_scalar_value(
                rho_e_aux, rho_e_aux_shell, cell_layout, i, j, k,
            )
            min_p = @static if @isdefined(pressure_floor)
                FT(pressure_floor)
            else
                zero(FT)
            end
            primitive = _ct_point6_apply_dual_energy_pressure(
                primitive, q_carrier, FT(γ), min_p, recovery_mode,
            )
        end
    end
    if background_cell !== nothing
        no_background=(nothing,nothing,nothing)
        background = low_background !== nothing ? low_background : ct_recover_cell_b_lsq2_shell(
            background_fluxes,background_shells,no_background,no_background,
            face_metrics,area_vector_shells,face_layout,i,j,k,
        )
        @inbounds begin
            background_cell[i,j,k,1]=background[1]
            background_cell[i,j,k,2]=background[2]
            background_cell[i,j,k,3]=background[3]
        end
    end
    temperature = (isfinite(primitive[1]) && primitive[1] > zero(FT)) ?
        primitive[5]/(primitive[1]*FT(Rg)) : FT(NaN)
    @inbounds begin
        Q[i,j,k,1]=primitive[1]; Q[i,j,k,2]=primitive[2]
        Q[i,j,k,3]=primitive[3]; Q[i,j,k,4]=primitive[4]
        Q[i,j,k,5]=primitive[5]; Q[i,j,k,6]=temperature
        Q[i,j,k,QBX]=primitive[6]; Q[i,j,k,QBY]=primitive[7]
        Q[i,j,k,QBZ]=primitive[8]; Q[i,j,k,QPSI]=primitive[9]
    end
    return
end

function ct_apply_troubled_q_ghost_kernel!(
    E_pert_shell,
    Q,U,E_pert,mask,background_cell,conservative_shell,
    inverse_volume,inverse_volume_shell,cell_layout,
    face_fluxes,face_shells,background_fluxes,background_shells,
    face_metrics,area_vector_shells,face_layout,positivity_meta,
    nxp,nyp,nzp,physical_faces,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
    comm_faces::NTuple{6,Bool}=ntuple(_ -> false, Val(6)),
)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i>nxp+2NG || j>nyp+2NG || k>nzp+2NG) && return
    if NG<i<=nxp+NG && NG<j<=nyp+NG && NG<k<=nzp+NG
        return
    end
    physical =
        (physical_faces[1] && i<=NG) ||
        (physical_faces[2] && i>nxp+NG) ||
        (physical_faces[3] && j<=NG) ||
        (physical_faces[4] && j>nyp+NG) ||
        (physical_faces[5] && k<=NG) ||
        (physical_faces[6] && k>nzp+NG)
    comm =
        (comm_faces[1] && i<=NG) ||
        (comm_faces[2] && i>nxp+NG) ||
        (comm_faces[3] && j<=NG) ||
        (comm_faces[4] && j>nyp+NG) ||
        (comm_faces[5] && k<=NG) ||
        (comm_faces[6] && k>nzp+NG)
    (physical && !comm) && return
    _ct_store_troubled_q_shell!(
        Q,U,E_pert,mask,background_cell,conservative_shell,
        inverse_volume,inverse_volume_shell,cell_layout,
        face_fluxes,face_shells,background_fluxes,background_shells,
        face_metrics,area_vector_shells,face_layout,positivity_meta,i,j,k,E_pert_shell,
        rho_e_aux,rho_e_aux_shell,
    )
    return
end

function ct_apply_troubled_q_topological_active_kernel!(
    E_pert_shell,
    Q,U,E_pert,mask,background_cell,conservative_shell,
    inverse_volume,inverse_volume_shell,cell_layout,
    face_fluxes,face_shells,background_fluxes,background_shells,
    face_metrics,area_vector_shells,face_layout,positivity_meta,
    nxp,nyp,nzp,physical_faces,
    rho_e_aux=nothing, rho_e_aux_shell=nothing,
)
    i=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    j=(blockIdx().y-Int32(1))*blockDim().y+threadIdx().y
    k=(blockIdx().z-Int32(1))*blockDim().z+threadIdx().z
    (i>nxp || j>nyp || k>nzp) && return
    reach=Int32(2)
    touches_topology=
        (i<=reach && !physical_faces[1]) ||
        (i>nxp-reach && !physical_faces[2]) ||
        (j<=reach && !physical_faces[3]) ||
        (j>nyp-reach && !physical_faces[4]) ||
        (k<=reach && !physical_faces[5]) ||
        (k>nzp-reach && !physical_faces[6])
    touches_physical=
        (i<=reach && physical_faces[1]) ||
        (i>nxp-reach && physical_faces[2]) ||
        (j<=reach && physical_faces[3]) ||
        (j>nyp-reach && physical_faces[4]) ||
        (k<=reach && physical_faces[5]) ||
        (k>nzp-reach && physical_faces[6])
    (touches_topology && !touches_physical) || return
    _ct_store_troubled_q_shell!(
        Q,U,E_pert,mask,background_cell,conservative_shell,
        inverse_volume,inverse_volume_shell,cell_layout,
        face_fluxes,face_shells,background_fluxes,background_shells,
        face_metrics,area_vector_shells,face_layout,positivity_meta,
        i+NG,j+NG,k+NG,E_pert_shell,
        rho_e_aux,rho_e_aux_shell,
    )
    return
end

function ct_apply_troubled_q!(
    b,halo,nxp,nyp,nzp;
    physical_faces::NTuple{6,Bool}=ntuple(_->false,Val(6)),
    positivity_meta=nothing,
    comm_faces::NTuple{6,Bool}=ntuple(_->false,Val(6)),
)
    face_fluxes=(b.Bx_face,b.By_face,b.Bz_face)
    background_fluxes=hasproperty(b,:B0x_face) ?
        (b.B0x_face,b.B0y_face,b.B0z_face) : (nothing,nothing,nothing)
    background_cell=hasproperty(b,:B0_cell) ? b.B0_cell : nothing
    energy_carrier=hasproperty(b,:E_pert) ? b.E_pert : nothing
    energy_shell=hasproperty(halo,:perturbation_energy_shell) ? halo.perturbation_energy_shell : nothing
    aux_carrier=hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing
    aux_shell=hasproperty(halo,:rho_e_aux_shell) ? halo.rho_e_aux_shell : nothing
    face_metrics=(
        (b.Areai,b.nxi,b.nyi,b.nzi),
        (b.Areaj,b.nxj,b.nyj,b.nzj),
        (b.Areak,b.nxk,b.nyk,b.nzk),
    )
    active_blocks=(
        cld(nxp,nthreads[1]),cld(nyp,nthreads[2]),cld(nzp,nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=active_blocks ct_apply_troubled_q_kernel!(
        b.Q,b.U,energy_carrier,b.ϕ,b.Vol,
        face_fluxes,background_fluxes,face_metrics,
        background_cell,positivity_meta,Int32(nxp),Int32(nyp),Int32(nzp),
        physical_faces,aux_carrier,
    )
    @gpu_launch threads=nthreads blocks=active_blocks ct_apply_troubled_q_topological_active_kernel!(
        energy_shell,
        b.Q,b.U,energy_carrier,b.ϕ,background_cell,halo.conservative_shell,
        b.Vol,halo.inverse_volume_shell,halo.cell_layout,
        face_fluxes,halo.face_b_shells,background_fluxes,
        halo.background_face_shells,face_metrics,halo.face_area_vector_shells,
        halo.face_layout,positivity_meta,Int32(nxp),Int32(nyp),Int32(nzp),
        physical_faces,aux_carrier,aux_shell,
    )
    total=(nxp+2NG,nyp+2NG,nzp+2NG)
    ghost_blocks=ntuple(axis->cld(total[axis],nthreads[axis]),Val(3))
    @gpu_launch threads=nthreads blocks=ghost_blocks ct_apply_troubled_q_ghost_kernel!(
        energy_shell,
        b.Q,b.U,energy_carrier,b.ϕ,background_cell,halo.conservative_shell,
        b.Vol,halo.inverse_volume_shell,halo.cell_layout,
        face_fluxes,halo.face_b_shells,background_fluxes,
        halo.background_face_shells,face_metrics,halo.face_area_vector_shells,
        halo.face_layout,positivity_meta,Int32(nxp),Int32(nyp),Int32(nzp),
        physical_faces,aux_carrier,aux_shell,comm_faces,
    )
    return nothing
end

