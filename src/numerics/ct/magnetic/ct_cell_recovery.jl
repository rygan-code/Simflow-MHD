# Recover cell magnetic and primitive states from staggered face fluxes.

@inline function _ct_recover_cell_b_from_face_fluxes(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode, ii, jj, kk,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    @inbounds if recovery_mode == CT_CELL_B_POINT6
        return ct_recover_cell_b_point6(
            Bx_face, By_face, Bz_face,
            B0x_face, B0y_face, B0z_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            ii, jj, kk,
        )
    end
    @inbounds begin
        area_i_lo = SVector(
            Areai[ii,jj,kk]*nxi[ii,jj,kk],
            Areai[ii,jj,kk]*nyi[ii,jj,kk],
            Areai[ii,jj,kk]*nzi[ii,jj,kk],
        )
        area_i_hi = SVector(
            Areai[ii+Int32(1),jj,kk]*nxi[ii+Int32(1),jj,kk],
            Areai[ii+Int32(1),jj,kk]*nyi[ii+Int32(1),jj,kk],
            Areai[ii+Int32(1),jj,kk]*nzi[ii+Int32(1),jj,kk],
        )
        area_j_lo = SVector(
            Areaj[ii,jj,kk]*nxj[ii,jj,kk],
            Areaj[ii,jj,kk]*nyj[ii,jj,kk],
            Areaj[ii,jj,kk]*nzj[ii,jj,kk],
        )
        area_j_hi = SVector(
            Areaj[ii,jj+Int32(1),kk]*nxj[ii,jj+Int32(1),kk],
            Areaj[ii,jj+Int32(1),kk]*nyj[ii,jj+Int32(1),kk],
            Areaj[ii,jj+Int32(1),kk]*nzj[ii,jj+Int32(1),kk],
        )
        area_k_lo = SVector(
            Areak[ii,jj,kk]*nxk[ii,jj,kk],
            Areak[ii,jj,kk]*nyk[ii,jj,kk],
            Areak[ii,jj,kk]*nzk[ii,jj,kk],
        )
        area_k_hi = SVector(
            Areak[ii,jj,kk+Int32(1)]*nxk[ii,jj,kk+Int32(1)],
            Areak[ii,jj,kk+Int32(1)]*nyk[ii,jj,kk+Int32(1)],
            Areak[ii,jj,kk+Int32(1)]*nzk[ii,jj,kk+Int32(1)],
        )
        return ct_recover_cell_b(
            area_i_lo, area_i_hi, area_j_lo, area_j_hi,
            area_k_lo, area_k_hi,
            _ct_total_face_flux(Bx_face, B0x_face, ii, jj, kk),
            _ct_total_face_flux(Bx_face, B0x_face, ii+Int32(1), jj, kk),
            _ct_total_face_flux(By_face, B0y_face, ii, jj, kk),
            _ct_total_face_flux(By_face, B0y_face, ii, jj+Int32(1), kk),
            _ct_total_face_flux(Bz_face, B0z_face, ii, jj, kk),
            _ct_total_face_flux(Bz_face, B0z_face, ii, jj, kk+Int32(1)),
        )
    end
end

# CT face fluxes are authoritative. This kernel only refreshes the derived
# cell-centered magnetic cache; it never changes conservative total energy.
function ct_recover_cell_b_kernel!(
    Q, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode, nxp, nyp, nzp, cell_offset,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp; return; end
    ii = i + cell_offset
    jj = j + cell_offset
    kk = k + cell_offset

    magnetic = _ct_recover_cell_b_from_face_fluxes(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        recovery_mode, ii, jj, kk,
        B0x_face, B0y_face, B0z_face,
    )

    @inbounds begin
        Q[ii,jj,kk,QBX] = magnetic[1]
        Q[ii,jj,kk,QBY] = magnetic[2]
        Q[ii,jj,kk,QBZ] = magnetic[3]
        Q[ii,jj,kk,QPSI] = zero(FT)
    end
    return
end

# Topological ghosts are reconstructed from the packed authoritative halo.
# Physical ghosts instead own local, boundary-filled face fluxes; recover only
# that disjoint region here after every face-B halo transaction is complete.
function ct_recover_physical_ghost_b_kernel!(
    Q, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    nxp, nyp, nzp, physical_faces,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    if i > nxp+2NG || j > nyp+2NG || k > nzp+2NG
        return
    end
    if NG < i <= nxp+NG && NG < j <= nyp+NG && NG < k <= nzp+NG
        return
    end
    physical =
        (physical_faces[1] && i <= NG) ||
        (physical_faces[2] && i > nxp+NG) ||
        (physical_faces[3] && j <= NG) ||
        (physical_faces[4] && j > nyp+NG) ||
        (physical_faces[5] && k <= NG) ||
        (physical_faces[6] && k > nzp+NG)
    physical || return

    magnetic = _ct_recover_cell_b_from_face_fluxes(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        CT_CELL_B_LSQ2, i, j, k,
        B0x_face, B0y_face, B0z_face,
    )
    @inbounds begin
        Q[i,j,k,QBX] = magnetic[1]
        Q[i,j,k,QBY] = magnetic[2]
        Q[i,j,k,QBZ] = magnetic[3]
        Q[i,j,k,QPSI] = zero(FT)
    end
    return
end

function ct_recover_physical_ghost_b!(
    b, nxp, nyp, nzp;
    physical_faces::NTuple{6,Bool},
)
    any(physical_faces) || return nothing
    background_faces = hasproperty(b,:B0x_face) ?
        (b.B0x_face,b.B0y_face,b.B0z_face) : (nothing,nothing,nothing)
    total = (nxp+2NG,nyp+2NG,nzp+2NG)
    blocks = ntuple(axis -> cld(total[axis],nthreads[axis]),Val(3))
    @gpu_launch threads=nthreads blocks=blocks ct_recover_physical_ghost_b_kernel!(
        b.Q,b.Bx_face,b.By_face,b.Bz_face,
        b.Areai,b.nxi,b.nyi,b.nzi,
        b.Areaj,b.nxj,b.nyj,b.nzj,
        b.Areak,b.nxk,b.nyk,b.nzk,
        Int32(nxp),Int32(nyp),Int32(nzp),physical_faces,
        background_faces...,
    )
    return nothing
end

function ct_recover_background_cell_b_kernel!(
    background_cell, B0x_face, B0y_face, B0z_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    recovery_mode, nxp, nyp, nzp, cell_offset,
)
    i = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1))*blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1))*blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp; return; end
    ii, jj, kk = i+cell_offset, j+cell_offset, k+cell_offset
    magnetic = _ct_recover_cell_b_from_face_fluxes(
        B0x_face, B0y_face, B0z_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        recovery_mode, ii, jj, kk,
    )
    @inbounds begin
        background_cell[ii,jj,kk,1] = magnetic[1]
        background_cell[ii,jj,kk,2] = magnetic[2]
        background_cell[ii,jj,kk,3] = magnetic[3]
    end
    return
end

include(joinpath(@__DIR__, "ct_cell_recovery_point6_shell.jl"))
include(joinpath(@__DIR__, "ct_cell_recovery_troubled.jl"))

@inline function ct_local_periodic_directions(
    bid,face_bc,block_nprocs,periodic_code,
)
    return ntuple(Val(3)) do direction
        low_face = 2direction - 1
        high_face = 2direction
        get(face_bc,(bid,low_face),Int32(-1)) == periodic_code &&
        get(face_bc,(bid,high_face),Int32(-1)) == periodic_code &&
        block_nprocs[bid+1][direction] == 1
    end
end

function _ct_launch_recover_cell_b!(
    b, recovery_mode::Int32,
    range_nxp::Int32, range_nyp::Int32, range_nzp::Int32,
    cell_offset::Int32,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(range_nxp, range_nyp, range_nzp) : nthreads
    nb = (
        cld(range_nxp, th[1]),
        cld(range_nyp, th[2]),
        cld(range_nzp, th[3]),
    )
    @gpu_launch threads=th blocks=nb ct_recover_cell_b_kernel!(
        b.Q, b.Bx_face, b.By_face, b.Bz_face,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        recovery_mode, range_nxp, range_nyp, range_nzp, cell_offset,
        B0x_face, B0y_face, B0z_face)
    return nothing
end

function ct_recover_cell_b!(
    b, nxp, nyp, nzp;
    recovery_mode::Int32=ct_cell_b_recovery,
    include_ghosts::Bool=false,
)
    recovery_mode in (CT_CELL_B_LSQ2, CT_CELL_B_POINT6) ||
        throw(ArgumentError("unknown CT cell-B recovery mode $recovery_mode"))
    background_faces = hasproperty(b, :B0x_face) ?
        (b.B0x_face, b.B0y_face, b.B0z_face) :
        (nothing, nothing, nothing)
    B0x_face, B0y_face, B0z_face = background_faces
    if include_ghosts && recovery_mode == CT_CELL_B_POINT6
        # POINT6 needs two face layers on the low side and three on the high
        # side. Those layers do not exist outside the padded allocation, so
        # use the local six-face LSQ2 recovery for every ghost cell and then
        # overwrite the interior with POINT6. This preserves high-order
        # interior semantics without an out-of-bounds ghost stencil.
        _ct_launch_recover_cell_b!(
            b, CT_CELL_B_LSQ2,
            Int32(nxp + 2*NG), Int32(nyp + 2*NG), Int32(nzp + 2*NG),
            Int32(0), B0x_face, B0y_face, B0z_face,
        )
        _ct_launch_recover_cell_b!(
            b, CT_CELL_B_POINT6,
            Int32(nxp), Int32(nyp), Int32(nzp), Int32(NG),
            B0x_face, B0y_face, B0z_face,
        )
    else
        _ct_launch_recover_cell_b!(
            b, recovery_mode,
            Int32(include_ghosts ? nxp + 2*NG : nxp),
            Int32(include_ghosts ? nyp + 2*NG : nyp),
            Int32(include_ghosts ? nzp + 2*NG : nzp),
            Int32(include_ghosts ? 0 : NG),
            B0x_face, B0y_face, B0z_face,
        )
    end
    return nothing
end

function _ct_launch_recover_background_cell_b!(
    b, recovery_mode::Int32,
    range_nxp::Int32, range_nyp::Int32, range_nzp::Int32,
    cell_offset::Int32,
)
    b.B0_cell === nothing && return nothing
    nb = (
        cld(range_nxp,nthreads[1]), cld(range_nyp,nthreads[2]),
        cld(range_nzp,nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb ct_recover_background_cell_b_kernel!(
        b.B0_cell, b.B0x_face, b.B0y_face, b.B0z_face,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        recovery_mode, range_nxp, range_nyp, range_nzp, cell_offset,
    )
    return nothing
end

"""Recover the fixed cell-centered `B0` cache from authoritative face fluxes."""
function ct_recover_background_cell_b!(
    b, nxp, nyp, nzp;
    recovery_mode::Int32=ct_cell_b_recovery,
    include_ghosts::Bool=true,
)
    b.B0_cell === nothing && return nothing
    recovery_mode in (CT_CELL_B_LSQ2,CT_CELL_B_POINT6) ||
        throw(ArgumentError("unknown CT background recovery mode $recovery_mode"))
    if include_ghosts && recovery_mode == CT_CELL_B_POINT6
        _ct_launch_recover_background_cell_b!(
            b,CT_CELL_B_LSQ2,
            Int32(nxp+2NG),Int32(nyp+2NG),Int32(nzp+2NG),Int32(0),
        )
        _ct_launch_recover_background_cell_b!(
            b,CT_CELL_B_POINT6,
            Int32(nxp),Int32(nyp),Int32(nzp),Int32(NG),
        )
    else
        _ct_launch_recover_background_cell_b!(
            b,recovery_mode,
            Int32(include_ghosts ? nxp+2NG : nxp),
            Int32(include_ghosts ? nyp+2NG : nyp),
            Int32(include_ghosts ? nzp+2NG : nzp),
            Int32(include_ghosts ? 0 : NG),
        )
    end
    return nothing
end


function ct_update_q_b_kernel!(Q, U, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp; return; end
    ii = i + NG; jj = j + NG; kk = k + NG

    @inbounds state = SVector{9,FT}(
        (
            U[ii, jj, kk, 1], U[ii, jj, kk, 2], U[ii, jj, kk, 3],
            U[ii, jj, kk, 4], U[ii, jj, kk, 5], Q[ii, jj, kk, QBX],
            Q[ii, jj, kk, QBY], Q[ii, jj, kk, QBZ], zero(FT),
        ),
    )
    ρ, kinetic, magnetic, ei, p_v = mhd_raw_thermo(state, γ)
    if !(isfinite(ρ) && ρ > zero(FT) && isfinite(p_v)) ||
       !(isfinite(state[2]) && isfinite(state[3]) && isfinite(state[4]))
        @inbounds begin
            Q[ii,jj,kk,1] = FT(NaN); Q[ii,jj,kk,2] = FT(NaN)
            Q[ii,jj,kk,3] = FT(NaN); Q[ii,jj,kk,4] = FT(NaN)
            Q[ii,jj,kk,5] = FT(NaN); Q[ii,jj,kk,6] = FT(NaN)
            Q[ii,jj,kk,QBX] = state[6]; Q[ii,jj,kk,QBY] = state[7]
            Q[ii,jj,kk,QBZ] = state[8]; Q[ii,jj,kk,QPSI] = zero(FT)
        end
        return
    end
    ρinv = one(FT) / ρ
    u_v = state[2] * ρinv
    v_v = state[3] * ρinv
    w_v = state[4] * ρinv
    T_v = p_v / (ρ * Rg)
    @inbounds begin
        Q[ii,jj,kk,1]=ρ; Q[ii,jj,kk,2]=u_v
        Q[ii,jj,kk,3]=v_v; Q[ii,jj,kk,4]=w_v
        Q[ii,jj,kk,5]=p_v; Q[ii,jj,kk,6]=T_v
        Q[ii,jj,kk,QBX]=state[6]; Q[ii,jj,kk,QBY]=state[7]
        Q[ii,jj,kk,QBZ]=state[8]; Q[ii,jj,kk,QPSI]=zero(FT)
    end
    return
end

function ct_update_q_point6_kernel!(
    Q, U, E_pert, inverse_volume,
    face_fluxes, background_fluxes, face_metrics, background_cell,
    point_anchor, positivity_meta, nxp, nyp, nzp,
    rho_e_aux=nothing,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp; return; end
    ii = i + NG; jj = j + NG; kk = k + NG
    candidate_hydro, x_ao, y_ao, z_ao,
    x_coefficients, y_coefficients, z_coefficients, used_ao =
        _ct_conservative_average_to_point_adaptive_details(
            U,inverse_volume,ii,jj,kk,
        )
    ao_hydro = used_ao ? candidate_hydro :
        ct_conservative_average_to_point_coefficients(
            U,inverse_volume,ii,jj,kk,x_ao,y_ao,z_ao,
        )
    low_hydro = _ct_point6_cell_conservative(U,ii,jj,kk)
    @inbounds high_magnetic = SVector{3,FT}(
        Q[ii, jj, kk, QBX],
        Q[ii, jj, kk, QBY],
        Q[ii, jj, kk, QBZ],
    )
    low_magnetic = _ct_recover_cell_b_from_face_fluxes(
        face_fluxes[1],face_fluxes[2],face_fluxes[3],
        face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
        CT_CELL_B_LSQ2,ii,jj,kk,background_fluxes...,
    )
    low_background = background_cell === nothing ? nothing :
        _ct_recover_cell_b_from_face_fluxes(
            background_fluxes[1],background_fluxes[2],background_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_LSQ2,ii,jj,kk,
        )
    high_background = background_cell === nothing ? nothing :
        _ct_recover_cell_b_from_face_fluxes(
            background_fluxes[1],background_fluxes[2],background_fluxes[3],
            face_metrics[1]...,face_metrics[2]...,face_metrics[3]...,
            CT_CELL_B_POINT6,ii,jj,kk,
        )
    high_cond_bg = nothing
    low_cond_bg = nothing
    @static if @isdefined(CT_LOWBETA_CONDITIONING) && CT_LOWBETA_CONDITIONING
        if E_pert !== nothing && high_background !== nothing
            candidate_e_pert = ct_scalar_average_to_point_coefficients(
                E_pert,inverse_volume,ii,jj,kk,
                x_coefficients,y_coefficients,z_coefficients,
            )
            candidate_hydro = _ct_point6_lowbeta_anchor_hydro(
                candidate_hydro,candidate_e_pert,high_background,
            )
            if used_ao
                ao_hydro = candidate_hydro
            else
                ao_e_pert = ct_scalar_average_to_point_coefficients(
                    E_pert,inverse_volume,ii,jj,kk,x_ao,y_ao,z_ao,
                )
                ao_hydro = _ct_point6_lowbeta_anchor_hydro(
                    ao_hydro,ao_e_pert,high_background,
                )
            end
            high_cond_bg = high_background
        end
        if E_pert !== nothing && low_background !== nothing
            @inbounds low_hydro = _ct_point6_lowbeta_anchor_hydro(
                low_hydro,E_pert[ii,jj,kk],low_background,
            )
            low_cond_bg = low_background
        end
    end
    q_carrier_point = @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) && CT_DUAL_INTERNAL_ENERGY
        if rho_e_aux !== nothing
            @inbounds rho_e_aux[ii, jj, kk]
        else
            nothing
        end
    else
        nothing
    end
    @static if !isothermal_mhd
        if point_anchor !== nothing && _ct_point6_current_low_is_admissible(
            low_hydro, low_magnetic, q_carrier_point, FT(γ),
            FT(density_floor), FT(pressure_floor), low_cond_bg,
        )
            @inbounds anchor_primitive = SVector{9,FT}(
                point_anchor[ii,jj,kk,1],
                point_anchor[ii,jj,kk,2],
                point_anchor[ii,jj,kk,3],
                point_anchor[ii,jj,kk,4],
                point_anchor[ii,jj,kk,5],
                point_anchor[ii,jj,kk,QBX],
                point_anchor[ii,jj,kk,QBY],
                point_anchor[ii,jj,kk,QBZ],
                point_anchor[ii,jj,kk,QPSI],
            )
            temporal_hydro,temporal_magnetic,temporal_valid =
                ct_point6_temporal_anchor_candidate(
                    anchor_primitive,high_magnetic,low_magnetic,FT(γ),
                    FT(density_floor),FT(pressure_floor),
                    high_cond_bg,low_cond_bg,
                )
            if temporal_valid
                low_hydro = temporal_hydro
                # Keep POINT6 when its trace is finite; otherwise the recovery
                # state follows the compact six-face CT trace selected above.
                low_magnetic = temporal_magnetic
                # Keep the frozen background in the identical representation
                # selected for the total magnetic trace.  Otherwise theta<1
                # blends B0 from LSQ2 while Q[B] remains POINT6, violating
                # Q[B]-B0=R(phi) even for exactly zero perturbation faces.
                if low_background !== nothing &&
                   _ct_point6_vector_is_finite(high_magnetic) &&
                   _ct_point6_vector_is_finite(high_background) &&
                   (high_cond_bg === nothing || _ct_point6_vector_is_finite(high_cond_bg))
                    low_background = high_background
                    high_cond_bg !== nothing && (low_cond_bg = high_cond_bg)
                end
            end
        end
    end
    theta, recovery_mode, primitive = _ct_point6_select_with_dual_energy(
        candidate_hydro, ao_hydro, low_hydro, high_magnetic, low_magnetic,
        q_carrier_point, FT(γ),
        FT(density_floor), FT(pressure_floor), used_ao,
        high_cond_bg, low_cond_bg,
    )
    _ct_record_point6_recovery!(positivity_meta, recovery_mode)
    if background_cell !== nothing
        background = high_background
        if theta < one(theta)
            background = _ct_point6_blend(
                low_background,high_background,theta,
            )
        end
        @inbounds begin
            background_cell[ii,jj,kk,1]=background[1]
            background_cell[ii,jj,kk,2]=background[2]
            background_cell[ii,jj,kk,3]=background[3]
        end
    end
    temperature = (isfinite(primitive[1]) && primitive[1] > zero(FT)) ?
        primitive[5] / (primitive[1] * FT(Rg)) : FT(NaN)
    @inbounds begin
        Q[ii, jj, kk, 1] = primitive[1]
        Q[ii, jj, kk, 2] = primitive[2]
        Q[ii, jj, kk, 3] = primitive[3]
        Q[ii, jj, kk, 4] = primitive[4]
        Q[ii, jj, kk, 5] = primitive[5]
        Q[ii, jj, kk, 6] = temperature
        Q[ii, jj, kk, QBX] = primitive[6]
        Q[ii, jj, kk, QBY] = primitive[7]
        Q[ii, jj, kk, QBZ] = primitive[8]
        Q[ii, jj, kk, QPSI] = zero(FT)
    end
    return
end

function ct_update_q_b!(
    b, nxp, nyp, nzp; positivity_meta=nothing, point_anchor=nothing,
)
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(nxp, nyp, nzp) : nthreads
    nb = (cld(nxp, th[1]), cld(nyp, th[2]), cld(nzp, th[3]))
    @static if isdefined(@__MODULE__, :ct_primitive_recovery) &&
               ct_primitive_recovery == CT_PRIMITIVE_POINT6
        face_fluxes = (b.Bx_face,b.By_face,b.Bz_face)
        background_fluxes = hasproperty(b,:B0x_face) ?
            (b.B0x_face,b.B0y_face,b.B0z_face) : (nothing,nothing,nothing)
        face_metrics = (
            (b.Areai,b.nxi,b.nyi,b.nzi),
            (b.Areaj,b.nxj,b.nyj,b.nzj),
            (b.Areak,b.nxk,b.nyk,b.nzk),
        )
        background_cell = hasproperty(b,:B0_cell) ? b.B0_cell : nothing
        energy_carrier = hasproperty(b,:E_pert) ? b.E_pert : nothing
        aux_carrier = hasproperty(b,:rho_e_aux) ? b.rho_e_aux : nothing
        @gpu_launch threads=th blocks=nb ct_update_q_point6_kernel!(
            b.Q,b.U,energy_carrier,b.Vol,
            face_fluxes,background_fluxes,face_metrics,
            background_cell,point_anchor,positivity_meta,
            Int32(nxp),Int32(nyp),Int32(nzp),aux_carrier)
    else
        @gpu_launch threads=th blocks=nb ct_update_q_b_kernel!(
            b.Q, b.U, Int32(nxp), Int32(nyp), Int32(nzp))
    end
end
