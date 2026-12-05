if !@isdefined(CT_DIAGNOSTIC_OPTIONS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "config", "ct_diagnostic_options.jl"))
end

# interface_trace producer-native target-cell capture.
#
# This file is observational only.  It is included in the structured solver
# after `structured_reconstruction.jl`, where the compact producer schema and
# `_ct_interface_trace_face_slot` are defined.  The solver allocates these buffers only
# when CT_INTERFACE_TRACE_ENABLED is enabled.

const CT_INTERFACE_TRACE_FACEB_FIELDS = 24
const CT_INTERFACE_TRACE_BARRIER_FACE_FIELDS = 6
const CT_INTERFACE_TRACE_EDGE_EMF_FIELDS = 12
const CT_INTERFACE_TRACE_EX_SG07_FIELDS = 16

const CT_INTERFACE_TRACE_EX_FACE_Y_KM = 1
const CT_INTERFACE_TRACE_EX_FACE_Y_K = 2
const CT_INTERFACE_TRACE_EX_FACE_Z_JM = 3
const CT_INTERFACE_TRACE_EX_FACE_Z_J = 4
const CT_INTERFACE_TRACE_EX_CC_KM_JM = 5
const CT_INTERFACE_TRACE_EX_CC_KM_J = 6
const CT_INTERFACE_TRACE_EX_CC_K_JM = 7
const CT_INTERFACE_TRACE_EX_CC_K_J = 8
const CT_INTERFACE_TRACE_EX_WEIGHT_Y_KM = 9
const CT_INTERFACE_TRACE_EX_WEIGHT_Y_K = 10
const CT_INTERFACE_TRACE_EX_WEIGHT_Z_JM = 11
const CT_INTERFACE_TRACE_EX_WEIGHT_Z_J = 12
const CT_INTERFACE_TRACE_EX_EDGE_LENGTH = 13
const CT_INTERFACE_TRACE_EX_POINT_EMF = 14
const CT_INTERFACE_TRACE_EX_RECOMPUTED_LINE = 15
const CT_INTERFACE_TRACE_EX_RAW_LINE = 16

mutable struct CTInterfaceTraceScratch
    producer::Any
    faceb_before::Any
    faceb_after::Any
    faceb_barrier::Any
    edge_emf::Any
    ex_sg07::Any
    final_flux::Any
    prepared_step::Int
    prepared_stage::Int
end

function ct_interface_trace_scratch_new()
    return CTInterfaceTraceScratch(
        gpu_zeros(FT, 10, CT_INTERFACE_TRACE_CAPTURE_FIELDS),
        gpu_zeros(FT, CT_INTERFACE_TRACE_FACEB_FIELDS),
        gpu_zeros(FT, CT_INTERFACE_TRACE_FACEB_FIELDS),
        gpu_zeros(FT, CT_INTERFACE_TRACE_BARRIER_FACE_FIELDS),
        gpu_zeros(FT, CT_INTERFACE_TRACE_EDGE_EMF_FIELDS),
        gpu_zeros(FT, 4, CT_INTERFACE_TRACE_EX_SG07_FIELDS),
        gpu_zeros(FT, 6, Ncons),
        -1, -1,
    )
end

function ct_interface_trace_reset!(scratch::CTInterfaceTraceScratch)
    nan_value = FT(NaN)
    fill!(scratch.producer, nan_value)
    fill!(scratch.faceb_before, nan_value)
    fill!(scratch.faceb_after, nan_value)
    fill!(scratch.faceb_barrier, nan_value)
    fill!(scratch.edge_emf, nan_value)
    fill!(scratch.ex_sg07, nan_value)
    fill!(scratch.final_flux, nan_value)
    return nothing
end

function ct_interface_trace_prepare_stage!(scratch::CTInterfaceTraceScratch, step, stage)
    step_i = Int(step)
    stage_i = Int(stage)
    if scratch.prepared_step != step_i || scratch.prepared_stage != stage_i
        ct_interface_trace_reset!(scratch)
        scratch.prepared_step = step_i
        scratch.prepared_stage = stage_i
    end
    return nothing
end

function ct_interface_trace_global_to_local(
    cell, ox::Integer, oy::Integer, oz::Integer,
    nx::Integer, ny::Integer, nz::Integer,
)
    i, j, k = cell
    lo_i, hi_i = Int(ox) + 1, Int(ox) + Int(nx)
    lo_j, hi_j = Int(oy) + 1, Int(oy) + Int(ny)
    lo_k, hi_k = Int(oz) + 1, Int(oz) + Int(nz)
    if lo_i <= i <= hi_i && lo_j <= j <= hi_j && lo_k <= k <= hi_k
        return (true, i - Int(ox), j - Int(oy), k - Int(oz))
    end
    return (false, 0, 0, 0)
end

function ct_interface_trace_capture_config(blocks)
    (;block,cell,step,stage,interval,path,compact) = ct_interface_trace_options()
    lcell = (0, 0, 0)
    if haskey(blocks, block)
        b = blocks[block]
        owns, li, lj, lk = ct_interface_trace_global_to_local(
            cell, b.ox, b.oy, b.oz, b.Nx, b.Ny, b.Nz,
        )
        owns && (lcell = (li, lj, lk))
    end
    return (
        block=block, cell=cell, lcell=lcell, step=step, stage=stage,
        interval=interval, path=path, compact=compact,
    )
end

@inline function ct_interface_trace_target_matches(
    cfg, step::Integer, stage::Integer, block::Integer,
)
    step_matches = cfg !== nothing && (
        cfg.step == Int(step) ||
        (cfg.step == -1 && (Int(step) == 1 || Int(step) % cfg.interval == 0))
    )
    cfg !== nothing && cfg.block == Int(block) &&
        step_matches &&
        (cfg.stage == -1 || cfg.stage == Int(stage)) &&
        cfg.lcell != (0, 0, 0)
end

function ct_interface_trace_capture_schema()
    return (
        fields=CT_INTERFACE_TRACE_CAPTURE_FIELDS,
        face_slots=10,
        ncons=Ncons,
        nprim=Nprim,
        raw_ul=CT_INTERFACE_TRACE_CAPTURE_RAW_UL,
        raw_ur=CT_INTERFACE_TRACE_CAPTURE_RAW_UR,
        raw_ql=CT_INTERFACE_TRACE_CAPTURE_RAW_QL,
        raw_qr=CT_INTERFACE_TRACE_CAPTURE_RAW_QR,
        recon_ul=CT_INTERFACE_TRACE_CAPTURE_RECON_UL,
        recon_ur=CT_INTERFACE_TRACE_CAPTURE_RECON_UR,
        split_ul=CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL,
        split_ur=CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR,
        face_in_ul=CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL,
        face_in_ur=CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR,
        face_out_ul=CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL,
        face_out_ur=CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR,
        flux=CT_INTERFACE_TRACE_CAPTURE_FLUX,
        em_central=CT_INTERFACE_TRACE_CAPTURE_EM_CENTRAL,
        em_diss=CT_INTERFACE_TRACE_CAPTURE_EM_DISS,
        metadata=CT_INTERFACE_TRACE_CAPTURE_META_SOLVER:CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT,
    )
end

# Capture the same six face values, RK backup values, and oriented loop curls
# used by the existing local CT audit.  The explicit copy keeps interface_trace independent
# of whether that larger audit is enabled.
function ct_interface_trace_faceb_snapshot_kernel!(
    acc, Bx_face, By_face, Bz_face,
    Bx_face_n, By_face_n, Bz_face_n,
    Ex_edge, Ey_edge, Ez_edge,
    ii, jj, kk, mode::Int32,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    i = ii - Int32(NG)
    j = jj - Int32(NG)
    k = kk - Int32(NG)
    @inbounds begin
        if mode == Int32(1)
            acc[1] = Bx_face[ii, jj, kk]
            acc[2] = Bx_face[ii + Int32(1), jj, kk]
            acc[3] = By_face[ii, jj, kk]
            acc[4] = By_face[ii, jj + Int32(1), kk]
            acc[5] = Bz_face[ii, jj, kk]
            acc[6] = Bz_face[ii, jj, kk + Int32(1)]
            acc[7] = Bx_face_n[ii, jj, kk]
            acc[8] = Bx_face_n[ii + Int32(1), jj, kk]
            acc[9] = By_face_n[ii, jj, kk]
            acc[10] = By_face_n[ii, jj + Int32(1), kk]
            acc[11] = Bz_face_n[ii, jj, kk]
            acc[12] = Bz_face_n[ii, jj, kk + Int32(1)]
            acc[13] = (Ez_edge[i, j + Int32(1), k] - Ez_edge[i, j, k]) -
                      (Ey_edge[i, j, k + Int32(1)] - Ey_edge[i, j, k])
            acc[14] = (Ez_edge[i + Int32(1), j + Int32(1), k] -
                       Ez_edge[i + Int32(1), j, k]) -
                      (Ey_edge[i + Int32(1), j, k + Int32(1)] -
                       Ey_edge[i + Int32(1), j, k])
            acc[15] = (Ex_edge[i, j, k + Int32(1)] - Ex_edge[i, j, k]) -
                      (Ez_edge[i + Int32(1), j, k] - Ez_edge[i, j, k])
            acc[16] = (Ex_edge[i, j + Int32(1), k + Int32(1)] -
                       Ex_edge[i, j + Int32(1), k]) -
                      (Ez_edge[i + Int32(1), j + Int32(1), k] -
                       Ez_edge[i, j + Int32(1), k])
            acc[17] = (Ey_edge[i + Int32(1), j, k] - Ey_edge[i, j, k]) -
                      (Ex_edge[i, j + Int32(1), k] - Ex_edge[i, j, k])
            acc[18] = (Ey_edge[i + Int32(1), j, k + Int32(1)] -
                       Ey_edge[i, j, k + Int32(1)]) -
                      (Ex_edge[i, j + Int32(1), k + Int32(1)] -
                       Ex_edge[i, j, k + Int32(1)])
        else
            acc[19] = Bx_face[ii, jj, kk]
            acc[20] = Bx_face[ii + Int32(1), jj, kk]
            acc[21] = By_face[ii, jj, kk]
            acc[22] = By_face[ii, jj + Int32(1), kk]
            acc[23] = Bz_face[ii, jj, kk]
            acc[24] = Bz_face[ii, jj, kk + Int32(1)]
        end
    end
    return
end

function ct_interface_trace_snapshot_faceb!(acc, b, cell_local, mode::Int32)
    li, lj, lk = cell_local
    ii = Int32(li) + Int32(NG)
    jj = Int32(lj) + Int32(NG)
    kk = Int32(lk) + Int32(NG)
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_interface_trace_faceb_snapshot_kernel!(
        acc, b.Bx_face, b.By_face, b.Bz_face,
        b.Bx_face_n, b.By_face_n, b.Bz_face_n,
        b.Ex_edge, b.Ey_edge, b.Ez_edge,
        ii, jj, kk, mode,
    )
    gpu_sync()
    return nothing
end

function ct_interface_trace_barrier_faceb_snapshot_kernel!(
    acc, Bx_face, By_face, Bz_face, ii, jj, kk,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    @inbounds begin
        acc[1] = Bx_face[ii, jj, kk]
        acc[2] = Bx_face[ii + Int32(1), jj, kk]
        acc[3] = By_face[ii, jj, kk]
        acc[4] = By_face[ii, jj + Int32(1), kk]
        acc[5] = Bz_face[ii, jj, kk]
        acc[6] = Bz_face[ii, jj, kk + Int32(1)]
    end
    return
end

function ct_interface_trace_snapshot_barrier_faceb!(acc, b, cell_local)
    li, lj, lk = cell_local
    ii = Int32(li) + Int32(NG)
    jj = Int32(lj) + Int32(NG)
    kk = Int32(lk) + Int32(NG)
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_interface_trace_barrier_faceb_snapshot_kernel!(
        acc, b.Bx_face, b.By_face, b.Bz_face, ii, jj, kk,
    )
    gpu_sync()
    return nothing
end

function ct_interface_trace_edge_emf_snapshot_kernel!(acc, Ex_edge, Ey_edge, Ez_edge, i, j, k)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    @inbounds begin
        # x-oriented edges: z-low/high at y-low/high.
        acc[1] = Ex_edge[i, j, k]
        acc[2] = Ex_edge[i, j + Int32(1), k]
        acc[3] = Ex_edge[i, j, k + Int32(1)]
        acc[4] = Ex_edge[i, j + Int32(1), k + Int32(1)]
        # y-oriented edges: x-low/high at z-low/high.
        acc[5] = Ey_edge[i, j, k]
        acc[6] = Ey_edge[i + Int32(1), j, k]
        acc[7] = Ey_edge[i, j, k + Int32(1)]
        acc[8] = Ey_edge[i + Int32(1), j, k + Int32(1)]
        # z-oriented edges: x-low/high at y-low/high.
        acc[9] = Ez_edge[i, j, k]
        acc[10] = Ez_edge[i + Int32(1), j, k]
        acc[11] = Ez_edge[i, j + Int32(1), k]
        acc[12] = Ez_edge[i + Int32(1), j + Int32(1), k]
    end
    return
end

function ct_interface_trace_snapshot_edge_emf!(acc, b, cell_local)
    li, lj, lk = cell_local
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_interface_trace_edge_emf_snapshot_kernel!(
        acc, b.Ex_edge, b.Ey_edge, b.Ez_edge,
        Int32(li), Int32(lj), Int32(lk),
    )
    gpu_sync()
    return nothing
end

@inline function ct_interface_trace_store_ex_sg07_row!(
    acc, row,
    ex_yf_km, ex_yf_k, ex_zf_jm, ex_zf_j,
    cc_km_jm, cc_km_j, cc_k_jm, cc_k_j,
    w_yf_km, w_yf_k, w_zf_jm, w_zf_j,
    edge_length, raw_line_emf,
)
    point_emf = ct_sg07_edge_emf(
        ex_yf_km, ex_yf_k, ex_zf_jm, ex_zf_j,
        cc_km_jm, cc_km_j, cc_k_jm, cc_k_j,
        w_yf_km, w_yf_k, w_zf_jm, w_zf_j,
    )
    @inbounds begin
        acc[row, CT_INTERFACE_TRACE_EX_FACE_Y_KM] = ex_yf_km
        acc[row, CT_INTERFACE_TRACE_EX_FACE_Y_K] = ex_yf_k
        acc[row, CT_INTERFACE_TRACE_EX_FACE_Z_JM] = ex_zf_jm
        acc[row, CT_INTERFACE_TRACE_EX_FACE_Z_J] = ex_zf_j
        acc[row, CT_INTERFACE_TRACE_EX_CC_KM_JM] = cc_km_jm
        acc[row, CT_INTERFACE_TRACE_EX_CC_KM_J] = cc_km_j
        acc[row, CT_INTERFACE_TRACE_EX_CC_K_JM] = cc_k_jm
        acc[row, CT_INTERFACE_TRACE_EX_CC_K_J] = cc_k_j
        acc[row, CT_INTERFACE_TRACE_EX_WEIGHT_Y_KM] = w_yf_km
        acc[row, CT_INTERFACE_TRACE_EX_WEIGHT_Y_K] = w_yf_k
        acc[row, CT_INTERFACE_TRACE_EX_WEIGHT_Z_JM] = w_zf_jm
        acc[row, CT_INTERFACE_TRACE_EX_WEIGHT_Z_J] = w_zf_j
        acc[row, CT_INTERFACE_TRACE_EX_EDGE_LENGTH] = edge_length
        acc[row, CT_INTERFACE_TRACE_EX_POINT_EMF] = point_emf
        acc[row, CT_INTERFACE_TRACE_EX_RECOMPUTED_LINE] = edge_length * point_emf
        acc[row, CT_INTERFACE_TRACE_EX_RAW_LINE] = raw_line_emf
    end
    return nothing
end

function ct_interface_trace_ex_sg07_snapshot_kernel!(
    acc, Ex_edge,
    Fy, Fz, rho_sum_y, rho_sum_z, U_stage,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Vol, x, y, z, dt, Q_stage,
    cell_i, cell_j, cell_k, flux_halo,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end

    ng = Int32(NG)
    @inbounds for row in Int32(1):Int32(4)
        edge_j = cell_j + (row == Int32(2) || row == Int32(4) ? Int32(1) : Int32(0))
        edge_k = cell_k + (row >= Int32(3) ? Int32(1) : Int32(0))
        ni, nj, nk = cell_i + ng, edge_j + ng, edge_k + ng
        tx, ty, tz, edge_length = ct_edge_geometry(
            x[ni+Int32(1),nj,nk] - x[ni,nj,nk],
            y[ni+Int32(1),nj,nk] - y[ni,nj,nk],
            z[ni+Int32(1),nj,nk] - z[ni,nj,nk],
        )
        (yf_km, yf_k), (zf_jm, zf_j) = ct_ex_face_flux_indices(
            cell_i, edge_j, edge_k, flux_halo,
        )
        ex_yf_km, w_yf_km = ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage,
            Areaj, nxj, nyj, nzj, Vol,
            yf_km, tx, ty, tz, dt, flux_halo,
        )
        ex_yf_k, w_yf_k = ct_yface_edge_data(
            Fy, rho_sum_y, U_stage, Q_stage,
            Areaj, nxj, nyj, nzj, Vol,
            yf_k, tx, ty, tz, dt, flux_halo,
        )
        ex_zf_jm, w_zf_jm = ct_zface_edge_data(
            Fz, rho_sum_z, U_stage, Q_stage,
            Areak, nxk, nyk, nzk, Vol,
            zf_jm, tx, ty, tz, dt, flux_halo,
        )
        ex_zf_j, w_zf_j = ct_zface_edge_data(
            Fz, rho_sum_z, U_stage, Q_stage,
            Areak, nxk, nyk, nzk, Vol,
            zf_j, tx, ty, tz, dt, flux_halo,
        )
        cc_km_jm = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage,
            cell_i+ng, edge_j-Int32(1)+ng, edge_k-Int32(1)+ng,
            tx, ty, tz,
        )
        cc_km_j = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage,
            cell_i+ng, edge_j+ng, edge_k-Int32(1)+ng,
            tx, ty, tz,
        )
        cc_k_jm = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage,
            cell_i+ng, edge_j-Int32(1)+ng, edge_k+ng,
            tx, ty, tz,
        )
        cc_k_j = ct_cell_centered_edge_emf_from_state(
            U_stage, Q_stage,
            cell_i+ng, edge_j+ng, edge_k+ng,
            tx, ty, tz,
        )
        ct_interface_trace_store_ex_sg07_row!(
            acc, row,
            ex_yf_km, ex_yf_k, ex_zf_jm, ex_zf_j,
            cc_km_jm, cc_km_j, cc_k_jm, cc_k_j,
            w_yf_km, w_yf_k, w_zf_jm, w_zf_j,
            edge_length, Ex_edge[cell_i,edge_j,edge_k],
        )
    end
    return
end

function ct_interface_trace_snapshot_ex_sg07_inputs!(
    acc, b, Fy, Fz, rho_sum_y, rho_sum_z, dt, cell_local,
)
    li, lj, lk = cell_local
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_interface_trace_ex_sg07_snapshot_kernel!(
        acc, b.Ex_edge,
        Fy, Fz, rho_sum_y, rho_sum_z, b.U,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Vol, b.x, b.y, b.z, FT(dt), b.Q,
        Int32(li), Int32(lj), Int32(lk),
        Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
    )
    gpu_sync()
    return nothing
end

function ct_interface_trace_final_flux_snapshot_kernel!(
    acc, Fx, Fy, Fz, i, j, k, offset, direction::Int32,
)
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    @inbounds for n in 1:Ncons
        if direction == Int32(0) || direction == Int32(1)
            acc[1, n] = Fx[i, j + offset, k + offset, n]
            acc[2, n] = Fx[i + Int32(1), j + offset, k + offset, n]
        end
        if direction == Int32(0) || direction == Int32(2)
            acc[3, n] = Fy[i + offset, j, k + offset, n]
            acc[4, n] = Fy[i + offset, j + Int32(1), k + offset, n]
        end
        if direction == Int32(0) || direction == Int32(3)
            acc[5, n] = Fz[i + offset, j + offset, k, n]
            acc[6, n] = Fz[i + offset, j + offset, k + Int32(1), n]
        end
    end
    return
end

function ct_interface_trace_snapshot_final_flux!(
    acc, Fx, Fy, Fz, cell_local; direction::Integer=0,
)
    direction in 0:3 || throw(ArgumentError(
        "interface_trace final-flux snapshot direction must be 0, 1, 2, or 3",
    ))
    li, lj, lk = cell_local
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_interface_trace_final_flux_snapshot_kernel!(
        acc, Fx, Fy, Fz,
        Int32(li), Int32(lj), Int32(lk),
        Int32(STRUCTURED_FLUX_TANGENTIAL_HALO),
        Int32(direction),
    )
    gpu_sync()
    return nothing
end

@inline function _ct_interface_trace_printf_vector(io, label, values)
    print(io, " ", label, "=[")
    for n in eachindex(values)
        n > firstindex(values) && print(io, ',')
        @printf(io, "%.17e", Float64(values[n]))
    end
    print(io, "]")
    return nothing
end

function ct_interface_trace_emit_stage!(io, scratch::CTInterfaceTraceScratch;
                            step::Integer, stage::Integer, rank::Integer,
                            block::Integer, cell_local,
                            phase::AbstractString="face_barrier",
                            trigger_direction::Integer=0,
                            compact::Bool=false,
                            dt::Real=NaN,
                            rk_coeff::Real=NaN,
                            inv_volume::Real=NaN)
    io === nothing && return nothing
    producer = Array(scratch.producer)
    faceb_before = Array(scratch.faceb_before)
    faceb_after = Array(scratch.faceb_after)
    faceb_barrier = Array(scratch.faceb_barrier)
    edge_emf = Array(scratch.edge_emf)
    ex_sg07 = Array(scratch.ex_sg07)
    final_flux = Array(scratch.final_flux)
    directions = ("x", "x", "y", "y", "z", "z")
    sides = ("lo", "hi", "lo", "hi", "lo", "hi")
    @printf(
        io,
        "# INTERFACE_TRACE_STAGE step=%d stage=%d rank=%d block=%d cell=(%d,%d,%d) phase=%s trigger_direction=%d\n",
        step, stage, rank, block,
        Int(cell_local[1]), Int(cell_local[2]), Int(cell_local[3]),
        phase, trigger_direction,
    )
    if compact
        mass_faces = final_flux[:, 1]
        signed_mass_flux =
            mass_faces[1] - mass_faces[2] +
            mass_faces[3] - mass_faces[4] +
            mass_faces[5] - mass_faces[6]
        delta_rho = Float64(rk_coeff) * Float64(dt) *
            Float64(inv_volume) * signed_mass_flux
        rho_from_xlo = producer[1, CT_INTERFACE_TRACE_CAPTURE_RAW_QR]
        rho_from_xhi = producer[2, CT_INTERFACE_TRACE_CAPTURE_RAW_QL]
        @printf(
            io,
            "INTERFACE_TRACE_MASS dt=%.17e rk_coeff=%.17e inv_volume=%.17e rho_center_xlo=%.17e rho_center_xhi=%.17e signed_mass_flux=%.17e delta_rho_flux=%.17e final_mass_faces=(%.17e,%.17e,%.17e,%.17e,%.17e,%.17e)\n",
            Float64(dt), Float64(rk_coeff), Float64(inv_volume),
            rho_from_xlo, rho_from_xhi, signed_mass_flux, delta_rho,
            mass_faces...,
        )
        for face in 1:6
            row = face
            nx = producer[row, CT_INTERFACE_TRACE_CAPTURE_NX]
            ny = producer[row, CT_INTERFACE_TRACE_CAPTURE_NY]
            nz = producer[row, CT_INTERFACE_TRACE_CAPTURE_NZ]
            rho_left = producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL]
            rho_right = producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR]
            qn_left = (
                producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL + 1] * nx +
                producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL + 2] * ny +
                producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL + 3] * nz
            ) / rho_left
            qn_right = (
                producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR + 1] * nx +
                producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR + 2] * ny +
                producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR + 3] * nz
            ) / rho_right
            background_x = producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_X]
            background_y = producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_Y]
            background_z = producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_Z]
            background2 = background_x^2 + background_y^2 + background_z^2
            background_normal =
                background_x*nx + background_y*ny + background_z*nz
            area = producer[row, CT_INTERFACE_TRACE_CAPTURE_AREA]
            half_background2 = 0.5*background2
            background_stress_x = INV_MU0_SI*area*(
                half_background2*nx - background_normal*background_x
            )
            background_stress_y = INV_MU0_SI*area*(
                half_background2*ny - background_normal*background_y
            )
            background_stress_z = INV_MU0_SI*area*(
                half_background2*nz - background_normal*background_z
            )
            producer_mass = producer[row, CT_INTERFACE_TRACE_CAPTURE_FLUX] *
                area
            @printf(
                io,
                "INTERFACE_TRACE_MASS_FACE dir=%s side=%s area=%.17e normal=(%.17e,%.17e,%.17e) rho_left=%.17e rho_right=%.17e qn_left=%.17e qn_right=%.17e producer_mass_area=%.17e final_mass_area=%.17e applied_minus_producer=%.17e final_momentum_area=(%.17e,%.17e,%.17e) background=(%.17e,%.17e,%.17e) background_stress_area=(%.17e,%.17e,%.17e) b0n=%.17e solver=%.0f branch=%.0f fallback=%.0f fallback_reason=%.0f wave_left=%.17e wave_left_alfven=%.17e wave_contact=%.17e wave_right_alfven=%.17e wave_right=%.17e\n",
                directions[face], sides[face],
                area, nx, ny, nz,
                rho_left, rho_right, qn_left, qn_right,
                producer_mass, mass_faces[face],
                mass_faces[face] - producer_mass,
                final_flux[face, 2], final_flux[face, 3], final_flux[face, 4],
                background_x, background_y, background_z,
                background_stress_x, background_stress_y, background_stress_z,
                producer[row, CT_INTERFACE_TRACE_CAPTURE_B0N],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_SOLVER],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_BRANCH],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK_REASON],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT_ALFVEN],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_CONTACT],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT_ALFVEN],
                producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT],
            )
        end
        flush(io)
        return nothing
    end
    for face in 1:6
        row = face
        @printf(
            io,
            "INTERFACE_TRACE_PRODUCER dir=%s side=%s valid=%.17e area=%.17e normal=(%.17e,%.17e,%.17e) bn=%.17e b0n=%.17e background=(%.17e,%.17e,%.17e) phi=%.17e em_central=%.17e em_diss=%.17e producer_flux_density=%.17e producer_flux_area=%.17e final_flux_area=%.17e final_minus_producer=%.17e solver=%.0f branch=%.0f fallback=%.0f fallback_reason=%.0f blend_weight=%.17e wave_left=%.17e wave_left_alfven=%.17e wave_contact=%.17e wave_right_alfven=%.17e wave_right=%.17e",
            directions[face], sides[face],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_VALID],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_AREA],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_NX],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_NY],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_NZ],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BN],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_B0N],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_X],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_Y],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_Z],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_PHI],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_EM_CENTRAL],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_EM_DISS],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_FLUX + 4],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_FLUX + 4] * producer[row, CT_INTERFACE_TRACE_CAPTURE_AREA],
            final_flux[face, 5],
            final_flux[face, 5] - producer[row, CT_INTERFACE_TRACE_CAPTURE_FLUX + 4] * producer[row, CT_INTERFACE_TRACE_CAPTURE_AREA],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_SOLVER],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_BRANCH],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK_REASON],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_BLEND_WEIGHT],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT_ALFVEN],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_CONTACT],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT_ALFVEN],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT],
        )
        _ct_interface_trace_printf_vector(io, "raw_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_RAW_UL:CT_INTERFACE_TRACE_CAPTURE_RAW_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "raw_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_RAW_UR:CT_INTERFACE_TRACE_CAPTURE_RAW_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "raw_ql", producer[row, CT_INTERFACE_TRACE_CAPTURE_RAW_QL:CT_INTERFACE_TRACE_CAPTURE_RAW_QL + Nprim - 1])
        _ct_interface_trace_printf_vector(io, "raw_qr", producer[row, CT_INTERFACE_TRACE_CAPTURE_RAW_QR:CT_INTERFACE_TRACE_CAPTURE_RAW_QR + Nprim - 1])
        _ct_interface_trace_printf_vector(io, "recon_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_RECON_UL:CT_INTERFACE_TRACE_CAPTURE_RECON_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "recon_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_RECON_UR:CT_INTERFACE_TRACE_CAPTURE_RECON_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "split_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL:CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "split_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR:CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "face_in_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL:CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "face_in_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR:CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "face_out_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL:CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "face_out_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR:CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "producer_flux", producer[row, CT_INTERFACE_TRACE_CAPTURE_FLUX:CT_INTERFACE_TRACE_CAPTURE_FLUX + Ncons - 1])
        print(io, "\n")
    end
    support_labels = (
        "ylo_zlow_halo", "yhi_zlow_halo",
        "ylo_zhigh_halo", "yhi_zhigh_halo",
    )
    for (offset, row) in enumerate(7:10)
        @printf(
            io,
            "INTERFACE_TRACE_EX_SUPPORT_PRODUCER face=%s valid=%.17e area=%.17e normal=(%.17e,%.17e,%.17e) bn=%.17e b0n=%.17e background=(%.17e,%.17e,%.17e) phi=%.17e solver=%.0f branch=%.0f fallback=%.0f fallback_reason=%.0f",
            support_labels[offset],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_VALID],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_AREA],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_NX],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_NY],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_NZ],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BN],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_B0N],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_X],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_Y],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_BG_Z],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_PHI],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_SOLVER],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_BRANCH],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK],
            producer[row, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK_REASON],
        )
        _ct_interface_trace_printf_vector(io, "raw_ql", producer[row, CT_INTERFACE_TRACE_CAPTURE_RAW_QL:CT_INTERFACE_TRACE_CAPTURE_RAW_QL + Nprim - 1])
        _ct_interface_trace_printf_vector(io, "raw_qr", producer[row, CT_INTERFACE_TRACE_CAPTURE_RAW_QR:CT_INTERFACE_TRACE_CAPTURE_RAW_QR + Nprim - 1])
        _ct_interface_trace_printf_vector(io, "recon_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_RECON_UL:CT_INTERFACE_TRACE_CAPTURE_RECON_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "recon_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_RECON_UR:CT_INTERFACE_TRACE_CAPTURE_RECON_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "split_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL:CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "split_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR:CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "face_out_ul", producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL:CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "face_out_ur", producer[row, CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR:CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR + Ncons - 1])
        _ct_interface_trace_printf_vector(io, "producer_flux", producer[row, CT_INTERFACE_TRACE_CAPTURE_FLUX:CT_INTERFACE_TRACE_CAPTURE_FLUX + Ncons - 1])
        print(io, "\n")
    end
    @printf(io, "INTERFACE_TRACE_FACEB_BEFORE")
    _ct_interface_trace_printf_vector(io, "values", faceb_before[1:18])
    print(io, "\n")
    @printf(io, "INTERFACE_TRACE_FACEB_AFTER")
    _ct_interface_trace_printf_vector(io, "values", faceb_after[19:24])
    print(io, "\n")
    @printf(io, "INTERFACE_TRACE_FACEB_BARRIER")
    _ct_interface_trace_printf_vector(io, "values", faceb_barrier)
    print(io, "\n")
    @printf(io, "INTERFACE_TRACE_EDGE_EMF")
    _ct_interface_trace_printf_vector(io, "values", edge_emf)
    print(io, "\n")
    for edge in 1:4
        edge_j = Int(cell_local[2]) + (edge == 2 || edge == 4 ? 1 : 0)
        edge_k = Int(cell_local[3]) + (edge >= 3 ? 1 : 0)
        recomputed_line = ex_sg07[edge, CT_INTERFACE_TRACE_EX_RECOMPUTED_LINE]
        raw_line = ex_sg07[edge, CT_INTERFACE_TRACE_EX_RAW_LINE]
        final_line = edge_emf[edge]
        @printf(
            io,
            "INTERFACE_TRACE_EX_SG07 edge=%d index=(%d,%d,%d) face_emf=(%.17e,%.17e,%.17e,%.17e) cell_emf=(%.17e,%.17e,%.17e,%.17e) weights=(%.17e,%.17e,%.17e,%.17e) edge_length=%.17e point_emf=%.17e recomputed_line=%.17e raw_line=%.17e final_line=%.17e raw_minus_recomputed=%.17e final_minus_raw=%.17e\n",
            edge, Int(cell_local[1]), edge_j, edge_k,
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_FACE_Y_KM],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_FACE_Y_K],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_FACE_Z_JM],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_FACE_Z_J],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_CC_KM_JM],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_CC_KM_J],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_CC_K_JM],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_CC_K_J],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_WEIGHT_Y_KM],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_WEIGHT_Y_K],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_WEIGHT_Z_JM],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_WEIGHT_Z_J],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_EDGE_LENGTH],
            ex_sg07[edge, CT_INTERFACE_TRACE_EX_POINT_EMF],
            recomputed_line, raw_line, final_line,
            raw_line - recomputed_line, final_line - raw_line,
        )
    end
    @printf(io, "INTERFACE_TRACE_FINAL_FLUX_U5")
    _ct_interface_trace_printf_vector(io, "values", final_flux[:, 5])
    print(io, "\n")
    flush(io)
    return nothing
end
