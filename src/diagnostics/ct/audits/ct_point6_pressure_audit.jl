# ===========================================================================
# Default-off task-node pressure-consistency audit for structured CT-MHD.
#
# This module is observational only.  It compares the pressure cached in Q
# with pressures reconstructed from the conservative U5 using (a) Q's current
# cell-B cache and (b) the authoritative face-B recovery R_p(Phi).  Call sites
# are guarded by `@static if CT_POINT6_PRESSURE_AUDIT`, so the default solver
# path performs no allocation, kernel launch, reduction, or I/O.
# ===========================================================================

if !@isdefined(CT_DIAGNOSTIC_FLAGS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "config", "ct_diagnostic_flags.jl"))
end

const CT_POINT6_PRESSURE_AUDIT_FIELDS = 17
const CT_PPA_P_Q = 1
const CT_PPA_P_U_QB = 2
const CT_PPA_P_U_FACE = 3
const CT_PPA_RHO = 4
const CT_PPA_U5 = 5
const CT_PPA_KINETIC = 6
const CT_PPA_MAG_QB = 7
const CT_PPA_MAG_FACE = 8
const CT_PPA_INTERNAL_QB = 9
const CT_PPA_INTERNAL_FACE = 10
const CT_PPA_B_GAP = 11
const CT_PPA_BQ_X = 12
const CT_PPA_BQ_Y = 13
const CT_PPA_BQ_Z = 14
const CT_PPA_KINETIC_Q = 15
const CT_PPA_VOLUME = 16
const CT_PPA_J_POINT = 17

struct CTPoint6PressureAuditRecord
    step::Int
    stage::Int
    rank::Int
    block::Int
    node::Symbol
    authority::Symbol
    max_abs_pq_puqb::Float64
    max_abs_pq_puface::Float64
    max_abs_puqb_puface::Float64
    max_b_gap::Float64
    worst_cell::NTuple{3,Int}
    p_q::Float64
    p_u_qb::Float64
    p_u_face::Float64
    rho::Float64
    u5::Float64
    kinetic::Float64
    magnetic_qb::Float64
    magnetic_face::Float64
    internal_qb::Float64
    internal_face::Float64
    integral_eq_minus_u5::Float64
    integral_kinetic_gap::Float64
    integral_thermal_gap::Float64
    integral_magnetic_gap::Float64
    integral_point_measure_gap::Float64
end

@inline function _ct_point6_audit_recover_b(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k,
)
    if ct_cell_b_recovery == CT_CELL_B_POINT6
        return ct_recover_cell_b_point6(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, j, k,
        )
    end
    return ct_recover_cell_b_lsq2_at(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi,
        Areaj, nxj, nyj, nzj,
        Areak, nxk, nyk, nzk,
        i, j, k,
    )
end

@inline function _ct_point6_audit_magnetic_energy(b, b0)
    return INV_MU0_SI * (
        FT(0.5) * sum(abs2, b0) + dot(b0, b) + FT(0.5) * sum(abs2, b)
    )
end

@inline function _ct_point6_audit_jacobian_point(inverse_volume, i, j, k)
    T = eltype(inverse_volume)
    jacobian_point = zero(T)
    for x_index in 1:5
        di = x_index - 3
        wx = _ct_average_to_point6_weight(T, x_index)
        for y_index in 1:5
            dj = y_index - 3
            wxy = wx * _ct_average_to_point6_weight(T, y_index)
            for z_index in 1:5
                dk = z_index - 3
                weight = wxy * _ct_average_to_point6_weight(T, z_index)
                @inbounds jacobian_point +=
                    weight / inverse_volume[i+di,j+dj,k+dk]
            end
        end
    end
    return jacobian_point
end

function ct_point6_pressure_audit_kernel!(
    out, U, Q, Vol, Bx_face, By_face, Bz_face, B0_cell,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    nxp, nyp, nzp, split_active::Int32,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    ii, jj, kk = i + Int32(NG), j + Int32(NG), k + Int32(NG)
    @inbounds begin
        rho = U[ii,jj,kk,1]
        rho_inv = isfinite(rho) && rho > zero(FT) ? inv(rho) : FT(NaN)
        mx, my, mz = U[ii,jj,kk,2], U[ii,jj,kk,3], U[ii,jj,kk,4]
        kinetic = FT(0.5) * (mx*mx + my*my + mz*mz) * rho_inv
        b0 = if split_active == Int32(1) && B0_cell !== nothing
            SVector{3,FT}(
                B0_cell[ii,jj,kk,1], B0_cell[ii,jj,kk,2],
                B0_cell[ii,jj,kk,3],
            )
        else
            SVector{3,FT}(zero(FT), zero(FT), zero(FT))
        end
        bq_total = SVector{3,FT}(
            Q[ii,jj,kk,QBX], Q[ii,jj,kk,QBY], Q[ii,jj,kk,QBZ],
        )
        bq = bq_total - b0
        bf = _ct_point6_audit_recover_b(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi,
            Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            ii, jj, kk,
        )
        magnetic_qb = _ct_point6_audit_magnetic_energy(bq, b0)
        magnetic_face = _ct_point6_audit_magnetic_energy(bf, b0)
        u5 = U[ii,jj,kk,5]
        internal_qb = u5 - kinetic - magnetic_qb
        internal_face = u5 - kinetic - magnetic_face
        p_u_qb = mhd_thermodynamic_pressure(rho, internal_qb, γ)
        p_u_face = mhd_thermodynamic_pressure(rho, internal_face, γ)
        rho_q = Q[ii,jj,kk,1]
        kinetic_q = FT(0.5) * rho_q * (
            Q[ii,jj,kk,2]^2 + Q[ii,jj,kk,3]^2 + Q[ii,jj,kk,4]^2
        )
        jacobian_point = _ct_point6_audit_jacobian_point(Vol, ii, jj, kk)

        out[i,j,k,CT_PPA_P_Q] = Q[ii,jj,kk,5]
        out[i,j,k,CT_PPA_P_U_QB] = p_u_qb
        out[i,j,k,CT_PPA_P_U_FACE] = p_u_face
        out[i,j,k,CT_PPA_RHO] = rho
        out[i,j,k,CT_PPA_U5] = u5
        out[i,j,k,CT_PPA_KINETIC] = kinetic
        out[i,j,k,CT_PPA_MAG_QB] = magnetic_qb
        out[i,j,k,CT_PPA_MAG_FACE] = magnetic_face
        out[i,j,k,CT_PPA_INTERNAL_QB] = internal_qb
        out[i,j,k,CT_PPA_INTERNAL_FACE] = internal_face
        out[i,j,k,CT_PPA_B_GAP] = sqrt(sum(abs2, bq - bf))
        out[i,j,k,CT_PPA_BQ_X] = bq[1]
        out[i,j,k,CT_PPA_BQ_Y] = bq[2]
        out[i,j,k,CT_PPA_BQ_Z] = bq[3]
        out[i,j,k,CT_PPA_KINETIC_Q] = kinetic_q
        out[i,j,k,CT_PPA_VOLUME] = inv(Vol[ii,jj,kk])
        out[i,j,k,CT_PPA_J_POINT] = jacobian_point
    end
    return
end

@inline _ct_point6_pressure_gap(a, b) =
    isfinite(a) && isfinite(b) ? abs(Float64(a) - Float64(b)) : Inf

function ct_point6_pressure_audit_reduce(
    samples, step::Integer, stage::Integer, rank::Integer, block::Integer,
    node::Symbol, authority::Symbol; offsets=(0, 0, 0),
)
    nx, ny, nz, nf = size(samples)
    nf == CT_POINT6_PRESSURE_AUDIT_FIELDS || throw(DimensionMismatch(
        "pressure-audit sample field count $nf != $CT_POINT6_PRESSURE_AUDIT_FIELDS",
    ))
    max_q = -Inf
    max_face = -Inf
    max_rep = -Inf
    max_b = -Inf
    integral_eq_minus_u5 = 0.0
    integral_kinetic_gap = 0.0
    integral_thermal_gap = 0.0
    integral_magnetic_gap = 0.0
    integral_point_measure_gap = 0.0
    worst = (1, 1, 1)
    for k in 1:nz, j in 1:ny, i in 1:nx
        p_q = samples[i,j,k,CT_PPA_P_Q]
        p_u_qb = samples[i,j,k,CT_PPA_P_U_QB]
        p_u_face = samples[i,j,k,CT_PPA_P_U_FACE]
        gap_q = _ct_point6_pressure_gap(p_q, p_u_qb)
        gap_face = _ct_point6_pressure_gap(p_q, p_u_face)
        gap_rep = _ct_point6_pressure_gap(p_u_qb, p_u_face)
        b_gap = Float64(samples[i,j,k,CT_PPA_B_GAP])
        volume = Float64(samples[i,j,k,CT_PPA_VOLUME])
        kinetic_q = Float64(samples[i,j,k,CT_PPA_KINETIC_Q])
        kinetic_u = Float64(samples[i,j,k,CT_PPA_KINETIC])
        magnetic_q = Float64(samples[i,j,k,CT_PPA_MAG_QB])
        u5 = Float64(samples[i,j,k,CT_PPA_U5])
        jacobian_point = Float64(samples[i,j,k,CT_PPA_J_POINT])
        thermal_q = @isdefined(isothermal_mhd) && isothermal_mhd ? Float64(p_q) :
            Float64(p_q) / (Float64(γ) - 1.0)
        energy_q = kinetic_q + thermal_q + magnetic_q
        integral_kinetic_gap += volume * (kinetic_q - kinetic_u)
        integral_thermal_gap += volume * (
            thermal_q - Float64(samples[i,j,k,CT_PPA_INTERNAL_QB])
        )
        integral_magnetic_gap += volume * (
            magnetic_q - Float64(samples[i,j,k,CT_PPA_MAG_FACE])
        )
        integral_eq_minus_u5 += volume * (
            energy_q - u5
        )
        integral_point_measure_gap += jacobian_point * energy_q - volume * u5
        max_q = max(max_q, gap_q)
        max_rep = max(max_rep, gap_rep)
        max_b = max(max_b, isfinite(b_gap) ? b_gap : Inf)
        if gap_face > max_face
            max_face = gap_face
            worst = (i, j, k)
        end
    end
    i, j, k = worst
    gcell = (i + Int(offsets[1]), j + Int(offsets[2]), k + Int(offsets[3]))
    return CTPoint6PressureAuditRecord(
        Int(step), Int(stage), Int(rank), Int(block), node, authority,
        max_q, max_face, max_rep, max_b, gcell,
        Float64(samples[i,j,k,CT_PPA_P_Q]),
        Float64(samples[i,j,k,CT_PPA_P_U_QB]),
        Float64(samples[i,j,k,CT_PPA_P_U_FACE]),
        Float64(samples[i,j,k,CT_PPA_RHO]),
        Float64(samples[i,j,k,CT_PPA_U5]),
        Float64(samples[i,j,k,CT_PPA_KINETIC]),
        Float64(samples[i,j,k,CT_PPA_MAG_QB]),
        Float64(samples[i,j,k,CT_PPA_MAG_FACE]),
        Float64(samples[i,j,k,CT_PPA_INTERNAL_QB]),
        Float64(samples[i,j,k,CT_PPA_INTERNAL_FACE]),
        integral_eq_minus_u5, integral_kinetic_gap,
        integral_thermal_gap, integral_magnetic_gap,
        integral_point_measure_gap,
    )
end

function ct_point6_pressure_audit_sample!(
    scratch, b, step, stage, rank, node::Symbol, authority::Symbol,
    split_active, nthreads,
)
    nb = (
        cld(b.Nx, nthreads[1]), cld(b.Ny, nthreads[2]),
        cld(b.Nz, nthreads[3]),
    )
    @gpu_launch threads=nthreads blocks=nb ct_point6_pressure_audit_kernel!(
        scratch, b.U, b.Q, b.Vol,
        b.Bx_face, b.By_face, b.Bz_face, b.B0_cell,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
        Int32(split_active ? 1 : 0),
    )
    gpu_sync()
    host = Array(scratch)
    return ct_point6_pressure_audit_reduce(
        host, step, stage, rank, b.id, node, authority;
        offsets=(b.ox, b.oy, b.oz),
    )
end

function ct_point6_pressure_audit_emit(io, r::CTPoint6PressureAuditRecord)
    @printf(
        io,
        "step=%d stage=%d rank=%d block=%d node=%s authority=%s max_abs_pq_puqb=%.17e max_abs_pq_puface=%.17e max_abs_puqb_puface=%.17e max_b_gap=%.17e worst_cell=(%d,%d,%d) p_q=%.17e p_u_qb=%.17e p_u_face=%.17e rho=%.17e u5=%.17e kinetic=%.17e magnetic_qb=%.17e magnetic_face=%.17e internal_qb=%.17e internal_face=%.17e integral_eq_minus_u5=%.17e integral_kinetic_gap=%.17e integral_thermal_gap=%.17e integral_magnetic_gap=%.17e integral_point_measure_gap=%.17e\n",
        r.step, r.stage, r.rank, r.block, String(r.node), String(r.authority),
        r.max_abs_pq_puqb, r.max_abs_pq_puface,
        r.max_abs_puqb_puface, r.max_b_gap,
        r.worst_cell[1], r.worst_cell[2], r.worst_cell[3],
        r.p_q, r.p_u_qb, r.p_u_face, r.rho, r.u5, r.kinetic,
        r.magnetic_qb, r.magnetic_face, r.internal_qb, r.internal_face,
        r.integral_eq_minus_u5, r.integral_kinetic_gap,
        r.integral_thermal_gap, r.integral_magnetic_gap,
        r.integral_point_measure_gap,
    )
    flush(io)
    return nothing
end
