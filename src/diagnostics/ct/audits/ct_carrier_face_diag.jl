# Targeted, read-only face diagnostics for the entropy carrier.
#
# This file is compiled only when OPENCFD_CT_CARRIER_FACE_DIAG is enabled.
# When disabled, no buffer is allocated, no diagnostic kernel is launched, and
# the numerical update path is unchanged.

const CT_CARRIER_FACE_DIAG_CELLS = 7
const CT_CARRIER_FACE_DIAG_AD_SLOTS = 32
const CT_CARRIER_FACE_DIAG_COOL_SLOTS = 10

const CT_CARRIER_FACE_DIAG_VALID = 1
const CT_CARRIER_FACE_DIAG_QN = 2
const CT_CARRIER_FACE_DIAG_QSTAGE = 3
const CT_CARRIER_FACE_DIAG_QADV = 4
const CT_CARRIER_FACE_DIAG_RHS = 5
const CT_CARRIER_FACE_DIAG_DT = 6
const CT_CARRIER_FACE_DIAG_RKA = 7
const CT_CARRIER_FACE_DIAG_MDOT = 8
const CT_CARRIER_FACE_DIAG_UPWIND_Q = 14
const CT_CARRIER_FACE_DIAG_UPWIND_RHO = 20

const CT_CARRIER_FACE_DIAG_COOL_VALID = 1
const CT_CARRIER_FACE_DIAG_COOL_QPRE = 2
const CT_CARRIER_FACE_DIAG_COOL_DP = 3
const CT_CARRIER_FACE_DIAG_COOL_DQ = 4
const CT_CARRIER_FACE_DIAG_COOL_PPRE = 5
const CT_CARRIER_FACE_DIAG_COOL_PNEW = 6
const CT_CARRIER_FACE_DIAG_COOL_RHO = 7

if !@isdefined(CT_CARRIER_FACE_DIAG)
    const CT_CARRIER_FACE_DIAG::Bool =
        (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
        (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
        @isdefined(equation_type) && @isdefined(ct_mode) &&
        equation_type == :MHD && ct_mode &&
        (isdefined(@__MODULE__, :_diagnostics_flag_enabled) ?
            _diagnostics_flag_enabled(:ct_carrier_face_diag, "OPENCFD_CT_CARRIER_FACE_DIAG") :
            ((val -> val isa Bool ? val : lowercase(get(ENV, "OPENCFD_CT_CARRIER_FACE_DIAG", "false")) in ("1", "true", "yes", "on"))(
                isdefined(@__MODULE__, :ct_carrier_face_diag) ? getfield(@__MODULE__, :ct_carrier_face_diag) : nothing)))
end

function _ct_carrier_face_diag_parse_target(raw::AbstractString)
    parts = split(raw, r"[,\s]+"; keepempty=false)
    values = tryparse.(Int, parts)
    if length(values) == 5 &&
       values[1] !== nothing && values[1] >= 0 &&
       values[2] !== nothing && values[2] >= 0 &&
       values[3] !== nothing && values[3] > 0 &&
       values[4] !== nothing && values[4] > 0 &&
       values[5] !== nothing && values[5] > 0
        return (Int(values[1]), Int(values[2]), Int(values[3]),
                Int(values[4]), Int(values[5]))
    end
    return (4, 1, 2, 1, 43)
end

function _ct_carrier_face_diag_parse_steps(raw::AbstractString)
    ranges = Tuple{Int,Int}[]
    for token in split(raw, ',')
        text = strip(token)
        isempty(text) && continue
        bounds = split(text, '-')
        if length(bounds) == 2
            lo = tryparse(Int, strip(bounds[1]))
            hi = tryparse(Int, strip(bounds[2]))
            if lo !== nothing && hi !== nothing && lo <= hi
                push!(ranges, (lo, hi))
                continue
            end
        end
        value = tryparse(Int, text)
        value === nothing || push!(ranges, (value, value))
    end
    return Tuple(ranges)
end

const CT_CARRIER_FACE_DIAG_TARGET = _ct_carrier_face_diag_parse_target(
    get(ENV, "OPENCFD_CT_CARRIER_FACE_DIAG_TARGET", "4,1,2,1,43"),
)
const CT_CARRIER_FACE_DIAG_STEPS = _ct_carrier_face_diag_parse_steps(
    get(ENV, "OPENCFD_CT_CARRIER_FACE_DIAG_STEPS", "296331-296333,297159"),
)

@inline function ct_carrier_face_diag_step_active(step::Integer)
    for range in CT_CARRIER_FACE_DIAG_STEPS
        range[1] <= step <= range[2] && return true
    end
    return false
end

@inline function ct_carrier_face_diag_target_active(
    step::Integer, rank::Integer, bid::Integer,
)
    CT_CARRIER_FACE_DIAG || return false
    return rank == CT_CARRIER_FACE_DIAG_TARGET[1] &&
           bid == CT_CARRIER_FACE_DIAG_TARGET[2] &&
           ct_carrier_face_diag_step_active(step)
end

@inline function ct_carrier_face_diag_offset(record::Integer)
    record == 1 && return (Int32(0), Int32(0), Int32(0))
    record == 2 && return (Int32(1), Int32(0), Int32(0))
    record == 3 && return (Int32(-1), Int32(0), Int32(0))
    record == 4 && return (Int32(0), Int32(1), Int32(0))
    record == 5 && return (Int32(0), Int32(-1), Int32(0))
    record == 6 && return (Int32(0), Int32(0), Int32(1))
    return (Int32(0), Int32(0), Int32(-1))
end

@inline function ct_carrier_face_diag_upwind(
    q, Q, mdot, ii, jj, kk, axis, sgn,
)
    di = axis == 1 ? sgn : Int32(0)
    dj = axis == 2 ? sgn : Int32(0)
    dk = axis == 3 ? sgn : Int32(0)
    pick_offset = (mdot >= zero(mdot)) == (sgn < zero(sgn))
    a = pick_offset ? (ii + di, jj + dj, kk + dk) : (ii, jj, kk)
    return (q[a[1], a[2], a[3]], Q[a[1], a[2], a[3], 1])
end

function ct_carrier_face_diag_capture_advection_kernel!(
    out, q, q_n, Q, inverse_volume,
    Fx, Fy, Fz, dt, rk_a,
    target_i, target_j, target_k, nx, ny, nz,
)
    record = Int(threadIdx().x)
    (record < 1 || record > CT_CARRIER_FACE_DIAG_CELLS) && return nothing
    di, dj, dk = ct_carrier_face_diag_offset(record)
    i = target_i + di
    j = target_j + dj
    k = target_k + dk
    if i < Int32(1) || i > nx || j < Int32(1) || j > ny ||
       k < Int32(1) || k > nz
        @inbounds out[record, CT_CARRIER_FACE_DIAG_VALID] = zero(FT)
        return nothing
    end
    ii = i + Int32(NG)
    jj = j + Int32(NG)
    kk = k + Int32(NG)
    @inbounds begin
        q_n_value = q_n[ii, jj, kk]
        q_stage = q[ii, jj, kk]
        rhs = ct_carrier_entropy_rhs(
            q, Q, Fx, Fy, Fz, inverse_volume, i, j, k, ii, jj, kk,
        )
        out[record, CT_CARRIER_FACE_DIAG_VALID] = one(FT)
        out[record, CT_CARRIER_FACE_DIAG_QN] = q_n_value
        out[record, CT_CARRIER_FACE_DIAG_QSTAGE] = q_stage
        out[record, CT_CARRIER_FACE_DIAG_QADV] = rk_a * dt * rhs
        out[record, CT_CARRIER_FACE_DIAG_RHS] = rhs
        out[record, CT_CARRIER_FACE_DIAG_DT] = dt
        out[record, CT_CARRIER_FACE_DIAG_RKA] = rk_a
        mdots = ct_carrier_face_mass_fluxes(Fx, Fy, Fz, i, j, k)
        upwind = (
            ct_carrier_face_diag_upwind(
                q, Q, mdots[1], ii, jj, kk, Int32(1), Int32(-1)),
            ct_carrier_face_diag_upwind(
                q, Q, mdots[2], ii, jj, kk, Int32(1), Int32(1)),
            ct_carrier_face_diag_upwind(
                q, Q, mdots[3], ii, jj, kk, Int32(2), Int32(-1)),
            ct_carrier_face_diag_upwind(
                q, Q, mdots[4], ii, jj, kk, Int32(2), Int32(1)),
            ct_carrier_face_diag_upwind(
                q, Q, mdots[5], ii, jj, kk, Int32(3), Int32(-1)),
            ct_carrier_face_diag_upwind(
                q, Q, mdots[6], ii, jj, kk, Int32(3), Int32(1)),
        )
        out[record, CT_CARRIER_FACE_DIAG_MDOT] = mdots[1]
        out[record, CT_CARRIER_FACE_DIAG_MDOT + 1] = mdots[2]
        out[record, CT_CARRIER_FACE_DIAG_MDOT + 2] = mdots[3]
        out[record, CT_CARRIER_FACE_DIAG_MDOT + 3] = mdots[4]
        out[record, CT_CARRIER_FACE_DIAG_MDOT + 4] = mdots[5]
        out[record, CT_CARRIER_FACE_DIAG_MDOT + 5] = mdots[6]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_Q] = upwind[1][1]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_Q + 1] = upwind[2][1]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_Q + 2] = upwind[3][1]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_Q + 3] = upwind[4][1]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_Q + 4] = upwind[5][1]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_Q + 5] = upwind[6][1]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO] = upwind[1][2]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO + 1] = upwind[2][2]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO + 2] = upwind[3][2]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO + 3] = upwind[4][2]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO + 4] = upwind[5][2]
        out[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO + 5] = upwind[6][2]
    end
    return nothing
end

@inline _ct_carrier_face_diag_zero_dp(x, y, z, rho, p, dt, tau) = zero(p)

function ct_carrier_face_diag_capture_cooling_kernel!(
    out, q, Q, x, y, z, dt, tau, cooling_dp,
    target_i, target_j, target_k, nx, ny, nz, gamma,
)
    record = Int(threadIdx().x)
    (record < 1 || record > CT_CARRIER_FACE_DIAG_CELLS) && return nothing
    di, dj, dk = ct_carrier_face_diag_offset(record)
    i = target_i + di
    j = target_j + dj
    k = target_k + dk
    if i < Int32(1) || i > nx || j < Int32(1) || j > ny ||
       k < Int32(1) || k > nz
        @inbounds out[record, CT_CARRIER_FACE_DIAG_COOL_VALID] = zero(FT)
        return nothing
    end
    ii = i + Int32(NG)
    jj = j + Int32(NG)
    kk = k + Int32(NG)
    @inbounds begin
        q_pre = q[ii, jj, kk]
        rho = Q[ii, jj, kk, 1]
        p = Q[ii, jj, kk, 5]
        xc, yc, zc = structured_cell_center_coordinates(x, y, z, ii, jj, kk)
        dp = cooling_dp(xc, yc, zc, rho, p, dt, tau)
        p_new = p + dp
        dq = ct_carrier_entropy_cooling_increment(
            q_pre, dp, p, p_new, rho, gamma,
        )
        out[record, CT_CARRIER_FACE_DIAG_COOL_VALID] = one(FT)
        out[record, CT_CARRIER_FACE_DIAG_COOL_QPRE] = q_pre
        out[record, CT_CARRIER_FACE_DIAG_COOL_DP] = dp
        out[record, CT_CARRIER_FACE_DIAG_COOL_DQ] = dq
        out[record, CT_CARRIER_FACE_DIAG_COOL_PPRE] = p
        out[record, CT_CARRIER_FACE_DIAG_COOL_PNEW] = p_new
        out[record, CT_CARRIER_FACE_DIAG_COOL_RHO] = rho
    end
    return nothing
end

function ct_carrier_face_diag_capture_advection!(
    diag, b, Fx, Fy, Fz, dt, rk_a, step, world_rank,
)
    (b.rho_e_aux === nothing || b.rho_e_aux_n === nothing) && return nothing
    ct_carrier_face_diag_target_active(
        step, world_rank, b.id,
    ) || return nothing
    fill!(diag.advection, FT(NaN))
    target = CT_CARRIER_FACE_DIAG_TARGET
    @gpu_launch threads=(CT_CARRIER_FACE_DIAG_CELLS, 1, 1) blocks=(1, 1, 1) ct_carrier_face_diag_capture_advection_kernel!(
            diag.advection, b.rho_e_aux, b.rho_e_aux_n, b.Q, b.Vol,
            Fx, Fy, Fz, dt, rk_a,
            Int32(target[3]), Int32(target[4]), Int32(target[5]),
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
    )
    return nothing
end

function ct_carrier_face_diag_capture_cooling!(
    diag, b, dt, tau, step, world_rank; cooling_dp=nothing,
)
    b.rho_e_aux === nothing && return nothing
    ct_carrier_face_diag_target_active(
        step, world_rank, b.id,
    ) || return nothing
    fill!(diag.cooling, FT(NaN))
    target = CT_CARRIER_FACE_DIAG_TARGET
    dp_fn = cooling_dp === nothing ? _ct_carrier_face_diag_zero_dp : cooling_dp
    @gpu_launch threads=(CT_CARRIER_FACE_DIAG_CELLS, 1, 1) blocks=(1, 1, 1) ct_carrier_face_diag_capture_cooling_kernel!(
            diag.cooling, b.rho_e_aux, b.Q, b.x, b.y, b.z, dt, tau, dp_fn,
            Int32(target[3]), Int32(target[4]), Int32(target[5]),
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), FT(γ),
    )
    return nothing
end

@inline function _ct_carrier_face_diag_cell_scalar(array, i, j, k)
    return Float64(Array(@view array[i:i, j:j, k:k])[1])
end

@inline function _ct_carrier_face_diag_cell_vector(array, i, j, k)
    values = Array(@view array[i:i, j:j, k:k, :])
    return ntuple(n -> Float64(values[1, 1, 1, n]), size(values, 4))
end

function _ct_carrier_face_diag_branch(
    q, rho, u5, mx, my, mz, qbx, qby, qbz,
)
    kinetic = 0.5 * (mx * mx + my * my + mz * mz) / rho
    magnetic = 0.5 * INV_MU0_SI * (qbx * qbx + qby * qby + qbz * qbz)
    primary = u5 - kinetic - magnetic
    q_eq = (Float64(γ) - 1.0) * primary *
        rho^(1.0 - Float64(γ))
    branch = primary < CT_DUAL_E_CONDITION_ENTER *
        max(kinetic + magnetic, eps(Float64)) ? "carrier" : "primary"
    trust = ct_carrier_trust_provenance(
        q, rho, Float64(γ), primary,
    )
    selected = branch == "carrier" ?
        ct_carrier_pressure_candidate(q, rho, Float64(γ), primary) : primary
    return branch, trust, primary, selected, q_eq
end

function ct_carrier_face_diag_report_advection!(
    diag, b, step, stage, io, world_rank,
)
    (b.rho_e_aux === nothing || b.rho_e_aux_n === nothing) && return 0
    ct_carrier_face_diag_target_active(
        step, world_rank, b.id,
    ) || return 0
    gpu_sync()
    payload = Array(diag.advection)
    target = CT_CARRIER_FACE_DIAG_TARGET
    for record in 1:CT_CARRIER_FACE_DIAG_CELLS
        payload[record, CT_CARRIER_FACE_DIAG_VALID] == one(FT) || continue
        di, dj, dk = ct_carrier_face_diag_offset(record)
        i = target[3] + Int(di)
        j = target[4] + Int(dj)
        k = target[5] + Int(dk)
        ii = i + NG
        jj = j + NG
        kk = k + NG
        q_pre = payload[record, CT_CARRIER_FACE_DIAG_QN]
        q_stage = payload[record, CT_CARRIER_FACE_DIAG_QSTAGE]
        q_adv = payload[record, CT_CARRIER_FACE_DIAG_QADV]
        q_post = _ct_carrier_face_diag_cell_scalar(b.rho_e_aux, ii, jj, kk)
        u = _ct_carrier_face_diag_cell_vector(b.U, ii, jj, kk)
        qb = _ct_carrier_face_diag_cell_vector(b.Q, ii, jj, kk)
        branch, trust, primary, selected, q_eq = _ct_carrier_face_diag_branch(
            q_post, u[1], u[5], u[2], u[3], u[4],
            qb[7], qb[8], qb[9],
        )
        q_ratio_str = (isfinite(q_eq) && q_eq != 0.0) ? q_post / q_eq : NaN
        println(io,
            "CT_CARRIER_FACE_DIAG step=$step rk=$stage record=$record " *
            "rank=$world_rank block=$(b.id) local=($i,$j,$k) " *
            "q_pre=$q_pre q_stage=$q_stage q_adv=$q_adv q_post=$q_post " *
            "q_eq=$q_eq q_ratio=$q_ratio_str " *
            "rhs=$(payload[record, CT_CARRIER_FACE_DIAG_RHS]) " *
            "dt=$(payload[record, CT_CARRIER_FACE_DIAG_DT]) " *
            "rk_a=$(payload[record, CT_CARRIER_FACE_DIAG_RKA]) " *
            "branch=$branch trust=$trust primary=$primary selected=$selected")
        println(io,
            "  Fx1..Fz1=[" *
            join((payload[record, CT_CARRIER_FACE_DIAG_MDOT - 1 + f]
                  for f in 1:6), ",") * "]")
        println(io,
            "  upwind_q=[" *
            join((payload[record, CT_CARRIER_FACE_DIAG_UPWIND_Q - 1 + f]
                  for f in 1:6), ",") * "]")
        println(io,
            "  upwind_rho=[" *
            join((payload[record, CT_CARRIER_FACE_DIAG_UPWIND_RHO - 1 + f]
                  for f in 1:6), ",") * "]")
    end
    flush(io)
    return 1
end

function ct_carrier_face_diag_report_cooling!(
    diag, b, step, io, world_rank,
)
    b.rho_e_aux === nothing && return 0
    ct_carrier_face_diag_target_active(
        step, world_rank, b.id,
    ) || return 0
    gpu_sync()
    payload = Array(diag.cooling)
    target = CT_CARRIER_FACE_DIAG_TARGET
    for record in 1:CT_CARRIER_FACE_DIAG_CELLS
        payload[record, CT_CARRIER_FACE_DIAG_COOL_VALID] == one(FT) || continue
        di, dj, dk = ct_carrier_face_diag_offset(record)
        i = target[3] + Int(di)
        j = target[4] + Int(dj)
        k = target[5] + Int(dk)
        ii = i + NG
        jj = j + NG
        kk = k + NG
        q_pre = payload[record, CT_CARRIER_FACE_DIAG_COOL_QPRE]
        q_cool = payload[record, CT_CARRIER_FACE_DIAG_COOL_DQ]
        q_post = _ct_carrier_face_diag_cell_scalar(b.rho_e_aux, ii, jj, kk)
        u = _ct_carrier_face_diag_cell_vector(b.U, ii, jj, kk)
        qb = _ct_carrier_face_diag_cell_vector(b.Q, ii, jj, kk)
        branch, trust, primary, selected, q_eq = _ct_carrier_face_diag_branch(
            q_post, u[1], u[5], u[2], u[3], u[4],
            qb[7], qb[8], qb[9],
        )
        q_ratio_str = (isfinite(q_eq) && q_eq != 0.0) ? q_post / q_eq : NaN
        println(io,
            "CT_CARRIER_FACE_COOL_DIAG step=$step record=$record " *
            "rank=$world_rank block=$(b.id) local=($i,$j,$k) " *
            "q_pre=$q_pre q_cool=$q_cool q_post=$q_post q_eq=$q_eq " *
            "q_ratio=$q_ratio_str " *
            "dp=$(payload[record, CT_CARRIER_FACE_DIAG_COOL_DP]) " *
            "p_pre=$(payload[record, CT_CARRIER_FACE_DIAG_COOL_PPRE]) " *
            "p_new=$(payload[record, CT_CARRIER_FACE_DIAG_COOL_PNEW]) " *
            "rho=$(payload[record, CT_CARRIER_FACE_DIAG_COOL_RHO]) " *
            "branch=$branch trust=$trust primary=$primary selected=$selected")
    end
    flush(io)
    return 1
end
