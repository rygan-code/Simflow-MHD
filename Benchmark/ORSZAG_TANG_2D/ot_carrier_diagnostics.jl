# Benchmark-local, read-only entropy-carrier diagnostics for the 2-D
# Orszag-Tang case. This file is included by config/extensions/orszag_tang_2d.jl.
#
# It never writes to U, Q, or rho_e_aux. When the dual-energy entropy carrier
# is not enabled, every entry point returns without allocating or writing.

using Printf
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
using StaticArrays

const OT_CARRIER_STATS_COLUMNS = (
    :step, :time, :dt,
    :n_cells, :min_q, :min_q_ratio, :n_ratio_valid,
    :q_ratio_p01, :q_ratio_p10, :q_ratio_p50,
    :q_ratio_p90, :q_ratio_p99, :q_ratio_max,
    :n_ratio_lt_1e_2, :n_ratio_lt_1e_3, :n_ratio_lt_1e_4,
    :trust0, :trust1, :trust2, :trust3,
    :n_q_nonpositive, :n_q_nonfinite, :n_ratio_nonfinite,
    :n_primary_nonpositive,
    :branch_primary, :branch_carrier,
    :min_p_selected, :n_p_selected_nonpositive,
    :max_abs_p_selected_minus_primary,
    :min_beta_primary, :max_primary_over_em,
    :E_Q_primary, :E_Q_selected, :E_carrier, :E_cons,
    :E_Q_primary_minus_E_cons, :E_Q_selected_minus_E_cons,
    :E_internal_primary, :E_internal_selected,
    :E_carrier_minus_E_internal_primary,
    :primary_energy_drift,
    :divB_cell_L2, :divB_face_L2,
    :min_rho_primary, :min_ei_primary, :min_p_primary,
)

ot_carrier_stats_header() =
    "# " * join(string.(OT_CARRIER_STATS_COLUMNS), " ")

const _OT_CARRIER_LOG = Ref{Union{Nothing,IO}}(nothing)
const _OT_CARRIER_E_CONS0 = Ref(NaN)

@inline function _ot_carrier_enabled()
    @static if @isdefined(CT_DUAL_INTERNAL_ENERGY) &&
                 @isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY)
        return CT_DUAL_INTERNAL_ENERGY && CT_DUAL_ENERGY_CARRIER_ENTROPY
    else
        return false
    end
end

function _ot_carrier_stats_path()
    base = isempty(diagnostic_file) ?
        joinpath(dirname(plot_directory), "carrier_stats.dat") :
        joinpath(dirname(diagnostic_file), "carrier_stats.dat")
    return abspath(get(ENV, "OT2D_CARRIER_STATS_FILE", base))
end

function _init_ot_carrier_stats_file()
    _ot_carrier_enabled() || return nothing
    Simflow._case_observer_local!(@__MODULE__, :ot_carrier_header) do
        _OT_CARRIER_LOG[] === nothing || return nothing
        MPI.Comm_rank(MPI.COMM_WORLD) == 0 || return nothing
        path = _ot_carrier_stats_path()
        mkpath(dirname(path))
        io = Simflow._acquire_observer_io!(@__MODULE__, :ot_carrier_log, _OT_CARRIER_LOG) do
            open(path, "w")
        end
        println(io, "# 2D Orszag-Tang entropy-carrier diagnostics")
        println(io, ot_carrier_stats_header())
        nothing
    end
    return nothing
end

@inline function _ot_carrier_recover_cell_b(face_fluxes, face_metrics, i, j, k)
    Bx_face, By_face, Bz_face = face_fluxes
    (Areai, nxi, nyi, nzi), (Areaj, nxj, nyj, nzj),
        (Areak, nxk, nyk, nzk) = face_metrics
    @inbounds begin
        area_i_lo = SVector(
            Areai[i,j,k]*nxi[i,j,k],
            Areai[i,j,k]*nyi[i,j,k],
            Areai[i,j,k]*nzi[i,j,k],
        )
        area_i_hi = SVector(
            Areai[i+1,j,k]*nxi[i+1,j,k],
            Areai[i+1,j,k]*nyi[i+1,j,k],
            Areai[i+1,j,k]*nzi[i+1,j,k],
        )
        area_j_lo = SVector(
            Areaj[i,j,k]*nxj[i,j,k],
            Areaj[i,j,k]*nyj[i,j,k],
            Areaj[i,j,k]*nzj[i,j,k],
        )
        area_j_hi = SVector(
            Areaj[i,j+1,k]*nxj[i,j+1,k],
            Areaj[i,j+1,k]*nyj[i,j+1,k],
            Areaj[i,j+1,k]*nzj[i,j+1,k],
        )
        area_k_lo = SVector(
            Areak[i,j,k]*nxk[i,j,k],
            Areak[i,j,k]*nyk[i,j,k],
            Areak[i,j,k]*nzk[i,j,k],
        )
        area_k_hi = SVector(
            Areak[i,j,k+1]*nxk[i,j,k+1],
            Areak[i,j,k+1]*nyk[i,j,k+1],
            Areak[i,j,k+1]*nzk[i,j,k+1],
        )
    end
    return ct_recover_cell_b(
        area_i_lo, area_i_hi, area_j_lo, area_j_hi,
        area_k_lo, area_k_hi,
        Bx_face[i,j,k], Bx_face[i+1,j,k],
        By_face[i,j,k], By_face[i,j+1,k],
        Bz_face[i,j,k], Bz_face[i,j,k+1],
    )
end

function _ot_carrier_local_stats(blocks)
    min_q = Inf
    min_ratio = Inf
    n_cells = 0
    n_q_nonpositive = 0
    n_q_nonfinite = 0
    n_ratio_nonfinite = 0
    n_primary_nonpositive = 0
    n_ratio_lt_1e_2 = 0
    n_ratio_lt_1e_3 = 0
    n_ratio_lt_1e_4 = 0
    trust0 = 0
    trust1 = 0
    trust2 = 0
    trust3 = 0
    branch_primary = 0
    branch_carrier = 0
    min_p_selected = Inf
    n_p_selected_nonpositive = 0
    max_abs_p_selected_minus_primary = 0.0
    min_beta_primary = Inf
    max_primary_over_em = -Inf
    E_Q_primary = 0.0
    E_Q_selected = 0.0
    E_carrier = 0.0
    E_cons = 0.0
    E_internal_primary = 0.0
    E_internal_selected = 0.0
    min_rho = Inf
    min_ei = Inf
    min_p = Inf
    ratios = Float64[]

    gamma_local = Float64(γ)
    one_minus_gamma = 1.0 - gamma_local
    inv_gamma_minus_one = 1.0 / (gamma_local - 1.0)
    for (_, b) in blocks
        b.rho_e_aux === nothing && continue
        b.Bx_face === nothing && continue
        NGp = NG + 1
        nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG
        Uh = Array(@view b.U[NGp:nx_end, NGp:ny_end, NGp:nz_end, 1:5])
        qh = Array(@view b.rho_e_aux[NGp:nx_end, NGp:ny_end, NGp:nz_end])
        Volh = Array(@view b.Vol[NGp:nx_end, NGp:ny_end, NGp:nz_end])
        face_fluxes = (
            Array(@view b.Bx_face[NGp:nx_end+1, NGp:ny_end, NGp:nz_end]),
            Array(@view b.By_face[NGp:nx_end, NGp:ny_end+1, NGp:nz_end]),
            Array(@view b.Bz_face[NGp:nx_end, NGp:ny_end, NGp:nz_end+1]),
        )
        face_metrics = _ot_host_ct_metrics(b, NGp, nx_end, ny_end, nz_end)
        for k in 1:b.Nz, j in 1:b.Ny, i in 1:b.Nx
            n_cells += 1
            rho = Float64(Uh[i,j,k,1])
            mx = Float64(Uh[i,j,k,2])
            my = Float64(Uh[i,j,k,3])
            mz = Float64(Uh[i,j,k,4])
            energy = Float64(Uh[i,j,k,5])
            magnetic = _ot_carrier_recover_cell_b(
                face_fluxes, face_metrics, i, j, k,
            )
            kinetic = 0.5 * (mx*mx + my*my + mz*mz) / rho
            magnetic_energy = 0.5 * Float64(INV_MU0_SI) *
                (magnetic[1]^2 + magnetic[2]^2 + magnetic[3]^2)
            primary_internal = energy - kinetic - magnetic_energy
            em_total = kinetic + magnetic_energy
            q = Float64(qh[i,j,k])
            e_carrier = Float64(ct_carrier_internal_energy(
                q, rho, gamma_local,
            ))
            p_primary = (gamma_local - 1.0) * primary_internal
            is_carrier_branch = primary_internal <
                Float64(CT_DUAL_E_CONDITION_ENTER) *
                max(em_total, eps(Float64))
            if is_carrier_branch
                branch_carrier += 1
            else
                branch_primary += 1
            end
            selected_internal = is_carrier_branch ?
                Float64(ct_carrier_pressure_candidate(
                    q, rho, gamma_local, primary_internal,
                )) : primary_internal
            p_selected = (gamma_local - 1.0) * selected_internal
            min_p_selected = min(min_p_selected, p_selected)
            p_selected <= 0.0 && (n_p_selected_nonpositive += 1)
            max_abs_p_selected_minus_primary = max(
                max_abs_p_selected_minus_primary,
                abs(p_selected - p_primary),
            )
            magnetic_energy > 0.0 && (
                min_beta_primary = min(
                    min_beta_primary, p_primary / magnetic_energy,
                )
            )
            max_primary_over_em = max(
                max_primary_over_em,
                primary_internal / max(em_total, eps(Float64)),
            )
            inv_volume = Float64(Volh[i,j,k])
            E_Q_primary += (
                kinetic + p_primary * inv_gamma_minus_one +
                magnetic_energy
            ) / inv_volume
            E_Q_selected += (
                kinetic + p_selected * inv_gamma_minus_one +
                magnetic_energy
            ) / inv_volume
            E_carrier += e_carrier / inv_volume
            E_cons += energy / inv_volume
            E_internal_primary += primary_internal / inv_volume
            E_internal_selected += selected_internal / inv_volume
            min_rho = min(min_rho, rho)
            min_ei = min(min_ei, primary_internal)
            min_p = min(min_p, p_primary)
            min_q = min(min_q, q)
            if !isfinite(q)
                n_q_nonfinite += 1
            elseif q <= 0.0
                n_q_nonpositive += 1
            end
            if primary_internal > 0.0
                ratio = e_carrier / primary_internal
                if !isfinite(ratio)
                    n_ratio_nonfinite += 1
                else
                    push!(ratios, ratio)
                    min_ratio = min(min_ratio, ratio)
                    ratio < 1e-2 && (n_ratio_lt_1e_2 += 1)
                    ratio < 1e-3 && (n_ratio_lt_1e_3 += 1)
                    ratio < 1e-4 && (n_ratio_lt_1e_4 += 1)
                end
            else
                n_primary_nonpositive += 1
            end
            trust = ct_carrier_trust_provenance(
                q, rho, gamma_local, primary_internal,
            )
            trust == 0 && (trust0 += 1)
            trust == 1 && (trust1 += 1)
            trust == 2 && (trust2 += 1)
            trust == 3 && (trust3 += 1)
        end
    end
    return (
        min_q=min_q,
        min_ratio=min_ratio,
        ratios=ratios,
        n_cells=n_cells,
        n_q_nonpositive=n_q_nonpositive,
        n_q_nonfinite=n_q_nonfinite,
        n_ratio_nonfinite=n_ratio_nonfinite,
        n_primary_nonpositive=n_primary_nonpositive,
        n_ratio_lt_1e_2=n_ratio_lt_1e_2,
        n_ratio_lt_1e_3=n_ratio_lt_1e_3,
        n_ratio_lt_1e_4=n_ratio_lt_1e_4,
        trust0=trust0,
        trust1=trust1,
        trust2=trust2,
        trust3=trust3,
        branch_primary=branch_primary,
        branch_carrier=branch_carrier,
        min_p_selected=min_p_selected,
        n_p_selected_nonpositive=n_p_selected_nonpositive,
        max_abs_p_selected_minus_primary=max_abs_p_selected_minus_primary,
        min_beta_primary=min_beta_primary,
        max_primary_over_em=max_primary_over_em,
        E_Q_primary=E_Q_primary,
        E_Q_selected=E_Q_selected,
        E_carrier=E_carrier,
        E_cons=E_cons,
        E_internal_primary=E_internal_primary,
        E_internal_selected=E_internal_selected,
        min_rho=min_rho,
        min_ei=min_ei,
        min_p=min_p,
    )
end

function _ot_carrier_quantile(sorted_values, q)
    isempty(sorted_values) && return NaN
    position = q * (length(sorted_values) - 1) + 1
    lower = floor(Int, position)
    upper = ceil(Int, position)
    lower == upper && return Float64(sorted_values[lower])
    return Float64(
        sorted_values[lower] +
        (position - lower) * (sorted_values[upper] - sorted_values[lower]),
    )
end

function _ot_carrier_global_ratios(local_ratios, comm)
    nlocal = Simflow._case_observer_local!(@__MODULE__, :ot_carrier_ratio_count; communicator=comm) do
        length(local_ratios)
    end
    maxlocal = Simflow._case_observer_collective!(() -> MPI.Allreduce(nlocal, MPI.MAX, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    maxlocal == 0 && return Float64[]
    padded = Simflow._case_observer_local!(@__MODULE__, :ot_carrier_ratio_padding; communicator=comm) do
        padded = fill(NaN, maxlocal)
        nlocal > 0 && (padded[1:nlocal] .= local_ratios)
        padded
    end
    gathered = Simflow._case_observer_collective!(() -> MPI.Allgather(padded, comm), @__MODULE__, :ot_carrier_allgather; communicator=comm, refs=(padded,))
    return Simflow._case_observer_local!(@__MODULE__, :ot_carrier_ratio_sort; communicator=comm) do
        ratios = Float64[]
        for rank in 0:(MPI.Comm_size(comm)-1)
            chunk = view(gathered, rank*maxlocal+1:(rank+1)*maxlocal)
            for value in chunk
                isfinite(value) && push!(ratios, Float64(value))
            end
        end
        sort!(ratios)
        ratios
    end
end

function _ot_carrier_global_stats(local_stats, blocks, comm)
    n_cells = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_cells, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_q = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_q, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_ratio = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_ratio, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_q_nonpositive =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_q_nonpositive, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_q_nonfinite = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_q_nonfinite, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_ratio_nonfinite =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_ratio_nonfinite, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_primary_nonpositive =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_primary_nonpositive, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_ratio_lt_1e_2 =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_ratio_lt_1e_2, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_ratio_lt_1e_3 =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_ratio_lt_1e_3, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_ratio_lt_1e_4 =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_ratio_lt_1e_4, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    trust0 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust0, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    trust1 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust1, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    trust2 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust2, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    trust3 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust3, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    branch_primary =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.branch_primary, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    branch_carrier =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.branch_carrier, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_p_selected =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_p_selected, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    n_p_selected_nonpositive =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_p_selected_nonpositive, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    max_abs_p_selected_minus_primary = Simflow._case_observer_collective!(() -> MPI.Allreduce(
        local_stats.max_abs_p_selected_minus_primary, MPI.MAX, comm,
    ), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_beta_primary =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_beta_primary, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    max_primary_over_em =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.max_primary_over_em, MPI.MAX, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    E_Q_primary = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.E_Q_primary, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    E_Q_selected = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.E_Q_selected, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    E_carrier = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.E_carrier, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    E_cons = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.E_cons, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    E_internal_primary =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.E_internal_primary, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    E_internal_selected =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.E_internal_selected, MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_rho = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_rho, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_ei = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_ei, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    min_p = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_p, MPI.MIN, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)

    divB_sq_local = Simflow._case_observer_local!(@__MODULE__, :ot_carrier_divb_cell_sampling; communicator=comm) do
        _compute_divB_L2_local(blocks)
    end
    divB_sq_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(divB_sq_local), MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    divB_face_sq_local = Simflow._case_observer_local!(@__MODULE__, :ot_carrier_divb_face_sampling; communicator=comm) do
        _compute_divB_face_local(blocks)
    end
    divB_face_sq_global =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(divB_face_sq_local), MPI.SUM, comm), @__MODULE__, :ot_carrier_allreduce; communicator=comm)
    divB_cell_L2, divB_face_L2 = Simflow._case_observer_local!(@__MODULE__, :ot_carrier_norms; communicator=comm) do
        (sqrt(divB_sq_global / n_cells), sqrt(divB_face_sq_global / n_cells))
    end

    ratios = _ot_carrier_global_ratios(local_stats.ratios, comm)
    return Simflow._case_observer_local!(@__MODULE__, :ot_carrier_global_values; communicator=comm) do
        n_ratio_valid = length(ratios)
        (
            n_cells=n_cells,
            min_q=min_q,
            min_ratio=isinf(min_ratio) ? NaN : min_ratio,
            n_ratio_valid=n_ratio_valid,
            q_ratio_p01=_ot_carrier_quantile(ratios, 0.01),
            q_ratio_p10=_ot_carrier_quantile(ratios, 0.10),
            q_ratio_p50=_ot_carrier_quantile(ratios, 0.50),
            q_ratio_p90=_ot_carrier_quantile(ratios, 0.90),
            q_ratio_p99=_ot_carrier_quantile(ratios, 0.99),
            q_ratio_max=isempty(ratios) ? NaN : ratios[end],
            n_ratio_lt_1e_2=n_ratio_lt_1e_2,
            n_ratio_lt_1e_3=n_ratio_lt_1e_3,
            n_ratio_lt_1e_4=n_ratio_lt_1e_4,
            trust0=trust0,
            trust1=trust1,
            trust2=trust2,
            trust3=trust3,
            n_q_nonpositive=n_q_nonpositive,
            n_q_nonfinite=n_q_nonfinite,
            n_ratio_nonfinite=n_ratio_nonfinite,
            n_primary_nonpositive=n_primary_nonpositive,
            branch_primary=branch_primary,
            branch_carrier=branch_carrier,
            min_p_selected=min_p_selected,
            n_p_selected_nonpositive=n_p_selected_nonpositive,
            max_abs_p_selected_minus_primary=max_abs_p_selected_minus_primary,
            min_beta_primary=isinf(min_beta_primary) ? NaN : min_beta_primary,
            max_primary_over_em=max_primary_over_em,
            E_Q_primary=E_Q_primary,
            E_Q_selected=E_Q_selected,
            E_carrier=E_carrier,
            E_cons=E_cons,
            E_Q_primary_minus_E_cons=E_Q_primary - E_cons,
            E_Q_selected_minus_E_cons=E_Q_selected - E_cons,
            E_internal_primary=E_internal_primary,
            E_internal_selected=E_internal_selected,
            E_carrier_minus_E_internal_primary=E_carrier - E_internal_primary,
            primary_energy_drift=NaN,
            divB_cell_L2=divB_cell_L2,
            divB_face_L2=divB_face_L2,
            min_rho_primary=min_rho,
            min_ei_primary=min_ei,
            min_p_primary=min_p,
        )
    end
end

function _ot_carrier_format_row(row)
    parts = String[]
    for value in values(row)
        push!(parts, value isa Integer ? string(value) :
              @sprintf("%.16e", Float64(value)))
    end
    return join(parts, " ")
end

function _run_ot_carrier_diagnostics(
    tt, state_time, current_dt, blocks, world_rank,
    Block_Nprocs, block_comms,
)
    _ot_carrier_enabled() || return nothing
    _init_ot_carrier_stats_file()
    local_stats = Simflow._case_observer_local!(@__MODULE__, :ot_carrier_sampling) do
        _ot_carrier_local_stats(blocks)
    end
    global_stats = _ot_carrier_global_stats(
        local_stats, blocks, MPI.COMM_WORLD,
    )
    Simflow._case_observer_local!(@__MODULE__, :ot_carrier_append) do
        tt == 0 && (_OT_CARRIER_E_CONS0[] = global_stats.E_cons)
        e_cons0 = _OT_CARRIER_E_CONS0[]
        drift = isfinite(e_cons0) && e_cons0 != 0.0 ?
            abs(global_stats.E_cons / e_cons0 - 1.0) : NaN
        row = (
            tt, state_time, current_dt,
            global_stats.n_cells, global_stats.min_q,
            global_stats.min_ratio, global_stats.n_ratio_valid,
            global_stats.q_ratio_p01, global_stats.q_ratio_p10,
            global_stats.q_ratio_p50, global_stats.q_ratio_p90,
            global_stats.q_ratio_p99, global_stats.q_ratio_max,
            global_stats.n_ratio_lt_1e_2, global_stats.n_ratio_lt_1e_3,
            global_stats.n_ratio_lt_1e_4,
            global_stats.trust0, global_stats.trust1,
            global_stats.trust2, global_stats.trust3,
            global_stats.n_q_nonpositive, global_stats.n_q_nonfinite,
            global_stats.n_ratio_nonfinite,
            global_stats.n_primary_nonpositive,
            global_stats.branch_primary, global_stats.branch_carrier,
            global_stats.min_p_selected,
            global_stats.n_p_selected_nonpositive,
            global_stats.max_abs_p_selected_minus_primary,
            global_stats.min_beta_primary,
            global_stats.max_primary_over_em,
            global_stats.E_Q_primary, global_stats.E_Q_selected,
            global_stats.E_carrier, global_stats.E_cons,
            global_stats.E_Q_primary_minus_E_cons,
            global_stats.E_Q_selected_minus_E_cons,
            global_stats.E_internal_primary,
            global_stats.E_internal_selected,
            global_stats.E_carrier_minus_E_internal_primary,
            drift,
            global_stats.divB_cell_L2, global_stats.divB_face_L2,
            global_stats.min_rho_primary, global_stats.min_ei_primary,
            global_stats.min_p_primary,
        )
        if world_rank == 0
            io = _OT_CARRIER_LOG[]
            io === nothing || (println(io, _ot_carrier_format_row(row)); flush(io))
        end
    end
    return nothing
end
