# Benchmark-local uniform-flow passive-scalar fixture for the MetricCT carrier.
#
# The carrier is initialized as
#
#     q(x, 0) = q_eq * (1 + A*sin(2*pi*(x - x_lo)/Lx)),
#     q_eq = p0 * rho0^(1-gamma),
#
# while the MHD state remains uniform.  The exact passive-scalar solution is
# the same profile translated by u*t.  This isolates the q advection operator
# from MHD feedback and from the low-beta pressure-recovery branch.

using Printf
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

const METRIC_CT_PASSIVE_SCALAR_COLUMNS = (
    :step, :time, :dt, :n_cells,
    :l1_ratio, :l2_ratio,
    :min_ratio, :max_ratio, :max_abs_ratio_dev,
    :min_q, :max_q,
    :n_q_nonpositive, :n_q_nonfinite,
    :trust0, :trust1, :trust2, :trust3,
    :branch_primary, :branch_carrier,
    :integral_q, :integral_q0, :integral_q_rel_drift,
    :divB_face_L2, :E_cons,
    :min_rho_primary, :min_p_primary,
)

metric_ct_passive_scalar_stats_header() =
    "# " * join(string.(METRIC_CT_PASSIVE_SCALAR_COLUMNS), " ")

const _METRIC_CT_PASSIVE_SCALAR_LOG = Ref{Union{Nothing,IO}}(nothing)
const _METRIC_CT_PASSIVE_SCALAR_INTEGRAL0 = Ref(NaN)

@inline function _metric_ct_passive_scalar_enabled()
    lowercase(get(ENV, "METRIC_CT_PASSIVE_SCALAR", "false")) in
        ("1", "true", "yes", "on")
end

function _metric_ct_passive_scalar_amplitude(::Type{T}) where {T<:AbstractFloat}
    raw = get(ENV, "METRIC_CT_PASSIVE_SCALAR_AMPLITUDE", "0.1")
    value = tryparse(Float64, raw)
    (value === nothing || !isfinite(value) || !(0.0 < value < 1.0)) && error(
        "METRIC_CT_PASSIVE_SCALAR_AMPLITUDE must be finite and in (0,1), got $(raw)",
    )
    return T(value)
end

function _metric_ct_passive_scalar_state()
    isdefined(@__MODULE__, :metric_ct_uniform_state) || error(
        "passive-scalar fixture requires metric_ct_uniform_state",
    )
    return getfield(@__MODULE__, :metric_ct_uniform_state)
end

@inline function _metric_ct_passive_scalar_cell_x(x, i, j, k)
    return (
        x[i,     j,     k    ] + x[i + 1, j,     k    ] +
        x[i,     j + 1, k    ] + x[i + 1, j + 1, k    ] +
        x[i,     j,     k + 1] + x[i + 1, j,     k + 1] +
        x[i,     j + 1, k + 1] + x[i + 1, j + 1, k + 1]
    ) / 8
end

function _metric_ct_passive_scalar_block_length(b, x)
    lo = NG + 1
    x_lo = Float64(x[lo, lo, lo])
    x_hi = Float64(x[lo + b.Nx, lo, lo])
    length_x = x_hi - x_lo
    isfinite(length_x) && length_x > 0.0 || error(
        "passive-scalar fixture requires a positive physical x extent",
    )
    return x_lo, length_x
end

@inline function _metric_ct_passive_scalar_exact_ratio(
    x, x_lo, length_x, velocity, time, amplitude,
)
    phase = 2 * pi * (x - x_lo - velocity * time) / length_x
    return one(amplitude) + amplitude * sin(phase)
end

function _initialize_metric_ct_passive_scalar!(blocks)
    _metric_ct_passive_scalar_enabled() || return nothing
    state = _metric_ct_passive_scalar_state()
    rho0 = FT(state[1])
    velocity = FT(state[2])
    pressure0 = FT(state[5])
    gamma_local = FT(γ)
    amplitude = _metric_ct_passive_scalar_amplitude(FT)
    q_eq = pressure0 * rho0^(one(FT) - gamma_local)

    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        b.rho_e_aux === nothing && continue
        x = Array(b.x)
        q_host = Array{FT,3}(undef, size(b.rho_e_aux))
        x_lo, length_x = _metric_ct_passive_scalar_block_length(b, x)
        for k in axes(q_host, 3), j in axes(q_host, 2), i in axes(q_host, 1)
            xc = _metric_ct_passive_scalar_cell_x(x, i, j, k)
            ratio = _metric_ct_passive_scalar_exact_ratio(
                FT(xc), FT(x_lo), FT(length_x), velocity, zero(FT), amplitude,
            )
            q_host[i, j, k] = q_eq * ratio
        end
        _ct_copy_host_sheet_to_device!(b.rho_e_aux, q_host)
    end
    return nothing
end

function _metric_ct_passive_scalar_local_stats(blocks, state_time)
    gamma_local = Float64(γ)
    amplitude = Float64(_metric_ct_passive_scalar_amplitude(Float64))
    state = _metric_ct_passive_scalar_state()
    velocity = Float64(state[2])

    n_cells = 0
    l1_weighted = 0.0
    l2_weighted = 0.0
    physical_volume = 0.0
    min_ratio = Inf
    max_ratio = -Inf
    max_abs_ratio_dev = 0.0
    min_q = Inf
    max_q = -Inf
    n_q_nonpositive = 0
    n_q_nonfinite = 0
    trust0 = 0
    trust1 = 0
    trust2 = 0
    trust3 = 0
    branch_primary = 0
    branch_carrier = 0
    integral_q = 0.0
    min_rho = Inf
    min_p = Inf

    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        b.rho_e_aux === nothing && continue
        lo = NG + 1
        Uh = Array(@view b.U[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz, 1:5])
        Qh = Array(@view b.Q[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz, :])
        qh = Array(@view b.rho_e_aux[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz])
        Volh = Array(@view b.Vol[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz])
        x = Array(b.x)
        x_lo, length_x = _metric_ct_passive_scalar_block_length(b, x)

        for k in 1:b.Nz, j in 1:b.Ny, i in 1:b.Nx
            n_cells += 1
            rho = Float64(Uh[i, j, k, 1])
            pressure = Float64(Qh[i, j, k, 5])
            q = Float64(qh[i, j, k])
            primary_internal = pressure / (gamma_local - 1.0)
            carrier_internal = Float64(
                ct_carrier_internal_energy(q, rho, gamma_local),
            )
            ratio = primary_internal > 0.0 ?
                carrier_internal / primary_internal : NaN
            xc = _metric_ct_passive_scalar_cell_x(
                x, lo + i - 1, lo + j - 1, lo + k - 1,
            )
            exact = _metric_ct_passive_scalar_exact_ratio(
                Float64(xc), x_lo, length_x, velocity,
                Float64(state_time), amplitude,
            )
            volume = 1.0 / Float64(Volh[i, j, k])
            diff = ratio - exact
            l1_weighted += abs(diff) * volume
            l2_weighted += diff * diff * volume
            physical_volume += volume
            integral_q += q * volume

            min_ratio = min(min_ratio, ratio)
            max_ratio = max(max_ratio, ratio)
            max_abs_ratio_dev = max(max_abs_ratio_dev, abs(ratio - 1.0))
            min_q = min(min_q, q)
            max_q = max(max_q, q)
            if !isfinite(q)
                n_q_nonfinite += 1
            elseif q <= 0.0
                n_q_nonpositive += 1
            end

            bx = Float64(Qh[i, j, k, 7])
            by = Float64(Qh[i, j, k, 8])
            bz = Float64(Qh[i, j, k, 9])
            kinetic = 0.5 * (
                Float64(Uh[i, j, k, 2])^2 +
                Float64(Uh[i, j, k, 3])^2 +
                Float64(Uh[i, j, k, 4])^2
            ) / rho
            magnetic = 0.5 * Float64(INV_MU0_SI) *
                (bx * bx + by * by + bz * bz)
            em_total = kinetic + magnetic
            if primary_internal <
               Float64(CT_DUAL_E_CONDITION_ENTER) * max(em_total, eps(Float64))
                branch_carrier += 1
            else
                branch_primary += 1
            end
            trust = ct_carrier_trust_provenance(
                q, rho, gamma_local, primary_internal,
            )
            trust == 0 && (trust0 += 1)
            trust == 1 && (trust1 += 1)
            trust == 2 && (trust2 += 1)
            trust == 3 && (trust3 += 1)
            min_rho = min(min_rho, rho)
            min_p = min(min_p, pressure)
        end
    end

    return (
        n_cells=n_cells,
        l1_weighted=l1_weighted,
        l2_weighted=l2_weighted,
        physical_volume=physical_volume,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        max_abs_ratio_dev=max_abs_ratio_dev,
        min_q=min_q,
        max_q=max_q,
        n_q_nonpositive=n_q_nonpositive,
        n_q_nonfinite=n_q_nonfinite,
        trust0=trust0,
        trust1=trust1,
        trust2=trust2,
        trust3=trust3,
        branch_primary=branch_primary,
        branch_carrier=branch_carrier,
        integral_q=integral_q,
        min_rho=min_rho,
        min_p=min_p,
    )
end

function _metric_ct_passive_scalar_global_stats(local_stats, blocks, comm)
    n_cells = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_cells, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    l1_weighted = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.l1_weighted, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    l2_weighted = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.l2_weighted, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    physical_volume =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.physical_volume, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    min_ratio = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_ratio, MPI.MIN, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    max_ratio = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.max_ratio, MPI.MAX, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    max_abs_ratio_dev =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.max_abs_ratio_dev, MPI.MAX, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    min_q = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_q, MPI.MIN, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    max_q = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.max_q, MPI.MAX, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    n_q_nonpositive =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_q_nonpositive, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    n_q_nonfinite =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.n_q_nonfinite, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    trust0 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust0, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    trust1 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust1, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    trust2 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust2, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    trust3 = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.trust3, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    branch_primary =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.branch_primary, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    branch_carrier =
        Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.branch_carrier, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    integral_q = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.integral_q, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    min_rho = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_rho, MPI.MIN, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    min_p = Simflow._case_observer_collective!(() -> MPI.Allreduce(local_stats.min_p, MPI.MIN, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)

    divB_face_local = Simflow._case_observer_local!(@__MODULE__, :metric_ct_passive_scalar_divb_face_sampling; communicator=comm) do
        Float64(_compute_divB_face_local(blocks))
    end
    divB_face_sq = Simflow._case_observer_collective!(() -> MPI.Allreduce(divB_face_local, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)
    E_cons_local = Simflow._case_observer_local!(@__MODULE__, :metric_ct_passive_scalar_energy_sampling; communicator=comm) do
        _metric_ct_conservative_energy_local(blocks)
    end
    E_cons = Simflow._case_observer_collective!(() -> MPI.Allreduce(E_cons_local, MPI.SUM, comm), @__MODULE__, :metric_ct_passive_scalar_allreduce; communicator=comm)

    return Simflow._case_observer_local!(@__MODULE__, :metric_ct_passive_scalar_global_values; communicator=comm) do
        physical_volume > 0.0 || error("passive-scalar domain has zero volume")
        (
            n_cells=n_cells,
            l1_ratio=l1_weighted / physical_volume,
            l2_ratio=sqrt(l2_weighted / physical_volume),
            min_ratio=isinf(min_ratio) ? NaN : min_ratio,
            max_ratio=isinf(max_ratio) ? NaN : max_ratio,
            max_abs_ratio_dev=max_abs_ratio_dev,
            min_q=min_q,
            max_q=max_q,
            n_q_nonpositive=n_q_nonpositive,
            n_q_nonfinite=n_q_nonfinite,
            trust0=trust0,
            trust1=trust1,
            trust2=trust2,
            trust3=trust3,
            branch_primary=branch_primary,
            branch_carrier=branch_carrier,
            integral_q=integral_q,
            divB_face_L2=sqrt(divB_face_sq / n_cells),
            E_cons=E_cons,
            min_rho_primary=min_rho,
            min_p_primary=min_p,
        )
    end
end

function _metric_ct_passive_scalar_stats_path()
    base = get(
        ENV, "METRIC_CT_PASSIVE_SCALAR_STATS_FILE",
        joinpath(dirname(_ot_stats_file()), "passive_scalar_stats.dat"),
    )
    return abspath(base)
end

function _init_metric_ct_passive_scalar_stats_file()
    _metric_ct_passive_scalar_enabled() || return nothing
    Simflow._case_observer_local!(@__MODULE__, :metric_ct_passive_scalar_header) do
        _METRIC_CT_PASSIVE_SCALAR_LOG[] === nothing || return nothing
        MPI.Comm_rank(MPI.COMM_WORLD) == 0 || return nothing
        path = _metric_ct_passive_scalar_stats_path()
        mkpath(dirname(path))
        io = Simflow._acquire_observer_io!(@__MODULE__, :metric_ct_passive_scalar_log, _METRIC_CT_PASSIVE_SCALAR_LOG) do
            open(path, "w")
        end
        println(io, "# 3D MetricCT uniform-flow passive-scalar diagnostics")
        println(io, metric_ct_passive_scalar_stats_header())
        nothing
    end
    return nothing
end

function _run_metric_ct_passive_scalar_diagnostics(
    tt, state_time, current_dt, blocks, world_rank,
    Block_Nprocs, block_comms,
)
    _metric_ct_passive_scalar_enabled() || return nothing
    _init_metric_ct_passive_scalar_stats_file()
    local_stats = Simflow._case_observer_local!(@__MODULE__, :metric_ct_passive_scalar_sampling) do
        _metric_ct_passive_scalar_local_stats(blocks, state_time)
    end
    global_stats = _metric_ct_passive_scalar_global_stats(
        local_stats, blocks, MPI.COMM_WORLD,
    )
    Simflow._case_observer_local!(@__MODULE__, :metric_ct_passive_scalar_append) do
        tt == 0 && (_METRIC_CT_PASSIVE_SCALAR_INTEGRAL0[] = global_stats.integral_q)
        integral_q0 = _METRIC_CT_PASSIVE_SCALAR_INTEGRAL0[]
        integral_drift = isfinite(integral_q0) && integral_q0 != 0.0 ?
            abs(global_stats.integral_q / integral_q0 - 1.0) : NaN

        if world_rank == 0
            io = _METRIC_CT_PASSIVE_SCALAR_LOG[]
            io === nothing && return nothing
            parts = String[
                string(tt),
                @sprintf("%.16e", state_time),
                @sprintf("%.16e", current_dt),
                string(global_stats.n_cells),
                @sprintf("%.16e", global_stats.l1_ratio),
                @sprintf("%.16e", global_stats.l2_ratio),
                @sprintf("%.16e", global_stats.min_ratio),
                @sprintf("%.16e", global_stats.max_ratio),
                @sprintf("%.16e", global_stats.max_abs_ratio_dev),
                @sprintf("%.16e", global_stats.min_q),
                @sprintf("%.16e", global_stats.max_q),
                string(global_stats.n_q_nonpositive),
                string(global_stats.n_q_nonfinite),
                string(global_stats.trust0),
                string(global_stats.trust1),
                string(global_stats.trust2),
                string(global_stats.trust3),
                string(global_stats.branch_primary),
                string(global_stats.branch_carrier),
                @sprintf("%.16e", global_stats.integral_q),
                @sprintf("%.16e", integral_q0),
                @sprintf("%.16e", integral_drift),
                @sprintf("%.16e", global_stats.divB_face_L2),
                @sprintf("%.16e", global_stats.E_cons),
                @sprintf("%.16e", global_stats.min_rho_primary),
                @sprintf("%.16e", global_stats.min_p_primary),
            ]
            println(io, join(parts, " "))
            flush(io)
        end
    end
    return nothing
end
