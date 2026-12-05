# simflow-extension-loading: purelocal
# Physical 3-D Orszag-Tang/metric-CT observers in the isolated case runtime.
if test_case == "MetricCTAlfven"
    include(joinpath(@__DIR__, "..", "..", "Benchmark", "METRIC_CT_WARPED", "metric_ct_analytic.jl"))
end
include(joinpath(@__DIR__, "..", "..", "Benchmark", "METRIC_CT_WARPED", "metric_ct_diagnostics.jl"))
include(joinpath(@__DIR__, "..", "..", "Benchmark", "METRIC_CT_WARPED", "metric_ct_carrier_diagnostics.jl"))
include(joinpath(@__DIR__, "..", "..", "Benchmark", "METRIC_CT_WARPED", "metric_ct_passive_scalar_diagnostics.jl"))
_ot_stats_file() = isempty(diagnostic_file) ? joinpath(dirname(plot_directory), "stats.dat") : diagnostic_file
_ot_metric_case() = test_case in ("MetricCTUniform", "MetricCTAlfven")
function in_situ_initial_prepare(
    activeTime, blocks, world_rank, Block_Nprocs, block_comms,
)
    Simflow._case_observer_local!(@__MODULE__, :ot3d_initialize) do
        _initialize_metric_ct_passive_scalar!(blocks)
    end
    return nothing
end

function in_situ_initial_observe(
    activeTime, blocks, world_rank, Block_Nprocs, block_comms,
)
    _init_stats_file()
    _run_metric_ct_passive_scalar_diagnostics(
        0, activeTime, zero(FT), blocks, world_rank,
        Block_Nprocs, block_comms,
    )
    _run_metric_ct_carrier_diagnostics(
        0, activeTime, zero(FT), blocks, world_rank,
        Block_Nprocs, block_comms,
    )
    return nothing
end

function in_situ_initial_process(
    activeTime, blocks, world_rank, Block_Nprocs, block_comms,
)
    in_situ_initial_prepare(activeTime, blocks, world_rank, Block_Nprocs, block_comms)
    return in_situ_initial_observe(activeTime, blocks, world_rank, Block_Nprocs, block_comms)
end

function _init_stats_file()
    Simflow._case_observer_local!(@__MODULE__, :ot3d_header) do
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            mkpath(dirname(_ot_stats_file()))
            Simflow._observer_file!(@__MODULE__, _ot_stats_file(), "w") do io
                if _ot_metric_case()
                    println(io, metric_ct_stats_header())
                else
                    println(io, "# 3D Orszag-Tang MHD turbulence diagnostics")
                    println(io, "# step   time          dt            E_kin         E_th          E_mag         E_total       divB_cell_L2  divB_face_L2")
                end
            end
        end
    end
end

# Compute L2 norm of ∇·B over all local interior cells (2nd-order central diff).
# Bx,By,Bz are primitive components 7,8,9. For this uniform Cartesian mesh we use
# the constant cell spacing dx=dy=dz=Lx/Nx read from the coordinate arrays.
function _compute_divB_L2_local(blocks)
    divB_sq_local = zero(FT)
    for (bid, b) in blocks
        (b.Nx < 2 || b.Ny < 2 || b.Nz < 2) && continue   # need ≥2 cells per direction
        NGp = NG + 1
        nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG
        # Cell spacing from coordinate arrays (uniform, take first cell).
        # NOTE: b.x/b.y/b.z are GPU arrays — must Array() to host before scalar indexing.
        x_h = Array(@view b.x[NGp:NGp+1, NGp, NGp])
        y_h = Array(@view b.y[NGp, NGp:NGp+1, NGp])
        z_h = Array(@view b.z[NGp, NGp, NGp:NGp+1])
        dx = Float64(x_h[2] - x_h[1])
        dy = Float64(y_h[2] - y_h[1])
        dz = Float64(z_h[2] - z_h[1])
        if dx == 0 || dy == 0 || dz == 0
            continue
        end
        # Pull a padded B-field slab to host (one ghost on each side of interior)
        Bx_h = Array(@view b.Q[NGp-1:nx_end+1, NGp-1:ny_end+1, NGp-1:nz_end+1, 7])
        By_h = Array(@view b.Q[NGp-1:nx_end+1, NGp-1:ny_end+1, NGp-1:nz_end+1, 8])
        Bz_h = Array(@view b.Q[NGp-1:nx_end+1, NGp-1:ny_end+1, NGp-1:nz_end+1, 9])
        # Host array has shape (b.Nx+3, b.Ny+3, b.Nz+3); interior cell (ii=NGp..nx_end)
        # maps to host index h = ii - (NGp-1) + 1 = ii - NGp + 2, i.e. interior h ∈ 2..b.Nx+1
        for kk in 2:(b.Nz+1), jj in 2:(b.Ny+1), ii in 2:(b.Nx+1)
            dBxdx = (Bx_h[ii+1, jj, kk] - Bx_h[ii-1, jj, kk]) / (2.0 * dx)
            dBydy = (By_h[ii, jj+1, kk] - By_h[ii, jj-1, kk]) / (2.0 * dy)
            dBzdz = (Bz_h[ii, jj, kk+1] - Bz_h[ii, jj, kk-1]) / (2.0 * dz)
            divB = dBxdx + dBydy + dBzdz
            divB_sq_local += divB * divB
        end
    end
    return divB_sq_local
end

# CT-compatible divergence from face-centered B. This is the discrete quantity
# preserved by the curl update; cell-centered central differences are diagnostic only.
function _compute_divB_face_local(blocks)
    divB_sq_local = zero(FT)
    for (bid, b) in blocks
        b.Bx_face === nothing && continue
        NGp = NG + 1
        nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG
        Bxf = Array(@view b.Bx_face[NGp:nx_end+1, NGp:ny_end, NGp:nz_end])
        Byf = Array(@view b.By_face[NGp:nx_end, NGp:ny_end+1, NGp:nz_end])
        Bzf = Array(@view b.Bz_face[NGp:nx_end, NGp:ny_end, NGp:nz_end+1])
        inv_volume = Array(@view b.Vol[NGp:nx_end, NGp:ny_end, NGp:nz_end])
        for kk in 1:b.Nz, jj in 1:b.Ny, ii in 1:b.Nx
            divB = inv_volume[ii,jj,kk] * (
                Bxf[ii+1,jj,kk] - Bxf[ii,jj,kk] +
                Byf[ii,jj+1,kk] - Byf[ii,jj,kk] +
                Bzf[ii,jj,kk+1] - Bzf[ii,jj,kk]
            )
            divB_sq_local += divB * divB
        end
    end
    return divB_sq_local
end

function _metric_ct_raw_minima_local(blocks)
    min_rho = Inf
    min_ei = Inf
    min_p = Inf
    valid = true
    for (_, b) in blocks
        lo = NG + 1
        u = Array(@view b.U[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz, :])
        magnetic = Array(@view b.Q[
            lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz, 7:9,
        ])
        size(u, 4) >= 5 || error(
            "metric CT diagnostics require five compact hydro components",
        )
        for k in 1:b.Nz, j in 1:b.Ny, i in 1:b.Nx
            raw = mhd_raw_thermo_components(
                u[i,j,k,1], u[i,j,k,2], u[i,j,k,3], u[i,j,k,4],
                u[i,j,k,5], magnetic[i,j,k,1], magnetic[i,j,k,2],
                magnetic[i,j,k,3], γ,
            )
            valid &= isfinite(raw[1]) && isfinite(raw[4]) && isfinite(raw[5]) &&
                     raw[1] > 0 && raw[4] > 0 && raw[5] > 0
            min_rho = min(min_rho, raw[1])
            min_ei = min(min_ei, raw[4])
            min_p = min(min_p, raw[5])
        end
    end
    return (rho=min_rho, ei=min_ei, p=min_p, valid=valid)
end

function _metric_ct_conservative_energy_local(blocks)
    energy = 0.0
    for (_, b) in blocks
        lo = NG + 1
        u = Array(@view b.U[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz, 5])
        inverse_volume = Array(@view b.Vol[
            lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz,
        ])
        for index in eachindex(u, inverse_volume)
            energy += Float64(u[index]) / Float64(inverse_volume[index])
        end
    end
    return energy
end

function _metric_ct_uniform_error_local(blocks)
    target = collect(metric_ct_uniform_state)
    errors = zeros(FT, length(target))
    core_errors = zeros(FT, length(target))
    locations = fill((0, 0, 0, 0), length(target))
    for (bid, b) in blocks
        lo = NG + 1
        q = Array(@view b.Q[lo:NG+b.Nx, lo:NG+b.Ny, lo:NG+b.Nz, :])
        for n in eachindex(target)
            component_error = abs.(view(q, :, :, :, n) .- target[n])
            component_max, component_index = findmax(component_error)
            if component_max > errors[n]
                errors[n] = component_max
                locations[n] = (bid, Tuple(component_index)...)
            end
            if b.Nx > 4 && b.Ny > 4 && b.Nz > 4
                core_errors[n] = max(
                    core_errors[n],
                    maximum(view(component_error, 3:b.Nx-2, 3:b.Ny-2, 3:b.Nz-2)),
                )
            end
        end
    end
    return errors, core_errors, locations
end

function _emit_ot3d_diagnostics_console(payload::Simflow.StructuredObserverPayload)
    (; tt, state_time, current_dt, world_rank) = payload.metadata
    (; ekin, eth, emag, etot, divB_L2, divB_face_L2) = payload.data
    world_rank == 0 || return
    @printf("  [diag] step=%-6d t=%.4f dt=%.3e  E_kin=%.4e E_th=%.4e E_mag=%.4e  E_tot=%.4e  |divB|cell=%.4e |divB|face=%.4e\n",
            tt, state_time, current_dt, ekin, eth, emag, etot, divB_L2, divB_face_L2)
end

function in_situ_post_process(tt, activeTime, current_dt, blocks, world_rank, Block_Nprocs, block_comms)
    if tt % diagnostic_interval != 0 && tt != 1
        return
    end

    state_time = activeTime + current_dt
    raw_minima = (rho=NaN, ei=NaN, p=NaN)
    conservative_energy = NaN
    if _ot_metric_case()
        local_raw = Simflow._case_observer_local!(@__MODULE__, :ot3d_raw_sampling) do
            _metric_ct_raw_minima_local(blocks)
        end
        raw_minima = (
            rho=Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(local_raw.rho), MPI.MIN, MPI.COMM_WORLD), @__MODULE__, :ot3d_allreduce),
            ei=Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(local_raw.ei), MPI.MIN, MPI.COMM_WORLD), @__MODULE__, :ot3d_allreduce),
            p=Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(local_raw.p), MPI.MIN, MPI.COMM_WORLD), @__MODULE__, :ot3d_allreduce),
        )
        raw_valid = Simflow._case_observer_collective!(() -> MPI.Allreduce(
            local_raw.valid ? Int32(1) : Int32(0), MPI.MIN, MPI.COMM_WORLD,
        ), @__MODULE__, :ot3d_allreduce) == Int32(1)
        local_energy = Simflow._case_observer_local!(@__MODULE__, :ot3d_raw_validate) do
            raw_valid && all(isfinite, raw_minima) &&
                raw_minima.rho > 0 && raw_minima.ei > 0 && raw_minima.p > 0 || error(
                    "metric CT raw-state validation failed at step $tt: $raw_minima",
                )
            _metric_ct_conservative_energy_local(blocks)
        end
        conservative_energy = Simflow._case_observer_collective!(() -> MPI.Allreduce(
            local_energy,
            MPI.SUM,
            MPI.COMM_WORLD,
        ), @__MODULE__, :ot3d_allreduce)
    end

    ekin, eth, emag = compute_integral_energies(blocks, MPI.COMM_WORLD)
    divB_sq_local = Simflow._case_observer_local!(@__MODULE__, :ot3d_divb_cell_sampling) do
        _compute_divB_L2_local(blocks)
    end
    divB_sq_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(divB_sq_local), MPI.SUM, MPI.COMM_WORLD), @__MODULE__, :ot3d_allreduce)
    divB_face_sq_local = Simflow._case_observer_local!(@__MODULE__, :ot3d_divb_face_sampling) do
        _compute_divB_face_local(blocks)
    end
    divB_face_sq_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(
        Float64(divB_face_sq_local), MPI.SUM, MPI.COMM_WORLD,
    ), @__MODULE__, :ot3d_allreduce)

    # Cell count for normalization
    ncell_local = Simflow._case_observer_local!(@__MODULE__, :ot3d_cell_count) do
        ncell_local = 0
        for (bid, b) in blocks
            ncell_local += b.Nx * b.Ny * b.Nz
        end
        ncell_local
    end
    ncell_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(ncell_local, MPI.SUM, MPI.COMM_WORLD), @__MODULE__, :ot3d_allreduce)
    divB_L2, divB_face_L2 = Simflow._case_observer_local!(@__MODULE__, :ot3d_norms) do
        (sqrt(divB_sq_global / ncell_global),
         ct_mode ? sqrt(divB_face_sq_global / ncell_global) : FT(NaN))
    end
    uniform_errors = if test_case == "MetricCTUniform"
        local_errors, local_core_errors, uniform_locations, global_errors, global_core_errors =
            Simflow._case_observer_local!(@__MODULE__, :ot3d_uniform_sampling) do
                local_errors, local_core_errors, uniform_locations =
                    _metric_ct_uniform_error_local(blocks)
                (local_errors, local_core_errors, uniform_locations,
                 similar(local_errors, Float64), similar(local_core_errors, Float64))
        end
        for index in eachindex(local_errors)
            global_errors[index] = Simflow._case_observer_collective!(
                () -> MPI.Allreduce(Float64(local_errors[index]), MPI.MAX, MPI.COMM_WORLD),
                @__MODULE__, :ot3d_allreduce)
        end
        for index in eachindex(local_core_errors)
            global_core_errors[index] = Simflow._case_observer_collective!(
                () -> MPI.Allreduce(Float64(local_core_errors[index]), MPI.MAX, MPI.COMM_WORLD),
                @__MODULE__, :ot3d_allreduce)
        end
        (global_errors, global_core_errors, uniform_locations)
    else
        (Float64[], Float64[], NTuple{4,Int}[])
    end
    alfven_errors = if test_case == "MetricCTAlfven"
        metric_ct_error_norms(blocks, state_time)
    else
        (l1_transverse=0.0, l2_transverse=0.0, physical_volume=0.0)
    end

    Simflow._case_observer_local!(@__MODULE__, :ot3d_append) do
        etot = ekin + eth + emag
        if world_rank == 0
            payload = Simflow.StructuredObserverPayload(
                (; tt, state_time, current_dt, world_rank),
                (; statistics=:sampled_at_caller_window),
                (; ekin, eth, emag, etot, divB_L2, divB_face_L2),
            )
            Simflow.emit_structured_observer_payload(_emit_ot3d_diagnostics_console, payload)
            if test_case == "MetricCTUniform"
                global_errors, global_core_errors, uniform_locations = uniform_errors
                @printf(
                    "  [metric-ct] uniform L_inf error=%.6e  components=%s\n",
                    maximum(global_errors), string(global_errors),
                )
                @printf("  [metric-ct] core components=%s\n", string(global_core_errors))
                @printf("  [metric-ct] local max locations=%s\n", string(uniform_locations))
            elseif test_case == "MetricCTAlfven"
                @printf(
                    "  [metric-ct] Alfven L1=%.6e L2=%.6e\n",
                    alfven_errors.l1_transverse, alfven_errors.l2_transverse,
                )
            end
            Simflow._observer_file!(@__MODULE__, _ot_stats_file(), "a") do io
                if _ot_metric_case()
                    uniform_core_linf = test_case == "MetricCTUniform" ?
                        maximum(uniform_errors[2]) : 0.0
                    @printf(
                        io,
                        "%d %d %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e\n",
                        Nx_b[1], tt, state_time, current_dt,
                        alfven_errors.l1_transverse,
                        alfven_errors.l2_transverse,
                        uniform_core_linf,
                        raw_minima.rho,
                        raw_minima.ei,
                        raw_minima.p,
                        divB_face_L2,
                        conservative_energy,
                    )
                else
                    @printf(io, "%-7d %.6e  %.6e  %.6e  %.6e  %.6e  %.6e  %.6e  %.6e\n",
                            tt, state_time, current_dt, ekin, eth, emag, etot,
                            divB_L2, divB_face_L2)
                end
            end
        end
    end
    _run_metric_ct_carrier_diagnostics(
        tt, state_time, current_dt, blocks, world_rank,
        Block_Nprocs, block_comms,
    )
    _run_metric_ct_passive_scalar_diagnostics(
        tt, state_time, current_dt, blocks, world_rank,
        Block_Nprocs, block_comms,
    )
end


function validate_configured_case!()
    diagnostic_interval > 0 || error("diagnostic_interval must be positive")
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_process, :collective)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_prepare, :collective)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_observe, :collective)
