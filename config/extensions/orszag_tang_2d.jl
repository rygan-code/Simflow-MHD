# simflow-extension-loading: purelocal
# Physical 2-D Orszag-Tang observers and per-case snapshot state.
include(joinpath(@__DIR__, "..", "..", "Benchmark", "ORSZAG_TANG_2D", "ot_diagnostics.jl"))
include(joinpath(@__DIR__, "..", "..", "Benchmark", "ORSZAG_TANG_2D", "ot_carrier_diagnostics.jl"))
include(joinpath(@__DIR__, "..", "..", "Benchmark", "ORSZAG_TANG_2D", "ot_lowbeta_variant.jl"))

struct OT2DObserverState{T}
    metric_cache::Dict{NTuple{4,Int},NTuple{3,NTuple{4,Array{T,3}}}}
    snapshot_times::Vector{T}
    snapshot_pending::BitVector
end
# This Ref belongs to the isolated case runtime and is reset at initialization.
const _ot_observer_state = Ref{Union{Nothing,OT2DObserverState{FT}}}(nothing)
function _ot_observer()
    state = _ot_observer_state[]
    state === nothing && error("OT observer has not been initialized")
    return state
end
_ot_stats_file() = isempty(diagnostic_file) ? joinpath(dirname(plot_directory), "stats.dat") : diagnostic_file

function _ot_host_ct_metrics(b, NGp, nx_end, ny_end, nz_end)
    key = (Int(b.id),Int(b.Nx),Int(b.Ny),Int(b.Nz))
    return get!(_ot_observer().metric_cache,key) do
        (
            (
                Array(@view b.Areai[NGp:nx_end+1,NGp:ny_end,NGp:nz_end]),
                Array(@view b.nxi[NGp:nx_end+1,NGp:ny_end,NGp:nz_end]),
                Array(@view b.nyi[NGp:nx_end+1,NGp:ny_end,NGp:nz_end]),
                Array(@view b.nzi[NGp:nx_end+1,NGp:ny_end,NGp:nz_end]),
            ),
            (
                Array(@view b.Areaj[NGp:nx_end,NGp:ny_end+1,NGp:nz_end]),
                Array(@view b.nxj[NGp:nx_end,NGp:ny_end+1,NGp:nz_end]),
                Array(@view b.nyj[NGp:nx_end,NGp:ny_end+1,NGp:nz_end]),
                Array(@view b.nzj[NGp:nx_end,NGp:ny_end+1,NGp:nz_end]),
            ),
            (
                Array(@view b.Areak[NGp:nx_end,NGp:ny_end,NGp:nz_end+1]),
                Array(@view b.nxk[NGp:nx_end,NGp:ny_end,NGp:nz_end+1]),
                Array(@view b.nyk[NGp:nx_end,NGp:ny_end,NGp:nz_end+1]),
                Array(@view b.nzk[NGp:nx_end,NGp:ny_end,NGp:nz_end+1]),
            ),
        )
    end
end

# Target snapshot times for the classic 2D Orszag-Tang validation (density field).
# A PLT file is emitted once activeTime crosses each target.
# Emit a PLT snapshot bypassing plotFile_multiblock's tt%step_plt guard.
# Uses a large pseudo-step offset so snapshot files don't collide with regular ones.
function _emit_snapshot(tt, time, blocks, world_rank, Nblocks, block_comms)
    snap_id = tt + 1_000_000   # unique, far above any real step count
    Simflow._case_observer_local!(@__MODULE__, :ot_snapshot_descriptor) do
        mkpath(plot_directory)
        world_rank == 0 && write_XDMF_multiblock(snap_id, time, Nblocks; observer=true)
        nothing
    end
    Simflow._case_observer_collective!(@__MODULE__, :ot_snapshot_plot_barrier) do
        MPI.Barrier(MPI.COMM_WORLD)
    end
    # Every case rank enters every main-flow block slot, including nonmembers.
    # Local payloads precede any collective block writer. COMM_SELF serial I/O
    # is coordinated locally; after collective I/O starts, errors are unknown.
    for bid in 0:(Nblocks-1)
        payload = Simflow._case_observer_local!(@__MODULE__, :ot_snapshot_plot_payload; block=bid) do
            haskey(blocks, bid) ? _prepare_plt_for_block(blocks[bid], Nblocks) : nothing
        end
        Simflow._case_observer_write_slot!(@__MODULE__, :observer_plot_block, bid, blocks, block_comms) do
            on_collective_error = (error,trace,file) -> Simflow._observer_unknown!(
                @__MODULE__,Simflow._case_observer_domain(@__MODULE__),error,trace,
                (operation=:observer_plot_block,block=bid);refs=(payload,file,blocks,block_comms))
            cleanup_errors=Simflow._case_observer_domain(@__MODULE__).secondary_errors
            _write_plt_for_block(snap_id, blocks[bid], block_comms[bid], Nblocks; payload,on_collective_error,cleanup_errors)
        end
    end
    Simflow._case_observer_collective!(@__MODULE__, :ot_snapshot_plot_complete) do
        MPI.Barrier(MPI.COMM_WORLD)
    end
    if snapshot_checkpoints
        Simflow._case_observer_local!(@__MODULE__, :ot_snapshot_checkpoint_directory) do
            mkpath(structured_checkpoint_dir())
        end
        for bid in 0:(Nblocks-1)
            payload = Simflow._case_observer_local!(@__MODULE__, :ot_snapshot_checkpoint_payload; block=bid) do
                haskey(blocks, bid) ? _prepare_chk_for_block(blocks[bid]) : nothing
            end
            Simflow._case_observer_write_slot!(@__MODULE__, :observer_checkpoint_block, bid, blocks, block_comms) do
                on_collective_error = (error,trace,file) -> Simflow._observer_unknown!(
                    @__MODULE__,Simflow._case_observer_domain(@__MODULE__),error,trace,
                    (operation=:observer_checkpoint_block,block=bid);refs=(payload,file,blocks,block_comms))
                cleanup_errors=Simflow._case_observer_domain(@__MODULE__).secondary_errors
                _write_chk_for_block(snap_id, blocks[bid], block_comms[bid]; payload,on_collective_error,cleanup_errors)
            end
        end
        Simflow._case_observer_collective!(@__MODULE__, :ot_snapshot_checkpoint_complete) do
            MPI.Barrier(MPI.COMM_WORLD)
        end
        Simflow._case_observer_local!(@__MODULE__, :ot_snapshot_checkpoint_metadata) do
            if world_rank == 0
                checkpoint_dir = structured_checkpoint_dir()
                for bid in 0:(Nblocks-1)
                    chkname = joinpath(checkpoint_dir,"chk-$(snap_id)-b$(bid).h5")
                    cleanup_errors=Simflow._case_observer_domain(@__MODULE__).secondary_errors
                    _checkpoint_file(chkname,"r+";cleanup_errors) do file
                        file["step"] = Int64(tt)
                        file["time"] = Float64(time)
                        _write_ct_checkpoint_metadata!(file)
                    end
                end
            end
        end
        Simflow._case_observer_collective!(@__MODULE__, :ot_snapshot_metadata_complete) do
            MPI.Barrier(MPI.COMM_WORLD)
        end
    end
end

# Write header once on rank 0
function _init_stats_file()
    Simflow._case_observer_local!(@__MODULE__, :ot2d_header) do
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            mkpath(dirname(_ot_stats_file()))
            Simflow._observer_file!(@__MODULE__, _ot_stats_file(), "w") do io
                println(io, "# 2D Orszag-Tang MHD vortex diagnostics")
                println(io, ot_stats_header())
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

# Face-form ∇·B from CT face-B arrays (should be ~machine zero if CT is correct)
function _compute_divB_face_local(blocks)
    divB_sq_local = zero(FT)
    for (bid, b) in blocks
        (b.Nx < 2 || b.Ny < 2 || b.Nz < 2) && continue
        b.Bx_face === nothing && continue
        NGp = NG + 1
        nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG
        # Legacy face-B fields store oriented magnetic flux Phi_B.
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

function _emit_ot_diagnostics_console(payload::Simflow.StructuredObserverPayload)
    (; tt, state_time, current_dt, world_rank) = payload.metadata
    (; ekin, eth, emag, e_from_q, e_cons_global, E_Q_minus_E_cons,
        min_rho_raw, min_ei_raw, min_p_raw, divB_L2, divBf_L2) = payload.data
    world_rank == 0 || return
    @printf("  [diag] step=%-6d t=%.4f dt=%.3e  E_kin_proxy=%.4e E_th_proxy=%.4e E_mag_proxy=%.4e  E_Qproxy=%.4e E_cons=%.4e E_Qproxy-E_cons=%.4e min_rho_raw=%.3e min_ei_raw=%.3e min_p_raw=%.3e |divB|cell=%.4e |divB|face=%.4e\n",
            tt, state_time, current_dt, ekin, eth, emag, e_from_q,
            e_cons_global, E_Q_minus_E_cons, min_rho_raw, min_ei_raw,
            min_p_raw, divB_L2, divBf_L2)
end

function _emit_ot_diagnostics_file(payload::Simflow.StructuredObserverPayload, path::String)
    (; tt, state_time, current_dt, world_rank) = payload.metadata
    (; ekin, eth, emag, e_from_q, e_cons_global, E_Q_minus_E_cons,
        min_rho_raw, min_ei_raw, min_p_raw, divB_L2, divBf_L2) = payload.data
    world_rank == 0 || return
    Simflow._observer_file!(@__MODULE__, path, "a") do io
        @printf(io,
            "%d %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e\n",
            tt, state_time, current_dt, ekin, eth, emag, e_from_q,
            e_cons_global, E_Q_minus_E_cons, min_rho_raw, min_ei_raw,
            min_p_raw, divB_L2, divBf_L2,
        )
    end
end

function _write_ot_diagnostics(
    tt, state_time, current_dt, ekin, eth, emag, e_from_q,
    e_cons_global, E_Q_minus_E_cons, min_rho_raw, min_ei_raw,
    min_p_raw, divB_L2, divBf_L2, world_rank,
)
    world_rank == 0 || return
    payload = Simflow.StructuredObserverPayload(
        (; tt, state_time, current_dt, world_rank),
        (; statistics=:sampled_at_caller_window),
        (; ekin, eth, emag, e_from_q, e_cons_global, E_Q_minus_E_cons,
            min_rho_raw, min_ei_raw, min_p_raw, divB_L2, divBf_L2),
    )
    Simflow.emit_structured_observer_payload(_emit_ot_diagnostics_console, payload)
    # Resolve the configured path after the console record, as before.
    path = _ot_stats_file()
    return Simflow.emit_structured_observer_payload(payload) do owned
        _emit_ot_diagnostics_file(owned, path)
    end
end

function _run_ot_diagnostics(
    tt, state_time, current_dt, blocks, world_rank, Block_Nprocs, block_comms,
)
    # ── Target-time snapshots: emit a PLT file once state_time crosses each ──
    observer = Simflow._case_observer_local!(@__MODULE__, :ot2d_snapshot_selection) do
        _ot_observer()
    end
    for i in eachindex(observer.snapshot_times)
        if observer.snapshot_pending[i] && state_time >= observer.snapshot_times[i]
            Simflow._case_observer_local!(@__MODULE__, :ot2d_snapshot_log) do
                _ot_observer().snapshot_pending[i] = false
                if world_rank == 0
                    @printf("  [snapshot] emitting PLT at t=%.4f (step %d, target=%.1f)\n",
                            state_time, tt, _ot_observer().snapshot_times[i])
                    flush(stdout)
                end
            end
            _emit_snapshot(tt, state_time, blocks, world_rank, Nblocks, block_comms)
        end
    end

    # ── Regular stats logging (every diagnostic_interval steps) ──
    if tt % diagnostic_interval != 0 && tt != 1
        return
    end

    ekin, eth, emag = compute_integral_energies(blocks, MPI.COMM_WORLD)
    # Conservative energy: directly integrate U[5] (total conserved energy)
    e_cons_local, min_rho_raw_local, min_ei_raw_local, min_p_raw_local =
        Simflow._case_observer_local!(@__MODULE__, :ot2d_sampling) do
        e_cons_local = zero(FT)
        min_rho_raw_local = FT(Inf)
        min_ei_raw_local = FT(Inf)
        min_p_raw_local = FT(Inf)
        for (bid, b) in blocks
            NGp = NG + 1
            nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG
            U5_v = @view b.U[NGp:nx_end, NGp:ny_end, NGp:nz_end, 5]
            Vol_v = @view b.Vol[NGp:nx_end, NGp:ny_end, NGp:nz_end]
            e_cons_local += mapreduce((u, v) -> Float64(u) / Float64(v), +, U5_v, Vol_v)
            raw_minima = if b.Bx_face !== nothing && b.By_face !== nothing && b.Bz_face !== nothing
                Uh = Array(@view b.U[NGp:nx_end,NGp:ny_end,NGp:nz_end,1:5])
                face_fluxes = (
                    Array(@view b.Bx_face[NGp:nx_end+1,NGp:ny_end,NGp:nz_end]),
                    Array(@view b.By_face[NGp:nx_end,NGp:ny_end+1,NGp:nz_end]),
                    Array(@view b.Bz_face[NGp:nx_end,NGp:ny_end,NGp:nz_end+1]),
                )
                face_metrics = _ot_host_ct_metrics(b,NGp,nx_end,ny_end,nz_end)
                ot_raw_ct_mhd_minima(
                    Uh,face_fluxes,face_metrics,FT(γ),
                )
            else
                ot_raw_mhd_minima(Array(@view b.U[NGp:nx_end,NGp:ny_end,NGp:nz_end,:]), FT(γ))
            end
            min_rho_raw_local = min(min_rho_raw_local, raw_minima.rho)
            min_ei_raw_local = min(min_ei_raw_local, raw_minima.ei)
            min_p_raw_local = min(min_p_raw_local, raw_minima.p)
        end
        (e_cons_local, min_rho_raw_local, min_ei_raw_local, min_p_raw_local)
    end
    e_cons_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(e_cons_local), MPI.SUM, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)
    min_rho_raw = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(min_rho_raw_local), MPI.MIN, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)
    min_ei_raw = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(min_ei_raw_local), MPI.MIN, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)
    min_p_raw = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(min_p_raw_local), MPI.MIN, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)
    e_from_q = ekin + eth + emag
    E_Q_minus_E_cons = e_from_q - e_cons_global

    divB_sq_local = Simflow._case_observer_local!(@__MODULE__, :ot2d_divb_cell_sampling) do
        _compute_divB_L2_local(blocks)
    end
    divB_sq_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(divB_sq_local), MPI.SUM, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)
    divBf_sq_local = Simflow._case_observer_local!(@__MODULE__, :ot2d_divb_face_sampling) do
        _compute_divB_face_local(blocks)
    end
    divBf_sq_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(Float64(divBf_sq_local), MPI.SUM, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)

    # Cell count for normalization
    ncell_local = Simflow._case_observer_local!(@__MODULE__, :ot2d_cell_count) do
        ncell_local = 0
        for (bid, b) in blocks
            ncell_local += b.Nx * b.Ny * b.Nz
        end
        ncell_local
    end
    ncell_global = Simflow._case_observer_collective!(() -> MPI.Allreduce(ncell_local, MPI.SUM, MPI.COMM_WORLD), @__MODULE__, :ot2d_allreduce)
    Simflow._case_observer_local!(@__MODULE__, :ot2d_append) do
        divB_L2 = sqrt(divB_sq_global / ncell_global)
        divBf_L2 = sqrt(divBf_sq_global / ncell_global)
        _write_ot_diagnostics(
            tt, state_time, current_dt, ekin, eth, emag, e_from_q,
            e_cons_global, E_Q_minus_E_cons, min_rho_raw, min_ei_raw,
            min_p_raw, divB_L2, divBf_L2, world_rank,
        )
    end
    _run_ot_carrier_diagnostics(
        tt, state_time, current_dt, blocks, world_rank,
        Block_Nprocs, block_comms,
    )
end

function in_situ_initial_prepare(
    activeTime, blocks, world_rank, Block_Nprocs, block_comms,
)
    Simflow._case_observer_local!(@__MODULE__, :ot2d_initialize) do
        apply_ot_lowbeta_initial_state!(blocks)
        times = sort!(unique!(FT.(collect(snapshot_times))))
        all(>=(zero(FT)), times) || error("snapshot_times must be non-negative")
        _ot_observer_state[] = OT2DObserverState{FT}(
            Dict{NTuple{4,Int},NTuple{3,NTuple{4,Array{FT,3}}}}(), times, trues(length(times)))
    end
    return nothing
end

function in_situ_initial_observe(
    activeTime, blocks, world_rank, Block_Nprocs, block_comms,
)
    _init_stats_file()
    _run_ot_diagnostics(
        0, activeTime, zero(FT), blocks,
        world_rank, Block_Nprocs, block_comms,
    )
end

function in_situ_initial_process(
    activeTime, blocks, world_rank, Block_Nprocs, block_comms,
)
    in_situ_initial_prepare(activeTime, blocks, world_rank, Block_Nprocs, block_comms)
    return in_situ_initial_observe(activeTime, blocks, world_rank, Block_Nprocs, block_comms)
end

function in_situ_post_process(
    tt, activeTime, current_dt, blocks, world_rank, Block_Nprocs, block_comms,
)
    state_time = activeTime + current_dt
    _run_ot_diagnostics(
        tt, state_time, current_dt, blocks,
        world_rank, Block_Nprocs, block_comms,
    )
end


function validate_configured_case!()
    diagnostic_interval > 0 || error("diagnostic_interval must be positive")
    all(value -> isfinite(value) && value >= 0, snapshot_times) ||
        error("snapshot_times must be finite and non-negative")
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
