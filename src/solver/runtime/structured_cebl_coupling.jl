# Copy last NG layers from precursor outlet to main domain inlet ghost cells.
# Mean-fluctuation splitting: only the pressure *fluctuation* is copied;
# the mean level is replaced by the main-domain inlet mean to avoid a DC
# pressure jump at the precursor→main interface (which causes checkerboard
# oscillations in the first few inlet cells).
function couple_cebl_kernel!(U_main, Q_main, U_pre, Q_pre, nxp_pre, nyp, nzp,
                             NG, Ncons, Nprim, dp_offset, gamma_val, rg_val,
                             p_floor_val, rho_floor_val, is_mhd::Bool, inv_mu0_val)
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if j > nyp + 2*NG || k > nzp + 2*NG
        return
    end

    inv_gamma = one(FT) / gamma_val
    for g in 1:NG
        src_i = NG + nxp_pre - NG + g
        dst_i = g

        @inbounds ρ_pre = Q_pre[src_i, j, k, 1]
        @inbounds u_pre = Q_pre[src_i, j, k, 2]
        @inbounds v_pre = Q_pre[src_i, j, k, 3]
        @inbounds w_pre = Q_pre[src_i, j, k, 4]
        @inbounds p_pre = Q_pre[src_i, j, k, 5]

        # Isentropic pressure shift with positivity guard before log:
        # p_ghost = p_pre + Δp, ρ follows p^(1/γ).
        p_pre_safe = max(p_pre, p_floor_val)
        ρ_pre_safe = max(ρ_pre, rho_floor_val)
        p_ghost = max(p_pre + dp_offset, p_floor_val)
        ratio = max(p_ghost / p_pre_safe, FT(1.0e-30))
        ρ_ghost = max(ρ_pre_safe * exp(log(ratio) * inv_gamma), rho_floor_val)

        # Write Q: ρ and p shifted, u/v/w copied, T follows ideal gas EOS.
        @inbounds Q_main[dst_i, j, k, 1] = ρ_ghost
        @inbounds Q_main[dst_i, j, k, 2] = u_pre
        @inbounds Q_main[dst_i, j, k, 3] = v_pre
        @inbounds Q_main[dst_i, j, k, 4] = w_pre
        @inbounds Q_main[dst_i, j, k, 5] = p_ghost
        if Nprim >= 6
            @inbounds Q_main[dst_i, j, k, 6] = p_ghost / (ρ_ghost * rg_val)
        end

        bx = zero(FT); by = zero(FT); bz = zero(FT)
        if is_mhd && Nprim >= 9
            @inbounds begin
                bx = Q_pre[src_i, j, k, 7]
                by = Q_pre[src_i, j, k, 8]
                bz = Q_pre[src_i, j, k, 9]
                Q_main[dst_i, j, k, 7] = bx
                Q_main[dst_i, j, k, 8] = by
                Q_main[dst_i, j, k, 9] = bz
                if Nprim >= 10
                    Q_main[dst_i, j, k, 10] = Q_pre[src_i, j, k, 10]
                end
            end
        end

        # Recompute U from corrected primitives (including MHD magnetic energy/components).
        @inbounds U_main[dst_i, j, k, 1] = ρ_ghost
        @inbounds U_main[dst_i, j, k, 2] = ρ_ghost * u_pre
        @inbounds U_main[dst_i, j, k, 3] = ρ_ghost * v_pre
        @inbounds U_main[dst_i, j, k, 4] = ρ_ghost * w_pre
        e_int = gamma_val == one(FT) ? zero(FT) : p_ghost / ((gamma_val - one(FT)) * ρ_ghost)
        mag_e = is_mhd && Nprim >= 9 ? FT(0.5) * inv_mu0_val * (bx*bx + by*by + bz*bz) : zero(FT)
        @inbounds U_main[dst_i, j, k, 5] = ρ_ghost * (e_int + FT(0.5) * (u_pre*u_pre + v_pre*v_pre + w_pre*w_pre)) + mag_e
        if is_mhd && Ncons >= 8
            @inbounds begin
                U_main[dst_i, j, k, 6] = bx
                U_main[dst_i, j, k, 7] = by
                U_main[dst_i, j, k, 8] = bz
                if Ncons >= 9
                    U_main[dst_i, j, k, 9] = U_pre[src_i, j, k, 9]
                end
            end
        end
    end
    return
end

function _cebl_pressure_area_partial_kernel!(
    partial, Q_pre, A_pre, Q_main, A_main,
    ix_pre::Int32, ix_main::Int32, nyp::Int32, nzp::Int32, nblocks_x::Int32,
)
    tid = threadIdx().x
    bx = blockIdx().x
    bdim = blockDim().x
    worker = (bx - Int32(1)) * bdim + tid
    ng = Int32(NG)
    s_num_pre = 0.0
    s_den_pre = 0.0
    s_num_main = 0.0
    s_den_main = 0.0
    k = bx
    @inbounds while k <= nzp
        kk = k + ng
        j = tid
        while j <= nyp
            jj = j + ng
            ap = Float64(A_pre[ix_pre + Int32(1), jj, kk])
            am = Float64(A_main[ix_main, jj, kk])
            s_num_pre += Float64(Q_pre[ix_pre, jj, kk, Int32(5)]) * ap
            s_den_pre += ap
            s_num_main += Float64(Q_main[ix_main, jj, kk, Int32(5)]) * am
            s_den_main += am
            j += bdim
        end
        k += nblocks_x
    end
    @inbounds begin
        partial[worker, 1] = s_num_pre
        partial[worker, 2] = s_den_pre
        partial[worker, 3] = s_num_main
        partial[worker, 4] = s_den_main
    end
    return
end

function _cebl_pressure_area_collapse_kernel!(
    totals, partial, nworkers::Int32,
)
    slot = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    slot > Int32(4) && return
    acc = 0.0
    @inbounds for worker in Int32(1):nworkers
        acc += partial[worker, slot]
    end
    @inbounds totals[slot] = acc
    return
end

function _cebl_pressure_area_buffers(gpu_scratch, bid::Int, template, nworkers::Int)
    entry = get(gpu_scratch, bid, nothing)
    if entry !== nothing && size(entry.partial, 1) >= nworkers
        return entry.partial, entry.totals
    end
    new_workers = entry === nothing ? nworkers : max(nworkers, size(entry.partial, 1))
    partial = similar(template, Float64, new_workers, 4)
    totals = similar(template, Float64, 4)
    gpu_scratch[bid] = (; partial, totals)
    return partial, totals
end

function _cebl_pressure_area_sums(gpu_scratch, area_cache, bid::Int, bm, bp)
    nxp_pre = bp.Nx
    ix_pre = NG + nxp_pre
    ix_main = NG + 1
    if bm.Q isa Array && bp.Q isa Array
        p_pre_slice = @view bp.Q[ix_pre, NG+1:bp.Ny+NG, NG+1:bp.Nz+NG, 5]
        p_main_slice = @view bm.Q[ix_main, NG+1:bm.Ny+NG, NG+1:bm.Nz+NG, 5]
        cached = get(area_cache, bid, nothing)
        if cached === nothing
            A_pre_slice = Array(@view bp.Areai[ix_pre+1, NG+1:bp.Ny+NG, NG+1:bp.Nz+NG])
            A_main_slice = Array(@view bm.Areai[ix_main, NG+1:bm.Ny+NG, NG+1:bm.Nz+NG])
            area_cache[bid] = (A_pre_slice, A_main_slice)
        else
            A_pre_slice, A_main_slice = cached
        end
        num_pre = 0.0; den_pre = 0.0
        num_main = 0.0; den_main = 0.0
        @inbounds for idx in eachindex(A_pre_slice)
            ap = Float64(A_pre_slice[idx])
            am = Float64(A_main_slice[idx])
            num_pre += Float64(p_pre_slice[idx]) * ap
            den_pre += ap
            num_main += Float64(p_main_slice[idx]) * am
            den_main += am
        end
        return num_pre, den_pre, num_main, den_main
    end
    nyp = Int(bm.Ny)
    nzp = Int(bm.Nz)
    (nyp <= 0 || nzp <= 0) && return 0.0, 0.0, 0.0, 0.0
    tpb = min(64, max(nyp, 1))
    nblocks_x = min(max(nzp, 1), 64)
    nworkers = tpb * nblocks_x
    partial_d, totals_d = _cebl_pressure_area_buffers(gpu_scratch, bid, bm.Areai, nworkers)
    @gpu_launch threads=(Int32(tpb), Int32(1), Int32(1)) blocks=(Int32(nblocks_x), Int32(1), Int32(1)) _cebl_pressure_area_partial_kernel!(
        partial_d, bp.Q, bp.Areai, bm.Q, bm.Areai,
        Int32(ix_pre), Int32(ix_main), Int32(nyp), Int32(nzp), Int32(nblocks_x),
    )
    @gpu_launch threads=(Int32(4), Int32(1), Int32(1)) blocks=(Int32(1), Int32(1), Int32(1)) _cebl_pressure_area_collapse_kernel!(
        totals_d, partial_d, Int32(nworkers),
    )
    host_totals = Array(totals_d)
    return host_totals[1], host_totals[2], host_totals[3], host_totals[4]
end

function initialize_structured_cebl_coupling!(run_state::StructuredSolverState)
    # Host copies of the CEBL interface AREA slices are invariant for the
    # whole run (metrics are static). Caching them removes two full-slice
    # device→host round trips per step while keeping every summation identical.
    _cebl_area_cache = Dict{Int, Tuple{Matrix{FT},Matrix{FT}}}()
    _cebl_gpu_scratch = Dict{Int, Any}()
    if hasproperty(run_state, :runtime_scratch_dicts) && run_state.runtime_scratch_dicts !== nothing
        push!(run_state.runtime_scratch_dicts, _cebl_gpu_scratch)
    end

    run_state.couple_cebl! = function(blocks, world_rank)
        if !(isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing)
            return
        end
        γ_val = isdefined((@__MODULE__), :γ) ? FT((@__MODULE__).γ) : FT(1.4)
        rg_val = isdefined((@__MODULE__), :Rg) ? FT((@__MODULE__).Rg) : one(FT)
        p_floor_val = isdefined((@__MODULE__), :pressure_floor) ?
            max(FT((@__MODULE__).pressure_floor), FT(1.0e-30)) : FT(1.0e-30)
        rho_floor_val = isdefined((@__MODULE__), :density_floor) ?
            max(FT((@__MODULE__).density_floor), FT(1.0e-30)) : FT(1.0e-30)
        is_mhd = isdefined((@__MODULE__), :equation_type) && (@__MODULE__).equation_type == :MHD
        inv_mu0_val = is_mhd && isdefined((@__MODULE__), :INV_MU0_SI) ?
            FT((@__MODULE__).INV_MU0_SI) : (is_mhd ? one(FT) : zero(FT))
        ncons_val = Int32(isdefined((@__MODULE__), :Ncell_cons) ?
            (@__MODULE__).Ncell_cons : (@__MODULE__).Ncons)

        n_main = isdefined((@__MODULE__), :_cebl_main_block_count) ?
            _cebl_main_block_count(length(run_state.Block_Nprocs)) :
            (hasproperty(run_state, :Nblocks) && run_state.Nblocks > 0 ? Int(run_state.Nblocks) : max(length(run_state.Block_Nprocs) ÷ 2, 1))
        first_err = ""
        for bid in 0:(n_main - 1)
            pre_bid = bid + n_main
            has_main = haskey(blocks, bid)
            has_pre  = haskey(blocks, pre_bid)
            is_head = has_main ? (blocks[bid].rx == 0) : false
            if is_head && has_pre
                bp = blocks[pre_bid]
                if length(run_state.Block_Nprocs) >= pre_bid + 1 &&
                   run_state.Block_Nprocs[pre_bid + 1][1] > 1
                    isempty(first_err) && (first_err = "CEBL coupling requires precursor block $pre_bid to remain unpartitioned along ξ (got Nprocs_x=$(run_state.Block_Nprocs[pre_bid + 1][1]))")
                elseif bp.Nx < NG
                    isempty(first_err) && (first_err = "CEBL precursor block $pre_bid requires Nx >= NG (got Nx=$(bp.Nx), NG=$NG)")
                end
            end
        end
        err_flag = isempty(first_err) ? 0 : 1
        world_mpi = isdefined((@__MODULE__), :MPI) &&
            isdefined(MPI, :Initialized) &&
            isdefined(MPI, :COMM_WORLD) &&
            MPI.Initialized() &&
            MPI.Comm_size(MPI.COMM_WORLD) > 1
        if world_mpi
            any_err = MPI.Allreduce(err_flag, MPI.SUM, MPI.COMM_WORLD) > 0
            if any_err
                throw(ArgumentError(!isempty(first_err) ? first_err :
                    "CEBL coupling validation failed on another MPI rank"))
            end
        elseif isdefined((@__MODULE__), :MPI)
            any_err = err_flag > 0
            for bid in 0:(n_main - 1)
                _sub = get(run_state.block_comms, bid, nothing)
                if _sub !== nothing
                    any_err = (MPI.Allreduce(err_flag, MPI.SUM, _sub) > 0) || any_err
                end
            end
            if any_err
                throw(ArgumentError(!isempty(first_err) ? first_err :
                    "CEBL coupling validation failed on another MPI rank"))
            end
        elseif err_flag > 0
            throw(ArgumentError(first_err))
        end

        for bid in 0:(n_main - 1)
            # All ranks that own main block `bid` must participate in the Allreduce
            # below, even if they don't own the precursor block (bid + n_main). Only the
            # ξ-head rank (rx=0) owns both; ξ-tail ranks own only the main block.
            # Skipping the Allreduce on tail ranks would deadlock.
            pre_bid = bid + n_main
            has_main = haskey(blocks, bid)
            has_pre  = haskey(blocks, pre_bid)

            if has_main
                bm = blocks[bid]
                Nprocs_b = run_state.Block_Nprocs[bid+1]
                is_head = (bm.rx == 0)  # this rank owns the ξ=0 face
            else
                is_head = false
            end

            # ── Compute mean-pressure offset Δp = ⟨p⟩_main_inlet - ⟨p⟩_pre_outlet ──
            # Only the ξ-head rank (rx=0) owns both the inlet face and the precursor;
            # other ranks contribute zero.
            num_pre = 0.0; den_pre = 0.0
            num_main = 0.0; den_main = 0.0
            if is_head && has_pre
                bp = blocks[pre_bid]
                run_state.nyp = bm.Ny
                run_state.nzp = bm.Nz
                num_pre, den_pre, num_main, den_main = _cebl_pressure_area_sums(
                    _cebl_gpu_scratch, _cebl_area_cache, bid, bm, bp,
                )
            end

            _sub = get(run_state.block_comms, bid, nothing)
            if _sub === nothing
                num_pre_g = num_pre; den_pre_g = den_pre
                num_main_g = num_main; den_main_g = den_main
            else
                sums_g = MPI.Allreduce(
                    Float64[num_pre, den_pre, num_main, den_main], MPI.SUM, _sub,
                )
                num_pre_g = sums_g[1]; den_pre_g = sums_g[2]
                num_main_g = sums_g[3]; den_main_g = sums_g[4]
            end

            # Only the head rank with the precursor performs the ghost copy
            if is_head && has_pre
                bp = blocks[pre_bid]
                p_avg_pre = den_pre_g > 0.0 ? num_pre_g / den_pre_g : 0.0
                p_avg_main = den_main_g > 0.0 ? num_main_g / den_main_g : 0.0
                dp_offset = FT(p_avg_main - p_avg_pre)

                nxp_pre = bp.Nx
                run_state.nyp = bm.Ny
                run_state.nzp = bm.Nz
                threads_copy = (1, 16, 16)
                blocks_copy = (1, cld(run_state.nyp + 2*NG, threads_copy[2]), cld(run_state.nzp + 2*NG, threads_copy[3]))

                @gpu_launch threads=threads_copy blocks=blocks_copy couple_cebl_kernel!(
                    bm.U, bm.Q, bp.U, bp.Q, Int32(nxp_pre), Int32(run_state.nyp), Int32(run_state.nzp),
                    Int32(NG), ncons_val, Int32(Nprim), dp_offset, γ_val, rg_val,
                    p_floor_val, rho_floor_val, is_mhd, inv_mu0_val
                )
            end
        end
    end
    return nothing
end
