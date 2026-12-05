# Load local mesh blocks, metrics, initial state and block-owned buffers.
if !@isdefined(ClassicAlgorithmValidation)
    Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","core","config","classic_algorithm_validation.jl"))
end

function allocate_structured_optional_buffers(
    conservative_state, primitive_state, nxp, nyp, nzp, ghost_width, ncons,
)
    padded_dims = (nxp + 2ghost_width, nyp + 2ghost_width, nzp + 2ghost_width)
    dU_rhs = delta_state = inverse_diagonal = nothing
    sigma_i = sigma_j = sigma_k = nothing
    previous_state = krylov_basis = base_residual = gmres_workspace = nothing
    @static if !@isdefined(ENABLE_IMPLICIT_MODULE) || ENABLE_IMPLICIT_MODULE
        if implicit
            dU_rhs = gpu_zeros(FT, nxp, nyp, nzp, ncons)
            delta_state = gpu_zeros(FT, padded_dims..., ncons)
            inverse_diagonal = gpu_zeros(FT, padded_dims...)
            sigma_i = gpu_zeros(FT, nxp + 1, nyp, nzp)
            sigma_j = gpu_zeros(FT, nxp, nyp + 1, nzp)
            sigma_k = gpu_zeros(FT, nxp, nyp, nzp + 1)
            previous_state = dual_time ? gpu_zeros(FT, padded_dims..., ncons) : nothing
            if isdefined(@__MODULE__, :implicit_solver) && implicit_solver == :gmres
                krylov_size = isdefined(@__MODULE__, :gmres_m) ? gmres_m : 10
                krylov_basis = gpu_zeros(FT, padded_dims..., ncons, krylov_size + 1)
                base_residual = gpu_zeros(FT, nxp, nyp, nzp, ncons)
                gmres_workspace = GMRESWorkspace(conservative_state, primitive_state, dU_rhs, krylov_size)
            end
        end
    end
    average_state = (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
        isdefined(@__MODULE__, :average) && average ?
        gpu_zeros(FT, size(primitive_state)...) : nothing
    return (; dU_rhs, delta_state, inverse_diagonal, sigma_i, sigma_j, sigma_k,
        previous_state, krylov_basis, base_residual, gmres_workspace, average_state)
end

# This first segment is local: serial mesh/cache reads, metric computation and
# device allocation. The caller retains its result before the case agreement.
# It deliberately does not invoke the geometry termination policy or a case
# initializer whose communication contract has not yet been checked.
function prepare_structured_block_geometry(
    bid, rx, ry, rz, NG, Ncons, Nprim, Nprocs_block, world_rank,
    face_bc, connectivity, rank_offsets, temp_metrics_h,
    was_computed_h, temp_metric_auxiliary_h;
    singularity_info=nothing,
)
    _mesh_base = isdefined((@__MODULE__), :mesh_dir) ? mesh_dir : "MESH"
    mesh_path = joinpath(_mesh_base, "mesh_b$bid.h5")
    
    Nx_val, Ny_val, Nz_val, coords_real = read_structured_mesh_file(mesh_path)
    block_max_x = FT(maximum(@view coords_real[1, :, :, :]))

    if rx == 0 && ry == 0 && rz == 0
        println("  > Block $bid: Loading real-only mesh $Nx_val x $Ny_val x $Nz_val...")
    end
    
    # Domain decomposition within current block (non-uniform: first rem ranks get +1 cell)
    base_nx = Nx_val ÷ Nprocs_block[1]; rem_nx = Nx_val % Nprocs_block[1]
    base_ny = Ny_val ÷ Nprocs_block[2]; rem_ny = Ny_val % Nprocs_block[2]
    base_nz = Nz_val ÷ Nprocs_block[3]; rem_nz = Nz_val % Nprocs_block[3]
    nxp = rx < rem_nx ? base_nx + 1 : base_nx
    nyp = ry < rem_ny ? base_ny + 1 : base_ny
    nzp = rz < rem_nz ? base_nz + 1 : base_nz
    # Global offsets (0-indexed)
    ox = min(rx, rem_nx) * (base_nx + 1) + max(0, rx - rem_nx) * base_nx
    oy = min(ry, rem_ny) * (base_ny + 1) + max(0, ry - rem_ny) * base_ny
    oz = min(rz, rem_nz) * (base_nz + 1) + max(0, rz - rem_nz) * base_nz
    
    # Extract real node coords for this rank's subdomain
    lx = ox + 1; hx = ox + nxp + 1  # +1 for vertices
    ly = oy + 1; hy = oy + nyp + 1
    lz = oz + 1; hz = oz + nzp + 1
    x_real = Float64.(coords_real[1, lx:hx, ly:hy, lz:hz])
    y_real = Float64.(coords_real[2, lx:hx, ly:hy, lz:hz])
    z_real = Float64.(coords_real[3, lx:hx, ly:hy, lz:hz])
    
    if rx == 0 && ry == 0 && rz == 0
        println("  > Block $bid: Expanding ghost coordinates at runtime...")
    end
    
    # Expand to full padded coordinates with ghost cells
    x_full, y_full, z_full = expand_coords_with_ghost(
        x_real, y_real, z_real, nxp, nyp, nzp, NG, face_bc, bid, connectivity;
        cell_offsets=(ox, oy, oz),
        block_dims=(Nx_val, Ny_val, Nz_val),
        block_coordinates=ntuple(component -> @view(coords_real[component,:,:,:]), 3),
    )
    
    # Compute (or load cached) metrics from expanded coordinates
    cache_path, was_computed, Areai_h, nxi_h, nyi_h, nzi_h, Areaj_h, nxj_h, nyj_h, nzj_h,
    Areak_h, nxk_h, nyk_h, nzk_h, Vol_h = load_or_compute_metrics(
        bid, rx, ry, rz, x_full, y_full, z_full, nxp, nyp, nzp, NG;
        cache_metrics=cache_metrics,
        periodic=ntuple(3) do direction
            low_face = 2direction - 1
            high_face = 2direction
            Nprocs_block[direction] == 1 &&
                Int32(get(face_bc, (bid, low_face), BC_INTERBLOCK)) ==
                    Int32(BC_PERIODIC) &&
                Int32(get(face_bc, (bid, high_face), BC_INTERBLOCK)) ==
                    Int32(BC_PERIODIC)
        end,
        topology_fingerprint=structured_connectivity_fingerprint(connectivity),
        singularity_edges=structured_local_metric_singularity_edges(
            bid, face_bc, connectivity,
            (ox, oy, oz), (nxp, nyp, nzp),
            (Nx_val, Ny_val, Nz_val),
        ),
        metric_mode=structured_metric_mode_setting(),
        cell_offsets=(ox, oy, oz),
        block_dims=(Nx_val, Ny_val, Nz_val),
        metric_auxiliary=temp_metric_auxiliary_h,
    )
    
    temp_metrics_h[bid] = (cache_path, Areai_h, nxi_h, nyi_h, nzi_h, Areaj_h, nxj_h, nyj_h, nzj_h, Areak_h, nxk_h, nyk_h, nzk_h, Vol_h)
    was_computed_h[bid] = was_computed
    
    # Full array size for GPUArrays (with ghost cells)
    Nx_tot, Ny_tot, Nz_tot = nxp + 2*NG, nyp + 2*NG, nzp + 2*NG
    
    # Copy metrics to GPU
    Areai = GPUArray(Areai_h); nxi = GPUArray(nxi_h); nyi = GPUArray(nyi_h); nzi = GPUArray(nzi_h)
    Areaj = GPUArray(Areaj_h); nxj = GPUArray(nxj_h); nyj = GPUArray(nyj_h); nzj = GPUArray(nzj_h)
    Areak = GPUArray(Areak_h); nxk = GPUArray(nxk_h); nyk = GPUArray(nyk_h); nzk = GPUArray(nzk_h)
    Vol   = GPUArray(Vol_h)

    # Diagnostic check for metrics
    active_vol = @view Vol_h[NG+1:nxp+NG, NG+1:nyp+NG, NG+1:nzp+NG]
    active_areas = (
        @view(Areai_h[NG+1:nxp+NG+1, NG+1:nyp+NG, NG+1:nzp+NG]),
        @view(Areaj_h[NG+1:nxp+NG, NG+1:nyp+NG+1, NG+1:nzp+NG]),
        @view(Areak_h[NG+1:nxp+NG, NG+1:nyp+NG, NG+1:nzp+NG+1]),
    )
    invalid_volume = any(x -> !isfinite(x) || x <= zero(eltype(active_vol)), active_vol)
    invalid_face_area = any(area -> any(x -> !isfinite(x) || x <= zero(eltype(area)), area), active_areas)
    minimum_inverse_volume = invalid_volume ? minimum(Vol_h) : nothing
    return (; bid, rx, ry, rz, NG, Ncons, Nprim, Nprocs_block, world_rank,
        face_bc, Nx_val, Ny_val, Nz_val, nxp, nyp, nzp, ox, oy, oz, Nx_tot, Ny_tot, Nz_tot,
        x_full, y_full, z_full, block_max_x,
        Areai_h, nxi_h, nyi_h, nzi_h, Areaj_h, nxj_h, nyj_h, nzj_h,
        Areak_h, nxk_h, nyk_h, nzk_h, Vol_h,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol,
        invalid_volume, invalid_face_area, minimum_inverse_volume, singularity_info)
end

# Keep the established invalid-geometry process termination outside a local
# catch/agreement. MPI.Abort is not a recoverable local computation.
function abort_invalid_structured_block_geometry!(geometry)
    (; bid, world_rank, invalid_volume, invalid_face_area, minimum_inverse_volume) = geometry
    if invalid_volume
        println("Rank $world_rank, Block $bid: CRITICAL! Invalid inverse cell volumes detected. min(inv_volume) = $minimum_inverse_volume")
        MPI.Abort(MPI.COMM_WORLD, 1)
    end
    if invalid_face_area
        println("Rank $world_rank, Block $bid: CRITICAL! Non-finite or non-positive face area detected.")
        MPI.Abort(MPI.COMM_WORLD, 1)
    end
    return nothing
end

# After the common Custom preflight this segment is local. A successful Block
# must be stored in the run-state owner inside the caller's local segment,
# before its success/failure agreement can throw a peer summary.
function complete_structured_block(geometry; domain_max_x=nothing, singularity_info=nothing)
    (; bid, rx, ry, rz, NG, Ncons, Nprim, Nprocs_block, world_rank,
        face_bc, Nx_val, Ny_val, Nz_val, nxp, nyp, nzp, ox, oy, oz, Nx_tot, Ny_tot, Nz_tot,
        x_full, y_full, z_full,
        Areai_h, nxi_h, nyi_h, nzi_h, Areaj_h, nxj_h, nyj_h, nzj_h,
        Areak_h, nxk_h, nyk_h, nzk_h, Vol_h,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk, Vol) = geometry

    # Allocate primary and conservative variables
    Q = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot, Nprim)
    U = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot, Ncell_cons)
    ϕ = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot)
    
    # Upload expanded coordinates (nodes, including ghost) to GPU
    x = GPUArray(x_full)
    y = GPUArray(y_full)
    z = GPUArray(z_full)
    
    if rx == 0 && ry == 0 && rz == 0
        println("  > Block $bid: Metrics computed and coordinates loaded. Initializing...")
    end
    
    if isdefined(@__MODULE__, :CASE_INITIALIZATION)
        Simflow.initialize_structured_cells!(
            @__MODULE__, Q, x, y, z, rx, ry, Nprocs_block, nxp, nyp, nzp, bid;
            offsets=(ox, oy, oz), global_dims=(Nx_val, Ny_val, Nz_val),
        )
    else
        init_arg_types = typeof((Q, x, y, z, rx, ry, Nprocs_block, nxp, nyp, nzp, bid))
        accepts_offsets = isdefined(@__MODULE__, :Simflow) ?
            Simflow._structured_initialize_accepts_offsets(initialize, init_arg_types) :
            (hasmethod(Core.kwcall, Tuple{NamedTuple, typeof(initialize), init_arg_types.parameters...}) &&
             :offsets in Base.kwarg_decl(which(initialize, init_arg_types)))
        if accepts_offsets
            initialize(
                Q, x, y, z, rx, ry, Nprocs_block, nxp, nyp, nzp, bid;
                offsets=(ox, oy, oz), global_dims=(Nx_val, Ny_val, Nz_val),
            )
        else
            initialize(Q, x, y, z, rx, ry, Nprocs_block, nxp, nyp, nzp, bid)
        end
    end
    if rx == 0 && ry == 0 && rz == 0 && bid == 0 && world_rank == 0
        Q_cpu = Array(Q[NG+1, NG+1, NG+1, 1:6])
        println(">>> Debug init: rho=$(Q_cpu[1]), u=$(Q_cpu[2]), v=$(Q_cpu[3]), w=$(Q_cpu[4]), p=$(Q_cpu[5]), T=$(Q_cpu[6])")
        flush(stdout)
    end
    @check_nan(Q, "Q after initialize", bid, world_rank, 0)
    nb = (cld(Nx_tot, nthreads[1]), cld(Ny_tot, nthreads[2]), cld(Nz_tot, nthreads[3]))
    if structured_cell_average_initialization_active()
        structured_initialize_cell_average!(
            U, Q, x, y, z, nxp, nyp, nzp,
        )
    else
        @gpu_launch threads=nthreads blocks=nb prim2c(U, Q, nxp, nyp, nzp)
    end
    @check_nan(U, "U after initial conservative state", bid, world_rank, 0)

    # CT: Initialize face-centered B from cell-centered B
    if equation_type == :MHD && ct_mode
        # Face B arrays will be allocated below; init is deferred to after Block construction
    end



    LTS_dt = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot)
    # RK backup has the same compact persistent layout as U. Q remains the
    # full primitive state used by reconstruction and MHD diagnostics.
    Un = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot, Ncell_cons)

    if rx == 0 && ry == 0 && rz == 0
        println("  > Block $bid: Initialization complete.")
    end

    # Allocate MPI Buffers (page-locked host staging on GPU for async DMA; regular Arrays on CPU)
    _alloc_halo_host(dims...) = isdefined(@__MODULE__, :gpu_pinned_zeros) ?
        gpu_pinned_zeros(FT, dims...) : zeros(FT, dims...)
    sbuf_hx = _alloc_halo_host(NG, nyp+2*NG, nzp+2*NG, Nprim)
    rbuf_hx = _alloc_halo_host(NG, nyp+2*NG, nzp+2*NG, Nprim)
    sbuf_dx = GPUArray(sbuf_hx); rbuf_dx = GPUArray(rbuf_hx)
    # Second set for non-blocking MPI pipeline (x- direction)
    sbuf_hx2 = _alloc_halo_host(NG, nyp+2*NG, nzp+2*NG, Nprim)
    rbuf_hx2 = _alloc_halo_host(NG, nyp+2*NG, nzp+2*NG, Nprim)
    sbuf_dx2 = GPUArray(sbuf_hx2); rbuf_dx2 = GPUArray(rbuf_hx2)

    sbuf_hy = _alloc_halo_host(nxp+2*NG, NG, nzp+2*NG, Nprim)
    rbuf_hy = _alloc_halo_host(nxp+2*NG, NG, nzp+2*NG, Nprim)
    sbuf_dy = GPUArray(sbuf_hy); rbuf_dy = GPUArray(rbuf_hy)
    # Second y-direction buffers for the non-blocking MPI pipeline
    sbuf_hy2 = _alloc_halo_host(nxp+2*NG, NG, nzp+2*NG, Nprim)
    rbuf_hy2 = _alloc_halo_host(nxp+2*NG, NG, nzp+2*NG, Nprim)
    sbuf_dy2 = GPUArray(sbuf_hy2); rbuf_dy2 = GPUArray(rbuf_hy2)

    sbuf_hz = _alloc_halo_host(nxp+2*NG, nyp+2*NG, NG, Nprim)
    rbuf_hz = _alloc_halo_host(nxp+2*NG, nyp+2*NG, NG, Nprim)
    sbuf_dz = GPUArray(sbuf_hz); rbuf_dz = GPUArray(rbuf_hz)
    # Second z-direction buffers for the non-blocking MPI pipeline
    sbuf_hz2 = _alloc_halo_host(nxp+2*NG, nyp+2*NG, NG, Nprim)
    rbuf_hz2 = _alloc_halo_host(nxp+2*NG, nyp+2*NG, NG, Nprim)
    sbuf_dz2 = GPUArray(sbuf_hz2); rbuf_dz2 = GPUArray(rbuf_hz2)

    nb = (cld(Nx_tot, nthreads[1]), cld(Ny_tot, nthreads[2]), cld(Nz_tot, nthreads[3]))

    # ─── Fringe region initialization (only when _fringe_active) ───
    @static if !@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE
    if _fringe_active
        L_phys_val = isdefined((@__MODULE__), :L_phys) ? (@__MODULE__).L_phys : FT(0)
        L_total_val = isdefined((@__MODULE__), :L_total) ? (@__MODULE__).L_total : FT(0)
        fringe_lmax_val = isdefined((@__MODULE__), :fringe_lambda_max) ? (@__MODULE__).fringe_lambda_max : FT(0)
        fringe_rise_val = isdefined((@__MODULE__), :fringe_rise_fraction) ? (@__MODULE__).fringe_rise_fraction : FT(0.1)
        fringe_lambda_arr = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot)
        @gpu_launch threads=nthreads blocks=nb compute_fringe_lambda_kernel!(
            fringe_lambda_arr, x, nxp, nyp, nzp,
            FT(L_phys_val), FT(L_total_val), FT(fringe_lmax_val), FT(fringe_rise_val))
        # U_target: load precursor mean profile or initialize to zero
        U_target_cpu = zeros(FT, Nx_tot, Ny_tot, Nz_tot, Ncell_cons)
        if isdefined(@__MODULE__, :precursor_mean_path) && isfile(precursor_mean_path)
            # Load the persistent cell-state cross-section and tile along x.
            h5open(precursor_mean_path, "r") do fid
                grp_name = "b$(bid)"
                if haskey(fid, grp_name)
                    U_cross = FT.(read(fid["$(grp_name)/U_mean"]))  # (Ny_block, Nz_block, Ncons)
                    # Fill interior cells: tile the cross-section along x
                    for n in 1:Ncell_cons, k in 1:nzp, j in 1:nyp
                        jg = j + NG; kg = k + NG
                        # Map local (j,k) to global block (j,k) for precursor lookup
                        j_glob = j + oy  # oy = offset in block
                        k_glob = k + oz
                        if j_glob >= 1 && j_glob <= size(U_cross, 1) &&
                           k_glob >= 1 && k_glob <= size(U_cross, 2)
                            val = U_cross[j_glob, k_glob, n]
                            for i in 1:nxp
                                U_target_cpu[i + NG, jg, kg, n] = val
                            end
                        end
                    end
                    if world_rank == 0
                        println("  Fringe U_target loaded from: $(precursor_mean_path)")
                    end
                else
                    if world_rank == 0
                        @warn "Block $grp_name not found in $(precursor_mean_path), U_target = 0"
                    end
                end
            end
        else
            if world_rank == 0
                _path_str = isdefined(@__MODULE__, :precursor_mean_path) ? precursor_mean_path : "not defined"
                @warn "Precursor file $(_path_str), U_target = 0"
            end
        end
        U_target_arr = GPUArray(U_target_cpu)
        if world_rank == 0
            println("  Fringe region initialized: λ_max=$(fringe_lmax_val), L_phys=$(L_phys_val), L_fringe=$(L_total_val - L_phys_val)")
        end
    end

    # ─── Outlet sponge initialization (only when _outlet_sponge_active) ───
    # Mirror of fringe: σ(x) ramps over the last rise_fraction of the axial extent.
    # U_target initialized to a copy of U (tiled outlet-cross-section mean later).
    if _outlet_sponge_active
        sponge_sigma_arr = gpu_zeros(FT, Nx_tot, Ny_tot, Nz_tot)
        x_phys_start_s = isdefined((@__MODULE__), :sponge_x_phys_start) ? (@__MODULE__).sponge_x_phys_start : FT(0)
        x_total_s      = isdefined((@__MODULE__), :sponge_x_total)      ? (@__MODULE__).sponge_x_total      :
                         (isdefined((@__MODULE__), :L_total) ? (@__MODULE__).L_total :
                          (domain_max_x !== nothing ? FT(domain_max_x) :
                           (hasproperty(geometry, :block_max_x) ? geometry.block_max_x :
                            FT(maximum(@view x_full[(NG+1):(NG+nxp+1), (NG+1):(NG+nyp+1), (NG+1):(NG+nzp+1)])))))
        default_lmax_s = isdefined((@__MODULE__), :fringe_lambda_max) ? (@__MODULE__).fringe_lambda_max : FT(0)
        sigma_max_s    = isdefined((@__MODULE__), :sponge_sigma_max)    ? (@__MODULE__).sponge_sigma_max    : FT(default_lmax_s * 0.5)
        rise_frac_s    = isdefined((@__MODULE__), :sponge_rise_fraction) ? (@__MODULE__).sponge_rise_fraction : FT(0.10)
        @gpu_launch threads=nthreads blocks=nb compute_sponge_sigma_kernel!(
            sponge_sigma_arr, x, nxp, nyp, nzp,
            FT(x_phys_start_s), FT(x_total_s), FT(sigma_max_s), FT(rise_frac_s))
        # U_target: initialize to current U (running average updated later).
        sponge_U_target_cpu = Array(U)
        sponge_U_target_arr = GPUArray(sponge_U_target_cpu)
        if world_rank == 0
            println("  Outlet sponge initialized: σ_max=$sigma_max_s, x_total=$x_total_s, rise_frac=$rise_frac_s")
        end
    end
    else
        fringe_lambda_arr = nothing
        U_target_arr = nothing
        sponge_sigma_arr = nothing
        sponge_U_target_arr = nothing
    end

    # ─── Allocate implicit LU-SGS buffers (only when implicit==true) ───
    optional_buffers = allocate_structured_optional_buffers(U, Q, nxp, nyp, nzp, NG, Ncons)
    if implicit
        _use_gmres = isdefined(@__MODULE__, :implicit_solver) ? (implicit_solver == :gmres) : false
        if rx == 0 && ry == 0 && rz == 0
            imp_mem_mb = (prod((nxp, nyp, nzp, Ncons)) + prod((Nx_tot, Ny_tot, Nz_tot, Ncons)) +
                          prod((Nx_tot, Ny_tot, Nz_tot)) +
                          (nxp+1)*nyp*nzp + nxp*(nyp+1)*nzp + nxp*nyp*(nzp+1)) * sizeof(FT) / 1024^2
            if dual_time
                imp_mem_mb += prod((Nx_tot, Ny_tot, Nz_tot, Ncons)) * sizeof(FT) / 1024^2
            end
            if _use_gmres
                _gmres_m = isdefined(@__MODULE__, :gmres_m) ? gmres_m : 10
                gmres_mem = prod((Nx_tot, Ny_tot, Nz_tot, Ncons, _gmres_m + 1)) * sizeof(FT) / 1024^2
                gmres_mem += prod((nxp, nyp, nzp, Ncons)) * sizeof(FT) / 1024^2
                gmres_mem += (2length(U)+length(Q)+length(optional_buffers.dU_rhs))*sizeof(FT)/1024^2
                imp_mem_mb += gmres_mem
                println("  > Block $bid: Implicit buffers allocated (~$(round(imp_mem_mb, digits=1)) MB) [BDF2+GMRES($(_gmres_m))]")
            else
                println("  > Block $bid: Implicit buffers allocated (~$(round(imp_mem_mb, digits=1)) MB)$(dual_time ? " [BDF2]" : "")")
            end
        end
    end

    # ─── Initialize stencil arrays with compile-time constants (default) ───
    Ni = nxp + 2*NG; Nj = nyp + 2*NG; Nk = nzp + 2*NG
    _Lin_h = repeat(reshape(FT.(Linear), 1, 7), Ni, 1)
    _ΔLin_h = repeat(reshape(FT.(ΔLinear), 1, 7), Ni, 1)
    _phi_h = fill(FT(Linear_ϕ), Ni)
    stencil_i = GPUArray(_Lin_h); Δstencil_i = GPUArray(_ΔLin_h); lin_phi_i = GPUArray(_phi_h)
    stencil_R_i = GPUArray(_Lin_h); Δstencil_R_i = GPUArray(_ΔLin_h)
    _Lin_j = repeat(reshape(FT.(Linear), 1, 1, 7), Nj, Nk, 1)
    _ΔLin_j = repeat(reshape(FT.(ΔLinear), 1, 1, 7), Nj, Nk, 1)
    _phi_j = fill(FT(Linear_ϕ), Nj, Nk)
    _Lin_k = repeat(reshape(FT.(Linear), 1, 1, 7), Nj, Nk, 1)
    _ΔLin_k = repeat(reshape(FT.(ΔLinear), 1, 1, 7), Nj, Nk, 1)
    _phi_k = fill(FT(Linear_ϕ), Nj, Nk)
    owns_faces = (
        rx == 0, rx == Nprocs_block[1] - 1,
        ry == 0, ry == Nprocs_block[2] - 1,
        rz == 0, rz == Nprocs_block[3] - 1,
    )
    # Cross-seam tiered protection & topology singularity protection run in
    # synchronize_initial_structured_metrics! once face metrics and ghost Vol_h
    # are synchronized across all interblock faces.
    stencil_j = GPUArray(_Lin_j); Δstencil_j = GPUArray(_ΔLin_j); lin_phi_j = GPUArray(_phi_j)
    stencil_k = GPUArray(_Lin_k); Δstencil_k = GPUArray(_ΔLin_k); lin_phi_k = GPUArray(_phi_k)
    stencil_R_j = GPUArray(_Lin_j); Δstencil_R_j = GPUArray(_ΔLin_j)
    stencil_R_k = GPUArray(_Lin_k); Δstencil_R_k = GPUArray(_ΔLin_k)
    filter_σ_init = (FT(filtering_s0), FT(filtering_s0), FT(filtering_s0))
    is_inter = ntuple(
        fid -> owns_faces[fid] && get(face_bc, (bid, fid), -1) == 0,
        Val(6),
    )

    # ─── CT oriented face magnetic-flux arrays (only when ct_mode) ───
    # Bx_face: (Nx+1+2NG, Ny+2NG+1, Nz+2NG+1) -- +1 tangential ghost for extended reconstruct
    # By_face: (Nx+2NG+1, Ny+1+2NG, Nz+2NG+1)
    # Bz_face: (Nx+2NG+1, Ny+2NG+1, Nz+1+2NG)
    _ct_bx = ct_mode ? gpu_zeros(FT, nxp + 1 + 2*NG, nyp + 2*NG + 1, nzp + 2*NG + 1) : nothing
    _ct_by = ct_mode ? gpu_zeros(FT, nxp + 2*NG + 1, nyp + 1 + 2*NG, nzp + 2*NG + 1) : nothing
    _ct_bz = ct_mode ? gpu_zeros(FT, nxp + 2*NG + 1, nyp + 2*NG + 1, nzp + 1 + 2*NG) : nothing
    _ct_bx_n = ct_mode ? gpu_zeros(FT, nxp + 1 + 2*NG, nyp + 2*NG + 1, nzp + 2*NG + 1) : nothing
    _ct_by_n = ct_mode ? gpu_zeros(FT, nxp + 2*NG + 1, nyp + 1 + 2*NG, nzp + 2*NG + 1) : nothing
    _ct_bz_n = ct_mode ? gpu_zeros(FT, nxp + 2*NG + 1, nyp + 2*NG + 1, nzp + 1 + 2*NG) : nothing
    _ct_background_split = ct_mode && equation_type == :MHD &&
        isdefined((@__MODULE__), :external_magnetic_background_splitting) &&
        Bool((@__MODULE__).external_magnetic_background_splitting)
    _ct_b0x = _ct_background_split ?
        gpu_zeros(FT, nxp + 1 + 2*NG, nyp + 2*NG + 1, nzp + 2*NG + 1) : nothing
    _ct_b0y = _ct_background_split ?
        gpu_zeros(FT, nxp + 2*NG + 1, nyp + 1 + 2*NG, nzp + 2*NG + 1) : nothing
    _ct_b0z = _ct_background_split ?
        gpu_zeros(FT, nxp + 2*NG + 1, nyp + 2*NG + 1, nzp + 1 + 2*NG) : nothing
    _ct_b0_cell = _ct_background_split ?
        gpu_zeros(FT,nxp+2*NG,nyp+2*NG,nzp+2*NG,3) : nothing
    # Per-cell conservative perturbation-energy buffer.
    # Active only when the flag AND the background split are both on; otherwise
    # nothing. Optional-state checks and @static gates keep it unused off-flag.
    _ct_e_pert = CT_LOWBETA_CONDITIONING && _ct_background_split ?
        gpu_zeros(FT, nxp + 2*NG, nyp + 2*NG, nzp + 2*NG) : nothing
    _ct_e_pert_n = CT_LOWBETA_CONDITIONING && _ct_background_split ?
        gpu_zeros(FT, nxp + 2*NG, nyp + 2*NG, nzp + 2*NG) : nothing
    # Independent thermal carrier applies to both total-field and split CT MHD.
    _ct_rho_e_aux = CT_DUAL_INTERNAL_ENERGY && ct_mode && equation_type == :MHD ?
        gpu_zeros(FT, nxp + 2*NG, nyp + 2*NG, nzp + 2*NG) : nothing
    _ct_rho_e_aux_n = _ct_rho_e_aux === nothing ? nothing : similar(_ct_rho_e_aux)
    _ct_rho_e_aux_stage = _ct_rho_e_aux === nothing ? nothing : similar(_ct_rho_e_aux)
    # Carrier-representation compatibility gate.  The entropy carrier stores
    # q = p*rho^(1-gamma); paths that add energy DIFFERENCES straight into the
    # carrier (nonlinear filter, interface-filter projection, resistive carrier
    # heating) assume the internal-energy representation.  Refuse the
    # combination instead of silently mis-scaling the carrier.
    if _ct_rho_e_aux !== nothing && CT_DUAL_ENERGY_CARRIER_ENTROPY
        ClassicAlgorithmValidation.validate_entropy_carrier_combination(true,true;
            filtering=(@isdefined(filtering) && filtering),
            interface_filter=(@isdefined(interface_filter_enabled) && interface_filter_enabled),
            resistive=(@isdefined(resistive) && resistive))
    end
    _ct_ex = ct_mode ? gpu_zeros(FT, nxp, nyp + 1, nzp + 1) : nothing
    _ct_ey = ct_mode ? gpu_zeros(FT, nxp + 1, nyp, nzp + 1) : nothing
    _ct_ez = ct_mode ? gpu_zeros(FT, nxp + 1, nyp + 1, nzp) : nothing
    _ct_fofc_flag = ct_mode && ct_first_order_flux_correction ?
        gpu_zeros(FT, nxp + 2*NG, nyp + 2*NG, nzp + 2*NG, 2) : nothing

    return Block(bid, nxp, nyp, nzp, rx, ry, rz, ox, oy, oz, Q, U, ϕ, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk, Vol, x, y, z, LTS_dt, Un,
                 _ct_bx, _ct_by, _ct_bz, _ct_bx_n, _ct_by_n, _ct_bz_n,
                 _ct_b0x, _ct_b0y, _ct_b0z, _ct_b0_cell,
                 _ct_e_pert, _ct_e_pert_n, _ct_rho_e_aux,
                 _ct_rho_e_aux_n, _ct_rho_e_aux_stage,
                 _ct_ex, _ct_ey, _ct_ez, _ct_fofc_flag,
                 sbuf_hx, sbuf_dx, rbuf_hx, rbuf_dx, sbuf_hx2, sbuf_dx2, rbuf_hx2, rbuf_dx2,
                 # Keep positional construction identical to the field order:
                 # x, x2, y, z, y2, z2.  A y2/z swap aliases the z exchange
                 # buffer with the y layout and corrupts the first periodic
                 # ghost exchange when Ny != NG.
                 sbuf_hy, sbuf_dy, rbuf_hy, rbuf_dy,
                 sbuf_hz, sbuf_dz, rbuf_hz, rbuf_dz,
                 sbuf_hy2, sbuf_dy2, rbuf_hy2, rbuf_dy2,
                 sbuf_hz2, sbuf_dz2, rbuf_hz2, rbuf_dz2,
                 nb,
                 optional_buffers.dU_rhs, optional_buffers.delta_state, optional_buffers.inverse_diagonal,
                 optional_buffers.sigma_i, optional_buffers.sigma_j, optional_buffers.sigma_k,
                 optional_buffers.previous_state, optional_buffers.krylov_basis,
                 optional_buffers.base_residual, optional_buffers.gmres_workspace,
                 stencil_i, Δstencil_i, lin_phi_i,
                 stencil_j, Δstencil_j, lin_phi_j,
                 stencil_k, Δstencil_k, lin_phi_k,
                 stencil_R_i, Δstencil_R_i,
                 stencil_R_j, Δstencil_R_j,
                 stencil_R_k, Δstencil_R_k,
                 filter_σ_init,
                 optional_buffers.average_state,
                 is_inter,
                 # Fringe region fields (only when _fringe_active)
                 _fringe_active ? fringe_lambda_arr : nothing,
                 _fringe_active ? U_target_arr : nothing,
                 # Outlet sponge fields (only when _outlet_sponge_active)
                 _outlet_sponge_active ? sponge_sigma_arr : nothing,
                 _outlet_sponge_active ? sponge_U_target_arr : nothing)
end

function refresh_structured_outlet_sponge_sigma!(blocks, domain_max_x)
    (isdefined((@__MODULE__), :_outlet_sponge_active) && (@__MODULE__)._outlet_sponge_active) || return blocks
    isdefined((@__MODULE__), :sponge_x_total) && return blocks
    isdefined((@__MODULE__), :L_total) && return blocks
    x_phys_start_s = isdefined((@__MODULE__), :sponge_x_phys_start) ? (@__MODULE__).sponge_x_phys_start : FT(0)
    default_lmax_s = isdefined((@__MODULE__), :fringe_lambda_max) ? (@__MODULE__).fringe_lambda_max : FT(0)
    sigma_max_s    = isdefined((@__MODULE__), :sponge_sigma_max)    ? (@__MODULE__).sponge_sigma_max    : FT(default_lmax_s * 0.5)
    rise_frac_s    = isdefined((@__MODULE__), :sponge_rise_fraction) ? (@__MODULE__).sponge_rise_fraction : FT(0.10)
    x_total_s = FT(domain_max_x)
    for (_, b) in blocks
        b.sponge_sigma === nothing && continue
        nb_sp = (
            cld(b.Nx + 2*NG, nthreads[1]),
            cld(b.Ny + 2*NG, nthreads[2]),
            cld(b.Nz + 2*NG, nthreads[3]),
        )
        @gpu_launch threads=nthreads blocks=nb_sp compute_sponge_sigma_kernel!(
            b.sponge_sigma, b.x, b.Nx, b.Ny, b.Nz,
            FT(x_phys_start_s), x_total_s, FT(sigma_max_s), FT(rise_frac_s))
    end
    gpu_sync()
    return blocks
end
