# scripts/diagnostics/energy_spectrum.jl
# In-situ kinetic & magnetic energy spectrum E(k) for 3D periodic MHD turbulence.
#
# Usage (inside a solver module or standalone with NG / equation_type / MPI / FFTW):
#   include(joinpath(_project_root, "scripts", "diagnostics", "energy_spectrum.jl"))
#   # then inside in_situ_post_process:
#   if tt % _spectrum_interval == 0
#       write_energy_spectrum(tt, activeTime, blocks, rank, comm; out_dir=@__DIR__)
#   end
#
# Computes the isotropic shell-averaged spectrum per unit volume:
#   E_kin(k) = 0.5 * Σ_{|k|∈shell(k)} |v̂(k)|² / N²
#   E_mag(k) = 0.5 * Σ_{|k|∈shell(k)} |B̂(k)|² / N²
# where v̂ = FFTW.rfft(v), N = nx * ny * nz, and Σ E_kin(k) == 0.5 * mean(|v|²)
# by discrete Parseval's theorem.

import FFTW
import MPI
using Printf

function _energy_spectrum_gather(local_pieces, comm)
    if isdefined(@__MODULE__, :Simflow) &&
       isdefined((@__MODULE__).Simflow, :_mpi_gather_objects)
        return (@__MODULE__).Simflow._mpi_gather_objects(
            MPI, local_pieces, comm; root=0,
        )
    end
    return MPI.gather(local_pieces, comm; root=0)
end

function _energy_spectrum_shell_accumulate(
    u_g::Array{Float64,3}, v_g::Array{Float64,3}, w_g::Array{Float64,3},
    Bx_g, By_g, Bz_g;
    Lx::Real=2π, Ly::Real=2π, Lz::Real=2π,
)
    nx, ny, nz = size(u_g)
    Lx_f, Ly_f, Lz_f = Float64(Lx), Float64(Ly), Float64(Lz)
    (Lx_f > 0.0 && Ly_f > 0.0 && Lz_f > 0.0) ||
        throw(ArgumentError("compute_energy_spectrum: domain lengths must be positive"))

    u_hat = FFTW.rfft(u_g)
    v_hat = FFTW.rfft(v_g)
    w_hat = FFTW.rfft(w_g)
    Ekin_hat = 0.5 .* (abs2.(u_hat) .+ abs2.(v_hat) .+ abs2.(w_hat))

    has_B = Bx_g !== nothing && By_g !== nothing && Bz_g !== nothing
    Emag_hat = if has_B
        Bx_hat = FFTW.rfft(Bx_g)
        By_hat = FFTW.rfft(By_g)
        Bz_hat = FFTW.rfft(Bz_g)
        0.5 .* (abs2.(Bx_hat) .+ abs2.(By_hat) .+ abs2.(Bz_hat))
    else
        zeros(Float64, size(Ekin_hat))
    end

    kx_vec = [2π * k / Lx_f for k in 0:(nx ÷ 2)]
    ky_vec = [2π * (ky <= ny ÷ 2 ? ky : ky - ny) / Ly_f for ky in 0:(ny - 1)]
    kz_vec = [2π * (kz <= nz ÷ 2 ? kz : kz - nz) / Lz_f for kz in 0:(nz - 1)]
    dk_shell = 2π / max(Lx_f, Ly_f, Lz_f)

    kmax = sqrt(kx_vec[end]^2 + maximum(abs2, ky_vec) + maximum(abs2, kz_vec))
    nk = round(Int, kmax / dk_shell) + 1
    Ekin_k = zeros(Float64, nk)
    Emag_k = zeros(Float64, nk)

    # rfft stores kx >= 0. Both kx == 0 and the even-nx Nyquist plane
    # (kx == nx ÷ 2, ikx == nx ÷ 2 + 1) are self-conjugate planes containing
    # their own +/- (ky, kz) Hermitian pairs, so their rfft weight is 1.0.
    nyquist_ikx = iseven(nx) ? (nx ÷ 2 + 1) : 0
    for (ikz, kz) in enumerate(kz_vec), (iky, ky) in enumerate(ky_vec), (ikx, kx) in enumerate(kx_vec)
        kmag = sqrt(kx * kx + ky * ky + kz * kz)
        ki = round(Int, kmag / dk_shell) + 1
        (1 <= ki <= nk) || continue
        weight = (ikx == 1 || ikx == nyquist_ikx) ? 1.0 : 2.0
        Ekin_k[ki] += weight * Ekin_hat[ikx, iky, ikz]
        Emag_k[ki] += weight * Emag_hat[ikx, iky, ikz]
    end

    # Parseval normalization: sum(|rfft(f)|^2) / N^2 == mean(f^2), where N = nx*ny*nz.
    norm_factor = 1.0 / (Float64(nx) * Float64(ny) * Float64(nz))^2
    Ekin_k .*= norm_factor
    Emag_k .*= norm_factor
    k_array = Float64.(0:(nk - 1)) .* dk_shell
    return k_array, Ekin_k, Emag_k
end

"""
    compute_energy_spectrum(blocks, rank, comm; Lx, Ly, Lz)

Return `(k_array, Ekin_k, Emag_k)` for the isotropic shell-averaged spectrum of a
single-block 3D periodic domain (distributed or serial).
"""
function compute_energy_spectrum(blocks, rank, comm; Lx=2π, Ly=2π, Lz=2π)
    ng_local = isdefined(@__MODULE__, :NG) ? Int(getfield(@__MODULE__, :NG)) : 4
    mhd_active = isdefined(@__MODULE__, :equation_type) &&
        getfield(@__MODULE__, :equation_type) == :MHD
    NGp = ng_local + 1

    local_pieces = Any[]
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        nx_end = Int(b.Nx) + ng_local
        ny_end = Int(b.Ny) + ng_local
        nz_end = Int(b.Nz) + ng_local
        u_h = Float64.(Array(@view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 2]))
        v_h = Float64.(Array(@view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 3]))
        w_h = Float64.(Array(@view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 4]))
        Bx_h = mhd_active ? Float64.(Array(@view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 7])) : nothing
        By_h = mhd_active ? Float64.(Array(@view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 8])) : nothing
        Bz_h = mhd_active ? Float64.(Array(@view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 9])) : nothing
        ox = hasproperty(b, :ox) ? Int(b.ox) : 0
        oy = hasproperty(b, :oy) ? Int(b.oy) : 0
        oz = hasproperty(b, :oz) ? Int(b.oz) : 0
        push!(local_pieces, (;
            bid=Int(bid), ox, oy, oz, nx=Int(b.Nx), ny=Int(b.Ny), nz=Int(b.Nz),
            u_h, v_h, w_h, Bx_h, By_h, Bz_h,
        ))
    end

    use_mpi = comm !== nothing && MPI.Initialized() && MPI.Comm_size(comm) > 1
    is_root = !use_mpi || MPI.Comm_rank(comm) == 0
    gathered = use_mpi ? _energy_spectrum_gather(local_pieces, comm) : [local_pieces]

    result = nothing
    err_msg = ""
    if is_root
        try
            pieces = Any[]
            for rank_list in gathered
                rank_list === nothing && continue
                append!(pieces, rank_list)
            end
            isempty(pieces) && error("compute_energy_spectrum: no blocks found")
            block_ids = unique([p.bid for p in pieces])
            length(block_ids) == 1 || error(
                "compute_energy_spectrum requires a single periodic block; got block IDs $(sort!(block_ids))",
            )
            nx_g = maximum(p.ox + p.nx for p in pieces)
            ny_g = maximum(p.oy + p.ny for p in pieces)
            nz_g = maximum(p.oz + p.nz for p in pieces)
            total_cells = sum(p.nx * p.ny * p.nz for p in pieces)
            total_cells == nx_g * ny_g * nz_g || error(
                "compute_energy_spectrum: subdomain cell count $total_cells != global $(nx_g * ny_g * nz_g)",
            )
            u_g = zeros(Float64, nx_g, ny_g, nz_g)
            v_g = zeros(Float64, nx_g, ny_g, nz_g)
            w_g = zeros(Float64, nx_g, ny_g, nz_g)
            Bx_g = mhd_active ? zeros(Float64, nx_g, ny_g, nz_g) : nothing
            By_g = mhd_active ? zeros(Float64, nx_g, ny_g, nz_g) : nothing
            Bz_g = mhd_active ? zeros(Float64, nx_g, ny_g, nz_g) : nothing
            for p in pieces
                xr = (p.ox + 1):(p.ox + p.nx)
                yr = (p.oy + 1):(p.oy + p.ny)
                zr = (p.oz + 1):(p.oz + p.nz)
                @inbounds u_g[xr, yr, zr] .= p.u_h
                @inbounds v_g[xr, yr, zr] .= p.v_h
                @inbounds w_g[xr, yr, zr] .= p.w_h
                if mhd_active
                    @inbounds Bx_g[xr, yr, zr] .= p.Bx_h
                    @inbounds By_g[xr, yr, zr] .= p.By_h
                    @inbounds Bz_g[xr, yr, zr] .= p.Bz_h
                end
            end
            result = _energy_spectrum_shell_accumulate(
                u_g, v_g, w_g, Bx_g, By_g, Bz_g; Lx=Lx, Ly=Ly, Lz=Lz,
            )
        catch err
            err_msg = sprint(showerror, err)
        end
    end

    if use_mpi
        err_msg = MPI.bcast(err_msg, 0, comm)
        isempty(err_msg) || error(err_msg)
        result = MPI.bcast(result, 0, comm)
    else
        isempty(err_msg) || error(err_msg)
    end
    return result
end

"""
    write_energy_spectrum(tt, t, blocks, rank, comm; out_dir, Lx, Ly, Lz)

Compute and write the energy spectrum to `out_dir/SPEC/spectrum_t<step>.dat`.
Only rank 0 writes the file.
"""
function write_energy_spectrum(tt, t, blocks, rank, comm; out_dir=".", Lx=2π, Ly=2π, Lz=2π)
    k, Ekin, Emag = compute_energy_spectrum(blocks, rank, comm; Lx=Lx, Ly=Ly, Lz=Lz)
    is_writer = (comm !== nothing && MPI.Initialized()) ?
        (MPI.Comm_rank(comm) == 0) : (rank == 0)
    if is_writer
        fname = joinpath(out_dir, "SPEC", @sprintf("spectrum_t%d.dat", tt))
        mkpath(dirname(fname))
        open(fname, "w") do io
            @printf(io, "# Energy spectrum at step=%d  t=%.6e\n", tt, t)
            @printf(io, "# k          E_kin(k)            E_mag(k)\n")
            for i in eachindex(k)
                @printf(io, "%-12.6f %-20.10e %-20.10e\n", k[i], Ekin[i], Emag[i])
            end
        end
    end
end
