# simflow-extension-loading: purelocal
# Physical turbulence observers; numerical formulas retained from the benchmark.
using FFTW, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "scripts", "diagnostics", "energy_spectrum.jl"))

_mhd_stats_file() = joinpath(dirname(plot_directory), "stats.dat")
in_situ_initial_process(args...) = _init_stats_file()

function _init_stats_file()
    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        mkpath(dirname(_mhd_stats_file()))
        open(_mhd_stats_file(), "w") do io
            println(io, test_case == "MHDdecay" ?
                "# Decaying 3D MHD turbulence diagnostics (Passot-Pouquet IC)" :
                "# Forced MHD-HIT turbulence diagnostics (linear forcing A=$(hit_forcing_A))")
            println(io, "# step   time          dt            E_kin         E_th          E_mag         E_total       divB_L2")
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

function in_situ_post_process(tt, activeTime, current_dt, blocks, world_rank, Block_Nprocs, block_comms)
    if tt % diagnostic_interval != 0 && tt != 1
        return
    end

    ekin, eth, emag = compute_integral_energies(blocks, MPI.COMM_WORLD)
    divB_sq_local = _compute_divB_L2_local(blocks)
    divB_sq_global = MPI.Allreduce(Float64(divB_sq_local), MPI.SUM, MPI.COMM_WORLD)

    # Cell count for normalization
    ncell_local = 0
    for (bid, b) in blocks
        ncell_local += b.Nx * b.Ny * b.Nz
    end
    ncell_global = MPI.Allreduce(ncell_local, MPI.SUM, MPI.COMM_WORLD)
    divB_L2 = sqrt(divB_sq_global / ncell_global)

    etot = ekin + eth + emag

    if world_rank == 0
        @printf("  [diag] step=%-6d t=%.4f dt=%.3e  E_kin=%.4e E_th=%.4e E_mag=%.4e  E_tot=%.4e  |divB|_L2=%.4e\n",
                tt, activeTime, current_dt, ekin, eth, emag, etot, divB_L2)
        open(_mhd_stats_file(), "a") do io
            @printf(io, "%-7d %.6e  %.6e  %.6e  %.6e  %.6e  %.6e  %.6e\n",
                    tt, activeTime, current_dt, ekin, eth, emag, etot, divB_L2)
        end
    end

    # Energy spectrum E_kin(k) / E_mag(k) — written to SPEC/ every spectrum_interval
    if spectrum_interval > 0 && tt % spectrum_interval == 0
        write_energy_spectrum(tt, activeTime, blocks, world_rank, MPI.COMM_WORLD;
                              out_dir=dirname(plot_directory), Lx=Lx, Ly=Lx, Lz=Lx)
    end
end


function validate_configured_case!()
    diagnostic_interval > 0 || error("diagnostic_interval must be positive")
    spectrum_interval >= 0 || error("spectrum_interval must be non-negative")
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_process, :purelocal)
