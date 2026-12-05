if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

# Global flow statistics and integral energies.

# =============================================================================
# Global flow statistics and volume-integrated energies.
# =============================================================================

using MPI
using Printf
using DelimitedFiles

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "core", "state", "mhd_units.jl"))
end

if !isdefined(@__MODULE__, :StructuredFaceFrame)
    include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "structured_interface_transform.jl"))
end

"""
    compute_bulk_quantities(blocks, comm_world)

Compute volume-averaged bulk quantities across all MPI ranks:
- Average density (rho_avg)
- Bulk velocity (u_avg, v_avg, w_avg)
- Average pressure (p_avg)
- Average temperature (T_avg)
"""
function compute_bulk_quantities(blocks, comm_world)
    ρ_local_sum = 0.0
    u_local_sum = 0.0
    v_local_sum = 0.0
    w_local_sum = 0.0
    p_local_sum = 0.0
    T_local_sum = 0.0
    volume_local_sum = 0.0

    for (bid, b) in blocks
        NGp = NG + 1
        nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG

        # Views excluding ghost cells
        ρ_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 1]
        u_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 2]
        v_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 3]
        w_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 4]
        p_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 5]
        T_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 6]
        vol_v = @view b.Vol[NGp:nx_end, NGp:ny_end, NGp:nz_end]

        # Sums weighted by cell volume (divided by cell Vol = cell volume)
        ρ_local_sum += mapreduce((r, v) -> Float64(r)/Float64(v), +, ρ_v, vol_v; init=0.0)
        u_local_sum += mapreduce((r, u, v) -> Float64(r)*Float64(u)/Float64(v), +, ρ_v, u_v, vol_v; init=0.0)
        v_local_sum += mapreduce((r, v_vel, v) -> Float64(r)*Float64(v_vel)/Float64(v), +, ρ_v, v_v, vol_v; init=0.0)
        w_local_sum += mapreduce((r, w, v) -> Float64(r)*Float64(w)/Float64(v), +, ρ_v, w_v, vol_v; init=0.0)
        p_local_sum += mapreduce((p, v) -> Float64(p)/Float64(v), +, p_v, vol_v; init=0.0)
        T_local_sum += mapreduce((t, v) -> Float64(t)/Float64(v), +, T_v, vol_v; init=0.0)
        volume_local_sum += mapreduce(v -> 1.0/Float64(v), +, vol_v; init=0.0)
    end

    # Global reductions
    ρ_sum_global = MPI.Allreduce(ρ_local_sum, MPI.SUM, comm_world)
    u_sum_global = MPI.Allreduce(u_local_sum, MPI.SUM, comm_world)
    v_sum_global = MPI.Allreduce(v_local_sum, MPI.SUM, comm_world)
    w_sum_global = MPI.Allreduce(w_local_sum, MPI.SUM, comm_world)
    p_sum_global = MPI.Allreduce(p_local_sum, MPI.SUM, comm_world)
    T_sum_global = MPI.Allreduce(T_local_sum, MPI.SUM, comm_world)
    volume_sum_global = MPI.Allreduce(volume_local_sum, MPI.SUM, comm_world)

    # Compute averages
    ρ_avg = ρ_sum_global / volume_sum_global
    u_avg = u_sum_global / ρ_sum_global
    v_avg = v_sum_global / ρ_sum_global
    w_avg = w_sum_global / ρ_sum_global
    p_avg = p_sum_global / volume_sum_global
    T_avg = T_sum_global / volume_sum_global

    return ρ_avg, u_avg, v_avg, w_avg, p_avg, T_avg, volume_sum_global
end

"""
    compute_integral_energies(blocks, comm_world)

Compute volume-weighted energies reconstructed from the primitive cache `Q`:
- Kinetic energy (E_kin = 0.5 * integral( rho * (u^2 + v^2 + w^2) dV ))
- Thermal energy (E_th = integral( p / (gamma - 1) dV )); isothermal MHD
  reports integral(p dV), the thermal term of its compatibility carrier.
- Magnetic energy (E_mag = integral( B^2/(2*mu0) dV )) (only if MHD)

For direct primitive recovery these are conventional cell-centered integral
estimates. For CT POINT6, `Q` stores nonlinear reconstructed point states, not
cell averages; the returned values are point-state proxies and their sum must
not be used as a conservation residual against `sum(U[5] dV)`. The conserved
total-energy authority remains `U[5]`.
"""
function compute_integral_energies(blocks, comm_world)
    ekin_local, eth_local, emag_local = Simflow._case_observer_local!(
        @__MODULE__, :observer_integral_energy_sample; communicator=comm_world) do
        ekin_local = 0.0
        eth_local = 0.0
        emag_local = 0.0

        for (bid, b) in blocks
            NGp = NG + 1
            nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG

            ρ_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 1]
            u_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 2]
            v_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 3]
            w_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 4]
            p_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 5]
            vol_v = @view b.Vol[NGp:nx_end, NGp:ny_end, NGp:nz_end]

            # Kinetic energy density integrated: 0.5 * rho * (u^2+v^2+w^2) / Vol
            ekin_local += mapreduce((r, u, v_vel, w, v) -> 0.5 * Float64(r) * (Float64(u)^2 + Float64(v_vel)^2 + Float64(w)^2) / Float64(v), +, ρ_v, u_v, v_v, w_v, vol_v; init=0.0)

            # Thermal energy density integrated: p / (gamma - 1) / Vol
            gamma_factor = equation_type == :MHD && isothermal_mhd ?
                1.0 : 1.0 / (Float64(γ) - 1.0)
            eth_local += mapreduce((p, v) -> Float64(p) * gamma_factor / Float64(v), +, p_v, vol_v; init=0.0)

            @static if equation_type == :MHD
                Bx_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 7]
                By_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 8]
                Bz_v = @view b.Q[NGp:nx_end, NGp:ny_end, NGp:nz_end, 9]

                # Magnetic energy density is B^2/(2*mu0), integrated using 1/Vol.
                inv_mu0 = Float64(INV_MU0_SI)
                emag_local += mapreduce((bx, by, bz, v) ->
                    0.5 * inv_mu0 * (Float64(bx)^2 + Float64(by)^2 +
                                      Float64(bz)^2) / Float64(v), +,
                    Bx_v, By_v, Bz_v, vol_v; init=0.0)
            end
        end
        (ekin_local, eth_local, emag_local)
    end

    ekin_global, eth_global, emag_global = Simflow._case_observer_collective!(
        @__MODULE__, :observer_integral_energy_reduce; communicator=comm_world) do
        ekin_global = MPI.Allreduce(ekin_local, MPI.SUM, comm_world)
        eth_global = MPI.Allreduce(eth_local, MPI.SUM, comm_world)
        emag_global = MPI.Allreduce(emag_local, MPI.SUM, comm_world)
        (ekin_global, eth_global, emag_global)
    end

    return ekin_global, eth_global, emag_global
end
