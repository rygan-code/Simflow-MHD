# CT discrete energy-budget diagnostics.
#
# The diagnostic is intentionally read-only. It never changes U, face-B, or
# any flux. It is compiled into the solver include chain but allocates no
# storage and launches no kernels unless OPENCFD_CT_ENERGY_BUDGET=true or
# OPENCFD_CT_ENERGY_AUDIT=true.

if !@isdefined(MHD_SI_UNITS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "state", "mhd_units.jl"))
end
if !@isdefined(CT_ENERGY_AUDIT_ALGEBRA_LOADED)
    include(joinpath(@__DIR__, "..", "reference", "ct_energy_audit_algebra.jl"))
end

const CT_ENERGY_BUDGET_STATE_LEN = 4
const CT_ENERGY_BUDGET_FLUX_LEN = 4

const CT_ENERGY_STATE_TOTAL = 1
const CT_ENERGY_STATE_KINETIC = 2
const CT_ENERGY_STATE_MAGNETIC = 3
const CT_ENERGY_STATE_INTERNAL = 4

const CT_ENERGY_FLUX_IDEAL = 1
const CT_ENERGY_FLUX_NONIDEAL_BEFORE = 2
const CT_ENERGY_FLUX_TOTAL = 3
const CT_ENERGY_FLUX_NONIDEAL_AFTER = 4

# NOTE ON ATOMICS. The obvious whole-volume reduction is one global atomic per
# cell per slot. That does not work on gfx906 (this project's DCU), which has
# no 64-bit global atomic: gpu_atomic_add! on a Float64 accumulator faults the
# kernel, and AMDGPU's own atomic_add! on Float64 fails even earlier with an
# InvalidIRError. 32-bit atomics are fine, so the Int32 diagnostics elsewhere in
# the tree are unaffected; it is specifically the Float64 budget accumulators
# that break. The reduction below is therefore atomic-free: each worker reduces a
# strided slice in registers, does ONE plain store per slot into a
# partial[worker,slot] buffer that no other worker touches, and a single-thread
# collapse kernel sums the partials. This is exact (no competing updates at all)
# and identical on the CPU and ROCm backends.
const CT_ENERGY_BUDGET_WORKERS = 65536

@inline function _ct_energy_budget_indices()
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    return i, j, k
end

@inline function _ct_energy_budget_physical_cell(lin, nxp, nyp)
    i = lin % nxp + 1
    j = (lin ÷ nxp) % nyp + 1
    k = lin ÷ (nxp*nyp) + 1
    return i, j, k
end

@inline function _ct_energy_budget_cell(lin, nxp, nyp)
    i, j, k = _ct_energy_budget_physical_cell(lin, nxp, nyp)
    return i + NG, j + NG, k + NG
end

@inline function _ct_energy_budget_worker_id()
    return (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
end

@inline function _ct_energy_budget_worker_count(nxp, nyp, nzp)
    ncell = Int(nxp) * Int(nyp) * Int(nzp)
    return max(Int32(1), Int32(min(ncell, CT_ENERGY_BUDGET_WORKERS)))
end

@inline function _ct_energy_budget_worker_grid(nworkers)
    per_block = Int32(64)
    nblocks = Int32(cld(Int(nworkers), Int(per_block)))
    return (per_block, Int32(1), Int32(1)), (nblocks, Int32(1), Int32(1))
end

function _ct_energy_budget_collapse!(acc, partial, nworkers, nslot)
    launch_threads = (Int32(1), Int32(1), Int32(1))
    launch_blocks = (Int32(1), Int32(1), Int32(1))
    @gpu_launch threads=launch_threads blocks=launch_blocks ct_energy_budget_collapse_kernel!(
        acc, partial, Int32(nworkers), Int32(nslot),
    )
    return nothing
end

function ct_energy_budget_collapse_kernel!(acc, partial, nworkers::Int32, nslot::Int32)
    slot = Int32(1)
    @inbounds while slot <= nslot
        total = FT(0)
        worker = Int32(1)
        while worker <= nworkers
            total += partial[worker, slot]
            worker += Int32(1)
        end
        acc[slot] += total
        slot += Int32(1)
    end
    return
end

function ct_energy_budget_state_kernel!(
    acc, U, Q, inverse_volume, nxp, nyp, nzp, nworkers::Int32,
)
    worker = _ct_energy_budget_worker_id()
    if worker > nworkers
        return
    end
    ncell = Int(nxp) * Int(nyp) * Int(nzp)
    nxpi, nypi = Int(nxp), Int(nyp)
    total = FT(0)
    kinetic = FT(0)
    magnetic = FT(0)
    internal = FT(0)
    @inbounds begin
        for lin in (Int(worker) - 1):Int(nworkers):(ncell - 1)
            ii, jj, kk = _ct_energy_budget_cell(lin, nxpi, nypi)
            rho = U[ii, jj, kk, 1]
            rho_inv = rho > zero(FT) ? inv(rho) : zero(FT)
            u = U[ii, jj, kk, 2] * rho_inv
            v = U[ii, jj, kk, 3] * rho_inv
            w = U[ii, jj, kk, 4] * rho_inv
            bx = Q[ii, jj, kk, QBX]
            by = Q[ii, jj, kk, QBY]
            bz = Q[ii, jj, kk, QBZ]
            volume = inv(inverse_volume[ii, jj, kk])
            kinetic_density = FT(0.5) * rho * (u*u + v*v + w*w)
            magnetic_density = FT(0.5) * INV_MU0_SI * (
                bx*bx + by*by + bz*bz)
            energy = U[ii, jj, kk, 5]
            total += energy * volume
            kinetic += kinetic_density * volume
            magnetic += magnetic_density * volume
            internal += (energy - kinetic_density - magnetic_density) * volume
        end
        acc[worker, CT_ENERGY_STATE_TOTAL] = total
        acc[worker, CT_ENERGY_STATE_KINETIC] = kinetic
        acc[worker, CT_ENERGY_STATE_MAGNETIC] = magnetic
        acc[worker, CT_ENERGY_STATE_INTERNAL] = internal
    end
    return
end

function ct_energy_budget_total_kernel!(
    acc, U, inverse_volume, nxp, nyp, nzp, nworkers::Int32,
)
    worker = _ct_energy_budget_worker_id()
    if worker > nworkers
        return
    end
    ncell = Int(nxp) * Int(nyp) * Int(nzp)
    nxpi, nypi = Int(nxp), Int(nyp)
    total = FT(0)
    @inbounds for lin in (Int(worker) - 1):Int(nworkers):(ncell - 1)
        ii, jj, kk = _ct_energy_budget_cell(lin, nxpi, nypi)
        total += U[ii, jj, kk, 5] * inv(inverse_volume[ii, jj, kk])
    end
    @inbounds acc[worker, 1] = total
    return
end

function ct_energy_budget_flux_kernel!(
    acc, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
    dt_stage::FT, rk_a::FT, nxp, nyp, nzp, mode::Int32, nworkers::Int32,
)
    worker = _ct_energy_budget_worker_id()
    if worker > nworkers
        return
    end

    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    ncell = Int(nxp) * Int(nyp) * Int(nzp)
    nxpi, nypi = Int(nxp), Int(nyp)
    slot_ideal = FT(0)
    slot_nonideal_before = FT(0)
    slot_total = FT(0)
    slot_nonideal_after = FT(0)
    @inbounds begin
        for lin in (Int(worker) - 1):Int(nworkers):(ncell - 1)
            # Flux normal indices are physical faces 1:N+1; only tangential
            # indices carry the flux halo. NG belongs to U/Q/geometry storage.
            i, j, k = _ct_energy_budget_physical_cell(lin, nxpi, nypi)
            inviscid =
                Fx[i, j + offset, k + offset, 5] -
                Fx[i + Int32(1), j + offset, k + offset, 5] +
                Fy[i + offset, j, k + offset, 5] -
                Fy[i + offset, j + Int32(1), k + offset, 5] +
                Fz[i + offset, j + offset, k, 5] -
                Fz[i + offset, j + offset, k + Int32(1), 5]
            # Match the physical Fv consumer in structured_divergence.jl.
            # Full Fv may instead be POINT6/characteristic scratch.
            @static if (@isdefined(viscous) && viscous) || (equation_type == :MHD && (@isdefined(resistive) && resistive))
                diffusive =
                    Fv_x[i, j + offset, k + offset, 5] -
                    Fv_x[i + Int32(1), j + offset, k + offset, 5] +
                    Fv_y[i + offset, j, k + offset, 5] -
                    Fv_y[i + offset, j + Int32(1), k + offset, 5] +
                    Fv_z[i + offset, j + offset, k, 5] -
                    Fv_z[i + offset, j + offset, k + Int32(1), 5]
            else
                diffusive = zero(FT)
            end
            ideal_delta = rk_a * dt_stage * inviscid
            nonideal_delta = -rk_a * dt_stage * diffusive
            if mode == Int32(1)
                slot_ideal += ideal_delta
                slot_nonideal_before += nonideal_delta
            else
                slot_total += ideal_delta + nonideal_delta
                slot_nonideal_after += nonideal_delta
            end
        end
        acc[worker, 1] = slot_ideal
        acc[worker, 2] = slot_nonideal_before
        acc[worker, 3] = slot_total
        acc[worker, 4] = slot_nonideal_after
    end
    return
end

function ct_energy_budget_state_sample!(
    acc, U, Q, inverse_volume, nxp, nyp, nzp, threads,
)
    nworkers = _ct_energy_budget_worker_count(nxp, nyp, nzp)
    partial = gpu_zeros(FT, nworkers, CT_ENERGY_BUDGET_STATE_LEN)
    launch_threads, launch_blocks = _ct_energy_budget_worker_grid(nworkers)
    fill!(acc, zero(FT))
    @gpu_launch threads=launch_threads blocks=launch_blocks ct_energy_budget_state_kernel!(
        partial, U, Q, inverse_volume,
        Int32(nxp), Int32(nyp), Int32(nzp), Int32(nworkers),
    )
    gpu_sync()
    _ct_energy_budget_collapse!(acc, partial, nworkers, CT_ENERGY_BUDGET_STATE_LEN)
    return Float64.(Array(acc))
end

function ct_energy_budget_total_sample!(
    acc, U, inverse_volume, nxp, nyp, nzp, threads,
)
    nworkers = _ct_energy_budget_worker_count(nxp, nyp, nzp)
    partial = gpu_zeros(FT, nworkers, 1)
    launch_threads, launch_blocks = _ct_energy_budget_worker_grid(nworkers)
    fill!(acc, zero(FT))
    @gpu_launch threads=launch_threads blocks=launch_blocks ct_energy_budget_total_kernel!(
        partial, U, inverse_volume,
        Int32(nxp), Int32(nyp), Int32(nzp), Int32(nworkers),
    )
    gpu_sync()
    _ct_energy_budget_collapse!(acc, partial, nworkers, 1)
    return Float64.(Array(acc))
end

function ct_energy_budget_reset_flux!(acc)
    fill!(acc, zero(FT))
    return nothing
end

function ct_energy_budget_accumulate_flux!(
    acc, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
    dt_stage, rk_a, nxp, nyp, nzp, threads, mode::Int32,
)
    nworkers = _ct_energy_budget_worker_count(nxp, nyp, nzp)
    partial = gpu_zeros(FT, nworkers, CT_ENERGY_BUDGET_FLUX_LEN)
    launch_threads, launch_blocks = _ct_energy_budget_worker_grid(nworkers)
    @gpu_launch threads=launch_threads blocks=launch_blocks ct_energy_budget_flux_kernel!(
        partial, Fx, Fy, Fz, Fv_x, Fv_y, Fv_z,
        FT(dt_stage), FT(rk_a),
        Int32(nxp), Int32(nyp), Int32(nzp), mode, Int32(nworkers),
    )
    gpu_sync()
    _ct_energy_budget_collapse!(acc, partial, nworkers, CT_ENERGY_BUDGET_FLUX_LEN)
    return nothing
end

function ct_energy_budget_read_flux!(acc)
    gpu_sync()
    return Float64.(Array(acc))
end

# One keyed schema for file and stdout; original keys retained for readers.
function ct_energy_budget_write_record!(io, record)
    print(io, "CT_ENERGY_BUDGET")
    for (key,value) in pairs(record)
        if value isa Integer
            @printf(io, " %s=%d", String(key), value)
        else
            @printf(io, " %s=%.17e", String(key), value)
        end
    end
    println(io)
    return nothing
end

function ct_energy_budget_record_stage!(
    io, world_rank, comm, step, rk_stage, dt_stage, rk_a,
    blocks, scratch, stage_start, prediv, threads,
)
    # [1:4] fluxes, [5:14] base/start/pre/post state totals,
    # [15:16] block-boundary energy flux (physical, inter-block).
    local_values = zeros(Float64, 16)
    for (bid, b) in blocks
        s = scratch[bid]
        base = ct_energy_budget_total_sample!(
            s.base, b.Un, b.Vol, b.Nx, b.Ny, b.Nz, threads,
        )
        post = ct_energy_budget_state_sample!(
            s.state, b.U, b.Q, b.Vol, b.Nx, b.Ny, b.Nz, threads,
        )
        flux = ct_energy_budget_read_flux!(s.flux)
        start = stage_start[bid]
        before = prediv[bid]

        local_values[1] += flux[CT_ENERGY_FLUX_IDEAL]
        local_values[2] += flux[CT_ENERGY_FLUX_NONIDEAL_BEFORE]
        local_values[3] += flux[CT_ENERGY_FLUX_TOTAL]
        local_values[4] += flux[CT_ENERGY_FLUX_NONIDEAL_AFTER]
        local_values[5] += base[CT_ENERGY_STATE_TOTAL]
        local_values[6] += start[CT_ENERGY_STATE_TOTAL]
        local_values[7] += before[CT_ENERGY_STATE_TOTAL]
        local_values[8] += before[CT_ENERGY_STATE_KINETIC]
        local_values[9] += before[CT_ENERGY_STATE_MAGNETIC]
        local_values[10] += before[CT_ENERGY_STATE_INTERNAL]
        local_values[11] += post[CT_ENERGY_STATE_TOTAL]
        local_values[12] += post[CT_ENERGY_STATE_KINETIC]
        local_values[13] += post[CT_ENERGY_STATE_MAGNETIC]
        local_values[14] += post[CT_ENERGY_STATE_INTERNAL]
        # Read the boundary accumulator back to the HOST before indexing, the
        # same way `flux` is handled above.  `s.boundary` is a device array;
        # `s.boundary[slot]` on the host is scalar indexing of a GPU array, which
        # is illegal under allowscalar(false) and aborts the run.
        boundary = Float64.(Array(s.boundary))
        local_values[15] += boundary[CT_BOUNDARY_SLOT_PHYSICAL]
        local_values[16] += boundary[CT_BOUNDARY_SLOT_INTERBLOCK]
    end

    global_values = MPI.Allreduce(local_values, MPI.SUM, comm)
    if world_rank == 0
        flux = ct_energy_budget_flux_attribution(global_values)
        residual, forcing_energy_delta, actual_dU5, base_energy_delta,
            rk_carry_delta = ct_energy_budget_closure_from_packed(global_values,rk_a)
        delta_kinetic = global_values[12] - global_values[8]
        delta_magnetic = global_values[13] - global_values[9]
        delta_internal = global_values[14] - global_values[10]
        internal_plus_magnetic_residual =
            actual_dU5 - delta_kinetic - delta_magnetic - delta_internal
        record = (;step=Int(step),rk=Int(rk_stage),dt=Float64(dt_stage),
            ideal_flux_delta_pre_fofc=flux.pre_ideal,
            total_flux_delta=flux.applied_total,
            fofc_replacement_flux_delta=flux.replacement,
            actual_dU5,delta_magnetic_energy=delta_magnetic,
            delta_internal_energy=delta_internal,
            energy_flux_closure_residual=residual,internal_plus_magnetic_residual,
            forcing_energy_delta,base_energy_delta,
            boundary_physical_flux=global_values[15],
            boundary_interblock_flux=global_values[16],
            budget_schema=2,
            nonideal_flux_delta_pre_fofc=flux.pre_nonideal,
            total_flux_delta_pre_fofc=flux.pre_total,
            ideal_flux_delta_applied=flux.applied_ideal,
            nonideal_flux_delta_applied=flux.applied_nonideal,
            flux_replacement_delta=flux.replacement,rk_carry_delta,
            source_energy_delta=forcing_energy_delta,
            energy_base=global_values[5],energy_stage_start=global_values[6],
            energy_source_input=global_values[7],energy_after=global_values[11],
            # These existing boundary accumulators contain F, not F-Fv, and
            # rates, not another energy contribution to add to total_flux_delta.
            boundary_physical_inviscid_rate=global_values[15],
            boundary_interblock_highside_inviscid_rate=global_values[16])
        if io !== nothing
            ct_energy_budget_write_record!(io,record)
            flush(io)
        end
        ct_energy_budget_write_record!(stdout,record)
    end
    return global_values
end

# ═══════════════════════════════════════════════════════════════════════════════
# Per-stage CT/split-field perturbation-b audit (read-only, default OFF).
#
# Purpose: at ONE target cell of ONE target block, sample each RK stage the
# two perturbation-b representations that coexist in a background-split CT run:
#   b_flux     = Q[B] - B0_cell   (cell-centered perturbation used by the
#                                  flux/reconstruction path)
#   b_pressure = recovery of the perturbation directly from the evolved
#                staggered face flux Phi_b (Bx_face etc. store Phi_b in split
#                mode), which is exactly what _structured_raw_thermodynamics
#                feeds into the split adiabatic pressure recovery.
# Also reports U5 + its RHS closure contributions (kinetic/cell-magnetic/
# internal/pressure) and the two local signatures of a b mismatch:
#   B0.(b_flux-b_pressure)/mu0   (linear in the discrepancy)
#   magnetic deficit = |b_flux|^2/(2mu0) - |b_pressure|^2/(2mu0)
# The gate is the separate environment flag OPENCFD_CT_ENERGY_AUDIT. When
# literal off, nothing here is called, no storage is allocated and no kernel
# is launched, so the default path is bit-identical.
# ═══════════════════════════════════════════════════════════════════════════════

const CT_ENERGY_AUDIT_LEN = 16

const CT_AUDIT_U5          = 1
const CT_AUDIT_KINETIC     = 2
const CT_AUDIT_MAGNETIC    = 3   # |B_total|^2/(2mu0) from cell-centered B
const CT_AUDIT_INTERNAL    = 4   # U5 - kin - (mag), split-aware
const CT_AUDIT_PRESSURE    = 5
const CT_AUDIT_BFLUX       = 6   # 6..8
const CT_AUDIT_BPRESS      = 9   # 9..11
const CT_AUDIT_B0          = 12  # 12..14
const CT_AUDIT_B0DOT_DELTA = 15  # B0.(b_flux-b_pressure)/mu0
const CT_AUDIT_MAGDEFICIT  = 16  # |b_flux|^2/(2mu0) - |b_pressure|^2/(2mu0)

function ct_energy_audit_cell_kernel!(
    acc, U, Q,
    Bx_face, By_face, Bz_face,
    B0_cell,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    cell_i, cell_j, cell_k,
    nxp, nyp, nzp,
    background_split_active::Int32,
)
    # Single thread only. Read-only: never writes U/Q/faces/metrics.
    if blockIdx().x != Int32(1) || blockIdx().y != Int32(1) ||
       blockIdx().z != Int32(1) || threadIdx().x != Int32(1) ||
       threadIdx().y != Int32(1) || threadIdx().z != Int32(1)
        return
    end
    if cell_i < Int32(1) || cell_j < Int32(1) || cell_k < Int32(1) ||
       cell_i > nxp || cell_j > nyp || cell_k > nzp
        return
    end
    i  = cell_i + Int32(NG)
    j  = cell_j + Int32(NG)
    k  = cell_k + Int32(NG)

    @inbounds begin
        rho = U[i, j, k, 1]
        rho_inv = rho > zero(FT) ? inv(rho) : zero(FT)
        u = U[i, j, k, 2] * rho_inv
        v = U[i, j, k, 3] * rho_inv
        w = U[i, j, k, 4] * rho_inv
        kinetic = FT(0.5) * rho * (u*u + v*v + w*w)

        btotal = ct_cell_magnetic(U, Q, i, j, k)
        magnetic = FT(0.5) * INV_MU0_SI * sum(abs2, btotal)

        # b_flux: cell-centered perturbation used by reconstruction. In the
        # canonical path this cache difference is only a boundary/diagnostic
        # compatibility read; the authoritative pressure perturbation below
        # comes from the evolved face flux through R_p(phi).
        if background_split_active == Int32(1) && B0_cell !== nothing
            b_flux = SVector{3,FT}(
                btotal[1] - B0_cell[i, j, k, 1],
                btotal[2] - B0_cell[i, j, k, 2],
                btotal[3] - B0_cell[i, j, k, 3],
            )
            b0 = SVector{3,FT}(
                B0_cell[i, j, k, 1],
                B0_cell[i, j, k, 2],
                B0_cell[i, j, k, 3],
            )
        else
            b_flux = SVector{3,FT}(btotal[1], btotal[2], btotal[3])
            b0 = SVector{3,FT}(zero(FT), zero(FT), zero(FT))
        end

        # b_pressure: perturbation recovered from the evolved perturbation
        # face flux (Bx_face stores Phi_b in split mode; passing no B0 faces
        # recovers the perturbation, matching the pressure-recovery path).
        if Bx_face !== nothing
            @static if @isdefined(ct_canonical_recover_perturbation_b)
                bp = ct_canonical_recover_perturbation_b(
                    Bx_face, By_face, Bz_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    ct_cell_b_recovery, i, j, k,
                )
            else
                bp = ct_recover_cell_b_lsq2_at(
                    Bx_face, By_face, Bz_face,
                    Areai, nxi, nyi, nzi,
                    Areaj, nxj, nyj, nzj,
                    Areak, nxk, nyk, nzk,
                    i, j, k,
                )
            end
            b_pressure = SVector{3,FT}(bp[1], bp[2], bp[3])
        else
            b_pressure = b_flux
        end

        # internal / pressure (split-aware, matches _structured_raw_thermo-
        # dynamics: retains |B0|^2, B0.b and |b|^2 terms analytically).
        if background_split_active == Int32(1) && B0_cell !== nothing
            b2 = sum(abs2, b_pressure)
            b02 = sum(abs2, b0)
            b0db = b0[1]*b_pressure[1] + b0[2]*b_pressure[2] +
                   b0[3]*b_pressure[3]
            internal = U[i, j, k, 5] - kinetic -
                INV_MU0_SI * (FT(0.5)*b02 + b0db + FT(0.5)*b2)
        else
            internal = U[i, j, k, 5] - kinetic - magnetic
        end
        pressure = mhd_thermodynamic_pressure(rho, internal, γ)

        b0dot_delta, mag_deficit = ct_audit_b_mismatch(
            (b_flux[1], b_flux[2], b_flux[3]),
            (b_pressure[1], b_pressure[2], b_pressure[3]),
            (b0[1], b0[2], b0[3]),
            INV_MU0_SI,
        )

        acc[CT_AUDIT_U5]          = U[i, j, k, 5]
        acc[CT_AUDIT_KINETIC]     = kinetic
        acc[CT_AUDIT_MAGNETIC]    = magnetic
        acc[CT_AUDIT_INTERNAL]    = internal
        acc[CT_AUDIT_PRESSURE]    = pressure
        acc[CT_AUDIT_BFLUX]       = b_flux[1]
        acc[CT_AUDIT_BFLUX + 1]   = b_flux[2]
        acc[CT_AUDIT_BFLUX + 2]   = b_flux[3]
        acc[CT_AUDIT_BPRESS]      = b_pressure[1]
        acc[CT_AUDIT_BPRESS + 1]  = b_pressure[2]
        acc[CT_AUDIT_BPRESS + 2]  = b_pressure[3]
        acc[CT_AUDIT_B0]          = b0[1]
        acc[CT_AUDIT_B0 + 1]      = b0[2]
        acc[CT_AUDIT_B0 + 2]      = b0[3]
        acc[CT_AUDIT_B0DOT_DELTA] = b0dot_delta
        acc[CT_AUDIT_MAGDEFICIT]  = mag_deficit
    end
    return
end

function ct_energy_audit_cell_sample!(
    acc, b, cell, background_split_active,
)
    fill!(acc, zero(FT))
    @gpu_launch threads=(1, 1, 1) blocks=(1, 1, 1) ct_energy_audit_cell_kernel!(
        acc, b.U, b.Q,
        b.Bx_face, b.By_face, b.Bz_face,
        b.B0_cell,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        Int32(cell[1]), Int32(cell[2]), Int32(cell[3]),
        Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
        Int32(background_split_active ? 1 : 0),
    )
    gpu_sync()
    return Float64.(Array(acc))
end

function ct_energy_audit_record_stage!(
    io, world_rank, comm, step, rk_stage, dt_stage, rk_a,
    cfg, blocks, scratch,
)
    target_block = cfg.block
    cell = cfg.cell          # 1-based BLOCK-GLOBAL real-cell coordinate
    split_active = cfg.split_active
    local_vals = zeros(Float64, CT_ENERGY_AUDIT_LEN + 1)
    # The last slot is a packed single-owner count: exactly the rank that owns
    # the block-global cell contributes a sample (its full CT_ENERGY_AUDIT_LEN
    # vector), every other rank contributes all zeros. The Allreduce therefore
    # reproduces the sole owner's sample WITHOUT summing unrelated cells (the
    # owner count slot guards against accidental double-ownership).
    if haskey(blocks, target_block)
        b = blocks[target_block]
        owns, li, lj, lk = ct_audit_global_to_local(
            cell, b.ox, b.oy, b.oz, b.Nx, b.Ny, b.Nz,
        )
        if owns
            v = ct_energy_audit_cell_sample!(
                scratch, b, (li, lj, lk), split_active,
            )
            for n in 1:CT_ENERGY_AUDIT_LEN
                local_vals[n] = v[n]
            end
            local_vals[CT_ENERGY_AUDIT_LEN + 1] = 1.0
        end
    end
    global_vals = MPI.Allreduce(local_vals, MPI.SUM, comm)
    owner_count = global_vals[CT_ENERGY_AUDIT_LEN + 1]
    # Every rank throws the identical error when the single-owner invariant
    # breaks. A rank-0-only guard here would unwind rank 0 while the others
    # went on to later collectives, risking an MPI hang; throwing on all ranks
    # from the same (collective-known) value keeps the job's failure coherent.
    if owner_count == 0.0
        error(
            "CT_ENERGY_AUDIT: no rank owns block-global cell " *
            "block=$target_block cell=($(cell[1]),$(cell[2]),$(cell[3])); " *
            "nothing sampled. Check OPENCFD_CT_ENERGY_AUDIT_BLOCK/CELL.",
        )
    elseif owner_count > 1.0
        error(
            "CT_ENERGY_AUDIT: $owner_count ranks report owning block-global " *
            "cell block=$target_block cell=($(cell[1]),$(cell[2]),$(cell[3])); " *
            "the global-to-local ownership mapping is not single-valued. " *
            "Refusing to sum multiple samples.",
        )
    end
    if world_rank == 0
        @printf(
            io,
            "CT_ENERGY_AUDIT step=%d rk=%d rk_a=%.6f dt=%.6e block=%d gcell=(%d,%d,%d) U5=%.10e kinetic=%.10e cellmag=%.10e internal=%.10e pressure=%.10e b_flux=(%.6e,%.6e,%.6e) b_pressure=(%.6e,%.6e,%.6e) B0=(%.6e,%.6e,%.6e) B0dotDelta=%.6e magdeficit=%.6e\n",
            step, rk_stage, rk_a, dt_stage, target_block,
            cell[1], cell[2], cell[3],
            global_vals[CT_AUDIT_U5],
            global_vals[CT_AUDIT_KINETIC],
            global_vals[CT_AUDIT_MAGNETIC],
            global_vals[CT_AUDIT_INTERNAL],
            global_vals[CT_AUDIT_PRESSURE],
            global_vals[CT_AUDIT_BFLUX], global_vals[CT_AUDIT_BFLUX+1],
            global_vals[CT_AUDIT_BFLUX+2],
            global_vals[CT_AUDIT_BPRESS], global_vals[CT_AUDIT_BPRESS+1],
            global_vals[CT_AUDIT_BPRESS+2],
            global_vals[CT_AUDIT_B0], global_vals[CT_AUDIT_B0+1],
            global_vals[CT_AUDIT_B0+2],
            global_vals[CT_AUDIT_B0DOT_DELTA],
            global_vals[CT_AUDIT_MAGDEFICIT],
        )
        flush(io)
    end
    return global_vals
end
