# unstructured_rk3_solver.jl — Main time-stepping loop for unstructured FVM
# Part of the second-order unstructured FVM branch
#
# Shared infrastructure (must be included BEFORE this file):
#   gpu_backend.jl, case-module physics constants, boundary_types.jl, euler_flux.jl / mhd_flux.jl,
#   unstructured_mesh.jl, unstructured_reconstruction.jl, unstructured_divergence.jl,
#   unstructured_boundary.jl, unstructured_io.jl, unstructured_gradients.jl
#
# Implements RK3 explicit time stepping for Euler equations
# on unstructured grids.

using StaticArrays

if !@isdefined(resistive)
    const resistive = false
end
if !@isdefined(η_mhd)
    const η_mhd = zero(FT)
end
if !@isdefined(cr_glm)
    const cr_glm = FT(0.18)
end

# ═════════════════════════════════════════════════════════════
# Initialization kernel — Sod shock tube
# ═════════════════════════════════════════════════════════════

function init_sod_unstruct_kernel!(Q, cell_cx, ncell_tot::Int)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if c > ncell_tot
        return
    end
    @inbounds xc = cell_cx[c]
    if xc < FT(0.5)
        ρ = one(FT); u = zero(FT); p = one(FT)
    else
        ρ = FT(0.125); u = zero(FT); p = FT(0.1)
    end
    @inbounds Q[c, 1] = ρ
    @inbounds Q[c, 2] = u
    @inbounds Q[c, 3] = zero(FT)
    @inbounds Q[c, 4] = zero(FT)
    @inbounds Q[c, 5] = p
    @inbounds Q[c, 6] = p / (ρ * Rg)
    return
end

# ═════════════════════════════════════════════════════════════
# Initialization kernel — TGV (Taylor-Green Vortex)
# ═════════════════════════════════════════════════════════════

function init_tgv_unstruct_kernel!(Q, cell_cx, cell_cy, cell_cz, ncell_tot::Int)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if c > ncell_tot
        return
    end
    @inbounds x = cell_cx[c]
    @inbounds y = cell_cy[c]
    @inbounds z = cell_cz[c]

    ρ0 = one(FT)
    V0 = FT(0.1)
    p0 = FT(1.0) / γ  # Ma = 0.1 → p0 = ρ0 c² / γ = 1/γ for c=1

    u =  V0 * sin(x) * cos(y) * cos(z)
    v = -V0 * cos(x) * sin(y) * cos(z)
    w = zero(FT)
    p = p0 + ρ0 * V0^2 / FT(16.0) * (cos(2*x) + cos(2*y)) * (cos(2*z) + FT(2.0))

    @inbounds Q[c, 1] = ρ0
    @inbounds Q[c, 2] = u
    @inbounds Q[c, 3] = v
    @inbounds Q[c, 4] = w
    @inbounds Q[c, 5] = p
    @inbounds Q[c, 6] = p / (ρ0 * Rg)
    return
end

function init_brio_wu_unstruct_kernel!(Q, cell_cx, ncell_tot::Int)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell_tot && return
    @inbounds x = cell_cx[cell]
    if x < FT(0.5)
        density = one(FT)
        pressure = one(FT)
        magnetic_y = SQRT_MU0_SI
    else
        density = FT(0.125)
        pressure = FT(0.1)
        magnetic_y = -SQRT_MU0_SI
    end
    @inbounds begin
        Q[cell,1] = density
        Q[cell,2] = zero(FT)
        Q[cell,3] = zero(FT)
        Q[cell,4] = zero(FT)
        Q[cell,5] = pressure
        Q[cell,6] = pressure/(density*Rg)
        Q[cell,7] = FT(0.75) * SQRT_MU0_SI
        Q[cell,8] = magnetic_y
        Q[cell,9] = zero(FT)
        Q[cell,10] = zero(FT)
    end
    return
end

# ═════════════════════════════════════════════════════════════
# Initialize wrapper
# ═════════════════════════════════════════════════════════════

function initialize_unstruct!(block::UnstructBlock, test_case_::String; initialization=nothing)
    if initialization !== nothing
        Simflow.initialize_unstructured_cells!(@__MODULE__,block,test_case_,initialization)
    else
        _initialize_unstructured_primitives!(block,test_case_)
    end
    unstruct_prim2c!(block)
    return nothing
end

function _initialize_unstructured_primitives!(block::UnstructBlock, test_case_::String)
    nb = cld(block.ncell_tot, block.nthreads_cell)
    if test_case_ == "BrioWu"
        @static if equation_type == :MHD
            @gpu_launch threads=block.nthreads_cell blocks=nb init_brio_wu_unstruct_kernel!(
                block.Q, block.cell_cx, block.ncell_tot)
        else
            error("BrioWu initialization requires equation_type=:MHD")
        end
    elseif test_case_ == "Sod"
        @gpu_launch threads=block.nthreads_cell blocks=nb init_sod_unstruct_kernel!(
            block.Q, block.cell_cx, block.ncell_tot)
    elseif test_case_ == "TGV"
        @gpu_launch threads=block.nthreads_cell blocks=nb init_tgv_unstruct_kernel!(
            block.Q, block.cell_cx, block.cell_cy, block.cell_cz, block.ncell_tot)
    else
        error("Unknown test case: $test_case_")
    end
    return
end

# ═════════════════════════════════════════════════════════════
# NaN check kernel
# ═════════════════════════════════════════════════════════════

function check_nan_kernel!(flag, Q, ncell::Int)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if c > ncell
        return
    end
    @inbounds for n in 1:Nprim
        if !isfinite(Q[c, n])
            @inbounds flag[1] = Int32(1)
            return
        end
    end
    return
end

function check_nan_unstruct(block::UnstructBlock)
    block.ncell <= 0 && return false
    flag = block.positivity_count
    fill!(flag, Int32(0))
    nb = cld(block.ncell, block.nthreads_cell)
    @gpu_launch threads=block.nthreads_cell blocks=nb check_nan_kernel!(
        flag, block.Q, block.ncell)
    return Array(flag)[1] != Int32(0)
end

# ═════════════════════════════════════════════════════════════
# RK3 coefficients (same as structured solver)
# ═════════════════════════════════════════════════════════════
const UNSTRUCT_RK_A = (FT(1.0), FT(0.25), FT(2.0/3.0))

include(joinpath(@__DIR__, "..", "resources", "unstructured_stage_context.jl"))
include(joinpath(@__DIR__, "..", "..", "numerics", "operators", "unstructured_stage_operators.jl"))

# === Initialization and complete numerical step ===

"""
    initialize_unstructured_solver!(block, test_case; comm_cart, gpu_aware, initialize_state)

Initialize the supplied block in place, including boundary/halo and CT startup.
`initialize_state=false` skips only the named primitive initializer; boundary,
halo and CT reconstruction still run, as in the legacy whole-run wrapper.
This function owns no clock, output cadence or persistent lifecycle state.
"""
function initialize_unstructured_solver!(block::UnstructBlock, test_case_::String;
                                        comm_cart=nothing, gpu_aware::Bool=false,
                                        initialize_state::Bool=true, initialization=nothing)
    if initialize_state
        initialize_unstruct!(block, test_case_; initialization)
    end
    if comm_cart !== nothing && isdefined(@__MODULE__, :_halo_failure_domain) &&
       isdefined(@__MODULE__, :_mpi_local_agreement!)
        _mpi_local_agreement!(() -> validate_unstruct_boundary_support(block),
            _halo_failure_domain(comm_cart);
            context=(operation=:unstructured_boundary_support,),
            validate_boundary=false)
    else
        validate_unstruct_boundary_support(block)
    end

    # Initial ghost fill and CT bootstrap have no RK stage/clock.
    _fill_unstructured_ghost!(block, comm_cart, gpu_aware)
    _initialize_unstructured_ct_bootstrap!(block, comm_cart, gpu_aware)

    return nothing
end

"""
    advance_unstructured_step!(block, remaining_time, CFL, order, splitMethodID; step, comm_cart, gpu_aware)

Apply one complete SSP-RK3 step and the two GLM source halves in place.
`remaining_time` is a positive physical time interval used to cap the CFL step;
`step` is the caller's cumulative step number for failure context. Return the
actual `(dt, ch_glm)` after all numerical stages. The caller commits its clock
and performs diagnostics/output. Failure does not roll back the block arrays.
"""
function advance_unstructured_step!(block::UnstructBlock, remaining_time::FT,
                                   CFL_::FT, order::Int, splitMethodID_::Int32;
                                   step::Int=1, comm_cart=nothing, gpu_aware::Bool=false)
    remaining_time > zero(FT) || throw(ArgumentError("remaining_time must be positive"))
    CFL_ > zero(FT) || throw(ArgumentError("CFL must be positive"))
    order in (1, 2) || throw(ArgumentError(
        "unstructured reconstruction order must be 1 or 2",
    ))
    splitMethodID_ in (Int32(0), Int32(1)) || throw(ArgumentError(
        "unstructured splitMethodID must be 0 (Rusanov) or 1 (HLLC)",
    ))
    step > 0 || throw(ArgumentError("step must be positive"))
    @static if equation_type == :MHD
        if resistive && !(isfinite(η_mhd) && η_mhd > zero(FT))
            throw(ArgumentError(
                "unstructured resistive MHD requires finite η_mhd > 0"))
        end
        splitMethodID_ == Int32(0) || throw(ArgumentError(
            "unstructured GLM-MHD currently supports Rusanov flux only"))
    end

    multi_rank = comm_cart !== nothing && MPI.Comm_size(comm_cart) > 1
    ranges = unstructured_entity_ranges(block)
    fields = unstructured_field_borrows(block)
    local dt::FT = zero(FT)
    local ch_glm::FT = zero(FT)
    for KRK in 1:3
        rk_a = UNSTRUCT_RK_A[KRK]

        if KRK == 1
            # Compute dt
            @static if equation_type == :MHD && !ct_mode
                local_ch = unstruct_compute_ch!(block)
                if multi_rank
                    bad_ch = MPI.Allreduce(Int32(!isfinite(local_ch)), MPI.MAX, comm_cart)
                    bad_ch == 0 || error(
                        "Non-finite unstructured GLM wave speed ch_glm detected at step $step",
                    )
                    ch_glm = MPI.Allreduce(local_ch, MPI.MAX, comm_cart)
                else
                    isfinite(local_ch) || error(
                        "Non-finite unstructured GLM wave speed ch_glm=$local_ch at step $step",
                    )
                    ch_glm = local_ch
                end
            end
            local_dt = unstruct_compute_dt!(block, CFL_, ch_glm)
            if multi_rank
                bad_dt = MPI.Allreduce(
                    Int32(!(isfinite(local_dt) && local_dt > zero(FT))),
                    MPI.MAX, comm_cart,
                )
                bad_dt == 0 || error(
                    "Non-finite or non-positive unstructured dt detected at step $step",
                )
                dt = MPI.Allreduce(local_dt, MPI.MIN, comm_cart)
            else
                dt = local_dt
            end
            if !isfinite(dt) || dt <= zero(FT)
                error("Invalid unstructured dt=$dt at step $step")
            end
            dt = min(dt, remaining_time)

            # Exact GLM source solve, symmetrically split around SSP-RK3.
            apply_unstructured_glm_half_source!(block, dt, ch_glm)

            # SSP-RK3 uses the post-source state as its time-level backup.
            seed_unstructured_rk_state!(block)
        end

        # Borrow the seeded block and this stage's already selected parameters.
        context = UnstructuredStageContext(
            block, step, KRK, dt, rk_a, ch_glm,
            order, splitMethodID_, comm_cart, gpu_aware, ranges, fields,
        )

        # Stage identity accompanies actual batches; standalone calls keep the
        # original no-owner path. This adds no numerical or transport work.
        let stage_context = context
            operation=() -> begin
                fill_unstructured_stage_ghost!(stage_context)
                prepare_unstructured_stage_reconstruction!(stage_context)
                compute_unstructured_stage_transport!(stage_context)
                apply_unstructured_stage_ct_recovery!(stage_context)
                apply_unstructured_stage_divergence_rk_recovery!(stage_context)
            end
            scope=@isdefined(Simflow) ? Simflow.current_transport_scope() : nothing
            if scope===nothing
                operation()
            else
                Simflow.with_transport_scope!(operation,scope.ledger;
                    epoch=(:unstructured_stage,step,KRK),consumer_stream=:default)
            end
        end
    end
    apply_unstructured_glm_half_source!(block, dt, ch_glm)
    return (dt=dt, ch_glm=ch_glm)
end

include(joinpath(@__DIR__, "..", "resources", "unstructured_run_state.jl"))

# ═════════════════════════════════════════════════════════════
# Main time-stepping function
# ═════════════════════════════════════════════════════════════

"""
    unstruct_time_step(block, test_case, Time, maxStep, CFL, step_plt, out_dir, order, splitMethodID)

Run RK3 explicit time stepping on an UnstructBlock.
- order: 1 (first-order upwind) or 2 (second-order MUSCL)
- splitMethodID: 0=Rusanov, 1=HLLC
"""
function unstruct_time_step(block::UnstructBlock, test_case_::String,
                             Time::FT, maxStep::Int, CFL_::FT,
                             step_plt::Int, out_dir::String,
                             order::Int, splitMethodID_::Int32;
                             comm_cart=nothing, gpu_aware::Bool=false,
                             initialize_state::Bool=true,
                             write_output::Bool=true)
    Time >= zero(FT) || throw(ArgumentError("Time must be non-negative"))
    maxStep >= 0 || throw(ArgumentError("maxStep must be non-negative"))
    CFL_ > zero(FT) || throw(ArgumentError("CFL must be positive"))
    order in (1, 2) || throw(ArgumentError(
        "unstructured reconstruction order must be 1 or 2",
    ))
    splitMethodID_ in (Int32(0), Int32(1)) || throw(ArgumentError(
        "unstructured splitMethodID must be 0 (Rusanov) or 1 (HLLC)",
    ))
    step_plt > 0 || throw(ArgumentError("step_plt must be positive"))
    @static if equation_type == :MHD
        if resistive && !(isfinite(η_mhd) && η_mhd > zero(FT))
            throw(ArgumentError(
                "unstructured resistive MHD requires finite η_mhd > 0"))
        end
        splitMethodID_ == Int32(0) || throw(ArgumentError(
            "unstructured GLM-MHD currently supports Rusanov flux only"))
    end

    run_state=UnstructuredRunState(block,Time,maxStep,CFL_,order,splitMethodID_;
        comm_cart=comm_cart,gpu_aware=gpu_aware)
    mpi_multi = comm_cart !== nothing && MPI.Comm_size(comm_cart) > 1
    mpi_rank = mpi_multi ? MPI.Comm_rank(comm_cart) : 0
    rank_out_dir = mpi_multi ?
        joinpath(out_dir, "rank-$(lpad(mpi_rank, 4, '0'))") : out_dir
    function _unstruct_collective_io!(fn, context::AbstractString)
        io_err = try
            fn()
            nothing
        catch err
            err
        end
        if mpi_multi
            failed = MPI.Allreduce(io_err === nothing ? 0 : 1, MPI.SUM, comm_cart)
            if failed != 0
                io_err !== nothing ? throw(io_err) : error(
                    "$context ($failed rank(s) failed)",
                )
            end
        elseif io_err !== nothing
            throw(io_err)
        end
        return nothing
    end
    # ── Initialize ──
    write_output && _unstruct_collective_io!(
        () -> mkpath(rank_out_dir),
        "Unstructured output directory setup failed",
    )
    if initialize_state
        @info "Initializing unstructured solver: test_case=$test_case_, order=$order"
    end
    initialize_unstructured_solver!(run_state, test_case_;initialize_state=initialize_state)

    @info "Starting unstructured time loop: Time=$Time, maxStep=$maxStep, CFL=$CFL_"
    @info "  ncell=$(block.ncell), nface=$(block.nface), nghost=$(block.nghost)"

    result=advance_unstructured_solver!(run_state;after_step=state -> begin
        tt=state.accepted_steps
        activeTime=state.accepted_time
        # Output & diagnostics
        if tt % step_plt == 0 || tt == 1
            has_nan = check_nan_unstruct(block)
            any_nan = (mpi_multi ? MPI.Allreduce(Int(has_nan), MPI.SUM, comm_cart) : Int(has_nan)) > 0
            if any_nan
                error("NaN detected in unstructured state at step $tt")
            end
            # Compute mass/momentum/energy for monitoring
            Q_h = Array(block.Q)
            ρ_avg = sum(Q_h[1:block.ncell, 1]) / block.ncell
            p_avg = sum(Q_h[1:block.ncell, 5]) / block.ncell
            @info "Step $tt: t=$(round(activeTime, digits=6)), ρ_avg=$(round(ρ_avg, digits=6)), p_avg=$(round(p_avg, digits=6))"

            # Write VTK
            if write_output
                _unstruct_collective_io!(
                    () -> write_vtu(block, joinpath(rank_out_dir, "plt-$(tt).vtu"), tt),
                    "Unstructured VTU output failed at step $tt",
                )
            end
        end
    end)

    tt=run_state.accepted_steps
    activeTime=run_state.accepted_time
    # Final output
    final_nan = check_nan_unstruct(block)
    any_final_nan = (mpi_multi ? MPI.Allreduce(Int(final_nan), MPI.SUM, comm_cart) : Int(final_nan)) > 0
    any_final_nan && error(
        "NaN detected in final unstructured state at step $tt",
    )
    if write_output
        _unstruct_collective_io!(
            () -> write_vtu(block, joinpath(rank_out_dir, "plt-final.vtu"), tt),
            "Unstructured final VTU output failed at step $tt",
        )
    end
    @info "Unstructured solver finished: $tt steps, t=$activeTime"
    return result
end
