# Derived planning data for one resistive interval, not a persistent owner.
# Vectors are shallow read-only plan inputs borrowed by the existing step state.
# Keep raw physical inputs: their FT conversion belongs to the original driver
# publication window, after graph preparation when split overrides are supplied.
struct ResistiveStagePlan{ActiveTime,PhysicalDt,SplitHalf}
    active_time_input::ActiveTime
    physical_dt_input::PhysicalDt
    step_dt::FT
    start_time::FT
    split_half::SplitHalf
    kind::Symbol
    stage_count::Int
    explicit_dt::FT
    coefficients::Union{Nothing,RKL2ScheduleCoefficients}
end

"""Resolve the original split interval/start, without publishing physical time."""
function structured_resistive_interval(
    active_time, current_dt; split_dt=nothing, split_start_time=nothing,
)
    step_dt = split_dt === nothing ?
        (ct_resistive_strang_active ?
         FT(0.5) * FT(current_dt) : FT(current_dt)) : FT(split_dt)
    start_time = split_start_time === nothing ?
        (ct_resistive_strang_active ?
         FT(active_time) + step_dt : FT(active_time)) : FT(split_start_time)
    return (; step_dt, start_time)
end

function estimate_resistive_explicit_dt!(mesh)
    explicit_dt_local = FT(Inf)
    for (_, b) in mesh.blocks
        b.Bx_face === nothing && continue
        fill!(b.LTS_dt, zero(FT))
        nb_dt = (
            cld(b.Nx, nthreads[1]),
            cld(b.Ny, nthreads[2]),
            cld(b.Nz, nthreads[3]),
        )
        @gpu_launch threads=nthreads blocks=nb_dt ct_resistive_explicit_dt_kernel!(
            b.LTS_dt, b.Vol, b.Areai, b.Areaj, b.Areak,
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz),
        )
        interior_dt = @view(b.LTS_dt[NG+1:NG+b.Nx, NG+1:NG+b.Ny, NG+1:NG+b.Nz])
        block_dt = FT(mapreduce(
            value -> ifelse(isfinite(value) && value > zero(FT), value, FT(NaN)),
            (a, c) -> ifelse(isnan(a) || isnan(c), FT(NaN), ifelse(a < c, a, c)),
            interior_dt; init=FT(Inf),
        ))
        explicit_dt_local = (isnan(explicit_dt_local) || isnan(block_dt)) ?
            FT(NaN) : min(explicit_dt_local, block_dt)
    end
    any_invalid = MPI.Allreduce(
        (isnan(explicit_dt_local) || explicit_dt_local <= zero(FT)) ? Int32(1) : Int32(0),
        MPI.MAX, MPI.COMM_WORLD,
    ) != Int32(0)
    any_invalid && error("Invalid or non-finite resistive explicit dt in estimate_resistive_explicit_dt!")
    global_dt = MPI.Allreduce(explicit_dt_local, MPI.MIN, MPI.COMM_WORLD)
    return ct_resistive_rkl2_active ? ct_rkl2_safety * global_dt : global_dt
end

function plan_structured_resistive_stages(
    mesh, step_dt::FT, start_time::FT, step::Integer;
    split_half::Integer=2, active_time=nothing, physical_dt=nothing,
)
    explicit_resistive_dt = estimate_resistive_explicit_dt!(mesh)
    isfinite(step_dt) && step_dt > zero(FT) || throw(ArgumentError("resistive step dt must be positive and finite"))
    !isnan(explicit_resistive_dt) && explicit_resistive_dt > zero(FT) || throw(ArgumentError("resistive explicit dt must be positive and finite"))
    if ct_resistive_rkl2_active
        stage_count = ct_rkl2_stage_count(
            step_dt, explicit_resistive_dt;
            max_stages=ct_rkl2_max_stages,
        )
        if mesh.world_rank == 0 && (step <= 2 || stage_count > 2)
            @printf(
                "CT_RKL2 taskgraph step=%d stages=%d dt=%.8e explicit_dt=%.8e\n",
                step, stage_count, step_dt, explicit_resistive_dt,
            )
        end
        return ResistiveStagePlan(
            active_time, physical_dt, step_dt, start_time, split_half,
            :rkl2, stage_count, explicit_resistive_dt,
            ct_rkl2_coefficients(stage_count, FT),
        )
    else
        return ResistiveStagePlan(
            active_time, physical_dt, step_dt, start_time, split_half,
            :none, 1, explicit_resistive_dt, nothing,
        )
    end
end

# Preserve the existing branch-specific presence and array identities. This
# is still the sole mutable stage cursor; no plan is stored in run control.
function resistive_step_state(plan::ResistiveStagePlan)
    if plan.kind === :rkl2
        return ResistiveStepState(
            :kind => :rkl2,
            :stage_count => plan.stage_count,
            :coefficients => plan.coefficients,
            :step_dt => plan.step_dt,
            :start_time => plan.start_time,
            :split_half => plan.split_half,
        )
    else
        return ResistiveStepState(
            :kind => :none,
            :stage_count => 1,
            :step_dt => plan.step_dt,
            :start_time => plan.start_time,
            :split_half => plan.split_half,
        )
    end
end
