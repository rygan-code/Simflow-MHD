# Persistent scalar owner. These are not all accepted-state metadata: tt is
# incremented before an attempt, dt_min is a reduction workspace, and explicit
# prepare publishes current_dt before the numerical graph succeeds.
Base.@kwdef mutable struct RunControl
    # Legacy restart without time metadata computes FT(tt) * raw dt; that
    # expression can be Float64 even in a Float32 case. Keep its original type.
    activeTime::Union{Nothing,FT,Float32,Float64} = nothing
    tt::Union{Nothing,Int} = nothing
    # Legacy entry scripts may bind raw dt/Time as Float64 or Int even with
    # FT=Float32. Retain those initial values; computed intervals remain FT.
    current_dt::Union{Nothing,FT,Float32,Float64,Int} = nothing
    dt_min::Union{Nothing,FT} = nothing
    max_time_limit::Union{Nothing,FT,Float32,Float64,Int} = nothing
    bdf2_previous_dt::Union{Nothing,FT} = nothing
    bdf2_growth_limit::Union{Nothing,FT} = nothing
    forcex::Union{Nothing,FT} = nothing
    flowx::Union{Nothing,FT} = nothing
    cmf_f1_val::Union{Nothing,FT} = nothing
    deschamps_f1_val::Union{Nothing,FT} = nothing
    deschamps_flowx_val::Union{Nothing,FT} = nothing
    hit_u_mean::Union{Nothing,FT} = nothing
    hit_v_mean::Union{Nothing,FT} = nothing
    hit_w_mean::Union{Nothing,FT} = nothing
    ch_glm_current::Union{Nothing,FT} = nothing
    global_avg_count::Union{Nothing,Int} = nothing
end

const STRUCTURED_RUN_CONTROL_FIELDS = fieldnames(RunControl)
