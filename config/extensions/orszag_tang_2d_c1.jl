# simflow-extension-loading: purelocal
# Runtime-local C1 diagnostics; all settings come from the effective case.
using Serialization
_ot2d_debug_bool(raw::AbstractString) = lowercase(strip(raw)) in ("1", "true", "yes", "on")
_ot2d_debug_int_set(raw::AbstractString) =
    Set(parse(Int, strip(token)) for token in split(raw, ',') if !isempty(strip(token)))
const DEBUG_INITIAL_FIELD = @isdefined(ot2d_debug_initial_field) ?
    Bool(ot2d_debug_initial_field) :
    _ot2d_debug_bool(get(ENV, "OT2D_DEBUG_INITIAL_FIELD", "false"))
const DEBUG_INTERFACE_FLUX = @isdefined(ot2d_debug_interface_flux) ?
    Bool(ot2d_debug_interface_flux) :
    _ot2d_debug_bool(get(ENV, "OT2D_DEBUG_INTERFACE_FLUX", "false"))
const DEBUG_STAGE_STEPS = @isdefined(ot2d_debug_stage_steps) ?
    Set(Int.(ot2d_debug_stage_steps)) :
    _ot2d_debug_int_set(get(ENV, "OT2D_DEBUG_STAGE_STEPS", "1"))
const DEBUG_STAGE_RKS = @isdefined(ot2d_debug_stage_rks) ?
    Set(Int.(ot2d_debug_stage_rks)) :
    _ot2d_debug_int_set(get(ENV, "OT2D_DEBUG_STAGE_RKS", "1"))
const CASE_DIR=dirname(diagnostic_file)
function in_situ_ct_initial_edge_integral_process(
    blocks, world_rank, Block_Nprocs, block_comms, metric_coordinates,
)
    vector_potential(x, y, z, time) = SVector{3,Float64}(
        0.0,
        0.0,
        SQRT_MU0_SI * (cos(y) + 0.5 * cos(2.0 * x)),
    )
    for block in values(blocks)
        ct_initial_edge_line_integrals_from_vector_potential!(
            block, vector_potential;
            coordinates=get(metric_coordinates, block.id, nothing),
            junction_fallback=(
                structured_metric_mode_setting() !=
                STRUCTURED_METRIC_LOCAL_CHART
            ),
        )
    end
    return nothing
end

function _ot2d_debug_initial_field(blocks, world_rank)
    DEBUG_INITIAL_FIELD || return nothing
    world_rank == 0 || return nothing
    for (bid, block) in blocks
        nx, ny, nz = block.Nx, block.Ny, block.Nz
        q_h = Array(block.Q)
        u_h = Array(block.U)
        vol_h = Array(block.Vol)
        x_h = Array(block.x)
        y_h = Array(block.y)
        max_node = 0.0
        max_center = 0.0
        e_q = 0.0
        e_u = 0.0
        first_sample = nothing
        for kk in (NG + 1):(NG + nz), jj in (NG + 1):(NG + ny), ii in (NG + 1):(NG + nx)
            x0 = Float64(x_h[ii, jj, kk])
            y0 = Float64(y_h[ii, jj, kk])
            dx = Float64(x_h[ii + 1, jj, kk] - x_h[ii, jj, kk])
            dy = Float64(y_h[ii, jj + 1, kk] - y_h[ii, jj, kk])
            bx = Float64(q_h[ii, jj, kk, 7])
            by = Float64(q_h[ii, jj, kk, 8])
            bx_node = -Float64(SQRT_MU0_SI) * sin(y0)
            by_node = Float64(SQRT_MU0_SI) * sin(2.0 * x0)
            bx_center = -Float64(SQRT_MU0_SI) * sin(y0 + 0.5 * dy)
            by_center = Float64(SQRT_MU0_SI) * sin(2.0 * (x0 + 0.5 * dx))
            max_node = max(max_node, abs(bx - bx_node), abs(by - by_node))
            max_center = max(max_center, abs(bx - bx_center), abs(by - by_center))
            rho = Float64(u_h[ii, jj, kk, 1])
            mx = Float64(u_h[ii, jj, kk, 2])
            my = Float64(u_h[ii, jj, kk, 3])
            mz = Float64(u_h[ii, jj, kk, 4])
            pressure = Float64(q_h[ii, jj, kk, 5])
            q_energy = 0.5 * (mx^2 + my^2 + mz^2) / rho +
                       pressure / (5.0 / 3.0 - 1.0) +
                       0.5 * Float64(INV_MU0_SI) * (bx^2 + by^2)
            cell_weight = 1.0 / Float64(vol_h[ii, jj, kk])
            e_q += q_energy * cell_weight
            e_u += Float64(u_h[ii, jj, kk, 5]) * cell_weight
            if first_sample === nothing
                first_sample = (x0=x0, y0=y0, bx=bx, by=by,
                                bx_node=bx_node, by_node=by_node,
                                bx_center=bx_center, by_center=by_center)
            end
        end
        println(
            "[OT2D-INIT-DEBUG] block=$bid max_abs_B_error_node=$(max_node) " *
            "max_abs_B_error_center=$(max_center) E_Q=$(e_q) E_U=$(e_u) " *
            "sample=$(first_sample)",
        )
    end
    flush(stdout)
    return nothing
end

const _OT2D_INTERFACE_FLUX_CACHE = Dict{Tuple{Int,Int,Int},Any}()

function _ot2d_debug_interface_flux!(b, Fx, Fy, Fz, step, stage, world_rank)
    DEBUG_INTERFACE_FLUX || return nothing
    stage == 1 || return nothing
    step in (1, 2, 10, 100, 110) || return nothing
    gpu_sync()

    nx, ny, nz = b.Nx, b.Ny, b.Nz
    fy_h = Array(Fy)
    q_h = Array(b.Q)
    u_h = Array(b.U)
    # The shared POINT6 arrays carry two tangential layers.  Divergence reads
    # i/k at `STRUCTURED_FLUX_TANGENTIAL_HALO + cell_index`; the old diagnostic
    # used 2:n+1 and therefore compared a shifted strip.
    g = Int(STRUCTURED_FLUX_TANGENTIAL_HALO)
    i_range = (g + 1):(g + nx)
    k_range = (g + 1):(g + nz)
    fy_lo = sum(fy_h[ii, 1, kk, 5] for ii in i_range, kk in k_range)
    fy_hi = sum(fy_h[ii, ny + 1, kk, 5] for ii in i_range, kk in k_range)

    j_lo = NG + 1
    j_hi = ny + NG
    j_lo_ghost = NG
    j_hi_ghost = ny + NG + 1
    ii = NG + max(1, nx ÷ 2)
    kk = NG + max(1, nz ÷ 2)
    sample = (
        q_lo=(q_h[ii, j_lo, kk, 1], q_h[ii, j_lo, kk, 5],
              q_h[ii, j_lo, kk, 7], q_h[ii, j_lo, kk, 8],
              u_h[ii, j_lo, kk, 5]),
        q_lo_ghost=(q_h[ii, j_lo_ghost, kk, 1], q_h[ii, j_lo_ghost, kk, 5],
                    q_h[ii, j_lo_ghost, kk, 7], q_h[ii, j_lo_ghost, kk, 8],
                    u_h[ii, j_lo_ghost, kk, 5]),
        q_hi=(q_h[ii, j_hi, kk, 1], q_h[ii, j_hi, kk, 5],
              q_h[ii, j_hi, kk, 7], q_h[ii, j_hi, kk, 8],
              u_h[ii, j_hi, kk, 5]),
        q_hi_ghost=(q_h[ii, j_hi_ghost, kk, 1], q_h[ii, j_hi_ghost, kk, 5],
                    q_h[ii, j_hi_ghost, kk, 7], q_h[ii, j_hi_ghost, kk, 8],
                    u_h[ii, j_hi_ghost, kk, 5]),
    )
    # This hook runs once per *local block*, not once collectively.  The old
    # per-callback Allreduce combined one block with zeros (and can deadlock
    # when connected blocks live on different ranks), so its `interface_sum`
    # was not a paired-interface residual.  Cache both local planes and compare
    # only after the two connected sides are simultaneously available.
    _OT2D_INTERFACE_FLUX_CACHE[(Int(step), Int(stage), Int(b.id))] = (
        lo=copy(@view(fy_h[i_range, 1, k_range, :])),
        hi=copy(@view(fy_h[i_range, ny + 1, k_range, :])),
    )
    println(
        "[OT2D-INTERFACE-FLUX] step=$step stage=$stage rank=$world_rank " *
        "block=$(b.id) fy_lo=$fy_lo fy_hi=$fy_hi sample=$sample",
    )
    key0 = (Int(step), Int(stage), 0)
    key1 = (Int(step), Int(stage), 1)
    if haskey(_OT2D_INTERFACE_FLUX_CACHE, key0) &&
       haskey(_OT2D_INTERFACE_FLUX_CACHE, key1)
        p0 = _OT2D_INTERFACE_FLUX_CACHE[key0]
        p1 = _OT2D_INTERFACE_FLUX_CACHE[key1]
        for (label, side0, side1) in (
            ("b0_eta-_b1_eta+", p0.lo, p1.hi),
            ("b0_eta+_b1_eta-", p0.hi, p1.lo),
        )
            difference = side0 .- side1
            scale = max(
                sqrt(sum(abs2, side0)), sqrt(sum(abs2, side1)), eps(Float64),
            )
            println(
                "[OT2D-INTERFACE-PAIR] step=$step stage=$stage " *
                "rank=$world_rank pair=$label " *
                "maxabs=$(maximum(abs, difference)) " *
                "rel_l2=$(sqrt(sum(abs2, difference))/scale) " *
                "component_sum=$(vec(sum(difference; dims=(1,2))))",
            )
        end
        delete!(_OT2D_INTERFACE_FLUX_CACHE, key0)
        delete!(_OT2D_INTERFACE_FLUX_CACHE, key1)
    end
    flush(stdout)
    return nothing
end

function _ot2d_debug_stage_snapshot!(
    b, label, step, stage, world_rank;
    Fx=nothing, Fy=nothing, Fz=nothing,
)
    DEBUG_INTERFACE_FLUX || return nothing
    step in DEBUG_STAGE_STEPS || return nothing
    stage in DEBUG_STAGE_RKS || return nothing
    gpu_sync()

    payload = Dict{Symbol,Any}(
        :label => String(label),
        :step => Int(step),
        :stage => Int(stage),
        :rank => Int(world_rank),
        :block => Int(b.id),
        :dimensions => (Int(b.Nx), Int(b.Ny), Int(b.Nz)),
        :U => Array(b.U),
        :Un => Array(b.Un),
        :Q => Array(b.Q),
        :Vol => Array(b.Vol),
        :Bx_face => Array(b.Bx_face),
        :By_face => Array(b.By_face),
        :Bz_face => Array(b.Bz_face),
        :Bx_face_n => Array(b.Bx_face_n),
        :By_face_n => Array(b.By_face_n),
        :Bz_face_n => Array(b.Bz_face_n),
        :Areai => Array(b.Areai),
        :nxi => Array(b.nxi),
        :nyi => Array(b.nyi),
        :nzi => Array(b.nzi),
        :Areaj => Array(b.Areaj),
        :nxj => Array(b.nxj),
        :nyj => Array(b.nyj),
        :nzj => Array(b.nzj),
        :Areak => Array(b.Areak),
        :nxk => Array(b.nxk),
        :nyk => Array(b.nyk),
        :nzk => Array(b.nzk),
        :Ex_edge => Array(b.Ex_edge),
        :Ey_edge => Array(b.Ey_edge),
        :Ez_edge => Array(b.Ez_edge),
    )
    b.fofc_flag === nothing || (payload[:fofc_flag] = Array(b.fofc_flag))
    Fx === nothing || (payload[:Fx] = Array(Fx))
    Fy === nothing || (payload[:Fy] = Array(Fy))
    Fz === nothing || (payload[:Fz] = Array(Fz))

    output_dir = joinpath(CASE_DIR, "stage_debug")
    mkpath(output_dir)
    filename = @sprintf(
        "step%06d_rk%d_%s_block%d_rank%d.jls",
        step, stage, label, b.id, world_rank,
    )
    Simflow._observer_file!(@__MODULE__, joinpath(output_dir, filename), "w") do io
        serialize(io, payload)
    end
    return nothing
end

function _ot2d_debug_all_blocks!(blocks, label, step, stage, world_rank)
    DEBUG_INTERFACE_FLUX || return nothing
    for b in values(blocks)
        _ot2d_debug_stage_snapshot!(b, label, step, stage, world_rank)
    end
    return nothing
end

function _ot2d_debug_ghost_pair!(blocks, label, world_rank)
    DEBUG_INTERFACE_FLUX || return nothing
    world_rank == 0 || return nothing
    gpu_sync()
    haskey(blocks, 0) && haskey(blocks, 1) || return nothing
    b0 = blocks[0]
    b1 = blocks[1]
    u0 = Array(b0.U)
    u1 = Array(b1.U)
    q0 = Array(b0.Q)
    q1 = Array(b1.Q)
    i_range = (NG + 1):(NG + b0.Nx)
    k_range = (NG + 1):(NG + b0.Nz)
    j0_hi = NG + b0.Ny
    j1_lo = NG + 1
    j0_hi_ghost = j0_hi + 1
    j1_lo_ghost = NG
    for n in (1, 5)
        d_forward = maximum(abs.(
            u0[i_range, j0_hi_ghost, k_range, n] .-
            u1[i_range, j1_lo, k_range, n],
        ))
        d_reverse = maximum(abs.(
            u1[i_range, j1_lo_ghost, k_range, n] .-
            u0[i_range, j0_hi, k_range, n],
        ))
        println(
            "[OT2D-GHOST-DEBUG] label=$(label) U$(n) " *
            "b0_hi_ghost-vs-b1_lo_active=$(d_forward) " *
            "b1_lo_ghost-vs-b0_hi_active=$(d_reverse)",
        )
    end
    for n in (1, 5, 7, 8, 9)
        d_forward = maximum(abs.(
            q0[i_range, j0_hi_ghost, k_range, n] .-
            q1[i_range, j1_lo, k_range, n],
        ))
        d_reverse = maximum(abs.(
            q1[i_range, j1_lo_ghost, k_range, n] .-
            q0[i_range, j0_hi, k_range, n],
        ))
        println(
            "[OT2D-GHOST-DEBUG] label=$(label) Q$(n) " *
            "b0_hi_ghost-vs-b1_lo_active=$(d_forward) " *
            "b1_lo_ghost-vs-b0_hi_active=$(d_reverse)",
        )
    end
    flush(stdout)
    return nothing
end


function configure_case_extensions!(builder)
    DEBUG_INTERFACE_FLUX || return nothing
    ghost_labels=(:u_interblock_face_copy=>"after_first_U_copy",
        :u_interblock_full_copy=>"after_full_U_copy",:interface_filter=>"after_interface_filter",
        :filtered_u_interblock_full_copy=>"after_filtered_full_U_copy",:ct_point6_state=>"after_ct_point6_state")
    block_labels=(:rk_flux=>"post_flux",:rk_edge_emf=>"post_edge_emf",
        :rk_fofc_detect=>"post_detect",:rk_divergence=>"post_divergence",
        :rk_face_b_update=>"post_face_b_update")
    global_labels=(:rk_edge_sync=>"post_edge_sync",:rk_junction_solve=>"post_junction",
        :rk_face_barrier=>"post_face_barrier",:rk_stage_sync=>"post_stage_sync")
    observer=(ctx)->begin
        key=ctx.operation
        if ctx.scope==:ghost
            for (operation,label) in ghost_labels
                operation==key || continue
                _ot2d_debug_ghost_pair!(ctx.blocks,label,ctx.world_rank)
                _ot2d_debug_all_blocks!(ctx.blocks,label,ctx.step,ctx.stage,ctx.world_rank)
                return nothing
            end
        elseif ctx.scope==:rk
            for (operation,label) in block_labels
                operation==key || continue
                ctx.fofc_active || return nothing
                bid=ctx.block
                haskey(ctx.blocks,bid) || return nothing
                b=ctx.blocks[bid]
                if key==:rk_flux
                    _ot2d_debug_interface_flux!(b,ctx.shared_Fx,ctx.shared_Fy,ctx.shared_Fz,ctx.step,ctx.stage,ctx.world_rank)
                end
                snapshot_label=key==:rk_flux ? label : string(ctx.display_label,"_",label)
                if key in (:rk_flux,:rk_fofc_detect)
                    _ot2d_debug_stage_snapshot!(b,snapshot_label,ctx.step,ctx.stage,ctx.world_rank;
                        Fx=ctx.shared_Fx,Fy=ctx.shared_Fy,Fz=ctx.shared_Fz)
                else
                    _ot2d_debug_stage_snapshot!(b,snapshot_label,ctx.step,ctx.stage,ctx.world_rank)
                end
                return nothing
            end
            for (operation,label) in global_labels
                operation==key || continue
                _ot2d_debug_all_blocks!(ctx.blocks,string(ctx.display_label,"_",label),
                    ctx.step,ctx.stage,ctx.world_rank)
                return nothing
            end
        end
        return nothing
    end
    Simflow.register_case_extension!(builder,:operation_observe,:ot2d_c1_operations,
        observer;contract=:purelocal)
    return nothing
end

# Observe initialized fields after the base OT observer receives the committed
# state. Operation observations are registered before graph construction.
function in_situ_initial_observe(active_time::AbstractFloat,blocks,world_rank,Block_Nprocs,block_comms)
    invoke(in_situ_initial_observe,Tuple{Any,Any,Any,Any,Any},
        active_time,blocks,world_rank,Block_Nprocs,block_comms)
    Simflow._case_observer_local!(@__MODULE__, :ot2d_c1_initial_debug) do
        _ot2d_debug_initial_field(blocks,world_rank)
    end
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :configure_case_extensions!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_ct_initial_edge_integral_process, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_process, :collective)
