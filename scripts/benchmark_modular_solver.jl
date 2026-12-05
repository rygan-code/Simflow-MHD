"""Benchmark modular load time, Block/RMHD workspace memory, steady-state step rate, and checkpoint latency across CPU/CUDA/ROCm and multi-rank MPI."""

using Dates, MPI, Statistics, TOML, Simflow

const REPO_ROOT = abspath(joinpath(@__DIR__, ".."))
_rtcall(rt::Module, sym::Symbol, args...; kwargs...) =
    Base.invokelatest(Base.invokelatest(getfield, rt, sym), args...; kwargs...)

function _write_json(io::IO, x, indent::Int=0)
    pad = "  "^indent
    if x === nothing
        print(io, "null")
    elseif x isa Bool
        print(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, Int64(x))
    elseif x isa AbstractFloat
        isfinite(x) ? print(io, Float64(x)) : print(io, "null")
    elseif x isa AbstractString || x isa Symbol
        s = replace(String(x), "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
        print(io, "\"", s, "\"")
    elseif x isa AbstractVector || x isa Tuple
        if isempty(x)
            print(io, "[]")
        else
            println(io, "[")
            vals = collect(x)
            for (i, item) in enumerate(vals)
                print(io, "  "^(indent + 1))
                _write_json(io, item, indent + 1)
                println(io, i < length(vals) ? "," : "")
            end
            print(io, pad, "]")
        end
    elseif x isa AbstractDict
        if isempty(x)
            print(io, "{}")
        else
            println(io, "{")
            ks = sort!(collect(keys(x)); by=string)
            for (i, k) in enumerate(ks)
                print(io, "  "^(indent + 1))
                _write_json(io, string(k), indent + 1)
                print(io, ": ")
                _write_json(io, x[k], indent + 1)
                println(io, i < length(ks) ? "," : "")
            end
            print(io, pad, "}")
        end
    else
        _write_json(io, string(x), indent)
    end
end

function _array_bytes_walk!(seen::IdDict{Any,Bool}, obj)
    obj === nothing && return 0
    if isbits(obj) && !(obj isa Tuple) && !(obj isa NamedTuple)
        return 0
    end
    if !(obj isa Tuple) && !(obj isa NamedTuple)
        haskey(seen, obj) && return 0
        seen[obj] = true
    end
    if obj isa AbstractArray
        T = eltype(obj)
        total = isbitstype(T) ? length(obj) * sizeof(T) : sizeof(obj)
        if !isbitstype(T)
            for item in obj
                total += _array_bytes_walk!(seen, item)
            end
        end
        return total
    elseif obj isa AbstractDict
        total = 0
        for v in values(obj)
            total += _array_bytes_walk!(seen, v)
        end
        return total
    elseif obj isa Tuple || obj isa NamedTuple
        total = 0
        for item in obj
            total += _array_bytes_walk!(seen, item)
        end
        return total
    elseif obj isa Module || obj isa Type || obj isa Function || obj isa AbstractString || obj isa Symbol
        return 0
    else
        total = 0
        T = typeof(obj)
        for i in 1:fieldcount(T)
            isdefined(obj, i) || continue
            total += _array_bytes_walk!(seen, getfield(obj, i))
        end
        return total
    end
end

_total_array_bytes(obj) = Base.invokelatest(_array_bytes_walk!, IdDict{Any,Bool}(), obj)

function _profile_document(name::String, backend::String, cells::Vector{Int}, work_dir::String, nranks::Int, total_steps::Int)
    common_out = Dict{String,Any}("directory" => joinpath(work_dir, "OUT_$name"), "write" => false)
    parallel_doc = nranks > 1 ? Dict{String,Any}("enabled" => true, "partitioner" => "auto", "gpu_aware" => false) :
                                Dict{String,Any}("enabled" => false)
    if name == "rmhd_3d"
        doc = case_config_document(load_case_config(joinpath(REPO_ROOT, "config", "cases", "rmhd_volume_alfven")))
        doc["name"] = name
        doc["modules"] = Dict{String,Any}("enabled" => ["relativistic_mhd"])
        doc["backend"] = Dict{String,Any}("mesh_type" => "structured", "device" => backend)
        doc["mesh"]["cells"] = cells
        doc["time"] = Dict{String,Any}("final_time" => 10.0, "max_steps" => total_steps, "output_interval" => total_steps + 100)
        doc["output"] = common_out
        doc["checkpoint"] = Dict{String,Any}("enabled" => true, "interval" => total_steps + 100, "keep" => 4,
            "directory" => joinpath(work_dir, "CHK_$name"))
        if nranks > 1
            doc["parallel"] = Dict{String,Any}("enabled" => true, "gpu_aware" => false)
            doc["structured"]["block_grid"] = [1, 1, 1]
            doc["structured"]["rank_layout"] = [[nranks, 1, 1]]
        end
        return doc
    end
    is_visc = name in ("hydro_viscous", "full_mhd_ct")
    is_mhd = name == "full_mhd_ct"
    mods = name == "hydro_only" ? ["hydro"] :
           name == "hydro_viscous" ? ["hydro", "viscous_turbulence"] :
           ["hydro", "viscous_turbulence", "electromagnetics", "resistive_mhd", "flow_control_sources", "diagnostics_monitors"]
    return Dict{String,Any}(
        "name" => name,
        "initializer" => "TGV",
        "modules" => Dict("enabled" => mods),
        "backend" => Dict("mesh_type" => "structured", "device" => backend),
        "mesh" => Dict("kind" => "cartesian", "cells" => cells,
            "lower" => [0.0, 0.0, 0.0], "upper" => [2.0pi, 2.0pi, 2.0pi],
            "boundaries" => Dict(k => "periodic" for k in ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi"))),
        "physics" => Dict("equations" => is_mhd ? "MHD" : "compressible", "gamma" => 1.4,
            "gas_constant" => 1.0, "prandtl" => 0.72, "wall_temperature" => 1.0,
            "viscous" => is_visc, "resistive" => is_mhd, "resistivity" => is_mhd ? 1e-4 : 0.0, "ct" => is_mhd),
        "numerics" => Dict("order" => 7, "riemann" => is_mhd ? "hlld" : "hllc", "cfl" => 0.3,
            "density_floor" => 1e-8, "pressure_floor" => 1e-8),
        "time" => Dict("final_time" => 10.0, "max_steps" => total_steps, "output_interval" => total_steps + 100),
        "parallel" => parallel_doc,
        "output" => common_out,
        "structured" => Dict("precision" => "float64", "ghost_width" => 4, "periodic" => [true, true, true],
            "parameters" => Dict("debug_nan" => false, "debug_sync" => false)),
    )
end

function _step_stats(step_ms::Vector{Float64}, cell_count::Int, warmup::Int)
    steady = length(step_ms) > warmup ? step_ms[(warmup + 1):end] : step_ms
    med = median(steady)
    mn, mx = minimum(steady), maximum(steady)
    return Dict{String,Any}(
        "all_steps_ms" => round.(step_ms; digits=3),
        "steady_steps_ms" => round.(steady; digits=3),
        "warmup_steps" => warmup,
        "steady_count" => length(steady),
        "median_ms" => round(med; digits=3),
        "min_ms" => round(mn; digits=3),
        "max_ms" => round(mx; digits=3),
        "relative_range_pct" => round(med > 0 ? 100.0 * (mx - mn) / med : 0.0; digits=2),
        "mcells_per_sec" => round(med > 0 ? (cell_count / (med / 1000.0)) / 1e6 : 0.0; digits=3),
    )
end

function _shared_work_dir(comm::MPI.Comm, parent::Union{Nothing,String})
    rank = MPI.Comm_rank(comm)
    dir = rank == 0 ? (parent === nothing ? mktempdir() : (mkpath(parent); mktempdir(parent))) : ""
    return MPI.bcast(dir, 0, comm)
end

function _run_profile(name::String, backend::String, cells::Vector{Int}, warmup::Int, steady::Int,
                      work_parent::Union{Nothing,String}, comm::MPI.Comm)
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)
    total_steps = warmup + steady
    work_dir = _shared_work_dir(comm, work_parent)
    try
        cfg = Simflow.validate_case_config(Simflow.case_config_from_document(
            _profile_document(name, backend, cells, work_dir, nranks, total_steps)))
        sb = Simflow.StructuredBackend()
        state = Simflow.prepare_backend_case(sb, cfg, REPO_ROOT)
        try
            MPI.Barrier(comm)
            t0 = time_ns()
            Simflow.validate_backend_case!(sb, state)
            t1 = time_ns()
            Simflow.initialize_backend_case!(sb, state)
            MPI.Barrier(comm)
            t2 = time_ns()
            validate_ms = (t1 - t0) / 1e6
            init_ms = (t2 - t1) / 1e6

            rt = state.runtime
            ncells = prod(cells)
            block_bytes = 0
            host_summary = 0
            addon_slots = Dict{String,Bool}()
            ckpt_cold_ms = nothing
            ckpt_cached_ms = Float64[]
            step_ms = Float64[]

            if name == "rmhd_3d"
                block_bytes = _total_array_bytes(state.run_state)
                host_obj = nranks > 1 ? Base.invokelatest(getfield, state.run_state, :native) :
                           (backend == "cpu" ? state.run_state : Base.invokelatest(getfield, state.run_state, :host))
                host_summary = Base.invokelatest(Base.summarysize, host_obj)
                MPI.Barrier(comm)
                tc0 = time_ns()
                Simflow.write_rmhd_backend_checkpoint!(state)
                MPI.Barrier(comm)
                ckpt_cold_ms = round((time_ns() - tc0) / 1e6; digits=3)
                advance_sym = nranks > 1 ? :advance_rmhd_configured_partition! :
                              backend == "cuda" ? :advance_rmhd_cuda_configured! :
                              backend == "rocm" ? :advance_rmhd_rocm_configured! :
                              :advance_rmhd_configured_state!
                ckpt_start = max(warmup + 1, total_steps - min(3, steady) + 1)
                prev_ns = Ref(time_ns())
                after_cb = host_or_run -> begin
                    MPI.Barrier(comm)
                    now_ns = time_ns()
                    push!(step_ms, (now_ns - prev_ns[]) / 1e6)
                    if host_or_run.steps >= ckpt_start
                        tc = time_ns()
                        Simflow.write_rmhd_backend_checkpoint!(state)
                        MPI.Barrier(comm)
                        push!(ckpt_cached_ms, round((time_ns() - tc) / 1e6; digits=3))
                    end
                    MPI.Barrier(comm)
                    prev_ns[] = time_ns()
                    nothing
                end
                if nranks > 1
                    _rtcall(rt, advance_sym, state.run_state, state.config; after_accept=after_cb)
                else
                    _rtcall(rt, advance_sym, state.run_state, state.config; after_accept=after_cb)
                end
            else
                blocks = collect(values(state.run_state.blocks))
                block_bytes = sum(_total_array_bytes, blocks)
                host_summary = backend == "cpu" ? Base.summarysize(state.run_state) : 0
                blk = first(blocks)
                for slot in (:electromagnetics, :implicit_solver, :flow_control, :diagnostics)
                    addon_slots[String(slot)] = Base.invokelatest(getfield, blk, slot) !== nothing
                end
                run_state = state.run_state
                _rtcall(rt, :gpu_sync)
                Simflow._communicators_in_use!(run_state.communicator_resources)
                try
                    for _ in 1:total_steps
                        MPI.Barrier(comm)
                        ts0 = time_ns()
                        run_state.tt += 1
                        st = Base.invokelatest(run_state.run_structured_explicit_taskgraph_step!,
                            run_state.tt, run_state.activeTime)
                        run_state.current_dt = st[:current_dt]
                        _rtcall(rt, :run_structured_explicit_resistive_tail!, run_state)
                        _rtcall(rt, :complete_structured_physical_step!, run_state)
                        _rtcall(rt, :gpu_sync)
                        MPI.Barrier(comm)
                        push!(step_ms, (time_ns() - ts0) / 1e6)
                    end
                finally
                    Simflow._communicators_completed!(run_state.communicator_resources)
                end
            end

            total_array_bytes = MPI.Allreduce(Int64(block_bytes), MPI.SUM, comm)
            total_host_bytes = MPI.Allreduce(Int64(host_summary), MPI.SUM, comm)
            result = Dict{String,Any}(
                "profile" => name,
                "modules" => String.(cfg.modules),
                "cells" => cells,
                "ranks" => nranks,
                "validate_compile_ms" => round(validate_ms; digits=3),
                "initialize_ms" => round(init_ms; digits=3),
                "total_setup_ms" => round(validate_ms + init_ms; digits=3),
                "workspace_array_mib" => round(block_bytes / (1024^2); digits=3),
                "total_workspace_array_mib" => round(total_array_bytes / (1024^2); digits=3),
                "host_summary_mib" => round(host_summary / (1024^2); digits=3),
                "total_host_summary_mib" => round(total_host_bytes / (1024^2); digits=3),
                "addon_slots" => addon_slots,
                "step_timing" => _step_stats(step_ms, ncells, warmup),
            )
            if name == "rmhd_3d"
                result["checkpoint_ms"] = Dict{String,Any}(
                    "cold_step0_ms" => ckpt_cold_ms,
                    "cached_steps_ms" => ckpt_cached_ms,
                    "cached_median_ms" => isempty(ckpt_cached_ms) ? nothing : round(median(ckpt_cached_ms); digits=3),
                )
            end
            return result
        finally
            Simflow.finalize_backend_case!(sb, state)
        end
    finally
        MPI.Barrier(comm)
        rank == 0 && isdir(work_dir) && rm(work_dir; recursive=true, force=true)
        MPI.Barrier(comm)
    end
end

function _parse_cli(args::Vector{String})
    out_path = ""
    cells = nothing
    warmup = 2
    steady = 5
    profiles = ["hydro_only", "hydro_viscous", "full_mhd_ct", "rmhd_3d"]
    work_parent = nothing
    i = 1
    while i <= length(args)
        flag = args[i]
        i += 1
        i <= length(args) || error("missing value for $flag")
        val = args[i]
        if flag == "--backend-out"
            out_path = val
        elseif flag == "--cells"
            n = parse(Int, val)
            cells = [n, n, n]
        elseif flag == "--grid"
            parts = parse.(Int, split(val, ','))
            length(parts) == 3 || error("--grid requires Nx,Ny,Nz")
            cells = collect(parts)
        elseif flag == "--warmup"
            warmup = parse(Int, val)
        elseif flag == "--steady"
            steady = parse(Int, val)
        elseif flag == "--profiles"
            profiles = String.(strip.(split(val, ',')))
        elseif flag == "--work-parent"
            work_parent = val
        else
            error("unknown option: $flag")
        end
        i += 1
    end
    isempty(out_path) && error("usage: benchmark_modular_solver.jl --backend-out <out.json> [--cells N | --grid Nx,Ny,Nz] [--warmup K] [--steady S] [--profiles p1,p2] [--work-parent dir]")
    return (; out_path, cells, warmup, steady, profiles, work_parent)
end

function _run_backend_benchmark_loaded(opts, backend::String)
    owns_mpi = !MPI.Initialized()
    owns_mpi && MPI.Init()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)
    try
        bound_device = "cpu"
        if backend in ("cuda", "rocm")
            if nranks > 1
                bound_device = String(Base.invokelatest(Simflow.bind_mpi_device!, Symbol(backend), Main))
            elseif backend == "cuda"
                bound_device = String(Core.eval(Main, :(string(CUDA.uuid(CUDA.device())))))
            else
                bound_device = String(Core.eval(Main, :(Simflow._rocm_physical_device_id(AMDGPU, AMDGPU.device()))))
            end
        end
        gathered_devices = Simflow._mpi_gather_objects(MPI, bound_device, comm; root=0)
        cells = opts.cells === nothing ? (backend in ("cuda", "rocm") ? [64, 64, 64] : [32, 32, 32]) : opts.cells
        results = [_run_profile(name, backend, cells, opts.warmup, opts.steady, opts.work_parent, comm) for name in opts.profiles]
        if rank == 0
            doc = Dict{String,Any}(
                "schema_version" => 1,
                "generated_at" => string(Dates.now()),
                "backend" => backend,
                "ranks" => nranks,
                "bound_devices" => String.(gathered_devices),
                "unique_bound_devices" => length(unique(String.(gathered_devices))),
                "julia_version" => string(VERSION),
                "cuda_memory_pool" => get(ENV, "JULIA_CUDA_MEMORY_POOL", "default"),
                "grid" => cells,
                "warmup_steps" => opts.warmup,
                "steady_steps" => opts.steady,
                "profiles" => results,
            )
            mkpath(dirname(abspath(opts.out_path)))
            open(opts.out_path, "w") do io
                _write_json(io, doc)
                println(io)
            end
            println("BENCHMARK_COMPLETE backend=$backend ranks=$nranks grid=$(join(cells, 'x')) output=$(abspath(opts.out_path))")
        end
    finally
        owns_mpi && !MPI.Finalized() && MPI.Finalize()
    end
end

function run_backend_benchmark(opts)
    backend = lowercase(get(ENV, "OPENCFD_DEVICE", "cpu"))
    if backend == "rocm"
        Simflow.activate_requested_device!(:rocm; target=Main)
        Core.eval(Main, :(let w = AMDGPU.fill(3.0, 4); @assert Array(w) == fill(3.0, 4); AMDGPU.unsafe_free!(w); end))
    elseif backend == "cuda"
        Simflow.activate_requested_device!(:cuda; target=Main)
    end
    return Base.invokelatest(_run_backend_benchmark_loaded, opts, backend)
end

run_backend_benchmark(_parse_cli(collect(ARGS)))
