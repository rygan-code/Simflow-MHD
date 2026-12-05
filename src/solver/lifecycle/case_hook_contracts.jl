# Declarations describe communication, not physics or successful recovery.
# Pure local hooks must not communicate, hide collectives or leave requests.
# Collective hooks retain their existing internal protocol; this declaration
# alone does not qualify failures inside that protocol.
function declare_case_hook!(runtime::Module, name::Symbol, contract::Symbol)
    contract in (:purelocal, :collective) || throw(ArgumentError("unknown hook contract $contract"))
    if !_runtime_isdefined(runtime, :CASE_HOOK_CONTRACTS)
        contracts = Dict{Symbol,Symbol}()
        Core.eval(runtime, :(const CASE_HOOK_CONTRACTS = $contracts))
    end
    contracts = _runtime_binding(runtime, :CASE_HOOK_CONTRACTS)
    contracts[name] = contract
    return nothing
end

# A collective observer is bound to its current numeric owner while called.
# Standalone diagnostic scripts borrow their explicit MPI communicator instead;
# these helpers never initialize/finalize MPI or imply a sandbox for user hooks.
const _observer_failure_domains = WeakKeyDict{Module,Dict{Any,Any}}()
const _observer_resource_registries = WeakKeyDict{Module,CaseResourceRegistry}()
const _OBSERVER_CONTEXT_KEY = :simflow_observer_context

function _with_case_observer_state!(operation, runtime::Module, run_state)
    return task_local_storage(operation, _OBSERVER_CONTEXT_KEY, (runtime, run_state))
end

function _observer_run_state(runtime::Module)
    context = get(task_local_storage(), _OBSERVER_CONTEXT_KEY, nothing)
    return context !== nothing && context[1] === runtime ? context[2] : nothing
end

function _case_observer_domain(runtime::Module; communicator=nothing)
    mpi = _runtime_binding(runtime, :MPI)
    comm = communicator === nothing ? _runtime_binding(mpi, :COMM_WORLD) : communicator
    run_state = _observer_run_state(runtime)
    if run_state !== nothing && comm == _runtime_binding(mpi, :COMM_WORLD)
        return _runtime_call(runtime, :_structured_case_domain!, run_state)
    end
    return get!(get!(() -> Dict{Any,Any}(), _observer_failure_domains, runtime), comm) do
        MPIFailureDomain(comm; adapter=MPIFailureAdapter(mpi),
            terminate_handler=(domain, envelope) -> begin
                domain.size == 1 && return nothing
                _mpi_call(mpi, :Abort, domain.communicator, 99)
            end)
    end
end

function _record_observer_failure!(runtime, domain)
    run_state = _observer_run_state(runtime)
    if run_state !== nothing && domain === run_state.case_failure_domain
        _runtime_call(runtime, :_structured_record_case_failure!, run_state, domain)
    end
    return nothing
end

function _observer_unknown!(runtime, domain, error, backtrace, context; refs=())
    run_state = _observer_run_state(runtime)
    _mark_mpi_unusable!(domain, error, backtrace; context, requests=(),
        buffer_refs=(run_state, get(_observer_resource_registries, runtime, nothing), refs),
        post_complete=false)
    _record_observer_failure!(runtime, domain)
    return nothing
end

# Host sampling failure is recoverable only when device completion is known.
# Failed sync retains its own error separately from the original sampling error.
function _observer_device_complete!(runtime, domain, context; primary=nothing, backtrace=nothing)
    device = _runtime_isdefined(runtime, :EFFECTIVE_DEVICE) ?
        _runtime_binding(runtime, :EFFECTIVE_DEVICE) :
        any(name -> _runtime_get(runtime, name, false), (:USE_CUDA, :USE_ROCM)) ? :gpu : :cpu
    device === :cpu && return nothing
    try
        _runtime_isdefined(runtime, :gpu_sync) ||
            throw(ArgumentError("observer requires device completion hook"))
        _runtime_call(runtime, :gpu_sync)
    catch error
        trace = catch_backtrace()
        if primary !== nothing
            _append_cleanup_failure!(domain.secondary_errors, :observer_device_completion, error, trace)
        end
        _observer_unknown!(runtime, domain, primary === nothing ? error : primary,
            primary === nothing ? trace : backtrace, context)
        primary === nothing && rethrow()
    end
    return nothing
end

function _case_observer_local!(operation, runtime::Module, name::Symbol;
                                block=nothing, communicator=nothing)
    # Algebra-only serial diagnostic includes remain usable without importing
    # or initializing MPI merely to establish a nonexistent peer boundary.
    _runtime_isdefined(runtime, :MPI) || return operation()
    mpi = _runtime_binding(runtime, :MPI)
    _mpi_call(mpi, :Initialized) || return operation()
    domain = _case_observer_domain(runtime; communicator)
    context = (operation=name, block=block)
    local_work = () -> begin
        result = try
            operation()
        catch error
            _observer_device_complete!(runtime, domain, context;
                primary=error, backtrace=catch_backtrace())
            rethrow()
        end
        _observer_device_complete!(runtime, domain, context)
        result
    end
    run_state = _observer_run_state(runtime)
    try
        if run_state !== nothing && domain === run_state.case_failure_domain
            return _runtime_call(runtime, :_structured_case_local!,
                local_work, run_state, name; context=(block=block,))
        end
        return _mpi_local_agreement!(local_work, domain; context, validate_boundary=false)
    catch
        _record_observer_failure!(runtime, domain)
        rethrow()
    end
end

# Guard only known communications. An exception after entering communication
# cannot be translated into a new agreement or a speculative collective close.
function _case_observer_collective!(operation, runtime::Module, name::Symbol;
                                     block=nothing, communicator=nothing, refs=())
    domain = _case_observer_domain(runtime; communicator)
    context = (operation=name, block=block)
    _require_mpi_available(domain, context)
    isempty(domain.pending) || throw(ArgumentError("observer communication has unresolved requests"))
    try
        return operation()
    catch error
        _observer_unknown!(runtime, domain, error, catch_backtrace(), context; refs)
        rethrow()
    end
end

function _observer_resource_registry(runtime::Module)
    run_state = _observer_run_state(runtime)
    if run_state !== nothing
        run_state.observer_resources === nothing &&
            (run_state.observer_resources = CaseResourceRegistry())
        return run_state.observer_resources
    end
    return get!(() -> CaseResourceRegistry(), _observer_resource_registries, runtime)
end

# Snapshot callers schedule a common global bid sequence. A single-member
# writer contains serial I/O; a larger writer is never treated as pure local.
function _case_observer_write_slot!(write, runtime::Module, name::Symbol,
                                    bid::Integer, blocks, block_comms)
    participating = haskey(blocks, bid)
    size = participating ? _case_observer_collective!(runtime, :observer_writer_domain;
        block=Int(bid), refs=(blocks, block_comms)) do
        mpi = _runtime_binding(runtime, :MPI)
        _mpi_call(mpi, :Comm_size, block_comms[bid])
    end : 0
    # All case members vote at the same local slot. Multi-member operations run
    # separately and terminate on unknown error before returning to this vote.
    if participating && size > 1
        _case_observer_collective!(write, runtime, name;
            block=Int(bid), refs=(blocks, block_comms))
    end
    _case_observer_local!(runtime, name; block=Int(bid)) do
        participating && size == 1 && write()
        nothing
    end
    return nothing
end

function _acquire_observer_io!(acquire, runtime::Module, name::Symbol, slot::Ref)
    registry = _observer_resource_registry(runtime)
    io = acquire_case_resource!(acquire, registry, name; phase=:observing,
        cleanup=handle -> begin
            handle === nothing && return nothing
            isopen(handle) && close(handle)
            slot[] === handle && (slot[] = nothing)
            nothing
        end)
    slot[] = io
    return io
end

function _cleanup_observer_resources!(runtime::Module)
    registry = get(_observer_resource_registries, runtime, nothing)
    registry === nothing || _cleanup_case_resources!(registry)
    return nothing
end

# Transient serial files have a lexical owner. A failed write still closes once;
# its independent close failure must not replace the original exception.
function _observer_file!(operation, runtime::Module, path, mode)
    errors = if _runtime_isdefined(runtime, :MPI) &&
                _mpi_call(_runtime_binding(runtime, :MPI), :Initialized)
        _case_observer_domain(runtime).secondary_errors
    else
        _observer_resource_registry(runtime).cleanup_failures
    end
    file = _runtime_call(runtime, :open, path, mode)
    result = try
        operation(file)
    catch
        _attempt_cleanup!(errors, :observer_file_close, () -> close(file)) ||
            _retain_case_resource_owner!(file)
        rethrow()
    end
    try
        close(file)
    catch
        _retain_case_resource_owner!(file)
        rethrow()
    end
    return result
end

# Read a declaration before evaluating an extension. Hook declarations inside
# a file describe later calls, and cannot establish how loading that file behaves.
function _extension_loading_contract(source::AbstractString)
    contract = :undeclared
    seen = false
    for line in eachline(IOBuffer(source))
        line = strip(replace(line, '\ufeff' => ""))
        isempty(line) && continue
        startswith(line, "#") || break
        occursin(r"^#\s*simflow-extension-loading\b", line) || continue
        matched = match(r"^#\s*simflow-extension-loading:\s*(\S+)\s*$", line)
        matched === nothing && throw(ArgumentError("malformed extension loading declaration"))
        seen && throw(ArgumentError("duplicate extension loading declaration"))
        seen = true
        contract = Symbol(only(matched.captures))
    end
    return contract
end

function _case_extension_loading_contract!(state, domain)
    read_inputs() = [(path, read(abspath(joinpath(state.project_root, path)), String))
                     for path in state.config.structured.extensions]
    domain.size == 1 && return read_inputs() # legacy single-process loading
    context = (operation=:structured_extension_loading_contract,)
    inputs = _mpi_local_agreement!(domain; context, validate_boundary=false) do
        inputs = read_inputs()
        for (path, source) in inputs
            _extension_loading_contract(source) === :purelocal || throw(ArgumentError(
                "multi-rank extension $path requires leading # simflow-extension-loading: purelocal; " *
                "top-level communication is not supported"))
        end
        inputs
    end
    expected = try
        domain.adapter.broadcast(inputs, 0, domain.communicator)
    catch error
        _mark_mpi_unusable!(domain, error, catch_backtrace(); context)
        rethrow()
    end
    _mpi_local_agreement!(domain; context, validate_boundary=false) do
        inputs == expected || throw(ArgumentError(
            "extension paths, order or content differ across case ranks"))
        nothing
    end
    return inputs
end

function _case_hook_contract!(runtime::Module, name::Symbol, domain)
    lookup = () -> begin
        _runtime_isdefined(runtime, name) || return 0
        # Keep single-process legacy hooks usable without a declaration.
        domain.size == 1 && return 1
        contracts = _runtime_get(runtime, :CASE_HOOK_CONTRACTS, Dict{Symbol,Symbol}())
        contract = get(contracts, name, :undeclared)
        contract in (:purelocal, :collective) || throw(ArgumentError(
            "multi-rank hook $name requires declare_case_hook! with :purelocal or :collective"))
        return contract === :purelocal ? 1 : 2
    end
    context = (operation=Symbol("hook_contract_", name),)
    if domain.size == 1
        return lookup() == 0 ? :absent : :purelocal
    end
    code = _mpi_local_agreement!(lookup, domain; context, validate_boundary=false)
    # Presence and communication contract must match before any hook executes.
    low, high = try
        (domain.adapter.minimum(code, domain.communicator),
         domain.adapter.maximum(code, domain.communicator))
    catch error
        _mark_mpi_unusable!(domain, error, catch_backtrace(); context)
        rethrow()
    end
    if low != high
        _mpi_local_agreement!(domain; context, validate_boundary=false) do
            throw(ArgumentError("hook $name presence or communication contract differs across case ranks"))
        end
    end
    return code == 0 ? :absent : code == 1 ? :purelocal : :collective
end
