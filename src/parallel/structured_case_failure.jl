# Only declared local segments and completed block exchanges reach these case
# boundaries. Never wrap an entire initialization, RK stage or arbitrary hook.
function _structured_case_domain!(run_state)
    run_state.case_failure_domain === nothing &&
        (run_state.case_failure_domain = _halo_failure_domain(MPI.COMM_WORLD))
    return run_state.case_failure_domain
end

function _structured_record_case_failure!(run_state, domain)
    run_state.case_failure === nothing && (run_state.case_failure = domain.failure)
    if domain.status === :failed && isempty(domain.pending) &&
       run_state.communicator_resources !== nothing &&
       !run_state.communicator_resources.closed
        # This is a case-wide, no-pending-request failure boundary, not a local
        # initializer return. All members have stopped before the next consumer.
        Simflow._communicators_completed!(run_state.communicator_resources)
    end
    return nothing
end

function _structured_require_case_available!(domain, context)
    Simflow._require_mpi_available(domain, context)
    isempty(domain.pending) || throw(ArgumentError(
        "structured case boundary requires no unresolved requests"))
    return nothing
end

function _structured_case_local!(operation, run_state, name::Symbol; context=(;))
    domain = _structured_case_domain!(run_state)
    _structured_require_case_available!(domain, merge((operation=name,), context))
    try
        if domain.size == 1
            return operation()
        end
        return _mpi_local_agreement!(operation, domain;
            context=merge((operation=name,), context), validate_boundary=false)
    catch error
        if domain.size == 1 && domain.failure === nothing
            domain.failure = Simflow._mpi_failure_envelope(domain,
                merge((operation=name,), context), error, catch_backtrace())
            domain.status = :failed
        end
        _structured_record_case_failure!(run_state, domain)
        rethrow()
    end
end

function _structured_case_hook_operation!(operation, run_state, name::Symbol; absent=false)
    domain = _structured_case_domain!(run_state)
    contract = try
        Simflow._case_hook_contract!(@__MODULE__, name, domain)
    catch
        _structured_record_case_failure!(run_state, domain)
        rethrow()
    end
    contract === :absent && return absent
    if contract === :purelocal
        return _structured_case_local!(run_state, name) do
            Simflow._with_case_observer_state!(operation, @__MODULE__, run_state)
        end
    end
    # Explicit collective hooks keep their internal communication ordering.
    # Their failures remain unqualified; a local return grants no completion.
    run_state.communicator_resources === nothing ||
        Simflow._communicators_in_use!(run_state.communicator_resources)
    return Simflow._with_case_observer_state!(operation, @__MODULE__, run_state)
end

function _structured_case_hook!(run_state, name::Symbol, args...)
    return _structured_case_hook_operation!(run_state, name; absent=nothing) do
        return Simflow._runtime_call(@__MODULE__, name, args...)
    end
end

# Called by every case rank before entering any block-subset loop. A Custom
# initializer runs once per local block, so even a declared WORLD collective
# cannot be scheduled safely here.
function _structured_custom_initialization_contract!(run_state)
    domain = _structured_case_domain!(run_state)
    selection = _structured_case_local!(run_state, :structured_custom_initialization_contract) do
        registered = isdefined(@__MODULE__, :CASE_INITIALIZATION) &&
            CASE_INITIALIZATION.initializer.origin === :registered
        custom = !registered && isdefined(@__MODULE__, :test_case) && test_case == "Custom"
        if custom
            isdefined(@__MODULE__, :initialize_case_state!) || throw(ArgumentError(
                "Custom initialization requires initialize_case_state!"))
            if domain.size > 1
                contracts = isdefined(@__MODULE__, :CASE_HOOK_CONTRACTS) ? CASE_HOOK_CONTRACTS : Dict{Symbol,Symbol}()
                get(contracts, :initialize_case_state!, :undeclared) === :purelocal ||
                    throw(ArgumentError("multi-rank Custom initialize_case_state! requires :purelocal; " *
                        "collective initialization in block-subset loops is not supported"))
            end
        end
        custom
    end
    domain.size == 1 && return nothing
    context = (operation=:structured_custom_initialization_contract,)
    expected = try
        domain.adapter.broadcast(selection, 0, domain.communicator)
    catch error
        _mark_mpi_unusable!(domain, error, catch_backtrace(); context)
        _structured_record_case_failure!(run_state, domain)
        rethrow()
    end
    _structured_case_local!(run_state, :structured_custom_initialization_contract) do
        selection == expected || throw(ArgumentError("Custom initializer selection differs across case ranks"))
        nothing
    end
    return nothing
end

# All case ranks call this slot, including nonmembers of a precursor Cart.
# Reservation is local and recoverable. Once a factory starts, its failure is
# a transport failure: never vote, query or free on an unknown communicator.
function _structured_acquire_communicator!(acquire, run_state, name::Symbol;
                                           parent=nothing, participating=true)
    domain = _structured_case_domain!(run_state)
    owner = run_state.communicator_resources
    reservation = Ref{Any}(nothing)
    try
        _structured_case_local!(run_state, :structured_communicator_reserve;
                                context=(communicator=name,)) do
            participating && (reservation[] = Simflow._reserve_owned_communicator!(owner, name; parent))
            nothing
        end
    catch
        item = reservation[]
        item === nothing || filter!(entry -> entry !== item, owner.entries)
        rethrow()
    end
    result = MPI.COMM_NULL
    try
        Simflow._communicators_in_use!(owner)
        if participating
            result = Simflow._acquire_reserved_communicator!(acquire, owner, MPI, reservation[])
        end
    catch error
        _mark_mpi_unusable!(domain, error, catch_backtrace();
            context=(operation=:structured_communicator_acquire, communicator=name),
            requests=(), buffer_refs=(owner, run_state.blocks, run_state.startup_block_geometry),
            post_complete=false)
        _structured_record_case_failure!(run_state, domain)
        rethrow()
    end
    _structured_case_local!(() -> nothing, run_state, :structured_communicator_acquired;
                            context=(communicator=name,))
    return result
end

function _structured_block_slot!(operation, run_state, bid::Integer; context=(;))
    case_domain = _structured_case_domain!(run_state)
    slot_context = merge((operation=:structured_block_halo, block=Int(bid)), context)
    _structured_require_case_available!(case_domain, slot_context)
    local_primary = nothing
    block_failure = nothing
    if haskey(run_state.blocks, bid)
        block_domain = nothing
        try
            block_domain = _halo_failure_domain(run_state.block_comms[bid])
            operation(block_domain)
        catch error
            if block_domain === nothing || block_domain.status !== :failed ||
               !isempty(block_domain.pending) || block_domain.failure === nothing
                # A partial post, failed Waitall or unclassified error is not a
                # completed block protocol. Do not attempt a WORLD agreement.
                _mark_mpi_unusable!(case_domain, error, catch_backtrace();
                    context=slot_context,
                    buffer_refs=(run_state.blocks,), post_complete=false)
                _structured_record_case_failure!(run_state, case_domain)
                rethrow()
            end
            block_failure = block_domain.failure
            # A block peer summary is not a second local origin. Only real
            # origins vote, so block-local rank cannot replace the WORLD rank.
            # A callback may itself throw a PeerFailure object. The protocol's
            # retained original, rather than its exception type, proves origin.
            block_failure.error === error && (local_primary = error)
        end
    end
    try
        _structured_case_local!(run_state, :structured_block_halo;
            context=merge((block=Int(bid),), context)) do
            local_primary === nothing || throw(local_primary)
            nothing
        end
    catch
        if local_primary !== nothing && case_domain.failure !== nothing &&
           case_domain.failure.error === local_primary && block_failure !== nothing
            case_domain.failure.backtrace = block_failure.backtrace
            append!(case_domain.failure.cleanup_failures, block_failure.cleanup_failures)
        end
        rethrow()
    end
    return nothing
end

const _STRUCTURED_BLOCK_WAVES_CACHE = IdDict{Any, Vector{Vector{Int}}}()

function _structured_serial_block_waves_enabled()::Bool
    env = isdefined(@__MODULE__, :ENV) ? getfield(@__MODULE__, :ENV) : Base.ENV
    raw = lowercase(strip(String(get(env, "OPENCFD_SERIAL_BLOCK_WAVES", "0"))))
    return raw in ("1", "true", "yes", "on")
end

function _structured_compute_block_waves_from_conflicts(conflict::AbstractMatrix{<:Integer})
    nblocks = size(conflict, 1)
    waves = Vector{Vector{Int}}()
    for bid in 0:(nblocks - 1)
        placed = false
        for wave in waves
            if all(wb -> conflict[bid + 1, wb + 1] == 0, wave)
                push!(wave, bid)
                placed = true
                break
            end
        end
        if !placed
            push!(waves, Int[bid])
        end
    end
    return waves
end

function _structured_block_waves!(run_state)
    nblocks = length(run_state.Block_Nprocs)
    nblocks == 0 && return Vector{Vector{Int}}()
    if _structured_serial_block_waves_enabled()
        return [Int[bid] for bid in 0:(nblocks - 1)]
    end
    cached = get(_STRUCTURED_BLOCK_WAVES_CACHE, run_state, nothing)
    if cached !== nothing && sum(length, cached) == nblocks
        return cached
    end
    case_domain = _structured_case_domain!(run_state)
    waves = if nblocks <= 1 || case_domain.size <= 1 ||
               !(isdefined(@__MODULE__, :MPI) && isdefined(MPI, :Allreduce) && isdefined(MPI, :MAX))
        [Int[bid] for bid in 0:(nblocks - 1)]
    else
        wave_ctx = (operation=:structured_block_waves,)
        _structured_require_case_available!(case_domain, wave_ctx)
        local_conflict = zeros(Int32, nblocks, nblocks)
        owned = Int[Int(bid) for bid in keys(run_state.blocks) if 0 <= Int(bid) < nblocks]
        for a in owned, b in owned
            local_conflict[a + 1, b + 1] = Int32(1)
        end
        global_conflict = try
            MPI.Allreduce(local_conflict, MPI.MAX, case_domain.communicator)
        catch error
            _mark_mpi_unusable!(case_domain, error, catch_backtrace(); context=wave_ctx)
            _structured_record_case_failure!(run_state, case_domain)
            rethrow()
        end
        _structured_compute_block_waves_from_conflicts(global_conflict)
    end
    _STRUCTURED_BLOCK_WAVES_CACHE[run_state] = waves
    if hasproperty(run_state, :world_rank) && run_state.world_rank == 0 &&
       length(waves) < nblocks
        println("  > Halo block waves: $(length(waves)) parallel waves (max_parallel=$(maximum(length, waves))) for $nblocks blocks")
        flush(stdout)
    end
    return waves
end

function _structured_block_wave_slot!(
    operation, run_state, wave_bids::AbstractVector{<:Integer}; context=(;),
)
    case_domain = _structured_case_domain!(run_state)
    wave_tuple = Tuple(Int(b) for b in wave_bids)
    slot_context = merge((operation=:structured_block_halo, wave=wave_tuple), context)
    _structured_require_case_available!(case_domain, slot_context)
    owned_bid = nothing
    for bid in wave_bids
        if haskey(run_state.blocks, bid)
            owned_bid === nothing || throw(ArgumentError(
                "rank owns multiple blocks ($owned_bid, $bid) in the same halo wave $wave_tuple",
            ))
            owned_bid = Int(bid)
        end
    end
    local_primary = nothing
    block_failure = nothing
    if owned_bid !== nothing
        block_domain = nothing
        try
            block_domain = _halo_failure_domain(run_state.block_comms[owned_bid])
            operation(owned_bid, block_domain)
        catch error
            if block_domain === nothing || block_domain.status !== :failed ||
               !isempty(block_domain.pending) || block_domain.failure === nothing
                _mark_mpi_unusable!(case_domain, error, catch_backtrace();
                    context=merge((operation=:structured_block_halo, block=owned_bid), context),
                    buffer_refs=(run_state.blocks,), post_complete=false)
                _structured_record_case_failure!(run_state, case_domain)
                rethrow()
            end
            block_failure = block_domain.failure
            block_failure.error === error && (local_primary = error)
        end
    end
    agree_ctx = owned_bid === nothing ?
        merge((wave=wave_tuple,), context) :
        merge((block=owned_bid, wave=wave_tuple), context)
    try
        _structured_case_local!(run_state, :structured_block_halo;
            context=agree_ctx) do
            local_primary === nothing || throw(local_primary)
            nothing
        end
    catch
        if local_primary !== nothing && case_domain.failure !== nothing &&
           case_domain.failure.error === local_primary && block_failure !== nothing
            case_domain.failure.backtrace = block_failure.backtrace
            append!(case_domain.failure.cleanup_failures, block_failure.cleanup_failures)
        end
        rethrow()
    end
    return nothing
end
