# Structured solver task graph.
#
# This file intentionally has no GPU, MPI, or solver-state dependencies.  It
# provides the dependency contract used by the structured orchestration layer;
# numerical kernels remain owned by their existing modules.

@enum StructuredTaskResult::UInt8 begin
    StructuredTaskDone = 0
    StructuredTaskPending = 1
    StructuredTaskFailed = 2
end

@enum StructuredTaskNodeState::UInt8 begin
    StructuredTaskUnstarted = 0
    StructuredTaskRunning = 1
    StructuredTaskCompleted = 2
end

struct StructuredTaskEpoch
    step::Int
    stage::Int
    substage::Int
end

StructuredTaskEpoch(step::Integer, stage::Integer) =
    StructuredTaskEpoch(Int(step), Int(stage), 0)
StructuredTaskEpoch(step::Integer, stage::Integer, substage::Integer) =
    StructuredTaskEpoch(Int(step), Int(stage), Int(substage))

struct StructuredTaskFailure <: Exception
    task_id::Symbol
    message::String
end

Base.showerror(io::IO, err::StructuredTaskFailure) =
    print(io, "structured task '", err.task_id, "' failed: ", err.message)

struct StructuredTaskDeadlock <: Exception
    epoch::StructuredTaskEpoch
    pending_tasks::Vector{Symbol}
    blocked_resources::Dict{Symbol,Vector{Symbol}}
end

function Base.showerror(io::IO, err::StructuredTaskDeadlock)
    print(io, "structured task graph stalled at epoch ", err.epoch,
          "; pending tasks: ", join(string.(err.pending_tasks), ", "))
    isempty(err.blocked_resources) ||
        print(io, "; blocked resources: ", err.blocked_resources)
end

struct StructuredTaskGraphError <: Exception
    message::String
end

Base.showerror(io::IO, err::StructuredTaskGraphError) = print(io, err.message)

# Supplement the thrown exception with task/phase context without replacing its
# identity or reducing independent cleanup exceptions to message strings.
struct StructuredTaskExceptionRecord
    task_id::Symbol
    phase::Symbol
    error::Any
    backtrace::Any
end

const _structured_task_noop_callback = (context, runtime, node) -> StructuredTaskDone
const _structured_task_noop_cleanup = (context, runtime, node) -> nothing

# Construction parameters, not a parse of the display/trace id.  `nothing`
# means the parameter is absent; block 0 and FOFC iteration 0 are real values.
# This describes provider granularity, not a promise that every callback is an
# enabled numerical operation. Callback/no-op policy remains a separate contract.
struct StructuredTaskMetadata
    operation::Symbol
    stage::Union{Nothing,Int}
    block::Union{Nothing,Int}
    iteration::Union{Nothing,Int}
    phase::Symbol

    function StructuredTaskMetadata(
        operation::Symbol,
        stage::Union{Nothing,Integer},
        block::Union{Nothing,Integer},
        iteration::Union{Nothing,Integer},
        phase::Symbol,
    )
        stage === nothing || stage >= 1 || throw(ArgumentError(
            "structured task metadata stage must be positive or nothing",
        ))
        iteration === nothing || iteration >= 0 || throw(ArgumentError(
            "structured task metadata iteration must be nonnegative or nothing",
        ))
        return new(operation, stage === nothing ? nothing : Int(stage),
            block === nothing ? nothing : Int(block),
            iteration === nothing ? nothing : Int(iteration), phase)
    end
end

StructuredTaskMetadata(operation;
    stage=nothing, block=nothing, iteration=nothing, phase=:custom,
) = StructuredTaskMetadata(Symbol(operation), stage, block, iteration, Symbol(phase))

struct StructuredTaskNode
    id::Symbol
    metadata::StructuredTaskMetadata
    dependencies::Vector{Symbol}
    reads::Vector{Symbol}
    writes::Vector{Symbol}
    exclusive_resources::Vector{Symbol}
    collective_sequence::Int
    start!::Function
    progress!::Function
    cleanup!::Function
    uses_transport::Bool
end

# Preserve the former direct constructors for custom callers. Catalog nodes use
# explicit metadata; this compatibility path never decodes parameters from id.
StructuredTaskNode(
    id, metadata::StructuredTaskMetadata, dependencies, reads, writes,
    exclusive, sequence, start!, progress!, cleanup!,
) = StructuredTaskNode(
    id, metadata, dependencies, reads, writes,
    exclusive, sequence, start!, progress!, cleanup!, true,
)

function StructuredTaskNode(
    id, dependencies, reads, writes, exclusive, sequence,
    start!, progress!, cleanup!,
)
    task_id = convert(Symbol, id)
    return StructuredTaskNode(task_id, StructuredTaskMetadata(task_id),
        dependencies, reads, writes, exclusive, sequence, start!, progress!, cleanup!, true)
end

mutable struct StructuredTaskGraphBuilder
    nodes::Vector{StructuredTaskNode}
    node_index::Dict{Symbol,Int}
    persistent_resources::Set{Symbol}
end

StructuredTaskGraphBuilder() = StructuredTaskGraphBuilder(
    StructuredTaskNode[], Dict{Symbol,Int}(), Set{Symbol}(),
)

function _structured_task_symbols(values)
    result = Symbol[]
    for value in values
        symbol = value isa Symbol ? value : Symbol(value)
        symbol in result || push!(result, symbol)
    end
    return result
end

function declare_structured_resource!(
    builder::StructuredTaskGraphBuilder,
    resource;
    persistent::Bool=false,
)
    key = resource isa Symbol ? resource : Symbol(resource)
    persistent && push!(builder.persistent_resources, key)
    return key
end

function add_structured_task!(
    builder::StructuredTaskGraphBuilder,
    id;
    depends=(),
    reads=(),
    writes=(),
    exclusive=(),
    collective_sequence::Integer=0,
    metadata::Union{Nothing,StructuredTaskMetadata}=nothing,
    start! = _structured_task_noop_callback,
    progress! = _structured_task_noop_callback,
    cleanup! = _structured_task_noop_cleanup,
    transport::Bool=true,
)
    task_id = id isa Symbol ? id : Symbol(id)
    haskey(builder.node_index, task_id) && throw(StructuredTaskGraphError(
        "duplicate structured task id: $task_id",
    ))

    dependencies = _structured_task_symbols(depends)
    reads = _structured_task_symbols(reads)
    writes = _structured_task_symbols(writes)
    exclusive = _structured_task_symbols(exclusive)
    isempty(intersect(reads, writes)) || throw(StructuredTaskGraphError(
        "task $task_id reads and writes the same resource; use separate " *
        "epoch resources to make the dependency explicit",
    ))
    collective_sequence >= 0 || throw(StructuredTaskGraphError(
        "task $task_id has a negative collective sequence",
    ))

    for resource in (reads..., writes..., exclusive...)
        declare_structured_resource!(builder, resource)
    end

    node = StructuredTaskNode(
        task_id, metadata === nothing ? StructuredTaskMetadata(task_id) : metadata,
        dependencies, reads, writes, exclusive,
        Int(collective_sequence), start!, progress!, cleanup!, transport,
    )
    push!(builder.nodes, node)
    builder.node_index[task_id] = length(builder.nodes)
    return builder
end

# Version 1 was an unversioned delimiter-joined topology hash. Version 2 adds
# semantic metadata and an unambiguous UTF-8 encoding. This is an agreement
# fingerprint, not checkpoint compatibility, authentication or an epoch stamp.
const STRUCTURED_TASK_SIGNATURE_VERSION = UInt32(2)

struct StructuredTaskGraph
    nodes::Vector{StructuredTaskNode}
    node_index::Dict{Symbol,Int}
    execution_order::Vector{Int}
    dependents::Vector{Vector{Int}}
    persistent_resources::Set{Symbol}
    signature_version::UInt32
    signature::UInt64
end

function _structured_task_stable_hash(text::AbstractString)
    value = UInt64(0xcbf29ce484222325)
    for byte in codeunits(text)
        value = (value ⊻ UInt64(byte)) * UInt64(0x100000001b3)
    end
    return value
end

# Symbols are byte-length-prefixed, integers and absence have distinct tags.
# Delimiters or Unicode in a custom symbol cannot alias another field/list.
function _structured_task_signature_atom(io::IO, value::Symbol)
    text = String(value)
    print(io, 's', ncodeunits(text), ':', text)
end

_structured_task_signature_atom(io::IO, value::Integer) = print(io, 'i', value, ';')
_structured_task_signature_atom(io::IO, ::Nothing) = print(io, "n;")

function _structured_task_signature_symbols(io::IO, values)
    sorted_values = sort!(collect(values); by=String)
    print(io, 'l', length(sorted_values), ':')
    for value in sorted_values
        _structured_task_signature_atom(io, value)
    end
end

function _structured_task_signature_payload(nodes, order, persistent_resources;
    version::Integer=STRUCTURED_TASK_SIGNATURE_VERSION,
)
    io = IOBuffer()
    print(io, "Simflow.StructuredTaskGraph\nversion=", version, '\n')
    print(io, 'l', length(order), ':')
    for index in order
        node = nodes[index]
        _structured_task_signature_atom(io, node.id)
        metadata = node.metadata
        for value in (metadata.operation, metadata.stage, metadata.block,
                      metadata.iteration, metadata.phase, node.collective_sequence)
            _structured_task_signature_atom(io, value)
        end
        for values in (node.dependencies, node.reads, node.writes,
                       node.exclusive_resources)
            _structured_task_signature_symbols(io, values)
        end
    end
    _structured_task_signature_symbols(io, persistent_resources)
    return String(take!(io))
end

function _structured_task_signature(nodes, order, persistent_resources)
    return _structured_task_stable_hash(
        _structured_task_signature_payload(nodes, order, persistent_resources),
    )
end

structured_task_graph_signature_payload(graph::StructuredTaskGraph) =
    _structured_task_signature_payload(graph.nodes, graph.execution_order,
        graph.persistent_resources; version=graph.signature_version)

function _structured_task_has_path(dependents, source::Int, target::Int)
    source == target && return true
    visited = falses(length(dependents))
    stack = Int[source]
    while !isempty(stack)
        current = pop!(stack)
        visited[current] && continue
        visited[current] = true
        for next in dependents[current]
            next == target && return true
            visited[next] || push!(stack, next)
        end
    end
    return false
end

function _structured_task_validate_conflicts!(nodes, dependents)
    read_sets = map(nodes) do node
        Set(node.reads)
    end
    raw_write_sets = map(nodes) do node
        Set(node.writes)
    end
    write_sets = map(nodes) do node
        Set(vcat(node.writes, node.exclusive_resources))
    end
    pure_exclusive_sets = map(eachindex(nodes)) do index
        setdiff(
            Set(nodes[index].exclusive_resources),
            union(read_sets[index], raw_write_sets[index]),
        )
    end
    # Build only pairs that touch the same resource with at least one writer.
    # The previous all-node-pairs scan became effectively cubic because each
    # apparent conflict also launched a graph path search.  A production FOFC
    # graph deliberately contains thousands of tasks sharing an exclusive
    # scratch token; exclusive-exclusive pairs are already serialized by that
    # token and need no conflict candidate at all.
    readers = Dict{Symbol,Vector{Int}}()
    writers = Dict{Symbol,Vector{Int}}()
    exclusive_users = Dict{Symbol,Vector{Int}}()
    for (index,node) in enumerate(nodes)
        for resource in node.reads
            push!(get!(readers,resource,Int[]),index)
        end
        for resource in node.writes
            push!(get!(writers,resource,Int[]),index)
        end
        for resource in node.exclusive_resources
            push!(get!(exclusive_users,resource,Int[]),index)
        end
    end

    candidate_pairs = Set{Tuple{Int,Int}}()
    add_pair!(left,right) = left == right ? nothing :
        push!(candidate_pairs,minmax(left,right))
    resources = union(
        Set(keys(readers)),Set(keys(writers)),Set(keys(exclusive_users)),
    )
    for resource in resources
        resource_readers = get(readers,resource,Int[])
        resource_writers = get(writers,resource,Int[])
        resource_exclusive = get(exclusive_users,resource,Int[])
        all_users = Iterators.flatten((
            resource_readers,resource_writers,resource_exclusive,
        ))
        for left in resource_writers, right in all_users
            add_pair!(left,right)
        end
        # Two exclusive-only users of this resource are intentionally allowed.
        # An exclusive user still conflicts with an ordinary reader or writer
        # that did not opt into the same serialization contract.
        for left in resource_exclusive,
            right in Iterators.flatten((resource_readers,resource_writers))
            add_pair!(left,right)
        end
    end

    for (left,right) in sort!(collect(candidate_pairs))
        conflicts = union(
            intersect(write_sets[left], union(read_sets[right], write_sets[right])),
            intersect(write_sets[right], union(read_sets[left], write_sets[left])),
        )
        isempty(conflicts) && continue

        # An explicit exclusive resource only clears conflicts on that shared
        # exclusive lock itself; unrelated read/write conflicts still require
        # an ordering dependency.
        shared_exclusive = intersect(
            pure_exclusive_sets[left],
            pure_exclusive_sets[right],
        )
        unresolved_conflicts = setdiff(conflicts, shared_exclusive)
        isempty(unresolved_conflicts) && continue

        ordered = _structured_task_has_path(dependents, left, right) ||
                  _structured_task_has_path(dependents, right, left)
        ordered && continue

        throw(StructuredTaskGraphError(
            "unordered structured tasks '$(nodes[left].id)' and '$(nodes[right].id)' " *
            "share resources $(sort!(collect(unresolved_conflicts); by=String)); " *
            "add a dependency or an exclusive resource",
        ))
    end
end

function build_structured_task_graph(builder::StructuredTaskGraphBuilder)
    nodes = copy(builder.nodes)
    node_index = copy(builder.node_index)
    n = length(nodes)
    indegree = zeros(Int, n)
    dependents = [Int[] for _ in 1:n]

    for (index, node) in enumerate(nodes)
        for dependency in node.dependencies
            haskey(node_index, dependency) || throw(StructuredTaskGraphError(
                "task '$(node.id)' depends on missing task '$dependency'",
            ))
            source = node_index[dependency]
            push!(dependents[source], index)
            indegree[index] += 1
        end
    end

    # Kahn's algorithm with insertion-order tie breaking makes the graph
    # signature and synchronous execution deterministic on every rank.
    ready = Int[index for index in 1:n if indegree[index] == 0]
    order = Int[]
    while !isempty(ready)
        current = popfirst!(ready)
        push!(order, current)
        for next in dependents[current]
            indegree[next] -= 1
            indegree[next] == 0 && push!(ready, next)
        end
    end
    length(order) == n || throw(StructuredTaskGraphError(
        "structured task graph contains a dependency cycle",
    ))

    _structured_task_validate_conflicts!(nodes, dependents)
    signature = _structured_task_signature(nodes, order, builder.persistent_resources)
    return StructuredTaskGraph(
        nodes, node_index, order, dependents,
        copy(builder.persistent_resources), STRUCTURED_TASK_SIGNATURE_VERSION, signature,
    )
end

mutable struct StructuredTaskResourceState
    ready_epoch::Union{Nothing,StructuredTaskEpoch}
    persistent::Bool
    producer::Union{Nothing,Symbol}
end

mutable struct StructuredTaskRuntime
    graph::StructuredTaskGraph
    epoch::StructuredTaskEpoch
    node_states::Vector{StructuredTaskNodeState}
    resources::Dict{Symbol,StructuredTaskResourceState}
    active_exclusive::Set{Symbol}
    last_collective_sequence::Int
    completed_count::Int
    context
    failure::Union{Nothing,StructuredTaskExceptionRecord}
    cleanup_failures::Vector{StructuredTaskExceptionRecord}
    cleanup_attempted::BitVector
    failure_cleanup_complete::Bool
end

function StructuredTaskRuntime(
    graph::StructuredTaskGraph;
    epoch::StructuredTaskEpoch=StructuredTaskEpoch(0, 0, 0),
    context=nothing,
)
    resources = Dict{Symbol,StructuredTaskResourceState}()
    for node in graph.nodes
        for resource in (node.reads..., node.writes..., node.exclusive_resources...)
            haskey(resources, resource) || (resources[resource] =
                StructuredTaskResourceState(nothing, resource in graph.persistent_resources, nothing))
        end
    end
    return StructuredTaskRuntime(
        graph, epoch,
        fill(StructuredTaskUnstarted, length(graph.nodes)),
        resources, Set{Symbol}(), 0, 0, context,
        nothing, StructuredTaskExceptionRecord[], falses(length(graph.nodes)), true,
    )
end

function begin_structured_task_epoch!(
    runtime::StructuredTaskRuntime,
    epoch::StructuredTaskEpoch;
    context=runtime.context,
)
    # Check real outstanding borrows before resetting graph failure/resources.
    _structured_task_transport_epoch_check!(context)
    if runtime.failure !== nothing
        runtime.failure_cleanup_complete || throw(StructuredTaskGraphError(
            "cannot begin an epoch while failed-task cleanup is running",
        ))
        isempty(runtime.cleanup_failures) || throw(StructuredTaskGraphError(
            "cannot reuse a task runtime after incomplete cleanup; retain its resource owners",
        ))
        epoch != runtime.epoch || throw(StructuredTaskGraphError(
            "a failed task runtime requires a new epoch before reuse",
        ))
    end
    runtime.epoch = epoch
    runtime.context = context
    fill!(runtime.node_states, StructuredTaskUnstarted)
    empty!(runtime.active_exclusive)
    runtime.last_collective_sequence = 0
    runtime.completed_count = 0
    runtime.failure = nothing
    empty!(runtime.cleanup_failures)
    fill!(runtime.cleanup_attempted, false)
    runtime.failure_cleanup_complete = true
    for state in values(runtime.resources)
        state.persistent || (state.ready_epoch = nothing)
        state.producer = nothing
    end
    return runtime
end

function mark_structured_resource_ready!(
    runtime::StructuredTaskRuntime,
    resource;
    epoch::StructuredTaskEpoch=runtime.epoch,
    producer::Union{Nothing,Symbol}=nothing,
)
    key = resource isa Symbol ? resource : Symbol(resource)
    state = get!(runtime.resources, key) do
        StructuredTaskResourceState(nothing, key in runtime.graph.persistent_resources, nothing)
    end
    if !state.persistent && epoch != runtime.epoch
        throw(StructuredTaskGraphError(
            "resource '$key' was marked ready at stale epoch $epoch; " *
            "current epoch is $(runtime.epoch)",
        ))
    end
    state.ready_epoch = state.persistent ? epoch : runtime.epoch
    state.producer = producer
    return runtime
end

function structured_resource_ready(
    runtime::StructuredTaskRuntime,
    resource;
    epoch::StructuredTaskEpoch=runtime.epoch,
)
    key = resource isa Symbol ? resource : Symbol(resource)
    state = get(runtime.resources, key, nothing)
    state === nothing && return false
    state.ready_epoch === nothing && return false
    return state.persistent || state.ready_epoch == epoch
end

function _structured_task_dependencies_ready(runtime, index)
    for dependency in runtime.graph.nodes[index].dependencies
        dependency_index = runtime.graph.node_index[dependency]
        runtime.node_states[dependency_index] == StructuredTaskCompleted || return false
    end
    return true
end

function _structured_task_reads_ready(runtime, node)
    for resource in node.reads
        structured_resource_ready(runtime, resource) || return false
    end
    for resource in node.exclusive_resources
        resource in runtime.active_exclusive && return false
    end
    return true
end

function _structured_task_blocked_resources(runtime, index)
    node = runtime.graph.nodes[index]
    blocked = Symbol[]
    for resource in node.reads
        structured_resource_ready(runtime, resource) || push!(blocked, resource)
    end
    return blocked
end

function _structured_task_callback_result(result, task_id)
    result === nothing && return StructuredTaskDone
    result isa StructuredTaskResult || throw(StructuredTaskFailure(
        task_id, "callback returned $(typeof(result)); expected StructuredTaskResult",
    ))
    return result
end

function _structured_task_record_failure!(runtime, task_id, phase, error, backtrace)
    runtime.failure === nothing || return nothing
    # Freeze execution before invoking cleanup: even a reentrant run cannot
    # start another node or attempt any running node's cleanup a second time.
    runtime.failure = StructuredTaskExceptionRecord(task_id, phase, error, backtrace)
    runtime.failure_cleanup_complete = false
    try
        try
            _structured_task_transport_failure!(runtime.context,error)
        catch cleanup_error
            push!(runtime.cleanup_failures, StructuredTaskExceptionRecord(
                task_id, :transport_retention, cleanup_error, catch_backtrace(),
            ))
        end
        for index in eachindex(runtime.node_states)
            runtime.node_states[index] == StructuredTaskRunning || continue
            runtime.cleanup_attempted[index] && continue
            running = runtime.graph.nodes[index]
            runtime.cleanup_attempted[index] = true
            try
                running.cleanup!(runtime.context, runtime, running)
            catch cleanup_error
                push!(runtime.cleanup_failures, StructuredTaskExceptionRecord(
                    running.id, :cleanup, cleanup_error, catch_backtrace(),
                ))
            end
        end
    finally
        runtime.failure_cleanup_complete = true
    end
    return nothing
end

function _structured_task_fail!(runtime, node, message; phase=:scheduler)
    try
        throw(StructuredTaskFailure(node.id, message))
    catch error
        _structured_task_record_failure!(runtime, node.id, phase, error, catch_backtrace())
        rethrow()
    end
end

function _structured_task_complete!(runtime, index)
    runtime.failure === nothing || throw(runtime.failure.error)
    node = runtime.graph.nodes[index]
    if node.collective_sequence > 0 &&
       node.collective_sequence < runtime.last_collective_sequence
        _structured_task_fail!(runtime, node, "collective sequence moved backwards")
    end
    runtime.node_states[index] = StructuredTaskCompleted
    runtime.completed_count += 1
    for resource in node.exclusive_resources
        delete!(runtime.active_exclusive, resource)
    end
    for resource in node.writes
        mark_structured_resource_ready!(runtime, resource; producer=node.id)
    end
    if node.collective_sequence > 0
        runtime.last_collective_sequence = node.collective_sequence
    end
end

# Standalone graph fixtures have no transport owner. Runtime contexts specialize
# this boundary without changing graph scheduling or adding device/MPI waits.
_structured_task_transport_call(operation,context,runtime,node)=operation()
_structured_task_transport_epoch_check!(context)=nothing
_structured_task_transport_failure!(context,error)=nothing

function _structured_task_start!(runtime, index)
    runtime.failure === nothing || throw(runtime.failure.error)
    node = runtime.graph.nodes[index]
    if node.collective_sequence > 0 &&
       node.collective_sequence < runtime.last_collective_sequence
        _structured_task_fail!(runtime, node, "collective sequence moved backwards")
    end
    for resource in node.exclusive_resources
        push!(runtime.active_exclusive, resource)
    end
    runtime.node_states[index] = StructuredTaskRunning
    result = try
        result = _structured_task_transport_call(runtime.context,runtime,node) do
            node.start!(runtime.context, runtime, node)
        end
        _structured_task_callback_result(result, node.id)
    catch error
        _structured_task_record_failure!(runtime, node.id, :start, error, catch_backtrace())
        rethrow()
    end
    if result == StructuredTaskFailed
        _structured_task_fail!(runtime, node, "start callback returned failure"; phase=:start)
    elseif result == StructuredTaskDone
        _structured_task_complete!(runtime, index)
    end
    return true
end

function _structured_task_progress!(runtime, index)
    runtime.failure === nothing || throw(runtime.failure.error)
    node = runtime.graph.nodes[index]
    result = try
        result = _structured_task_transport_call(runtime.context,runtime,node) do
            node.progress!(runtime.context, runtime, node)
        end
        _structured_task_callback_result(result, node.id)
    catch error
        _structured_task_record_failure!(runtime, node.id, :progress, error, catch_backtrace())
        rethrow()
    end
    if result == StructuredTaskFailed
        _structured_task_fail!(runtime, node, "progress callback returned failure"; phase=:progress)
    elseif result == StructuredTaskDone
        _structured_task_complete!(runtime, index)
    end
    return true
end

function run_structured_task_graph!(
    runtime::StructuredTaskRuntime;
    max_passes::Integer=typemax(Int),
)
    runtime.failure === nothing || throw(runtime.failure.error)
    try
        return _run_structured_task_graph!(runtime; max_passes)
    catch error
        # Callback failures already carry their exact node and phase. Scheduler
        # failures (including deadlock) retain their original exception too.
        _structured_task_record_failure!(runtime, :scheduler, :scheduler, error, catch_backtrace())
        rethrow()
    end
end

function _run_structured_task_graph!(
    runtime::StructuredTaskRuntime;
    max_passes::Integer=typemax(Int),
)
    passes = 0
    while runtime.completed_count < length(runtime.graph.nodes)
        passes += 1
        passes > max_passes && throw(StructuredTaskDeadlock(
            runtime.epoch,
            [runtime.graph.nodes[index].id for index in eachindex(runtime.node_states)
             if runtime.node_states[index] != StructuredTaskCompleted],
            Dict{Symbol,Vector{Symbol}}(),
        ))
        progress = false

        # Complete communication/event tasks that returned Pending before
        # starting more work.  Exclusive resources remain locked meanwhile.
        for index in runtime.graph.execution_order
            runtime.node_states[index] == StructuredTaskRunning || continue
            progress |= _structured_task_progress!(runtime, index)
        end

        for index in runtime.graph.execution_order
            runtime.node_states[index] == StructuredTaskUnstarted || continue
            _structured_task_dependencies_ready(runtime, index) || continue
            _structured_task_reads_ready(runtime, runtime.graph.nodes[index]) || continue
            progress |= _structured_task_start!(runtime, index)
        end

        runtime.completed_count == length(runtime.graph.nodes) && break
        progress && continue

        pending = Symbol[]
        blocked_resources = Dict{Symbol,Vector{Symbol}}()
        for index in runtime.graph.execution_order
            runtime.node_states[index] == StructuredTaskCompleted && continue
            push!(pending, runtime.graph.nodes[index].id)
            blocked = _structured_task_blocked_resources(runtime, index)
            isempty(blocked) || (blocked_resources[runtime.graph.nodes[index].id] = blocked)
        end
        throw(StructuredTaskDeadlock(runtime.epoch, pending, blocked_resources))
    end
    return runtime
end
