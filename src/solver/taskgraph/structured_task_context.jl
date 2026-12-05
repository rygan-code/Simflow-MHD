# Runtime context for the structured task-graph scheduler.

# One transaction's borrowed dependencies. No solver root, copied physical
# arrays or independent clock: step and resource owners retain their identities.
# Operations are selected providers, assembled after case decoration at entry.
abstract type AbstractStructuredTaskExecution end
struct StructuredTaskExecution{S,M,W,C,D,R,O} <: AbstractStructuredTaskExecution
    step::S
    mesh::M
    workspace::W
    communication::C
    diagnostics::D
    control::R
    operations::O
end

mutable struct StructuredTaskContext
    graph::StructuredTaskGraph
    runtime::StructuredTaskRuntime
    trace::Vector{Symbol}
    blocks
    connectivity
    mpi_requests
    gpu_events
    shared_scratch
    runtime_options
    execution::Union{Nothing,AbstractStructuredTaskExecution}
end

# Preserve the former low-level positional constructor.
StructuredTaskContext(graph, runtime, trace, blocks, connectivity, mpi_requests,
                      gpu_events, shared_scratch, runtime_options) =
    StructuredTaskContext(graph, runtime, trace, blocks, connectivity, mpi_requests,
                          gpu_events, shared_scratch, runtime_options, nothing)

function StructuredTaskContext(
    graph::StructuredTaskGraph;
    blocks=nothing,
    connectivity=nothing,
    mpi_requests=nothing,
    gpu_events=nothing,
    shared_scratch=nothing,
    runtime_options=NamedTuple(),
)
    context = StructuredTaskContext(
        graph, StructuredTaskRuntime(graph), Symbol[],
        blocks, connectivity, mpi_requests, gpu_events,
        shared_scratch, runtime_options,
    )
    context.runtime.context = context
    return context
end

function structured_task_execution(context::StructuredTaskContext)
    execution = context.execution
    execution === nothing && throw(ArgumentError("structured task has no active execution context"))
    return execution
end
structured_task_step(context::StructuredTaskContext) = structured_task_execution(context).step
structured_task_workspace(context::StructuredTaskContext) = structured_task_execution(context).workspace

function _structured_task_transport_owner(context::StructuredTaskContext)
    task=context.execution
    task isa StructuredTaskExecution || return nothing
    hasproperty(task.communication,:execution_owner) || return nothing
    return task.communication.execution_owner
end

function _structured_task_transport_epoch_check!(context::StructuredTaskContext)
    owner=_structured_task_transport_owner(context)
    owner===nothing && return nothing
    Simflow.assert_transport_owner_reusable!(owner;context=:structured_new_epoch)
    ledger=owner.transport_ledger
    ledger===nothing && return nothing
    incomplete=Tuple(Simflow.transport_snapshot(handle) for handle in ledger.active
        if !Simflow.transport_consumer_ready(handle;stream=:default))
    isempty(incomplete) || throw(Simflow.TransportCompletionUnconfirmed(incomplete))
    return nothing
end

function _structured_task_transport_failure!(context::StructuredTaskContext,error)
    owner=_structured_task_transport_owner(context)
    owner===nothing && return nothing
    owner.transport_ledger===nothing && return nothing
    Simflow.quarantine_transport!(owner.transport_ledger,error;unknown=true)
    return nothing
end

function _structured_task_transport_call(operation,context::StructuredTaskContext,runtime,node)
    task=context.execution
    # RMHD has its separate local-only transport contract; this adapter borrows
    # the classical structured communication owner, never a second owner.
    task isa StructuredTaskExecution || return operation()
    hasproperty(task.communication,:execution_owner) || return operation()
    owner=task.communication.execution_owner
    owner===nothing && return operation()
    node.uses_transport || return operation()
    epoch=(step=runtime.epoch.step,stage=runtime.epoch.stage,substage=runtime.epoch.substage,
           operation=node.metadata.operation,parameter_stage=node.metadata.stage,
           block=node.metadata.block,iteration=node.metadata.iteration)
    return Simflow.with_transport_scope!(owner;epoch,consumer_stream=:default,require_ready=false) do
        result=operation()
        # A pending task may retain an unfinished posted batch across progress
        # callbacks. Only its original Done boundary publishes graph resources.
        if result===nothing || result===StructuredTaskDone
            Simflow.assert_transport_consumer_order!(Simflow.transport_ledger(owner);
                epoch,stream=:default)
        end
        result
    end
end

function with_structured_task_execution!(operation, context::StructuredTaskContext,
                                         execution::AbstractStructuredTaskExecution)
    if execution isa StructuredTaskExecution && hasproperty(execution.communication,:execution_owner)
        Simflow.assert_execution_context!(execution.communication.execution_owner)
    end
    context.execution === nothing || throw(ArgumentError("structured execution is already bound"))
    context.execution = execution
    try
        return operation()
    finally
        context.execution = nothing
    end
end

structured_task_metadata(node::StructuredTaskNode) = node.metadata
function _structured_task_required_parameter(node, name::Symbol)
    value = getfield(structured_task_metadata(node), name)
    value === nothing && throw(ArgumentError(
        "structured task $(node.id) ($(node.metadata.operation)) requires metadata $name"))
    return value
end
structured_task_stage(node::StructuredTaskNode) = _structured_task_required_parameter(node, :stage)
structured_task_block(node::StructuredTaskNode) = _structured_task_required_parameter(node, :block)
structured_task_iteration(node::StructuredTaskNode; required::Bool=true) = required ?
    _structured_task_required_parameter(node, :iteration) : node.metadata.iteration

# These are controls for the auxiliary FOFC loop, not the main-line correction
# nodes whose iteration is intentionally absent. Iteration zero is real work.
structured_task_fofc_auxiliary(node::StructuredTaskNode) =
    node.metadata.phase in (:fofc_edge, :fofc_detect, :fofc_control)
function structured_task_fofc_active(node::StructuredTaskNode, state)
    structured_task_fofc_auxiliary(node) || return true
    iteration = structured_task_iteration(node)
    iteration == 0 && return true
    return state[:fofc_next_iteration][structured_task_stage(node)] == iteration
end
function structured_task_junction_epoch(node::StructuredTaskNode, state)
    stage = structured_task_stage(node)
    return structured_task_fofc_auxiliary(node) ?
        (state[:tt], 1000 + 100*stage + structured_task_iteration(node)) : (state[:tt], stage)
end

function assert_structured_taskgraph_only!(raw=nothing)
    configured = if raw !== nothing
        raw
    else
        get(ENV, "OPENCFD_STRUCTURED_TASK_MODE", "taskgraph")
    end
    mode = configured isa Symbol ? configured :
        Symbol(lowercase(string(configured)))
    mode == :taskgraph || throw(ArgumentError(
        "the structured legacy scheduler has been removed; " *
        "OPENCFD_STRUCTURED_TASK_MODE must be taskgraph, got $mode",
    ))
    return nothing
end

function begin_structured_task_stage!(
    context::StructuredTaskContext,
    epoch::StructuredTaskEpoch;
    seed_resources=(),
)
    begin_structured_task_epoch!(context.runtime, epoch; context=context)
    empty!(context.trace)
    for resource in seed_resources
        mark_structured_resource_ready!(context.runtime, resource)
    end
    return context
end

function _structured_task_node_index(runtime::StructuredTaskRuntime, id)
    task_id = id isa Symbol ? id : Symbol(id)
    haskey(runtime.graph.node_index, task_id) || throw(StructuredTaskGraphError(
        "task '$task_id' is not present in the structured task graph",
    ))
    return runtime.graph.node_index[task_id]
end

function record_structured_task_completion!(context::StructuredTaskContext, id)
    runtime = context.runtime
    index = _structured_task_node_index(runtime, id)
    node = runtime.graph.nodes[index]
    runtime.node_states[index] == StructuredTaskUnstarted || throw(
        StructuredTaskGraphError(
            "task '$(node.id)' was recorded more than once or after execution",
        ),
    )
    _structured_task_dependencies_ready(runtime, index) || throw(
        StructuredTaskGraphError(
            "task '$(node.id)' was observed before its dependencies completed",
        ),
    )
    _structured_task_reads_ready(runtime, node) || throw(
        StructuredTaskGraphError(
            "task '$(node.id)' was observed before its input resources were ready",
        ),
    )
    for resource in node.exclusive_resources
        push!(runtime.active_exclusive, resource)
    end
    runtime.node_states[index] = StructuredTaskRunning
    _structured_task_complete!(runtime, index)
    push!(context.trace, node.id)
    return context
end

function structured_task_epoch_complete(context::StructuredTaskContext)
    return context.runtime.completed_count == length(context.graph.nodes)
end

function assert_structured_task_epoch_complete!(context::StructuredTaskContext)
    structured_task_epoch_complete(context) && return context
    pending = [
        context.graph.nodes[index].id
        for index in eachindex(context.runtime.node_states)
        if context.runtime.node_states[index] != StructuredTaskCompleted
    ]
    throw(StructuredTaskDeadlock(
        context.runtime.epoch, pending, Dict{Symbol,Vector{Symbol}}(),
    ))
end

function structured_task_graph_signature(context::StructuredTaskContext)
    return context.graph.signature
end
