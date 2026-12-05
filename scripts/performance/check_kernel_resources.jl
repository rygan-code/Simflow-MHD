module KernelResourceGate

using Printf
using TOML

export compare_resource_snapshots, load_resource_snapshot

load_resource_snapshot(path::AbstractString) = TOML.parsefile(path)

function _required_number(table, key, context)
    haskey(table, key) || error("missing $context.$key")
    value = table[key]
    value isa Real || error("$context.$key must be numeric")
    return Float64(value)
end

function _compare_kernel!(failures, name, baseline, current, gates)
    baseline_registers = _required_number(baseline, "registers", name)
    current_registers = _required_number(current, "registers", name)
    register_limit = baseline_registers * (
        1 + _required_number(gates, "max_register_growth_fraction", "gates")
    )
    current_registers <= register_limit || push!(failures,
        "$name registers increased from $baseline_registers to $current_registers")

    if get(gates, "forbid_occupancy_drop", true)
        baseline_occupancy = _required_number(baseline, "occupancy", name)
        current_occupancy = _required_number(current, "occupancy", name)
        current_occupancy >= baseline_occupancy || push!(failures,
            "$name occupancy dropped from $baseline_occupancy to $current_occupancy")
    end

    if get(gates, "forbid_new_spills", true)
        baseline_spills = _required_number(baseline, "spill_bytes", name)
        current_spills = _required_number(current, "spill_bytes", name)
        current_spills <= baseline_spills || push!(failures,
            "$name spill bytes increased from $baseline_spills to $current_spills")
    end
    return nothing
end

function compare_resource_snapshots(baseline, current)
    get(baseline, "metadata", Dict())["backend"] ==
        get(current, "metadata", Dict())["backend"] ||
        error("resource snapshots use different GPU backends")
    get(baseline, "metadata", Dict())["device"] ==
        get(current, "metadata", Dict())["device"] ||
        error("resource snapshots target different devices")

    failures = String[]
    gates = baseline["gates"]
    baseline_kernels = baseline["kernels"]
    current_kernels = current["kernels"]
    for (name, baseline_kernel) in baseline_kernels
        haskey(current_kernels, name) || begin
            push!(failures, "missing kernel $name in current snapshot")
            continue
        end
        _compare_kernel!(failures, name, baseline_kernel, current_kernels[name], gates)
    end
    return failures
end

function main(args)
    length(args) == 2 || error(
        "usage: julia check_kernel_resources.jl BASELINE.toml CURRENT.toml",
    )
    baseline = load_resource_snapshot(args[1])
    current = load_resource_snapshot(args[2])
    failures = compare_resource_snapshots(baseline, current)
    for failure in failures
        @printf(stderr, "RESOURCE_GATE_FAILURE %s\n", failure)
    end
    isempty(failures) || error("kernel resource gate failed")
    kernel_count = length(baseline["kernels"])
    println("RESOURCE_GATE_PASSED kernels=$kernel_count")
    return nothing
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    KernelResourceGate.main(ARGS)
end
