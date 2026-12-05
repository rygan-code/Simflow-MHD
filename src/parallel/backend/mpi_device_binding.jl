if !isdefined(@__MODULE__,:_mpi_gather_objects)
    include(joinpath(@__DIR__,"..","mpi_object_collectives.jl"))
end

function plan_device_binding(visible, current; policy=:auto)
    policy in (:auto, :preserve) || error("device binding policy must be auto or preserve")
    length(visible) == length(current) || error("inconsistent device inventory")
    all(current[rank] in visible[rank] for rank in eachindex(current)) ||
        error("current device is absent from visible inventory")
    length(unique(current)) == length(current) && return copy(current)
    policy == :preserve && error("preserved device bindings collide on one physical device")
    owners = Dict{String,Int}()
    function assign(rank, visited)
        candidates = unique(vcat([current[rank]], visible[rank]))
        for device in candidates
            device in visited && continue
            if !haskey(owners, device)
                owners[device] = rank
                return true
            end
        end
        for device in candidates
            device in visited && continue
            push!(visited, device)
            if assign(owners[device], visited)
                owners[device] = rank
                return true
            end
        end
        return false
    end
    for rank in eachindex(current)
        assign(rank, Set{String}()) || error("not enough distinct visible physical GPUs for node-local ranks")
    end
    result = similar(current)
    for (device, rank) in owners
        result[rank] = device
    end
    return result
end

function bind_node_local_devices!(mpi, inventory, select!; comm=mpi.COMM_WORLD, policy=:auto)
    shared = mpi.Comm_split_type(comm, mpi.COMM_TYPE_SHARED, 0)
    local_error = ""
    selected = nothing
    try
        record = try
            visible, current = inventory()
            (visible=String.(visible), current=String(current), policy=policy, error="")
        catch exception
            (visible=String[], current="", policy=policy, error=sprint(showerror, exception))
        end
        records = _mpi_gather_objects(mpi,record,shared;root=0)
        decision = if mpi.Comm_rank(shared) == 0
            try
                all(isempty(item.error) for item in records) || error(join([item.error for item in records], "; "))
                all(item.policy == policy for item in records) || error("inconsistent node-local binding policies")
                (devices=plan_device_binding([item.visible for item in records],
                    [item.current for item in records]; policy=policy), error="")
            catch exception
                (devices=String[], error=sprint(showerror, exception))
            end
        else
            nothing
        end
        decision = mpi.bcast(decision, shared; root=0)
        local_error = decision.error
        if isempty(local_error)
            selected = decision.devices[mpi.Comm_rank(shared)+1]
            try
                selected == record.current || select!(selected)
                _, actual = inventory()
                actual == selected || error("device selection did not take effect")
            catch exception
                local_error = sprint(showerror, exception)
            end
        end
        failed = mpi.Allreduce(!isempty(local_error), mpi.LOR, comm)
        failed && error(isempty(local_error) ? "device binding failed on another rank" : local_error)
        return selected
    finally
        mpi.free(shared)
    end
end

"""Physical PCI domain/bus/device identity using the retained HIP properties API.
The PCI function number is unavailable here and is not inferred.
"""
function _rocm_physical_device_id(package, device)
    try
        properties = package.HIP.properties(device)
        numbers = map(name -> Int(getproperty(properties, name)), (:pciDomainID, :pciBusID, :pciDeviceID))
        if all(value -> value >= 0, numbers)
            fields = map((value, width) -> lpad(string(value; base=16), width, '0'), numbers, (4, 2, 2))
            return "pci-domain-bus-device:" * join(fields, ':')
        end
    catch
    end
    if isdefined(package, :device_id)
        return "rocm-device-id:" * string(Int(package.device_id(device)))
    elseif isdefined(package, :HIP) && isdefined(package.HIP, :device_id)
        return "rocm-device-id:" * string(Int(package.HIP.device_id(device)))
    elseif hasproperty(device, :device_id)
        return "rocm-device-id:" * string(Int(device.device_id))
    end
    throw(ArgumentError("invalid HIP PCI domain/bus/device properties"))
end

function bind_mpi_device!(backend::Symbol, target::Module; environment=ENV)
    backend == :cpu && return nothing
    mpi = getproperty(target, :MPI)
    mpi.Initialized() || error("initialize MPI before binding devices")
    package = getproperty(target, backend == :cuda ? :CUDA : :AMDGPU)
    physical_id = if backend == :cuda
        device -> string(package.uuid(device))
    else
        device -> _rocm_physical_device_id(package,device)
    end
    inventory = () -> (physical_id.(collect(package.devices())), physical_id(package.device()))
    select! = identity -> package.device!(only(filter(device -> physical_id(device) == identity,
        collect(package.devices()))))
    return bind_node_local_devices!(mpi, inventory, select!;
        policy=Symbol(lowercase(get(environment, "OPENCFD_DEVICE_BINDING", "auto"))))
end
