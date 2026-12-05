function resolve_requested_device(configured::Symbol; environment=ENV)
    override=lowercase(get(environment,"OPENCFD_DEVICE",""))
    requested=configured==:auto && !isempty(override) ? Symbol(override) : configured
    requested in (:auto,:cpu,:cuda,:rocm) || throw(ArgumentError(
        "device must be auto, cpu, cuda, or rocm; got $requested"))
    return requested
end

function _load_cuda!(target::Module)
    Core.eval(target,:(using CUDA))
    Core.eval(target,:(CUDA.functional())) ||
        error("CUDA was requested but is not functional")
    return :cuda
end

function _load_rocm!(target::Module)
    Core.eval(target,:(using AMDGPU))
    Core.eval(target,:(AMDGPU.functional())) ||
        error("ROCm was requested but is not functional")
    Core.eval(target,:(AMDGPU.device()))
    return :rocm
end

function activate_requested_device!(configured::Symbol; environment=ENV, target::Module=Main)
    requested=resolve_requested_device(configured;environment=environment)
    requested==:cpu && return :cpu
    requested==:cuda && return _load_cuda!(target)
    requested==:rocm && return _load_rocm!(target)
    try
        return _load_cuda!(target)
    catch
    end
    try
        return _load_rocm!(target)
    catch
    end
    return :cpu
end
