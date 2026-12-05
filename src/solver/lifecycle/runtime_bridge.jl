# Centralized world-age bridge for host-layer dynamic runtime modules and
# lazily loaded MPI/backend modules without importing MPI/GPU packages at
# Simflow package load time.
@inline _runtime_isdefined(mod::Module, name::Symbol)::Bool = Base.invokelatest(isdefined, mod, name)
@inline _runtime_binding(mod::Module, name::Symbol) = Base.invokelatest(getfield, mod, name)
@inline _runtime_get(mod::Module, name::Symbol, default) =
    _runtime_isdefined(mod, name) ? _runtime_binding(mod, name) : default
@inline _runtime_invoke(fn, args...; kwargs...) = Base.invokelatest(fn, args...; kwargs...)
@inline _runtime_call(mod::Module, name::Symbol, args...; kwargs...) =
    _runtime_invoke(_runtime_binding(mod, name), args...; kwargs...)
@inline _mpi_call(mpi::Module, name::Symbol, args...; kwargs...) =
    _runtime_call(mpi, name, args...; kwargs...)
_mpi_abort_handler(mpi::Module, comm, code::Integer=99) =
    (domain, envelope) -> _mpi_call(mpi, :Abort, comm, Int(code))

# Backward-compatible aliases used by existing lifecycle code and tests.
const _case_binding = _runtime_binding
const _case_isdefined = _runtime_isdefined
