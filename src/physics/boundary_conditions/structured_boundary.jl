# Facade entrypoint preserving structured boundary helpers, `_apply_bc!`,
# directional fill kernels, CT ghost finalizers, and dispatch driver.
Base.include(@__MODULE__, joinpath(@__DIR__, "structured_boundary_helpers.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "structured_boundary_apply.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "structured_boundary_dispatch.jl"))
