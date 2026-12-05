# Facade entrypoint preserving structured ghost-coordinate expansion and
# SCMM metric computation/cache helpers in exact load order.
Base.include(@__MODULE__, joinpath(@__DIR__, "structured_ghost_expansion.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "structured_scmm_metrics.jl"))
