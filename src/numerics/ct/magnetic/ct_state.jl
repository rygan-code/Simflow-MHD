# Facade entrypoint preserving the exact inclusion order of CT state algebra,
# POINT6 recovery, and characteristic reconstruction helpers.
Base.include(@__MODULE__, joinpath(@__DIR__, "ct_state_emf_thermo.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "ct_state_point6.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "ct_state_characteristic.jl"))
