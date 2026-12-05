# CT topology and MPI synchronization stack.
if !isdefined(@__MODULE__, :_structured_masked_cart_shift)
    include(joinpath(@__DIR__, "..", "halo", "structured_rank_halo.jl"))
end

include(joinpath(@__DIR__, "ct_sync_types.jl"))
include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "ct_junction_topology.jl"))
include(joinpath(@__DIR__, "ct_interface_sync.jl"))
include(joinpath(@__DIR__, "ct_junction_sync.jl"))
include(joinpath(@__DIR__, "..", "halo", "ct_face_halo.jl"))
include(joinpath(@__DIR__, "structured_metric_sync.jl"))
include(joinpath(@__DIR__, "..", "..", "mesh", "structured", "structured_metric_closure.jl"))
