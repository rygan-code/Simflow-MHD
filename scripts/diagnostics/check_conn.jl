# =============================================================================
# check_conn.jl — Print a block's inter-block connectivity (current API)
#
# The legacy per-block `io.jl` bootstrap and `load_multi_block_connectivity(
# mesh_dir, Nblocks)` loader no longer exist. The structured solver reads
# `MESH/block_connectivity.h5` through `load_multiblock_connectivity(path)`
# from the structured solver stack (src/solver/lifecycle/structured_solver.jl) and
# This diagnostic uses that current file path and API.
# Note: `Connectivity` stores `(src_b, src_f, transform, image_translation)`.
#
# Usage:
#   julia --project=. scripts/diagnostics/check_conn.jl [mesh_dir] [block_id]
#
# Defaults: mesh_dir = "MESH_LEN15_COARSE", block_id = 3 (historical behavior).
# =============================================================================

const PROJECT_ROOT = abspath(joinpath(@__DIR__, "..", ".."))

if !isdefined(@__MODULE__, :Simflow)
    using Simflow
end
# Run-script feature flags that the solver stack expects at include time
# (mirrors the entry scripts' defaults; irrelevant for a topology-only
# diagnostic but required for the stack to load).  `resistive`, `ct_mode`
# and friends already default in equation_config.jl.
if !@isdefined(viscous)
    const viscous = false
end
if !@isdefined(weno_z)
    const weno_z = false
end
Simflow.load_structured_solver_stack!(@__MODULE__)

"""
    print_block_connectivity(mesh_dir, block_id=3)

Load `block_connectivity.h5` with the current `load_multiblock_connectivity`
API and print block `block_id`'s inter-block connections. Returns
`(Nblocks, connectivity, face_bc)` for programmatic reuse.
"""
function print_block_connectivity(mesh_dir::AbstractString, block_id::Integer=3)
    path = joinpath(mesh_dir, "block_connectivity.h5")
    isfile(path) || error(
        "block_connectivity.h5 not found at $path; pass an existing mesh " *
        "directory (e.g. `julia check_conn.jl <mesh_dir> [block_id]`)",
    )
    Nblocks, connectivity, face_bc, _bc_params, _Nx_b, _Ny_b, _Nz_b =
        load_multiblock_connectivity(path; world_rank=0)
    println("Mesh dir: $(abspath(mesh_dir))  (Nblocks = $Nblocks)")
    println("Block $block_id Connectivity:")
    for fid in 1:6
        conn = get(connectivity, (block_id, fid), nothing)
        if conn === nothing
            bc = get(face_bc, (block_id, fid), nothing)
            println(
                "  Face $fid -> no inter-block connection " *
                "(face_bc = $(bc === nothing ? "unset" : bc))",
            )
        else
            println(
                "Face $fid -> Block $(conn.src_b), Face $(conn.src_f) " *
                "(transform=$(conn.transform.source_for_destination), " *
                "image_translation=$(conn.image_translation))",
            )
        end
    end
    return Nblocks, connectivity, face_bc
end

# ─── Entry point (only when executed directly; safe to include() from tests) ───
if abspath(PROGRAM_FILE) == @__FILE__
    mesh_dir = isempty(ARGS) ? "MESH_LEN15_COARSE" : ARGS[1]
    block_id = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3
    print_block_connectivity(mesh_dir, block_id)
end