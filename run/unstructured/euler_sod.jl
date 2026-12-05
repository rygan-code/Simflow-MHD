# euler_sod.jl — Sod shock tube on unstructured Cartesian mesh
# Entry point for the unstructured FVM branch
#
# Usage: julia -t auto run/unstructured/euler_sod.jl
# Or:    julia run/unstructured/euler_sod.jl  (single-threaded)
#
# This script is self-contained — it includes the shared infrastructure
# and the unstructured branch files directly, without touching solver.jl.

# ── GPU backend selection ──
# Uncomment one of the following:
# using CUDA          # NVIDIA GPU
# using AMDGPU       # AMD GPU
# (neither → CPU multi-threaded backend)

# ── Physics constants (normally in physics.jl, but we define inline
#    to avoid pulling in structured-specific deps) ──
const FT = Float64
const equation_type = :compressible
const Ncons = 5   # ρ, ρu, ρv, ρw, ρE
const Nprim = 6   # ρ, u, v, w, p, T

# ── Gas properties (non-dimensional for Sod: p~1, ρ~1) ──
const γ   = FT(1.4)
const Rg  = FT(1.0)     # non-dimensional gas constant (p = ρ*Rg*T)
const Tw  = FT(0.0)     # no wall temperature (disables T clamp for non-dim)
const Pr  = FT(0.72)

# ── Solver parameters ──
const mesh_type = :unstructured
const test_case = "Sod"
const reconstruction_order = 2     # 1 = first-order, 2 = second-order MUSCL
const splitMethodID = Int32(0)     # 0=Rusanov, 1=HLLC
const CFL = FT(0.4)
const Time = FT(0.2)
const maxStep = 5000
const step_plt = 500
const out_dir = "PLT_UNSTRUCT"

# ── Mesh parameters ──
const nx = 200
const ny = 1
const nz = 1
const x0 = FT(0.0); const x1 = FT(1.0)
const y0 = FT(0.0); const y1 = FT(0.01)
const z0 = FT(0.0); const z1 = FT(0.01)

# ── BC types (from bc_types.jl) ──
# x: outflow on both ends (for Sod shock tube)
# y,z: zero_gradient (quasi-1D)
const bc_xlo = 11  # BC_ZERO_GRADIENT
const bc_xhi = 11  # BC_ZERO_GRADIENT
const bc_ylo = 11  # BC_ZERO_GRADIENT
const bc_yhi = 11  # BC_ZERO_GRADIENT
const bc_zlo = 11  # BC_ZERO_GRADIENT
const bc_zhi = 11  # BC_ZERO_GRADIENT

# ═════════════════════════════════════════════════════════════
# Include shared infrastructure (order matters!)
# ═════════════════════════════════════════════════════════════

# Get project root (two levels up from this file)
const PROJECT_ROOT = joinpath(@__DIR__, "..", "..")
using Simflow
Simflow.load_unstructured_solver_stack!(Main)

# ═════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════

function main()
    println("=" ^ 60)
    println("Unstructured FVM — Sod Shock Tube")
    println("=" ^ 60)
    print_gpu_backend_info()
    println("  Mesh: $nx × $ny × $nz Cartesian (unstructured representation)")
    println("  Order: $reconstruction_order")
    flux_name = splitMethodID == Int32(1) ? "HLLC" : "Rusanov"
    println("  Flux: $flux_name (splitMethodID=$splitMethodID)")
    println("  CFL: $CFL")
    println("  Time: $Time, maxStep: $maxStep")
    println("=" ^ 60)

    # Generate Cartesian unstructured mesh
    block = gen_cartesian_unstruct(
        nx, ny, nz,
        x0, x1, y0, y1, z0, z1,
        bc_xlo, bc_xhi, bc_ylo, bc_yhi, bc_zlo, bc_zhi)

    backend = select_spatial_backend(mesh_type)
    run_solver_backend!(
        backend, block, test_case, Time, maxStep, CFL,
        step_plt, out_dir, reconstruction_order, splitMethodID,
    )
end

main()
