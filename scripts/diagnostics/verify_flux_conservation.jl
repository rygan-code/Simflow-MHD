# verify_flux_conservation.jl
#
# Numerical experiment: compute the j-face flux at the B0/B2 shared interface
# from BOTH blocks independently, and check if they are equal (conserved) or
# not. This directly tests the hypothesis that identical normals cause flux
# non-conservation.
#
# Method:
#   1. Load mesh coords for B0 and B2
#   2. Set a uniform flow state (ρ=1, u=0, v=0, w=0, p=1)
#   3. Compute j-face normal + area at the shared interface (B0 j=Ny+1 = B2 j=1)
#   4. Compute the physical flux F(U)·n·A for both blocks
#   5. Compare: if F_B0 == F_B2 (same sign) → NOT conserved (both subtract)
#               if F_B0 == -F_B2 (opposite sign) → conserved (one adds, one subtracts)
#
# Then test with a NON-uniform state (pressure gradient across interface) to
# see if the Riemann solver produces consistent or inconsistent fluxes.

using HDF5
using Printf

const γ = 1.4
const NG = 4

# ── Load mesh ──
mesh_dir = "MESH_LEN15_COARSE"
x0 = h5read("$mesh_dir/mesh_b0.h5", "x"); y0 = h5read("$mesh_dir/mesh_b0.h5", "y"); z0 = h5read("$mesh_dir/mesh_b0.h5", "z")
x2 = h5read("$mesh_dir/mesh_b2.h5", "x"); y2 = h5read("$mesh_dir/mesh_b2.h5", "y"); z2 = h5read("$mesh_dir/mesh_b2.h5", "z")
Nx0, Ny0_nodes, Nz0_nodes = size(x0)  # (513, 55, 55) → Nx=512, Ny_nodes=55
Nx2, Ny2_nodes, Nz2_nodes = size(x2)

# ── Compute j-face normal + area at a sample point ──
function jface_metric(x, y, z, i, j, k)
    # 4 corners of j-face
    p1 = Float64[x[i,j,k],   y[i,j,k],   z[i,j,k]]
    p2 = Float64[x[i+1,j,k], y[i+1,j,k], z[i+1,j,k]]
    p3 = Float64[x[i+1,j,k+1], y[i+1,j,k+1], z[i+1,j,k+1]]
    p4 = Float64[x[i,j,k+1], y[i,j,k+1], z[i,j,k+1]]
    # Edge vectors
    d1 = p2 .- p1  # along i
    d2 = p4 .- p1  # along k
    # Normal = cross(d1, d2) / |cross|
    cr = [d1[2]*d2[3]-d1[3]*d2[2], d1[3]*d2[1]-d1[1]*d2[3], d1[1]*d2[2]-d1[2]*d2[1]]
    area = sqrt(cr[1]^2 + cr[2]^2 + cr[3]^2)
    n = cr ./ area
    return n, area
end

# ── Physical flux F(U)·n for Euler ──
function euler_flux_n(U, n, γ)
    ρ, ρu, ρv, ρw, ρE = U
    u, v, w = ρu/ρ, ρv/ρ, ρw/ρ
    p = (γ-1)*(ρE - 0.5*ρ*(u^2+v^2+w^2))
    un = u*n[1] + v*n[2] + w*n[3]
    # F·n = (ρ*un, ρu*un + p*nx, ρv*un + p*ny, ρw*un + p*nz, (ρE+p)*un)
    return [ρ*un, ρu*un + p*n[1], ρv*un + p*n[2], ρw*un + p*n[3], (ρE+p)*un]
end

# ── Simple Rusanov flux (for comparison) ──
function rusanov_flux(UL, UR, n, γ)
    FL = euler_flux_n(UL, n, γ)
    FR = euler_flux_n(UR, n, γ)
    ρL = UL[1]; uL = UL[2]/ρL; vL = UL[3]/ρL; wL = UL[4]/ρL
    pL = (γ-1)*(UL[5] - 0.5*ρL*(uL^2+vL^2+wL^2))
    cL = sqrt(γ*pL/ρL)
    ρR = UR[1]; uR = UR[2]/ρR; vR = UR[3]/ρR; wR = UR[4]/ρR
    pR = (γ-1)*(UR[5] - 0.5*ρR*(uR^2+vR^2+wR^2))
    cR = sqrt(γ*pR/ρR)
    un_L = uL*n[1]+vL*n[2]+wL*n[3]
    un_R = uR*n[1]+vR*n[2]+wR*n[3]
    λmax = max(abs(un_L)+cL, abs(un_R)+cR)
    f = 0.5 .* (FL .+ FR) .- 0.5*λmax .* (UR .- UL)
    return f
end

# ═══════════════════════════════════════════════════════════════════
# Experiment 1: Uniform flow — flux should be zero (or identical)
# ═══════════════════════════════════════════════════════════════════
println("=" ^ 70)
println("Experiment 1: Uniform flow (ρ=1, u=0, p=1)")
println("=" ^ 70)

U_uniform = [1.0, 0.0, 0.0, 0.0, 1.0/(γ-1)]

i_s, k_s = 256, 27
n0, A0 = jface_metric(x0, y0, z0, i_s, Ny0_nodes, k_s)  # B0 j=55 (η+)
n2, A2 = jface_metric(x2, y2, z2, i_s, 1, k_s)          # B2 j=1  (η-)

F0 = euler_flux_n(U_uniform, n0, γ) .* A0
F2 = euler_flux_n(U_uniform, n2, γ) .* A2

println("  B0 η+ (j=$(Ny0_nodes)): n=$(round.(n0,digits=4)), A=$(round(A0,digits=6))")
println("  B2 η- (j=1):           n=$(round.(n2,digits=4)), A=$(round(A2,digits=6))")
println("  F_B0 = $(round.(F0,digits=8))")
println("  F_B2 = $(round.(F2,digits=8))")
println("  F_B0 == F_B2 ? $(F0 ≈ F2)")
println("  F_B0 == -F_B2 ? $(F0 ≈ -F2)")
println("  → If F_B0 == F_B2: both blocks subtract same flux → NOT conserved")
println("  → If F_B0 == -F_B2: opposite signs → conserved")

# ═══════════════════════════════════════════════════════════════════
# Experiment 2: Pressure gradient across interface
# B0 side: p=1.0, B2 side: p=1.2
# ═══════════════════════════════════════════════════════════════════
println("\n" * "=" ^ 70)
println("Experiment 2: Pressure jump (B0: p=1.0, B2: p=1.2)")
println("=" ^ 70)

U_B0 = [1.0, 0.0, 0.0, 0.0, 1.0/(γ-1)]       # p=1.0
U_B2 = [1.0, 0.0, 0.0, 0.0, 1.2/(γ-1)]       # p=1.2

# B0 at η+ face: UL = B0 interior, UR = B2 ghost (B2's first interior cell)
# B2 at η- face: UL = B0 ghost (B0's last interior cell), UR = B2 interior

# With B0's normal:
F_rusanov_B0 = rusanov_flux(U_B0, U_B2, n0, γ) .* A0
# With B2's normal:
F_rusanov_B2 = rusanov_flux(U_B0, U_B2, n2, γ) .* A2

println("  B0 computes: Rusanov(U_B0, U_B2, n_B0) * A_B0")
println("  B2 computes: Rusanov(U_B0, U_B2, n_B2) * A_B2")
println("  (Same L/R states because ghost exchange is symmetric)")
println()
println("  n_B0 = $(round.(n0,digits=4))")
println("  n_B2 = $(round.(n2,digits=4))")
println("  A_B0 = $(round(A0,digits=6))")
println("  A_B2 = $(round(A2,digits=6))")
println()
println("  F_B0 (Rusanov) = $(round.(F_rusanov_B0,digits=8))")
println("  F_B2 (Rusanov) = $(round.(F_rusanov_B2,digits=8))")
println()
println("  F_B0 == F_B2 ? $(F_rusanov_B0 ≈ F_rusanov_B2)")
println("  F_B0 == -F_B2 ? $(F_rusanov_B0 ≈ -F_rusanov_B2)")
println()

# What div.jl does:
# B0 last cell: U += (Fy[Ny] - Fy[Ny+1]) * J  →  subtracts Fy[interface] = F_B0
# B2 first cell: U += (Fy[1] - Fy[2]) * J      →  subtracts Fy[interface] = F_B2
# Net mass change at interface = -F_B0 - F_B2
# If F_B0 == F_B2: net = -2*F → both sides lose (NOT conserved)
# If F_B0 == -F_B2: net = 0 → conserved
net_flux = -(F_rusanov_B0[1] + F_rusanov_B2[1])
println("  div.jl behavior:")
println("    B0 subtracts F_B0, B2 subtracts F_B2")
println("    Net mass flux at interface = -(F_B0 + F_B2) = $(round(net_flux, digits=8))")
if abs(net_flux) > 1e-10
    println("    → NON-ZERO → flux NOT conserved! ($(round(net_flux, digits=6)) kg/step leaking)")
else
    println("    → ZERO → flux conserved ✓")
end

# ═══════════════════════════════════════════════════════════════════
# Experiment 3: What if we flip B2's normal?
# ═══════════════════════════════════════════════════════════════════
println("\n" * "=" ^ 70)
println("Experiment 3: With B2 normal FLIPPED (n_B2 = -n_B0)")
println("=" ^ 70)

n2_flipped = -n2
F_rusanov_B2_flipped = rusanov_flux(U_B0, U_B2, n2_flipped, γ) .* A2
println("  F_B2 (flipped) = $(round.(F_rusanov_B2_flipped,digits=8))")
println("  F_B0 == -F_B2(flipped) ? $(F_rusanov_B0 ≈ -F_rusanov_B2_flipped)")
net_flux_fixed = -(F_rusanov_B0[1] + F_rusanov_B2_flipped[1])
println("  Net mass flux with flip = $(round(net_flux_fixed, digits=10))")
if abs(net_flux_fixed) < 1e-10
    println("  → ZERO → flux conserved with flip ✓")
end
