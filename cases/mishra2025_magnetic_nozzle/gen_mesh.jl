# ============================================================================
# Mesh generator for the Mishra & Gurugubelli (2025) magnetic-nozzle
# reproduction case (isolated case directory).
#
# Geometry (paper Fig. 4): r-z axisymmetric domain 0.00125 x 0.00125 m;
# axis r = 0 along the bottom; inlet duct radius 6.25e-5 m at the bottom-left
# corner; left wall above the inlet = slip/dielectric; top & right outlets.
# The inlet/wall split lives on the single axial face via
# BC_MHD_AXIS_INLET_DIELECTRIC.
#
# Two mesh variants (both single block N x N x NTHETA):
#   * default : 2.5-D CARTESIAN SLAB  -- uniform hex cells, r = y, front/back
#               faces periodic.  The equations are Cartesian (no r-weighted
#               volumes), so this is a documented 2.5-D approximation of the
#               axisymmetric case (see docs/reproduction_notes.md §3).  It
#               RUNS: no axis ring, so the structured CT scheme is stable.
#   * --wedge : faithful r-z WEDGE around the axis (2 cells azimuthal across a
#               15 deg sector, periodic front/back, one-cell pilot cut at the
#               axis).  Physically exact r-weighted volumes, BUT the repo's
#               structured CT currently produces a NaN at the axis-adjacent
#               cell ring on the first step (documented blocker, §5.7).
#
# Run:
#   julia gen_mesh.jl             # Cartesian slab, 110/side
#   julia gen_mesh.jl --tiny      # Cartesian slab, 100/side (fast smoke)
#   julia gen_mesh.jl --paper     # Cartesian slab, 220/side
#   julia gen_mesh.jl --wedge     # faithful r-z wedge (CT-blocked)
# Output: ./mesh/{mesh_b0.h5, block_connectivity.h5}
# ============================================================================

using HDF5
using LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "src", "mesh", "topology", "structured_interface_transform.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "physics", "boundary_conditions", "boundary_types.jl"))

const NG = 4                       # ghost layers (solver-convention)
const paper = "--paper" in ARGS
const tiny = "--tiny" in ARGS
const wedge = "--wedge" in ARGS
const N = paper ? 220 : tiny ? 100 : 110     # 110/220 = paper grids

# --- Geometry (SI) ---------------------------------------------------------
const L = 1.25e-3             # domain side length [m]  (paper: 0.00125)
const r_inlet = 6.25e-5       # inlet duct radius [m]   (paper: 0.0000625)
const NTHETA = 2              # cells in the azimuthal/thickness direction
const THETA_WEDGE = deg2rad(15.0)   # wedge angle [rad], --wedge only
# Axis pilot cut (--wedge only): the metric pipeline requires strictly
# positive face areas and the CT scheme cannot take the extreme thin near-axis
# ring, so the singular wedge edge at r=0 is cut at a one-cell radius
# r0 = L/N.  (The wedge variant is CT-blocked regardless; see §5.7.)
const r_axis_cut = L / N

# --- Case parameters (bc_params; coil entries canonicalized at runtime) -----
const rho_in = 3.1e20 * 6.63352e-26       # n_e=3.1e20 m^-3 * m_Ar (assumption,
                                         #   beta~1 at B0=0.025 T; keep in
                                         #   lockstep with run_case.jl)
const T_in = 5.0 * 11604.51812           # 5 eV -> K (paper)
const u_in = 5268.0                      # axial inlet velocity [m/s] (paper)
const B0_ref = 0.0125                    # placeholder coil normalization [T]

const out_dir = joinpath(@__DIR__, "mesh")
mkpath(out_dir)

# --- Coordinates ------------------------------------------------------------
if wedge
    # faithful r-z wedge: x axial, y = r cos(theta), z = r sin(theta),
    # r in [r_axis_cut, L], theta in [0, THETA_WEDGE]
    function build_coords()
        x = zeros(Float64, N + 1, N + 1, NTHETA + 1)
        y = similar(x); z = similar(x)
        for k in 1:(NTHETA + 1), j in 1:(N + 1), i in 1:(N + 1)
            x[i, j, k] = L * (i - 1) / N
            rv = r_axis_cut + (L - r_axis_cut) * (j - 1) / N
            th = THETA_WEDGE * (k - 1) / NTHETA
            y[i, j, k] = rv * cos(th)
            z[i, j, k] = rv * sin(th)
        end
        return x, y, z
    end
    cell_vol(i, j, k) = (begin
        r_lo = hypot(y0[i, j, k], z0[i, j, k])
        r_hi = hypot(y0[i, j + 1, k], z0[i, j + 1, k])
        (L / N) * (THETA_WEDGE / NTHETA / 2) * (r_hi^2 - r_lo^2)
    end)
else
    # 2.5-D Cartesian slab: x axial, y = r in [0, L], z thickness.
    # Athena++ uses x3max=L/N with NTHETA cells, so DZ is the cell
    # thickness and the complete periodic slab is NTHETA*DZ=L/N.
    # Front/back faces are periodic.  r is read in the inlet/wall BC as
    # hypot(y,z) ~= y (z << y away from the axis).
    const DZ = L / (N * NTHETA)
    function build_coords()
        x = zeros(Float64, N + 1, N + 1, NTHETA + 1)
        y = similar(x); z = similar(x)
        for k in 1:(NTHETA + 1), j in 1:(N + 1), i in 1:(N + 1)
            x[i, j, k] = L * (i - 1) / N
            y[i, j, k] = L * (j - 1) / N
            z[i, j, k] = DZ * (k - 1)
        end
        return x, y, z
    end
    cell_vol(i, j, k) = (L / N) * (L / N) * DZ
end

x0, y0, z0 = build_coords()

h5open(joinpath(out_dir, "mesh_b0.h5"), "w") do file
    file["NG"] = Int32(NG)
    file["Nx"] = Int32(N)
    file["Ny"] = Int32(N)
    file["Nz"] = Int32(NTHETA)
    file["coords"] = cat(
        reshape(x0, 1, size(x0)...), reshape(y0, 1, size(y0)...),
        reshape(z0, 1, size(z0)...); dims=1,
    )
    file["x"] = x0; file["y"] = y0; file["z"] = z0
end

# --- Boundaries (single block) ----------------------------------------------
# face 1 (x-lo): axis inlet + dielectric wall;  2 (x-hi): outlet
# face 3 (y-lo): axis (r=0) symmetry;            4 (y-hi): outlet (top)
# face 5/6 (z-lo/z-hi): periodic (wedge-analog / slab)
face_bc = zeros(Int32, 1, 6)
face_bc[1, :] = Int32.([
    BC_MHD_AXIS_INLET_DIELECTRIC, BC_MHD_OUTFLOW_EXTERNAL_FIELD,
    BC_SYMMETRY, BC_MHD_OUTFLOW_EXTERNAL_FIELD, BC_PERIODIC, BC_PERIODIC,
])

bc_params = zeros(Float64, 1, 6, 20)
for face in 1:6
    bcp = view(bc_params, 1, face, :)
    bcp[BCP_MN_RHO0] = rho_in
    bcp[BCP_MN_T0] = T_in
    bcp[BCP_MN_B0] = B0_ref
    bcp[BCP_MN_XC] = 0.0                # coil center at inlet plane (assumption)
    bcp[BCP_MN_RB] = 2.0 * r_inlet      # coil radius around the inlet (assumption)
    bcp[BCP_MN_LB] = 2.0e-5             # coil axial length -> thin loop (assumption)
    bcp[BCP_MN_TURNS] = 1.0             # single-turn coil (assumption)
    bcp[BCP_MN_MODEL] = 0.0             # 0 = finite solenoid model
    bcp[BCP_MN_V0] = u_in               # inlet axial jet velocity
    bcp[BCP_MN_RIN] = r_inlet           # inlet duct radius (face 1)
end

h5open(joinpath(out_dir, "block_connectivity.h5"), "w") do file
    file["Nblocks"] = Int32(1)
    file["Nx_b"] = Int32[N]
    file["Ny_b"] = Int32[N]
    file["Nz_b"] = Int32[NTHETA]
    file["connectivity"] = zeros(Int32, 0, 4)   # single block: empty
    file["reverse_tan"] = zeros(Int32, 0)
    file["flip_normal"] = zeros(Int32, 0)
    file["face_bc"] = face_bc
    file["bc_params"] = bc_params
end

# ============================================================================
# Geometry self-checks
# ============================================================================
function run_geometry_checks()
    min_vol = Inf
    for k in 1:NTHETA, j in 1:N, i in 1:N
        v = cell_vol(i, j, k)
        min_vol = min(min_vol, v)
    end
    min_vol > 0 || error("non-positive cell volume")
    # axis (y-lo) face positive area
    axis_area = wedge ? r_axis_cut * (THETA_WEDGE / NTHETA) * (L / N) :
        (L / N) * DZ
    axis_area > 0 || error("axis face not positive")
    return min_vol, axis_area
end

min_vol, axis_area = run_geometry_checks()

println("MISHRA2025_NOZZLE_MESH dir=$(out_dir) N=$(N) blocks=1 " *
        "mode=$(wedge ? "wedge" : "cartesian-slab") " *
        "wedge_theta_deg=$(round(rad2deg(THETA_WEDGE), digits=3)) " *
        "axis_cut_r=$(wedge ? r_axis_cut : 0.0) inlet_radius=$r_inlet " *
        "min_volume=$min_vol axis_face_area=$axis_area")
println("  geometry self-checks: PASS")
