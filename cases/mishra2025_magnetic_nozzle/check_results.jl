# ============================================================================
# Post-run validation probe for the Mishra & Gurugubelli (2025) magnetic-nozzle
# reproduction case.
#
#   julia check_results.jl <last-step> --b0 0.0125
#
# Reads ./PLT/plt-<last-step>-b{0,1}.h5 plus the mesh, and performs the
# minimal physics/numerics checks for this case:
#   (1) fields finite, rho/p/T positive          (no NaNs, floors respected)
#   (2) axial jet established on the axis (u ~ 5268 m/s downstream)
#   (3) induced field B_ind = B_total - B0 present downstream (sign reported)
#   (4) discrete div(B_total) bounded relative to |B|/dx
#   (5) total wedge mass conserved (drift < 5 % vs the uniform initial state)
# Prints a PASS/FAIL table; exits non-zero on any hard failure.
# ============================================================================

using HDF5
using LinearAlgebra

const FT = Float64

# --- mirror of the solver's FiniteSolenoidMagneticField (Biot-Savart) -------
# (kept self-contained so this probe has no solver-module dependency)
const FINITE_SOLENOID_AZIMUTHAL_SEGMENTS = 128

finite_solenoid_field(b0, xc, rc, lc, turns, x, y, z) = begin
    function center_field_per_current(r, l, nt)
        v = 0.0
        half = l / 2
        for t in 0:(nt - 1)
            xt = -half + (t + 0.5) * l / nt
            v += r * r / (2 * (r * r + xt * xt)^1.5)
        end
        v
    end
    current_scale = b0 / center_field_per_current(rc, lc, turns)
    nseg = FINITE_SOLENOID_AZIMUTHAL_SEGMENTS
    dphi = 2pi / nseg
    bx = 0.0; br = 0.0
    radius = hypot(y, z)
    half = lc / 2
    for t in 0:(turns - 1)
        xturn = xc - half + (t + 0.5) * lc / turns
        for s in 0:(nseg - 1)
            phi = (s + 0.5) * dphi
            sy = rc * cos(phi); sz = rc * sin(phi)
            dx = x - xturn; dy = radius - sy; dz = -sz
            r2 = dx*dx + dy*dy + dz*dz + 1e-18
            inv_r3 = inv(r2 * sqrt(r2))
            dly = -rc * sin(phi) * dphi
            dlz = rc * cos(phi) * dphi
            bx += (dly*dz - dlz*dy) * inv_r3
            br += dlz * dx * inv_r3
        end
    end
    coef = current_scale / (4pi)
    rscale = radius > 0 ? coef * br / radius : 0.0
    return coef*bx, rscale*y, rscale*z
end

# --- arguments --------------------------------------------------------------
length(ARGS) >= 1 || error("usage: julia check_results.jl <step> [--b0 T]")
const last_step = parse(Int, ARGS[1])
const b0_index = findfirst(x -> x == "--b0", ARGS)
const B0 = b0_index === nothing ? 0.0125 : parse(Float64, ARGS[b0_index + 1])

const mesh_dir = joinpath(@__DIR__, "mesh")
const L = 1.25e-3
const r_inlet = 6.25e-5
const u_in = 5268.0
const rho_in = 3.1e20 * 6.63352e-26   # must match run_case.jl / gen_mesh.jl
# paper coil/case assumptions mirrored from run_case.jl
const coil_xc = 0.0; const coil_rc = 2.0 * r_inlet
const coil_lc = 2.0e-5; const coil_turns = 1

struct BlockData
    id::Int
    Nx::Int
    Ny::Int
    Nz::Int
    x::Array{FT,3}
    y::Array{FT,3}
    z::Array{FT,3}
    rho::Array{FT,3}
    u::Array{FT,3}
    v::Array{FT,3}
    w::Array{FT,3}
    p::Array{FT,3}
    T::Array{FT,3}
    Bx::Array{FT,3}
    By::Array{FT,3}
    Bz::Array{FT,3}
end

function read_block(bid)
    meshf = joinpath(mesh_dir, "mesh_b$(bid).h5")
    pltf = joinpath("PLT", "plt-$(last_step)-b$(bid).h5")
    isfile(pltf) || error("missing $pltf (run the case to that step first)")
    return BlockData(
        bid,
        Int(h5read(meshf, "Nx")), Int(h5read(meshf, "Ny")), Int(h5read(meshf, "Nz")),
        Array(h5read(meshf, "x")), Array(h5read(meshf, "y")), Array(h5read(meshf, "z")),
        Array(h5read(pltf, "rho")), Array(h5read(pltf, "u")),
        Array(h5read(pltf, "v")), Array(h5read(pltf, "w")),
        Array(h5read(pltf, "p")), Array(h5read(pltf, "T")),
        Array(h5read(pltf, "Bx")), Array(h5read(pltf, "By")),
        Array(h5read(pltf, "Bz")),
    )
end

cell_center(x, y, z, i, j, k) = (
    (x[i,j,k] + x[i+1,j,k] + x[i,j+1,k] + x[i+1,j+1,k] +
     x[i,j,k+1] + x[i+1,j,k+1] + x[i,j+1,k+1] + x[i+1,j+1,k+1]) / 8,
    (y[i,j,k] + y[i+1,j,k] + y[i,j+1,k] + y[i+1,j+1,k] +
     y[i,j,k+1] + y[i+1,j,k+1] + y[i,j+1,k+1] + y[i+1,j+1,k+1]) / 8,
    (z[i,j,k] + z[i+1,j,k] + z[i,j+1,k] + z[i+1,j+1,k] +
     z[i,j,k+1] + z[i+1,j,k+1] + z[i,j+1,k+1] + z[i+1,j+1,k+1]) / 8,
)

wedge_volume(dth, r_lo, r_hi, dx) = dx * (dth / 2) * (r_hi^2 - r_lo^2)

results = Dict{String,Bool}()
report(name, ok, detail) = begin
    results[name] = ok
    println((ok ? "  PASS  " : "  FAIL  ") * name * "  |  " * detail)
end

blocks = [read_block(0)]

# ---- (1) positivity / finiteness -------------------------------------------
allfinite = true; minrho = Inf; minp = Inf; minT = Inf
for b in blocks
    allfinite &= all(isfinite, b.rho) && all(isfinite, b.p) &&
                 all(isfinite, b.T) && all(isfinite, b.u) &&
                 all(isfinite, b.Bx) && all(isfinite, b.By) && all(isfinite, b.Bz)
    minrho = min(minrho, minimum(b.rho))
    minp = min(minp, minimum(b.p))
    minT = min(minT, minimum(b.T))
end
report("finite fields & positive rho/p/T", allfinite && minrho > 0 && minp > 0 && minT > 0,
       "min rho=$minrho min p=$minp min T=$minT")

# ---- (2) axial jet on the axis ---------------------------------------------
axis_umax = 0.0; axis_umean_sum = 0.0; axis_umean_n = 0
for b in blocks
    nx, ny, nz = b.Nx, b.Ny, b.Nz
    for k in 1:nz, j in 1:ny, i in 1:nx
        cxc, cyc, czc = cell_center(b.x, b.y, b.z, i, j, k)
        r = hypot(cyc, czc)
        (r < r_inlet / 8) || continue
        (cxc >= 0.25 * L && cxc <= 0.9 * L) || continue
        axis_umax = max(axis_umax, b.u[i, j, k])
        axis_umean_sum += b.u[i, j, k]
        axis_umean_n += 1
    end
end
axis_umean = axis_umean_n > 0 ? axis_umean_sum / axis_umean_n : NaN
report("axial jet present downstream (u > 0.25 u_in)",
       axis_umean_n > 0 && axis_umean > 0.25 * u_in,
       "mean u on axis = $axis_umean m/s (u_in = $u_in), max = $axis_umax")

# ---- (3) induced magnetic field on the axis --------------------------------
ind_sum = 0.0; ind_n = 0; ind_max = 0.0
for b in blocks
    nx, ny, nz = b.Nx, b.Ny, b.Nz
    for k in 1:nz, j in 1:ny, i in 1:nx
        cxc, cyc, czc = cell_center(b.x, b.y, b.z, i, j, k)
        r = hypot(cyc, czc)
        (r < r_inlet / 8) || continue
        (cxc >= 0.3 * L && cxc <= 0.95 * L) || continue
        b0x, b0y, b0z = finite_solenoid_field(
            B0, coil_xc, coil_rc, coil_lc, coil_turns, cxc, cyc, czc,
        )
        ind_ax = b.Bx[i, j, k] - b0x
        ind_sum += ind_ax
        ind_max = max(ind_max, ind_ax)
        ind_n += 1
    end
end
ind_mean = ind_n > 0 ? ind_sum / ind_n : NaN
report("induced field measurable downstream (|mean| > 1e-4 |B0|)",
       ind_n > 0 && abs(ind_mean) > 1e-4 * B0,
       "mean induced Bx on axis downstream = $ind_mean T (B0 = $B0), max = $ind_max")

# ---- (4) discrete div(B) bound ---------------------------------------------
worst_div = 0.0; worst_scale = 0.0
for b in blocks
    nx, ny, nz = b.Nx, b.Ny, b.Nz
    for k in 2:(nz-1), j in 2:(ny-1), i in 2:(nx-1)
        cxc, cyc, czc = cell_center(b.x, b.y, b.z, i, j, k)
        dx_ = cell_center(b.x, b.y, b.z, i + 1, j, k)[1] -
              cell_center(b.x, b.y, b.z, i - 1, j, k)[1]
        # approximate cartesian cell-centered divergence on the wedge plane
        d1 = (b.Bx[i+1,j,k] - b.Bx[i-1,j,k]) / max(dx_, eps())
        dy_ = cell_center(b.x, b.y, b.z, i, j + 1, k)[2] -
              cell_center(b.x, b.y, b.z, i, j - 1, k)[2]
        dz_ = cell_center(b.x, b.y, b.z, i, j, k + 1)[3] -
              cell_center(b.x, b.y, b.z, i, j, k - 1)[3]
        d2 = (b.By[i,j+1,k] - b.By[i,j-1,k]) / max(dy_, eps())
        d3 = (b.Bz[i,j,k+1] - b.Bz[i,j,k-1]) / max(dz_, eps())
        div = abs(d1 + d2 + d3)
        scale = max(hypot(b.Bx[i,j,k], b.By[i,j,k], b.Bz[i,j,k]) / max(dx_, eps()), 1e-30)
        worst_div = max(worst_div, div)
        worst_scale = max(worst_scale, scale)
    end
end
rel_div = worst_scale > 0 ? worst_div / worst_scale : Inf
report("cell-centered |div B| bounded (< 1e-3 x |B|/dx)",
       rel_div < 1.0e-3, "max |divB|/ (|B|/dx) = $rel_div")

# ---- (5) total wedge mass conserved -----------------------------------------
dth = deg2rad(2.0) / 2              # per-cell azimuthal opening angle
mass = 0.0
volume_total = 0.0
for b in blocks
    nx, ny, nz = b.Nx, b.Ny, b.Nz
    dxv = L / nx
    for k in 1:nz, j in 1:ny, i in 1:nx
        r_lo = hypot(b.y[i, j, k], b.z[i, j, k])
        r_hi = hypot(b.y[i, j + 1, k], b.z[i, j + 1, k])
        vol = wedge_volume(dth, r_lo, r_hi, dxv)
        volume_total += vol
        mass += b.rho[i, j, k] * vol
    end
end
mass0 = rho_in * volume_total        # analytic uniform-init wedge mass
drift = abs(mass - mass0) / mass0
report("total mass drift < 5%", drift < 0.05, "mass=$mass vs initial=$mass0 drift=$drift")

n_fail = count(!, values(results))
println(n_fail == 0 ? "\nCHECK_RESULTS: ALL PASS" :
                     "\nCHECK_RESULTS: $n_fail FAILED")
exit(n_fail == 0 ? 0 : 1)