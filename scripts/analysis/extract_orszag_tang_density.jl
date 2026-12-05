# scripts/analysis/extract_orszag_tang_density.jl
# Extract density field from 2D Orszag-Tang PLT snapshots and report min/max/mean.
#
# Usage: julia scripts/analysis/extract_orszag_tang_density.jl <plt_dir>
# Reads all plt-*-b0.h5 files in <plt_dir>, extracts the "rho" dataset, and
# prints summary statistics. ParaView can load the .xmf files directly for
# visualization; this script is for quick numerical verification.

using HDF5
using Printf
using Statistics

function _plt_xmf_time(plt_dir::AbstractString, tt::Integer)
    xmf_path = joinpath(plt_dir, "plt-$(tt).xmf")
    isfile(xmf_path) || return NaN
    m = match(r"<Time\s+Value=\"([^\"]+)\"", read(xmf_path, String))
    m === nothing && return NaN
    v = tryparse(Float64, m.captures[1])
    return v === nothing ? NaN : v
end

plt_dir = length(ARGS) >= 1 ? ARGS[1] : "PLT"

files = filter(f -> occursin(r"plt-\d+-b0\.h5$", f), readdir(plt_dir))
if isempty(files)
    println("No plt-*-b0.h5 files found in $plt_dir")
    exit(1)
end

println("=" ^ 60)
println("2D Orszag-Tang density snapshots in: $plt_dir")
println("=" ^ 60)

for fname in sort(files, by=f -> parse(Int, match(r"plt-(\d+)", f).captures[1]))
    tt = parse(Int, match(r"plt-(\d+)", fname).captures[1])
    t = _plt_xmf_time(plt_dir, tt)
    path = joinpath(plt_dir, fname)
    h5open(path, "r") do h
        ρ  = read(h["rho"])
        # ρ is (Nx, Ny, Nz) interior; collapse z for 2D (quasi-2D, Nz=8)
        ρ_2d = dropdims(mean(ρ, dims=3), dims=3)   # (Nx, Ny)
        @printf("  %-22s step=%-8d t=%.4f  ρ: min=%.4f max=%.4f mean=%.4f  (2D avg over z)\n",
                fname, tt, t, minimum(ρ_2d), maximum(ρ_2d), mean(ρ_2d))
    end
end
println("=" ^ 60)
println("Open the .xmf files in ParaView for density contour visualization.")
