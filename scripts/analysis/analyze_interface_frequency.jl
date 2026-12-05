# analyze_interface_frequency.jl
#
# Frequency analysis of the pressure oscillation at the B0/B2 interface.
# Extracts the pressure along the k-direction (azimuthal) at the interface
# for a fixed axial position, then computes the FFT to identify whether
# the oscillation is 2Δ (checkerboard) or long-wave.

using HDF5
using Printf
using Statistics

# Manual DFT (no FFTW dependency)
function dft_amplitude(signal::Vector{Float64})
    N = length(signal)
    centered = signal .- mean(signal)
    amps = Float64[]
    for mode in 0:N÷2
        re = sum(centered[k] * cos(2π*mode*(k-1)/N) for k in 1:N)
        im = sum(centered[k] * sin(2π*mode*(k-1)/N) for k in 1:N)
        push!(amps, 2*sqrt(re^2+im^2)/N)
    end
    return amps
end

const plt_dir = length(ARGS) >= 1 ? ARGS[1] : "PLT"
const step_str = length(ARGS) >= 2 ? ARGS[2] : "1000"

# Load interior-only pressure snapshots (plt-*-b*.h5 contain no ghost cells)
p0 = h5read(joinpath(plt_dir, "plt-$(step_str)-b0.h5"), "p")
p2 = h5read(joinpath(plt_dir, "plt-$(step_str)-b2.h5"), "p")

Nx0_int, Ny0_int, Nz0_int = size(p0)
j0_last = Ny0_int
j2_first = 1

# ── Extract pressure along k at fixed i, for both B0 and B2 sides ──
# Pick i = 10%, 50%, 90% of domain
for i_frac_label in [("inlet", 0.1), ("mid", 0.5), ("outlet", 0.9)]
    label, i_frac = i_frac_label
    i0 = clamp(round(Int, i_frac * Nx0_int), 1, Nx0_int)
    p_b0_k = Float64[p0[i0, j0_last, k] for k in 1:Nz0_int]
    p_b2_k = Float64[p2[i0, j2_first, k] for k in 1:Nz0_int]
    Δp_k = p_b2_k .- p_b0_k

    println("=" ^ 70)
    println("Axial position: $label (i=$i0, $(round(i_frac*100,digits=0))% of domain)")
    println("=" ^ 70)
    println("  Nz_interior = $Nz0_int")
    println("  p_B0 range: [$(round(minimum(p_b0_k),digits=2)), $(round(maximum(p_b0_k),digits=2))]")
    println("  p_B2 range: [$(round(minimum(p_b2_k),digits=2)), $(round(maximum(p_b2_k),digits=2))]")
    println("  Δp range:   [$(round(minimum(Δp_k),digits=2)), $(round(maximum(Δp_k),digits=2))]")
    println("  Δp mean:    $(round(mean(Δp_k),digits=4))")
    println("  Δp std:     $(round(std(Δp_k),digits=4))")
    println()

    # ── Print Δp as a function of k index to see the pattern ──
    println("  Δp(k) profile:")
    for (idx, val) in enumerate(Δp_k)
        bar = repeat("█", max(1, round(Int, abs(val) / 2)))
        sign_char = val >= 0 ? "+" : "-"
        @printf("    k=%2d: %+8.3f %s%s\n", idx, val, sign_char, bar)
    end
    println()

    # ── DFT of Δp(k) ──
    N = length(Δp_k)
    amps = dft_amplitude(Δp_k)
    half = N ÷ 2
    println("  DFT amplitude (modes 0..$half):")
    for mode in 0:min(half, 8)
        wl = mode == 0 ? N : N ÷ mode
        @printf("    mode %2d (wavelength=%2d cells): amplitude=%8.4f\n",
                mode, wl, amps[mode+1])
    end
    # Find dominant mode
    max_mode = argmax(amps[2:half+1])
    println("  Dominant mode: $(max_mode) (wavelength = $(N ÷ max_mode) cells)")
    if max_mode <= 1
        println("  → LONG WAVE (1-2 cycles across interface)")
    elseif N ÷ max_mode <= 2
        println("  → 2Δ CHECKERBOARD (alternating sign each cell)")
    elseif N ÷ max_mode <= 4
        println("  → 4Δ mode (short wave)")
    else
        println("  → Medium wave")
    end
    println()
end

# ── Also check Δp along i (axial) at fixed k ──
println("=" ^ 70)
println("Axial frequency analysis (fixed k=27, varying i)")
println("=" ^ 70)
k0 = clamp(div(Nz0_int, 2), 1, Nz0_int)
Δp_i = Float64[p2[i, j2_first, k0] - p0[i, j0_last, k0] for i in 1:Nx0_int]
println("  Δp(i) at k=$(k0):")
for (idx, val) in enumerate(Δp_i)
    if idx % 20 == 1 || idx == length(Δp_i)
        @printf("    i=%3d: %+8.3f\n", idx, val)
    end
end
N_i = length(Δp_i)
amps_i = dft_amplitude(Δp_i)
half_i = N_i ÷ 2
println("\n  DFT amplitude (first 10 modes):")
for mode in 1:min(10, half_i)
    @printf("    mode %3d (wavelength=%4d cells): amplitude=%8.4f\n",
            mode, N_i ÷ mode, amps_i[mode+1])
end
max_mode_i = argmax(amps_i[2:half_i+1])
println("  Dominant axial mode: $(max_mode_i) (wavelength = $(N_i ÷ max_mode_i) cells)")
