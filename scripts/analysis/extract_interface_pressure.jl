# extract_interface_pressure.jl
#
# Extract pressure at both sides of the B0/B2 and B0/B1 interblock interfaces
# from PLT output (supports both interior-only PLT arrays and legacy ghost-padded arrays).

using HDF5
using Printf

function _plt_interior_slice(field_arr, nx_int::Int, ny_int::Int, nz_int::Int, ng_fallback::Int)
    nx, ny, nz = size(field_arr)
    if (nx, ny, nz) == (nx_int, ny_int, nz_int)
        return field_arr
    elseif (nx, ny, nz) == (nx_int + 2ng_fallback, ny_int + 2ng_fallback, nz_int + 2ng_fallback)
        return @view field_arr[(ng_fallback + 1):(ng_fallback + nx_int),
                               (ng_fallback + 1):(ng_fallback + ny_int),
                               (ng_fallback + 1):(ng_fallback + nz_int)]
    else
        throw(DimensionMismatch(
            "PLT array size $(size(field_arr)) matches neither interior ($nx_int, $ny_int, $nz_int) " *
            "nor NG=$ng_fallback padded size ($(nx_int + 2ng_fallback), $(ny_int + 2ng_fallback), $(nz_int + 2ng_fallback))",
        ))
    end
end

function extract_interface_pressure(plt_dir::AbstractString="PLT", mesh_dir::AbstractString="MESH";
                                    step::Integer=1000, ng::Integer=4)
    p0_raw = h5read(joinpath(plt_dir, "plt-$(step)-b0.h5"), "p")
    p2_raw = h5read(joinpath(plt_dir, "plt-$(step)-b2.h5"), "p")
    p1_raw = h5read(joinpath(plt_dir, "plt-$(step)-b1.h5"), "p")
    rho0_raw = h5read(joinpath(plt_dir, "plt-$(step)-b0.h5"), "rho")
    rho2_raw = h5read(joinpath(plt_dir, "plt-$(step)-b2.h5"), "rho")
    u0_raw = h5read(joinpath(plt_dir, "plt-$(step)-b0.h5"), "u")
    u2_raw = h5read(joinpath(plt_dir, "plt-$(step)-b2.h5"), "u")

    b0_x = h5read(joinpath(mesh_dir, "mesh_b0.h5"), "x")
    b1_x = h5read(joinpath(mesh_dir, "mesh_b1.h5"), "x")
    b2_x = h5read(joinpath(mesh_dir, "mesh_b2.h5"), "x")
    nx0, ny0, nz0 = size(b0_x) .- 1
    nx1, ny1, nz1 = size(b1_x) .- 1
    nx2, ny2, nz2 = size(b2_x) .- 1

    p0 = _plt_interior_slice(p0_raw, nx0, ny0, nz0, ng)
    p1 = _plt_interior_slice(p1_raw, nx1, ny1, nz1, ng)
    p2 = _plt_interior_slice(p2_raw, nx2, ny2, nz2, ng)
    rho0 = _plt_interior_slice(rho0_raw, nx0, ny0, nz0, ng)
    rho2 = _plt_interior_slice(rho2_raw, nx2, ny2, nz2, ng)
    u0 = _plt_interior_slice(u0_raw, nx0, ny0, nz0, ng)
    u2 = _plt_interior_slice(u2_raw, nx2, ny2, nz2, ng)

    j0_last = ny0
    j2_first = 1
    println("Interior shapes: B0=$(size(p0)), B1=$(size(p1)), B2=$(size(p2))")
    println("=" ^ 70)
    println("Pressure at B0/B2 interface (step $step)")
    println("=" ^ 70)
    for i_frac in (0.1, 0.25, 0.5, 0.75, 0.9)
        i0 = clamp(round(Int, i_frac * nx0), 1, nx0)
        for k_frac in (0.1, 0.25, 0.5, 0.75, 0.9)
            k0 = clamp(round(Int, k_frac * nz0), 1, nz0)
            pb0 = p0[i0, j0_last, k0]
            pb2 = p2[i0, j2_first, k0]
            dp = pb2 - pb0
            dp_rel = dp / ((pb0 + pb2) / 2) * 100
            @printf("  i=%3d k=%2d: p_B0=%8.2f  p_B2=%8.2f  Δp=%+8.2f (%+5.1f%%)  ρ: %.3f→%.3f  u: %.1f→%.1f\n",
                    i0, k0, pb0, pb2, dp, dp_rel, rho0[i0, j0_last, k0], rho2[i0, j2_first, k0], u0[i0, j0_last, k0], u2[i0, j2_first, k0])
        end
        println()
    end

    j0_first = 1
    j1_last = ny1
    println("=" ^ 70)
    println("Pressure at B0/B1 interface (step $step)")
    println("=" ^ 70)
    i_mid = clamp(round(Int, 0.5 * nx0), 1, nx0)
    for k_frac in (0.1, 0.25, 0.5, 0.75, 0.9)
        k0 = clamp(round(Int, k_frac * nz0), 1, nz0)
        pb0 = p0[i_mid, j0_first, k0]
        pb1 = p1[i_mid, j1_last, k0]
        dp = pb1 - pb0
        dp_rel = dp / ((pb0 + pb1) / 2) * 100
        @printf("  i=%3d k=%2d: p_B0=%8.2f  p_B1=%8.2f  Δp=%+8.2f (%+5.1f%%)\n",
                i_mid, k0, pb0, pb1, dp, dp_rel)
    end

    dp_all = vec(p2[:, j2_first, :] .- p0[:, j0_last, :])
    mean_dp = sum(dp_all) / length(dp_all)
    std_dp = sqrt(sum((dp_all .- mean_dp) .^ 2) / length(dp_all))
    @printf("\n  Δp mean:   %+8.4f\n", mean_dp)
    @printf("  Δp std:    %8.4f\n", std_dp)
    @printf("  Δp min:    %+8.4f\n", minimum(dp_all))
    @printf("  Δp max:    %+8.4f\n", maximum(dp_all))
    @printf("  |Δp| mean: %8.4f\n", sum(abs.(dp_all)) / length(dp_all))
    return (dp_b0_b2=dp_all, mean_dp=mean_dp, std_dp=std_dp)
end

if abspath(PROGRAM_FILE) == @__FILE__
    plt_dir = length(ARGS) >= 1 ? ARGS[1] : "PLT"
    mesh_dir = length(ARGS) >= 2 ? ARGS[2] : "MESH"
    step = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1000
    extract_interface_pressure(plt_dir, mesh_dir; step=step)
end
