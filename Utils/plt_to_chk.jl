# plt_to_chk.jl - Convert PLT files to CHK format for restart
# Usage: julia --project=. Utils/plt_to_chk.jl <plt_dir> <step> <nblocks_main> <nblocks_pre>
using HDF5

function convert(plt_dir, step, n_main, n_pre)
    chk_dir = replace(plt_dir, "/PLT" => "/CHK")
    mkpath(chk_dir)
    for bid in 0:(n_main + n_pre - 1)
        plt_file = joinpath(plt_dir, "plt-$(step)-b$(bid).h5")
        chk_file = joinpath(chk_dir, "chk-$(step)-b$(bid).h5")
        if !isfile(plt_file)
            println("SKIP b$bid (no PLT)")
            continue
        end
        h5open(plt_file, "r") do f_in
            rho = read(f_in["rho"]); u = read(f_in["u"])
            v = read(f_in["v"]); w = read(f_in["w"])
            p = read(f_in["p"]); T = read(f_in["T"])
            # Q = [rho, u, v, w, p, T] (same layout as CHK)
            nx, ny, nz = size(rho)
            Q = zeros(Float64, nx, ny, nz, 6)
            Q[:,:,:,1] = rho; Q[:,:,:,2] = u; Q[:,:,:,3] = v
            Q[:,:,:,4] = w; Q[:,:,:,5] = p; Q[:,:,:,6] = T
            h5open(chk_file, "w") do f_out
                f_out["Q"] = Q
                f_out["step"] = Int64(step)
                # physical time from PLT metadata if available
                if haskey(f_in, "time")
                    f_out["time"] = Float64(read(f_in, "time"))
                end
            end
            println("  b$bid: $chk_file written ($(size(Q)))")
        end
    end
end

# args: plt_dir step n_main n_pre
plt_dir = ARGS[1]
step = parse(Int, ARGS[2])
n_main = parse(Int, ARGS[3])
n_pre = parse(Int, ARGS[4])
convert(plt_dir, step, n_main, n_pre)
