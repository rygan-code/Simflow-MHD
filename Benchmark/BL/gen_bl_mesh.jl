using HDF5

# --- Configuration ---
const FT = Float64
const NG::Int64 = 4
const Nx::Int64 = 128
const Ny::Int64 = 192
const Nz::Int64 = 4

const Lx::FT = FT(2.0)
const Ly::FT = FT(0.5)
const Lz::FT = FT(0.1)

const Nx_nodes_tot = Nx + 1 + 2*NG
const Ny_nodes_tot = Ny + 1 + 2*NG
const Nz_nodes_tot = Nz + 1 + 2*NG

# Stretching parameter
const beta = FT(2.0)

function stretch(yi_norm, H, b)
    return H * (one(FT) + (tanh(b * (yi_norm - one(FT))) / tanh(b)))
end

function generate_bl_mesh(out_dir::AbstractString=joinpath(@__DIR__, "bl_mesh"))
    println("Generating Flat Plate Boundary Layer Mesh ($Nx x $Ny x $Nz)...")
    
    y_nodes_uniform = collect(range(zero(FT), one(FT), length=Ny+1))
    y_nodes = [stretch(yi, Ly, beta) for yi in y_nodes_uniform]

    x = zeros(FT, Nx_nodes_tot, Ny_nodes_tot, Nz_nodes_tot)
    y = zeros(FT, Nx_nodes_tot, Ny_nodes_tot, Nz_nodes_tot)
    z = zeros(FT, Nx_nodes_tot, Ny_nodes_tot, Nz_nodes_tot)

    dx = Lx/Nx
    dz = Lz/Nz

    @inbounds for k_g ∈ 1:Nz_nodes_tot, j_g ∈ 1:Ny_nodes_tot, i_g ∈ 1:Nx_nodes_tot
        i = i_g - NG; j = j_g - NG; k = k_g - NG
        x[i_g, j_g, k_g] = (i-1) * dx
        if j >= 1 && j <= Ny+1
            y[i_g, j_g, k_g] = y_nodes[Int(j)]
        elseif j < 1
            dy0 = y_nodes[2] - y_nodes[1]
            y[i_g, j_g, k_g] = y_nodes[1] + (j-1) * dy0
        else
            dyn = y_nodes[end] - y_nodes[end-1]
            y[i_g, j_g, k_g] = y_nodes[end] + (j - (Ny+1)) * dyn
        end
        z[i_g, j_g, k_g] = (k-1) * dz
    end

    mkpath(out_dir)
    coords = zeros(FT, 3, Nx+1, Ny+1, Nz+1)
    coords[1, :, :, :] = x[1+NG:Nx+1+NG, 1+NG:Ny+1+NG, 1+NG:Nz+1+NG]
    coords[2, :, :, :] = y[1+NG:Nx+1+NG, 1+NG:Ny+1+NG, 1+NG:Nz+1+NG]
    coords[3, :, :, :] = z[1+NG:Nx+1+NG, 1+NG:Ny+1+NG, 1+NG:Nz+1+NG]

    tmp_mesh = joinpath(out_dir, ".mesh_b0.h5.tmp.$(getpid())")
    h5open(tmp_mesh, "w") do file
        file["NG"] = Int32(NG); file["Nx"] = Int32(Nx); file["Ny"] = Int32(Ny); file["Nz"] = Int32(Nz)
        file["coords"] = coords
        file["x"] = coords[1, :, :, :]
        file["y"] = coords[2, :, :, :]
        file["z"] = coords[3, :, :, :]
    end
    mv(tmp_mesh, joinpath(out_dir, "mesh_b0.h5"); force=true)

    gamma = 1.4
    rg = 287.0
    t_inf = 300.0
    p_inf = 101325.0
    ma_inf = 2.0
    rho_inf = p_inf / (rg * t_inf)
    u_inf = ma_inf * sqrt(gamma * rg * t_inf)
    bc_params = zeros(Float64, 1, 6, 20)
    bc_params[:, :, 1] .= 300.0
    for face in (1, 4)
        bc_params[1, face, 3] = rho_inf
        bc_params[1, face, 4] = u_inf
        bc_params[1, face, 5] = 0.0
        bc_params[1, face, 6] = 0.0
        bc_params[1, face, 7] = p_inf
    end

    tmp_conn = joinpath(out_dir, ".block_connectivity.h5.tmp.$(getpid())")
    h5open(tmp_conn, "w") do file
        file["Nblocks"] = Int32(1)
        file["Nx_b"] = Int32[Nx]
        file["Ny_b"] = Int32[Ny]
        file["Nz_b"] = Int32[Nz]
        file["face_bc"] = reshape(Int32[3, 4, 1, 10, 2, 2], 1, 6)
        file["bc_params"] = bc_params
        file["connectivity"] = zeros(Int32, 0, 6)
    end
    mv(tmp_conn, joinpath(out_dir, "block_connectivity.h5"); force=true)

    println("BL multiblock mesh generated in $(out_dir)!")
    return out_dir
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    generate_bl_mesh()
end
