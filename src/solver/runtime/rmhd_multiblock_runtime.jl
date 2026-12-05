# Multi-block curvilinear flat-spacetime RMHD runtime:
# - Built-in curved & 5-block butterfly mesh builders (exact Simflow HDF5 topology)
# - Divergence-free vector-potential & volume-averaged initialization
# - Atomic all-block / all-rank SSP-RK3 advancement with synchronous fluid+CT rollback
# - Global & junction diagnostics and configured `run_case!` HDF5 lifecycle bridge

struct RMHDMultiblockRecoveryFailure{T<:AbstractFloat} <: Exception
    bid::Int
    stage::Int
    cell::CartesianIndex{3}
    recovery::RelativisticHydro.MagneticPrimitiveRecovery{T}
    conservative::SVector{8,T}
end

function Base.showerror(io::IO, err::RMHDMultiblockRecoveryFailure)
    print(io, "RMHD multi-block recovery failed on block ", err.bid,
        " stage ", err.stage, " cell ", Tuple(err.cell), ": ",
        err.recovery.status, "; iterations=", err.recovery.iterations,
        "; residual=", err.recovery.residual)
end

struct RMHDMultiblockPeerFailure <: Exception
    stage::Int
    reason::Symbol
end

function Base.showerror(io::IO, err::RMHDMultiblockPeerFailure)
    print(io, "RMHD multi-block peer rank rejected stage ", err.stage, " (", err.reason, ")")
end

mutable struct RMHDMultiblockRunState{T<:AbstractFloat}
    model::RelativisticHydro.GammaLawRMHD{T}
    topology::RMHDMultiblockTopology
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}}
    states::Dict{Int,RMHDStructuredStageState{T}}
    workspaces::Dict{Int,RMHDStageWorkspace{T}}
    transports::Dict{Int,RMHDStageTransport{T}}
    inflow_by_block::Dict{Int,NTuple{6,SVector{8,T}}}
    comm::Any
    rank::Int
    nprocs::Int
    time::T
    steps::Int
    last_dt::T
    initial_integral::SVector{8,T}
    maximum_iterations::Int
    checkpoint::Any
end

# ── Built-in curved & multi-block mesh builders ──

"""Build a smooth sinusoidally warped single-block 2D (`nz=1`) or 3D periodic mesh."""
function rmhd_make_warped_single_block_mesh(
    nx::Int, ny::Int, nz::Int;
    lx::Float64=1.0, ly::Float64=1.0, lz::Float64=1.0,
    amp::Float64=0.06,
)
    x = Array{Float64,3}(undef, nx + 1, ny + 1, nz + 1)
    y = similar(x); z = similar(x)
    @inbounds for k in 1:nz+1, j in 1:ny+1, i in 1:nx+1
        xi = (i - 1) / nx
        eta = (j - 1) / ny
        zeta = (k - 1) / nz
        if nz == 1
            x[i, j, k] = lx * (xi + amp * sinpi(2.0 * xi) * sinpi(2.0 * eta))
            y[i, j, k] = ly * (eta + amp * sinpi(2.0 * xi) * sinpi(2.0 * eta))
            z[i, j, k] = lz * zeta
        else
            x[i, j, k] = lx * (xi + amp * sinpi(2.0 * eta) * sinpi(2.0 * zeta))
            y[i, j, k] = ly * (eta + amp * sinpi(2.0 * zeta) * sinpi(2.0 * xi))
            z[i, j, k] = lz * (zeta + amp * sinpi(2.0 * xi) * sinpi(2.0 * eta))
        end
    end
    raw_coords = Dict{Int,NTuple{3,Array{Float64,3}}}(0 => (x, y, z))
    conn = Dict{Tuple{Int,Int},RMHDBlockConnectivity}()
    face_bc = Dict{Tuple{Int,Int},Int}((0, f) => 2 for f in 1:6)
    return raw_coords, conn, face_bc
end

"""
    rmhd_make_two_block_curved_mesh(nx_total, ny, nz; lx=1.0, ly=1.0, lz=1.0, amp=0.05, mode=:C1_bend, periodic_x=true)

Build a conformal 2-block curved mesh (`bid = 0, 1`) joined across a curved `i`-interface:
- `mode === :C1_bend`: smooth C1 bend curving across the seam `xi = 0.5` with periodic wrap.
- `mode === :sinusoidal`: periodic sinusoidal 2D/3D warp across both blocks.
Returns `(raw_coords, connectivity, face_bc_simflow)`.
"""
function rmhd_make_two_block_curved_mesh(
    nx_total::Int, ny::Int, nz::Int;
    lx::Float64=1.0, ly::Float64=1.0, lz::Float64=1.0,
    amp::Float64=0.05,
    mode::Symbol=:C1_bend,
    periodic_x::Bool=true,
    periodic_y::Bool=true,
    periodic_z::Bool=true,
    split_ratio::Float64=0.5,
)
    nx0 = max(2, round(Int, nx_total * split_ratio))
    nx1 = nx_total - nx0
    nx1 >= 2 || throw(ArgumentError("nx_total=$nx_total too small for two-block mesh"))
    function eval_xyz(xi::Float64, eta::Float64, zeta::Float64)
        if mode === :C1_bend
            # Smooth C1 periodic bend along x with curved interface at xi = nx0 / nx_total.
            dx_warp = amp * sinpi(2.0 * eta) * (nz > 1 ? (0.5 + 0.5 * cospi(2.0 * zeta)) : 1.0)
            dy_warp = amp * sinpi(2.0 * xi) * (nz > 1 ? cospi(2.0 * zeta) : 1.0)
            dz_warp = nz > 1 ? (0.5 * amp * sinpi(2.0 * xi) * sinpi(2.0 * eta)) : 0.0
            return (lx * (xi + dx_warp), ly * (eta + dy_warp), lz * (zeta + dz_warp))
        elseif mode === :sinusoidal
            dx_warp = amp * sinpi(2.0 * xi) * sinpi(2.0 * eta)
            dy_warp = amp * sinpi(2.0 * xi) * sinpi(2.0 * eta)
            dz_warp = nz > 1 ? (amp * sinpi(2.0 * xi) * sinpi(2.0 * zeta)) : 0.0
            return (lx * (xi + dx_warp), ly * (eta + dy_warp), lz * (zeta + dz_warp))
        else
            throw(ArgumentError("unsupported two-block curved mesh mode :$mode"))
        end
    end
    raw_coords = Dict{Int,NTuple{3,Array{Float64,3}}}()
    for (bid, i_off, nb) in ((0, 0, nx0), (1, nx0, nx1))
        x = Array{Float64,3}(undef, nb + 1, ny + 1, nz + 1)
        y = similar(x); z = similar(x)
        @inbounds for k in 1:nz+1, j in 1:ny+1, i in 1:nb+1
            xi = (i_off + i - 1) / nx_total
            eta = (j - 1) / ny
            zeta = (k - 1) / nz
            px, py, pz = eval_xyz(xi, eta, zeta)
            x[i, j, k] = px; y[i, j, k] = py; z[i, j, k] = pz
        end
        raw_coords[bid] = (x, y, z)
    end
    t21 = structured_face_transform(2, 1)
    t12 = structured_face_transform(1, 2)
    conn = Dict{Tuple{Int,Int},RMHDBlockConnectivity}(
        (0, 2) => RMHDBlockConnectivity(1, 1, t21, (0.0, 0.0, 0.0)),
        (1, 1) => RMHDBlockConnectivity(0, 2, t12, (0.0, 0.0, 0.0)),
    )
    if periodic_x
        conn[(1, 2)] = RMHDBlockConnectivity(0, 1, t21, (lx, 0.0, 0.0))
        conn[(0, 1)] = RMHDBlockConnectivity(1, 2, t12, (-lx, 0.0, 0.0))
    end
    face_bc = Dict{Tuple{Int,Int},Int}()
    for bid in 0:1
        face_bc[(bid, 3)] = periodic_y ? 2 : 11
        face_bc[(bid, 4)] = periodic_y ? 2 : 11
        face_bc[(bid, 5)] = periodic_z ? 2 : 11
        face_bc[(bid, 6)] = periodic_z ? 2 : 11
    end
    face_bc[(0, 2)] = 0; face_bc[(1, 1)] = 0
    if periodic_x
        face_bc[(0, 1)] = 0; face_bc[(1, 2)] = 0
    else
        face_bc[(0, 1)] = 11; face_bc[(1, 2)] = 11
    end
    return raw_coords, conn, face_bc
end

"""
    rmhd_make_butterfly_multiblock_mesh(nx, ny0, nz0, nrad; lx=1.0, r_in=0.42, R_pipe=1.0, wall_bc=30)

Build a 5-block curvilinear butterfly circular-pipe mesh reusing Simflow's exact
5-block topology (Block 0 inner cushion square, Blocks 1..4 annular sectors,
8 interblock interfaces with 90-degree rotated seams, and 4 three-way junctions).
Works for both 2D pipe cross-sections (`nx=1`) and 3D pipes (`nx >= 2`).
`wall_bc`: Simflow BC id on outer circular pipe wall (`30` = conducting wall, `11` = outflow, `31` = inflow).
"""
function rmhd_make_butterfly_multiblock_mesh(
    nx::Int, ny0::Int, nz0::Int, nrad::Int;
    lx::Float64=1.0,
    r_in::Float64=0.42,
    R_pipe::Float64=1.0,
    c_blend::Float64=0.45,
    wall_bc::Int=30,
)
    nx >= 1 && ny0 >= 2 && nz0 >= 2 && nrad >= 2 ||
        throw(ArgumentError("butterfly mesh requires nx>=1 and ny0,nz0,nrad>=2"))
    ny0 == nz0 || throw(ArgumentError("butterfly mesh requires ny0 == nz0 for conformal 5-block seams"))
    @inline function inner_yz(uy::Float64, uz::Float64)
        return (r_in * uy * sqrt(1.0 - 0.5 * c_blend * uz * uz),
                r_in * uz * sqrt(1.0 - 0.5 * c_blend * uy * uy))
    end
    function extrude_x(y2d::Matrix{Float64}, z2d::Matrix{Float64})
        ny1, nz1 = size(y2d)
        x = Array{Float64,3}(undef, nx + 1, ny1, nz1)
        y = similar(x); z = similar(x)
        @inbounds for k in 1:nz1, j in 1:ny1, i in 1:nx+1
            x[i, j, k] = lx * (i - 1) / nx
            y[i, j, k] = y2d[j, k]
            z[i, j, k] = z2d[j, k]
        end
        return (x, y, z)
    end
    # Block 0: inner cushion square (ny0+1 x nz0+1)
    y0 = Matrix{Float64}(undef, ny0 + 1, nz0 + 1)
    z0 = similar(y0)
    for k in 1:nz0+1, j in 1:ny0+1
        uy = -1.0 + 2.0 * (j - 1) / ny0
        uz = -1.0 + 2.0 * (k - 1) / nz0
        y0[j, k], z0[j, k] = inner_yz(uy, uz)
    end
    # Block 1 (-y sector): j=1 outer wall -> j=nrad+1 inner seam (-1, uz)
    y1 = Matrix{Float64}(undef, nrad + 1, nz0 + 1); z1 = similar(y1)
    for k in 1:nz0+1, j in 1:nrad+1
        uz = -1.0 + 2.0 * (k - 1) / nz0
        sr = (j - 1) / nrad
        th = 0.25 * pi * uz
        yo, zo = -R_pipe * cos(th), R_pipe * sin(th)
        yi, zi = inner_yz(-1.0, uz)
        y1[j, k] = (1.0 - sr) * yo + sr * yi
        z1[j, k] = (1.0 - sr) * zo + sr * zi
    end
    # Block 2 (+y sector): j=1 inner seam (+1, uz) -> j=nrad+1 outer wall
    y2 = Matrix{Float64}(undef, nrad + 1, nz0 + 1); z2 = similar(y2)
    for k in 1:nz0+1, j in 1:nrad+1
        uz = -1.0 + 2.0 * (k - 1) / nz0
        sr = (j - 1) / nrad
        th = 0.25 * pi * uz
        yo, zo = R_pipe * cos(th), R_pipe * sin(th)
        yi, zi = inner_yz(1.0, uz)
        y2[j, k] = (1.0 - sr) * yi + sr * yo
        z2[j, k] = (1.0 - sr) * zi + sr * zo
    end
    # Block 3 (-z sector): k=1 outer wall -> k=nrad+1 inner seam (uy, -1)
    y3 = Matrix{Float64}(undef, ny0 + 1, nrad + 1); z3 = similar(y3)
    for k in 1:nrad+1, j in 1:ny0+1
        uy = -1.0 + 2.0 * (j - 1) / ny0
        sr = (k - 1) / nrad
        th = 0.25 * pi * uy
        yo, zo = R_pipe * sin(th), -R_pipe * cos(th)
        yi, zi = inner_yz(uy, -1.0)
        y3[j, k] = (1.0 - sr) * yo + sr * yi
        z3[j, k] = (1.0 - sr) * zo + sr * zi
    end
    # Block 4 (+z sector): k=1 inner seam (uy, +1) -> k=nrad+1 outer wall
    y4 = Matrix{Float64}(undef, ny0 + 1, nrad + 1); z4 = similar(y4)
    for k in 1:nrad+1, j in 1:ny0+1
        uy = -1.0 + 2.0 * (j - 1) / ny0
        sr = (k - 1) / nrad
        th = 0.25 * pi * uy
        yo, zo = R_pipe * sin(th), R_pipe * cos(th)
        yi, zi = inner_yz(uy, 1.0)
        y4[j, k] = (1.0 - sr) * yi + sr * yo
        z4[j, k] = (1.0 - sr) * zi + sr * zo
    end

    raw_coords = Dict{Int,NTuple{3,Array{Float64,3}}}(
        0 => extrude_x(y0, z0),
        1 => extrude_x(y1, z1),
        2 => extrude_x(y2, z2),
        3 => extrude_x(y3, z3),
        4 => extrude_x(y4, z4),
    )

    # Exact Simflow 5-block butterfly connectivity with right-handed transforms.
    pairs_spec = (
        (0, 3, 1, 4, false),
        (0, 4, 2, 3, false),
        (0, 5, 3, 6, false),
        (0, 6, 4, 5, false),
        (1, 5, 3, 3, false),
        (1, 6, 4, 3, true),
        (2, 5, 3, 4, true),
        (2, 6, 4, 4, false),
    )
    conn = Dict{Tuple{Int,Int},RMHDBlockConnectivity}()
    for (b1, f1, b2, f2, rev_v) in pairs_spec
        t12 = structured_face_transform(f1, f2; reverse_v=rev_v)
        t21 = structured_inverse_face_transform(t12)
        conn[(b1, f1)] = RMHDBlockConnectivity(b2, f2, t12, (0.0, 0.0, 0.0))
        conn[(b2, f2)] = RMHDBlockConnectivity(b1, f1, t21, (0.0, 0.0, 0.0))
    end

    face_bc = Dict{Tuple{Int,Int},Int}()
    for bid in 0:4
        face_bc[(bid, 1)] = 2
        face_bc[(bid, 2)] = 2
    end
    for (b1, f1) in keys(conn)
        face_bc[(b1, f1)] = 0
    end
    face_bc[(1, 3)] = wall_bc
    face_bc[(2, 4)] = wall_bc
    face_bc[(3, 5)] = wall_bc
    face_bc[(4, 6)] = wall_bc
    return raw_coords, conn, face_bc
end

# ── Initialization & Conservation Integral ──

function _rmhd_hex_cell_average_conservative(
    model::RelativisticHydro.GammaLawRMHD{T},
    prim_fn,
    geom::RMHDCurvilinearGeometry{T},
    gi::Int, gj::Int, gk::Int,
) where {T<:AbstractFloat}
    x, y, z = geom.nodes
    r000 = _rmhd_node_vec(x, y, z, gi, gj, gk)
    r100 = _rmhd_node_vec(x, y, z, gi + 1, gj, gk)
    r010 = _rmhd_node_vec(x, y, z, gi, gj + 1, gk)
    r110 = _rmhd_node_vec(x, y, z, gi + 1, gj + 1, gk)
    r001 = _rmhd_node_vec(x, y, z, gi, gj, gk + 1)
    r101 = _rmhd_node_vec(x, y, z, gi + 1, gj, gk + 1)
    r011 = _rmhd_node_vec(x, y, z, gi, gj + 1, gk + 1)
    r111 = _rmhd_node_vec(x, y, z, gi + 1, gj + 1, gk + 1)
    p100 = r100 - r000; p010 = r010 - r000; p110 = r110 - r000
    p001 = r001 - r000; p101 = r101 - r000; p011 = r011 - r000; p111 = r111 - r000
    p000 = zero(SVector{3,T})
    g0 = T(0.5) - inv(T(2) * sqrt(T(3)))
    g1 = T(0.5) + inv(T(2) * sqrt(T(3)))
    acc_u = zero(SVector{5,T})
    acc_v = zero(T)
    for kq in 1:2
        zeta = kq == 1 ? g0 : g1; omz = one(T) - zeta
        for jq in 1:2
            eta = jq == 1 ? g0 : g1; ome = one(T) - eta
            for iq in 1:2
                xi = iq == 1 ? g0 : g1; omx = one(T) - xi
                rq = r000 +
                     (xi * ome * omz) * p100 + (omx * eta * omz) * p010 + (xi * eta * omz) * p110 +
                     (omx * ome * zeta) * p001 + (xi * ome * zeta) * p101 + (omx * eta * zeta) * p011 +
                     (xi * eta * zeta) * p111
                dxi = (ome * omz) * (p100 - p000) + (eta * omz) * (p110 - p010) +
                      (ome * zeta) * (p101 - p001) + (eta * zeta) * (p111 - p011)
                deta = (omx * omz) * (p010 - p000) + (xi * omz) * (p110 - p100) +
                       (omx * zeta) * (p011 - p001) + (xi * zeta) * (p111 - p101)
                dzeta = (omx * ome) * (p001 - p000) + (xi * ome) * (p101 - p100) +
                        (omx * eta) * (p011 - p010) + (xi * eta) * (p111 - p110)
                c = SVector{3,T}(
                    dxi[2] * deta[3] - dxi[3] * deta[2],
                    dxi[3] * deta[1] - dxi[1] * deta[3],
                    dxi[1] * deta[2] - dxi[2] * deta[1],
                )
                detj = dot(c, dzeta)
                q = prim_fn(rq)
                u = RelativisticHydro.primitive_to_conservative(model, q)
                acc_u += detj * SVector{5,T}(u[1], u[2], u[3], u[4], u[5])
                acc_v += detj
            end
        end
    end
    return acc_u / acc_v
end

function rmhd_multiblock_conserved_integral(
    states::Dict{Int,RMHDStructuredStageState{T}},
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}},
    topology::RMHDMultiblockTopology;
    comm=nothing,
) where {T<:AbstractFloat}
    acc = zero(SVector{8,T})
    for bid in topology.local_blocks
        st = states[bid]
        geom = geometries[bid]
        dims = geom.stage.dimensions
        inv_v = geom.stage.inverse_volume
        @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
            p = CartesianIndex(i + NG, j + NG, k + NG)
            vol = inv(inv_v[p])
            b = rmhd_curvilinear_cell_magnetic(st, geom, p)
            acc += vol * SVector{8,T}(st.U[p, 1], st.U[p, 2], st.U[p, 3], st.U[p, 4], st.U[p, 5], b[1], b[2], b[3])
        end
    end
    if comm !== nothing && MPI.Comm_size(comm) > 1
        buf = Vector{T}(collect(acc))
        gbuf = MPI.Allreduce(buf, +, comm)
        return SVector{8,T}(ntuple(c -> gbuf[c], Val(8)))
    end
    return acc
end

"""Strict zero-floor primitive recovery on one curvilinear block using precomputed 3x6 QR cell-B pseudoinverse."""
function rmhd_curvilinear_recover_block!(
    state::RMHDStructuredStageState{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    geom::RMHDCurvilinearGeometry{T},
    bid::Int,
    stage::Int;
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
) where {T<:AbstractFloat}
    dims = geom.stage.dimensions
    max_iters = 0
    @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
        p = CartesianIndex(i + NG, j + NG, k + NG)
        b = rmhd_curvilinear_cell_magnetic(state, geom, p)
        cons = SVector{8,T}(state.U[p, 1], state.U[p, 2], state.U[p, 3], state.U[p, 4], state.U[p, 5], b[1], b[2], b[3])
        rec = RelativisticHydro.recover_primitive(model, cons; rtol, max_iterations)
        if rec.status != RelativisticHydro.RecoverySuccess
            return false, max_iters, RMHDMultiblockRecoveryFailure(bid, stage, CartesianIndex(i, j, k), rec, cons)
        end
        prim = rec.primitive
        for c in 1:8
            state.primitive[p, c] = prim[c]
        end
        max_iters = max(max_iters, rec.iterations)
    end
    return true, max_iters, nothing
end

"""
    initialize_rmhd_multiblock_run(topology, geometries, model, prim_fn; vecpot_fn=nothing, uniform_b=nothing, ...)

Initialize a multi-block curvilinear RMHD run state with exact divergence-free CT face fluxes,
strict primitive recovery, synchronized ghosts, and global conserved integrals.
"""
function initialize_rmhd_multiblock_run(
    topology::RMHDMultiblockTopology,
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}},
    model::RelativisticHydro.GammaLawRMHD{T},
    prim_fn;
    vecpot_fn=nothing,
    uniform_b::Union{Nothing,SVector{3,T}}=nothing,
    cell_average::Bool=true,
    inflow_by_block::Dict{Int,NTuple{6,SVector{8,T}}}=Dict{Int,NTuple{6,SVector{8,T}}}(),
    comm=nothing,
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
) where {T<:AbstractFloat}
    use_mpi = comm !== nothing && MPI.Comm_size(comm) > 1
    rank = use_mpi ? MPI.Comm_rank(comm) : 0
    nprocs = use_mpi ? MPI.Comm_size(comm) : 1
    states = Dict{Int,RMHDStructuredStageState{T}}()
    workspaces = Dict{Int,RMHDStageWorkspace{T}}()
    transports = Dict{Int,RMHDStageTransport{T}}()

    for bid in topology.local_blocks
        geom = geometries[bid]
        st = RMHDStructuredStageState(geom.stage)
        dims = geom.stage.dimensions
        xc, yc, zc = geom.cell_centers
        @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
            gi, gj, gk = i + NG, j + NG, k + NG
            u5 = if cell_average
                _rmhd_hex_cell_average_conservative(model, prim_fn, geom, gi, gj, gk)
            else
                q = prim_fn(SVector{3,T}(xc[gi, gj, gk], yc[gi, gj, gk], zc[gi, gj, gk]))
                u8 = RelativisticHydro.primitive_to_conservative(model, q)
                SVector{5,T}(u8[1], u8[2], u8[3], u8[4], u8[5])
            end
            for c in 1:5
                st.U[gi, gj, gk, c] = u5[c]
            end
        end
        if vecpot_fn !== nothing
            rmhd_face_flux_from_vector_potential!(st, geom, vecpot_fn)
            if uniform_b !== nothing
                rmhd_face_flux_from_uniform_b!(st, geom, uniform_b; accumulate=true)
            end
        elseif uniform_b !== nothing
            rmhd_face_flux_from_uniform_b!(st, geom, uniform_b)
        else
            # Default: sample B from prim_fn at origin if constant, otherwise require explicit vecpot_fn.
            q0 = prim_fn(SVector{3,T}(xc[NG + 1, NG + 1, NG + 1], yc[NG + 1, NG + 1, NG + 1], zc[NG + 1, NG + 1, NG + 1]))
            rmhd_face_flux_from_uniform_b!(st, geom, SVector{3,T}(q0[6], q0[7], q0[8]))
        end
        states[bid] = st
        transports[bid] = RMHDStageTransport(geom.stage)
    end

    # Synchronize shared-face Phi across interblock seams before recovery.
    rmhd_multiblock_sync_initial_phi!(states, topology; comm)

    max_init_iters = 0
    for bid in topology.local_blocks
        ok, iters, err = rmhd_curvilinear_recover_block!(states[bid], model, geometries[bid], bid, 0; rtol, max_iterations)
        ok || throw(err)
        max_init_iters = max(max_init_iters, iters)
    end
    rmhd_multiblock_exchange_ghosts!(states, geometries, topology, model; comm, inflow_by_block)

    for bid in topology.local_blocks
        workspaces[bid] = RMHDStageWorkspace(states[bid])
    end

    init_int = rmhd_multiblock_conserved_integral(states, geometries, topology; comm)
    return RMHDMultiblockRunState{T}(
        model, topology, geometries, states, workspaces, transports, inflow_by_block,
        comm, rank, nprocs, zero(T), 0, zero(T), init_int, max_init_iters, nothing,
    )
end

# ── Atomic All-Block / All-Rank SSP-RK3 Advancement & Synchronous Rollback ──

function rmhd_multiblock_dt(
    run::RMHDMultiblockRunState{T},
    cfl::T;
    cfl_mode::Symbol=:wave_speed,
) where {T<:AbstractFloat}
    local_rate = zero(T)
    for bid in run.topology.local_blocks
        r = cfl_mode === :light_speed ?
            rmhd_curvilinear_c1_rate(run.geometries[bid]) :
            rmhd_curvilinear_wave_rate(run.states[bid], run.model, run.geometries[bid])
        local_rate = max(local_rate, r)
    end
    global_rate = (run.comm !== nothing && run.nprocs > 1) ?
        MPI.Allreduce(local_rate, max, run.comm) : local_rate
    (isfinite(global_rate) && global_rate > zero(T)) ||
        throw(ArgumentError("non-finite or non-positive multi-block RMHD CFL rate: $global_rate"))
    safety = cfl_mode === :light_speed ? one(T) : T(0.9)
    return safety * cfl / global_rate
end

function _rmhd_cpu_hydro_stage!(
    candidate::RMHDStructuredStageState{T},
    previous::RMHDStructuredStageState{T},
    base::RMHDStructuredStageState{T},
    transport::RMHDStageTransport{T},
    g::RMHDStructuredStageGeometry{T},
    dt::T,
    rk_w::T,
) where {T}
    nx, ny, nz = g.dimensions
    fx, fy, fz = transport.fluxes
    inv_v = g.inverse_volume
    U_c, U_p, U_b = candidate.U, previous.U, base.U
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        idx = CartesianIndex(i + NG, j + NG, k + NG)
        vdt = inv_v[idx] * dt
        for c in 1:5
            diff = _structured_face_flux_difference(fx, fy, fz, i, j, k, c)
            upd = U_p[idx, c] + diff * vdt
            U_c[idx, c] = U_b[idx, c] + rk_w * (upd - U_b[idx, c])
        end
    end
    return nothing
end

function _rmhd_cpu_face_stage!(
    candidate::RMHDStructuredStageState{T},
    previous::RMHDStructuredStageState{T},
    base::RMHDStructuredStageState{T},
    transport::RMHDStageTransport{T},
    g::RMHDStructuredStageGeometry{T},
    dt::T,
    rk_w::T,
) where {T}
    nx, ny, nz = g.dimensions
    ex, ey, ez = transport.edges
    bx, by, bz = candidate.faces
    pbx, pby, pbz = previous.faces
    bbx, bby, bbz = base.faces
    @inbounds begin
        for k in 1:nz, j in 1:ny, i in 1:nx+1
            ii, jj, kk = i + NG, j + NG, k + NG
            bn = ct_stokes_update_i(pbx[ii, jj, kk], ey[i, j, k], ey[i, j, k + 1], ez[i, j, k], ez[i, j + 1, k], dt)
            bx[ii, jj, kk] = bbx[ii, jj, kk] + rk_w * (bn - bbx[ii, jj, kk])
        end
        for k in 1:nz, j in 1:ny+1, i in 1:nx
            ii, jj, kk = i + NG, j + NG, k + NG
            bn = ct_stokes_update_j(pby[ii, jj, kk], ex[i, j, k], ex[i, j, k + 1], ez[i, j, k], ez[i + 1, j, k], dt)
            by[ii, jj, kk] = bby[ii, jj, kk] + rk_w * (bn - bby[ii, jj, kk])
        end
        for k in 1:nz+1, j in 1:ny, i in 1:nx
            ii, jj, kk = i + NG, j + NG, k + NG
            bn = ct_stokes_update_k(pbz[ii, jj, kk], ex[i, j, k], ex[i, j + 1, k], ey[i, j, k], ey[i + 1, j, k], dt)
            bz[ii, jj, kk] = bbz[ii, jj, kk] + rk_w * (bn - bbz[ii, jj, kk])
        end
    end
    return nothing
end

"""
    advance_rmhd_multiblock_step!(run; dt, cfl, spatial_order=2, riemann=:hll, velocity_reconstruction=:velocity, ...)

Advance all blocks across all ranks through one 3-stage SSP-RK3 step.
`run.states[bid]` remains untouched until ALL 3 stages pass CFL, admissibility, and strict
zero-floor primitive recovery on EVERY block and EVERY MPI rank. Any failure rolls back
all blocks/ranks atomically (fluid `U` + `primitive` + all 3 `faces`) with zero partial commit.
"""
function advance_rmhd_multiblock_step!(
    run::RMHDMultiblockRunState{T};
    dt::T,
    cfl::T=T(0.4),
    spatial_order::Int=2,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
    threads::NTuple{3,Int}=(8, 4, 4),
    stage_hook=nothing,
) where {T<:AbstractFloat}
    (isfinite(dt) && dt > zero(T) && isfinite(run.time + dt) && run.time + dt > run.time) ||
        throw(ArgumentError("invalid RMHD multi-block dt=$dt"))
    use_mpi = run.comm !== nothing && run.nprocs > 1
    topo = run.topology
    local_bids = topo.local_blocks

    # Stage scratch: workspace.base holds current RK stage input; workspace.candidate holds stage output.
    # run.states[bid] stays strictly read-only (the immutable accepted epoch base) until stage 3 succeeds globally!
    stage_cur = Dict{Int,RMHDStructuredStageState{T}}()
    stage_cand = Dict{Int,RMHDStructuredStageState{T}}()
    for bid in local_bids
        _rmhd_copy_stage!(run.workspaces[bid].base, run.states[bid])
        stage_cur[bid] = run.workspaces[bid].base
        stage_cand[bid] = run.workspaces[bid].candidate
    end
    rmhd_multiblock_exchange_ghosts!(stage_cur, run.geometries, topo, run.model;
        comm=run.comm, inflow_by_block=run.inflow_by_block)

    max_stage_iters = 0
    max_stage_rate = zero(T)

    for stage in 1:3
        rk_w = structured_rk_weight(T, stage)
        # 1. Local flux computation & CFL rate across all local blocks.
        local_flux_ok = true
        local_rate = zero(T)
        local_flux_err = nothing
        for bid in local_bids
            fbcs = ntuple(f -> topo.face_bc[(bid, f)], 6)
            try
                r = rmhd_curvilinear_transport!(
                    run.transports[bid], stage_cur[bid], run.model, run.geometries[bid];
                    face_bcs=fbcs, spatial_order, riemann, velocity_reconstruction,
                    compute_edges=false, zero_conducting_walls=false,
                )
                local_rate = max(local_rate, r)
            catch err
                local_flux_ok = false
                local_flux_err = err
                break
            end
        end
        global_flux_ok = use_mpi ? MPI.Allreduce(local_flux_ok, &, run.comm) : local_flux_ok
        if !global_flux_ok
            local_flux_err !== nothing && throw(local_flux_err)
            throw(RMHDMultiblockPeerFailure(stage, :transport_failed))
        end
        global_rate = use_mpi ? MPI.Allreduce(local_rate, max, run.comm) : local_rate
        max_stage_rate = max(max_stage_rate, global_rate)
        if !(dt * global_rate <= cfl * (one(T) + T(64) * eps(T)))
            throw(RMHDPartitionCFLRejected(stage, global_rate, dt, cfl))
        end

        # 2. Canonical shared-face flux synchronization & valence-agnostic multi-block CT edge/junction EMF sync.
        rmhd_multiblock_sync_face_fluxes!(run.transports, topo; comm=run.comm)
        rmhd_multiblock_sync_edges!(stage_cur, run.transports, run.geometries, topo; comm=run.comm)

        # 3. Hydro conservative & CT Stokes face magnetic flux candidate update (pure host CPU loops).
        for bid in local_bids
            g = run.geometries[bid].stage
            _rmhd_cpu_hydro_stage!(stage_cand[bid], stage_cur[bid], run.states[bid], run.transports[bid], g, dt, rk_w)
            _rmhd_cpu_face_stage!(stage_cand[bid], stage_cur[bid], run.states[bid], run.transports[bid], g, dt, rk_w)
        end

        # Optional test hook (e.g. inject a recovery failure on one block/rank before recovery to verify atomic rollback).
        stage_hook === nothing || stage_hook(stage, stage_cand, run)

        # 4. Strict zero-floor primitive recovery across ALL local blocks + synchronous global agreement.
        local_rec_ok = true
        local_rec_err = nothing
        local_iters = 0
        for bid in local_bids
            ok, iters, err = rmhd_curvilinear_recover_block!(
                stage_cand[bid], run.model, run.geometries[bid], bid, stage; rtol, max_iterations,
            )
            local_iters = max(local_iters, iters)
            if !ok
                local_rec_ok = false
                local_rec_err = err
                break
            end
        end
        global_rec_ok = use_mpi ? MPI.Allreduce(local_rec_ok, &, run.comm) : local_rec_ok
        if !global_rec_ok
            # Atomic rollback: run.states[bid] was NEVER touched; restore workspaces cleanly.
            for bid in local_bids
                _rmhd_copy_stage!(run.workspaces[bid].base, run.states[bid])
                _rmhd_copy_stage!(run.workspaces[bid].candidate, run.states[bid])
            end
            local_rec_err !== nothing && throw(local_rec_err)
            throw(RMHDMultiblockPeerFailure(stage, :recovery_failed))
        end
        global_iters = use_mpi ? MPI.Allreduce(local_iters, max, run.comm) : local_iters
        max_stage_iters = max(max_stage_iters, global_iters)

        # 5. Synchronize ghosts on recovered candidate and promote candidate -> stage_cur.
        rmhd_multiblock_exchange_ghosts!(stage_cand, run.geometries, topo, run.model;
            comm=run.comm, inflow_by_block=run.inflow_by_block)
        for bid in local_bids
            stage_cur[bid], stage_cand[bid] = stage_cand[bid], stage_cur[bid]
        end
    end

    # All 3 stages passed globally across every block and rank: atomic commit!
    for bid in local_bids
        _rmhd_copy_stage!(run.states[bid], stage_cur[bid])
    end
    run.time += dt
    run.steps += 1
    run.last_dt = dt
    run.maximum_iterations = max(run.maximum_iterations, max_stage_iters)
    return (; time=run.time, steps=run.steps, last_dt=dt,
        maximum_iterations=max_stage_iters, maximum_rate=max_stage_rate)
end

"""Advance one multi-block step with bounded synchronous half-step retries on CFL or strict recovery failure."""
function advance_rmhd_multiblock_step_with_retry!(
    run::RMHDMultiblockRunState{T};
    dt::T,
    cfl::T=T(0.4),
    max_retries::Int=10,
    kwargs...,
) where {T<:AbstractFloat}
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    cur_dt = dt
    for rejected in 0:max_retries
        try
            res = advance_rmhd_multiblock_step!(run; dt=cur_dt, cfl, kwargs...)
            return merge(res, (rejected_attempts=rejected,))
        catch err
            recoverable = (err isa RMHDPartitionCFLRejected) ||
                (err isa RMHDMultiblockRecoveryFailure && err.stage > 0 &&
                 err.recovery.status in (RelativisticHydro.RecoveryInvalidState, RelativisticHydro.RecoveryNoConvergence)) ||
                (err isa RMHDMultiblockPeerFailure && err.reason in (:recovery_failed, :transport_failed))
            (recoverable && rejected < max_retries && run.time + cur_dt / T(2) > run.time) || rethrow()
            cur_dt /= T(2)
        end
    end
end

"""Compute comprehensive global & junction multi-block RMHD diagnostics (reduced cleanly across MPI ranks)."""
function rmhd_multiblock_diagnostics(
    run::RMHDMultiblockRunState{T};
    analytic_prim_fn=nothing,
) where {T<:AbstractFloat}
    use_mpi = run.comm !== nothing && run.nprocs > 1
    topo = run.topology
    max_div = zero(T)
    junc_div = zero(T)
    max_gcl = zero(T)
    min_rho = T(Inf)
    min_p = T(Inf)
    max_v2 = zero(T)
    l1_err = zero(SVector{8,T})
    l2_err_sq = zero(SVector{8,T})
    total_vol = zero(T)

    # Identify junction cells (cells incident to any closed multi-block edge group with valence != 4 or interblock).
    junc_edges_by_block = Dict{Int,Vector{RMHDBlockEdge}}()
    for grp in topo.edge_groups
        grp.has_interblock || continue
        for e in grp.edges
            push!(get!(junc_edges_by_block, e.bid, RMHDBlockEdge[]), e)
        end
    end

    for bid in topo.local_blocks
        st = run.states[bid]
        geom = run.geometries[bid]
        dims = geom.stage.dimensions
        inv_v = geom.stage.inverse_volume
        f1, f2, f3 = st.faces
        xc, yc, zc = geom.cell_centers
        max_gcl = max(max_gcl, rmhd_curvilinear_gcl_residual(geom))
        @inbounds for k in 1:dims[3], j in 1:dims[2], i in 1:dims[1]
            gi, gj, gk = i + NG, j + NG, k + NG
            p = CartesianIndex(gi, gj, gk)
            divb = abs(((f1[gi + 1, gj, gk] - f1[gi, gj, gk]) +
                        (f2[gi, gj + 1, gk] - f2[gi, gj, gk]) +
                        (f3[gi, gj, gk + 1] - f3[gi, gj, gk])) * inv_v[p])
            max_div = max(max_div, divb)
            q = _rmhd_curv_read_prim(st.primitive, p)
            min_rho = min(min_rho, q[1])
            min_p = min(min_p, q[5])
            max_v2 = max(max_v2, q[2]^2 + q[3]^2 + q[4]^2)
            vol = inv(inv_v[p])
            total_vol += vol
            if analytic_prim_fn !== nothing
                qa = analytic_prim_fn(SVector{3,T}(xc[p], yc[p], zc[p]), run.time)
                diff = abs.(q - qa)
                l1_err += vol * diff
                l2_err_sq += vol * (diff .* diff)
            end
        end
        for edge in get(junc_edges_by_block, bid, RMHDBlockEdge[])
            len = dims[rmhd_block_edge_axis(edge)]
            for seg in 1:len
                _, _, cloc = _rmhd_block_edge_local_coords(edge, dims, seg)
                gi, gj, gk = cloc[1] + NG, cloc[2] + NG, cloc[3] + NG
                divb = abs(((f1[gi + 1, gj, gk] - f1[gi, gj, gk]) +
                            (f2[gi, gj + 1, gk] - f2[gi, gj, gk]) +
                            (f3[gi, gj, gk + 1] - f3[gi, gj, gk])) * inv_v[gi, gj, gk])
                junc_div = max(junc_div, divb)
            end
        end
    end

    if use_mpi
        max_div = MPI.Allreduce(max_div, max, run.comm)
        junc_div = MPI.Allreduce(junc_div, max, run.comm)
        max_gcl = MPI.Allreduce(max_gcl, max, run.comm)
        min_rho = MPI.Allreduce(min_rho, min, run.comm)
        min_p = MPI.Allreduce(min_p, min, run.comm)
        max_v2 = MPI.Allreduce(max_v2, max, run.comm)
        total_vol = MPI.Allreduce(total_vol, +, run.comm)
        if analytic_prim_fn !== nothing
            l1_v = MPI.Allreduce(collect(l1_err), +, run.comm)
            l2_v = MPI.Allreduce(collect(l2_err_sq), +, run.comm)
            l1_err = SVector{8,T}(ntuple(c -> l1_v[c], Val(8)))
            l2_err_sq = SVector{8,T}(ntuple(c -> l2_v[c], Val(8)))
        end
    end

    integral = rmhd_multiblock_conserved_integral(run.states, run.geometries, topo; comm=run.comm)
    return (;
        maximum_divergence=max_div,
        junction_max_divergence=junc_div,
        gcl_max_residual=max_gcl,
        minimum_density=min_rho,
        minimum_pressure=min_p,
        maximum_speed_squared=max_v2,
        integral,
        initial_integral=run.initial_integral,
        conservation_error=integral - run.initial_integral,
        maximum_iterations=run.maximum_iterations,
        l1_primitive=analytic_prim_fn === nothing ? nothing : (l1_err / total_vol),
        l2_primitive=analytic_prim_fn === nothing ? nothing : sqrt.(l2_err_sq / total_vol),
    )
end

# ── Configured `run_case!` HDF5 Curvilinear Multi-Block RMHD Bridge ──

function _rmhd_hdf5_periodic_lengths(topology::RMHDMultiblockTopology, raw_coords, span::NTuple{3,Float64})
    per = [span[1], span[2], span[3]]
    tol = 1e-12 * max(1.0, span[1], span[2], span[3])
    # 1. Exact periodic translation shifts recorded on interblock periodic seams.
    for iface in topology.interfaces
        d = iface.image_translation_1to2
        nz_axes = [a for a in 1:3 if abs(d[a]) > tol]
        if length(nz_axes) == 1
            a = nz_axes[1]
            per[a] = abs(d[a])
        end
    end
    # 2. Exact periodic translation shifts on single-block periodic face pairs.
    for (bid, (x, y, z)) in raw_coords
        coords = (x, y, z)
        sz = size(x)
        for a in 1:3
            if topology.face_bc[(bid, 2 * a - 1)] == RMHD_BC_PERIODIC &&
               topology.face_bc[(bid, 2 * a)] == RMHD_BC_PERIODIC
                idx_lo = (1, 1, 1)
                idx_hi = Base.setindex(idx_lo, sz[a], a)
                delta = abs(coords[a][idx_hi...] - coords[a][idx_lo...])
                delta > tol && (per[a] = delta)
            end
        end
    end
    return (per[1], per[2], per[3])
end

function _rmhd_hdf5_initializer_functions(
    config,
    model::RelativisticHydro.GammaLawRMHD{Float64},
    topology::RMHDMultiblockTopology,
    raw_coords,
)
    params = Simflow.rmhd_case_parameter_values(config)
    rho0 = Float64(params[:rmhd_density])
    p0 = Float64(params[:rmhd_pressure])
    bx0 = Float64(params[:rmhd_bx])
    init = config.initializer

    # Compute global bounding box and exact periodic lengths across all mesh blocks.
    lo = [Inf, Inf, Inf]; hi = [-Inf, -Inf, -Inf]
    for (x, y, z) in values(raw_coords)
        lo[1] = min(lo[1], minimum(x)); hi[1] = max(hi[1], maximum(x))
        lo[2] = min(lo[2], minimum(y)); hi[2] = max(hi[2], maximum(y))
        lo[3] = min(lo[3], minimum(z)); hi[3] = max(hi[3], maximum(z))
    end
    span = (max(hi[1] - lo[1], eps()), max(hi[2] - lo[2], eps()), max(hi[3] - lo[3], eps()))
    per_len = _rmhd_hdf5_periodic_lengths(topology, raw_coords, span)
    center = (0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]), 0.5 * (lo[3] + hi[3]))

    if init == "RMHDUniform"
        v_raw = get(params, :rmhd_velocity, [0.0, 0.0, 0.0])
        b_raw = get(params, :rmhd_magnetic, [bx0, 0.0, 0.0])
        q0 = SVector{8,Float64}(rho0, Float64(v_raw[1]), Float64(v_raw[2]), Float64(v_raw[3]),
            p0, Float64(b_raw[1]), Float64(b_raw[2]), Float64(b_raw[3]))
        B0 = SVector{3,Float64}(q0[6], q0[7], q0[8])
        return (r -> q0), nothing, B0, true
    elseif init == "RMHDBlast"
        r_b = Float64(get(params, :rmhd_blast_radius, 0.15 * min(span[1], span[2])))
        p_b = Float64(get(params, :rmhd_blast_pressure, 10.0))
        rho_b = Float64(get(params, :rmhd_blast_density, rho0))
        b_raw = get(params, :rmhd_magnetic, [bx0, 0.0, 0.0])
        B0 = SVector{3,Float64}(Float64(b_raw[1]), Float64(b_raw[2]), Float64(b_raw[3]))
        prim_fn = function (r::SVector{3,Float64})
            dr2 = (r[1] - center[1])^2 + (r[2] - center[2])^2 + (r[3] - center[3])^2
            # Smooth blast transition for well-resolved multi-block blast tests.
            s = 0.5 * (1.0 - tanh((sqrt(dr2) - r_b) / (0.15 * r_b)))
            return SVector{8,Float64}(rho0 + (rho_b - rho0) * s, 0.0, 0.0, 0.0, p0 + (p_b - p0) * s, B0[1], B0[2], B0[3])
        end
        return prim_fn, nothing, B0, true
    elseif init == "RMHDOrszagTang"
        v0 = Float64(get(params, :rmhd_orszag_v0, 0.5))
        b0 = bx0
        lx, ly = per_len[1], per_len[2]
        prim_fn = function (r::SVector{3,Float64})
            ux = 2.0 * r[1] / lx
            uy = 2.0 * r[2] / ly
            return SVector{8,Float64}(rho0, -v0 * sinpi(uy), v0 * sinpi(ux), 0.0, p0, -b0 * sinpi(uy), b0 * sinpi(2.0 * ux), 0.0)
        end
        vecpot_fn = function (r::SVector{3,Float64})
            ux = 2.0 * r[1] / lx
            uy = 2.0 * r[2] / ly
            az = b0 * ((ly / (2.0 * pi)) * cospi(uy) + (lx / (4.0 * pi)) * cospi(2.0 * ux))
            return SVector{3,Float64}(0.0, 0.0, az)
        end
        return prim_fn, vecpot_fn, nothing, true
    elseif init == "RMHDVortex"
        amp = Float64(get(params, :rmhd_vortex_amplitude, 0.25))
        rv = Float64(get(params, :rmhd_vortex_radius, 0.25 * min(span[2], span[3])))
        b_raw = get(params, :rmhd_magnetic, [bx0, 0.0, 0.0])
        B0 = SVector{3,Float64}(Float64(b_raw[1]), Float64(b_raw[2]), Float64(b_raw[3]))
        # Localized smooth relativistic magnetized vortex in (y,z) cross-section (ideal for butterfly pipe!).
        prim_fn = function (r::SVector{3,Float64})
            dy = r[2] - center[2]; dz = r[3] - center[3]
            r2 = (dy * dy + dz * dz) / (rv * rv)
            fac = amp * exp(-0.5 * r2)
            vy = -fac * (dz / rv)
            vz = fac * (dy / rv)
            by = B0[2] - 0.5 * fac * (dz / rv)
            bz = B0[3] + 0.5 * fac * (dy / rv)
            return SVector{8,Float64}(rho0, 0.0, vy, vz, p0, B0[1], by, bz)
        end
        vecpot_fn = function (r::SVector{3,Float64})
            dy = r[2] - center[2]; dz = r[3] - center[3]
            r2 = (dy * dy + dz * dz) / (rv * rv)
            ax_v = 0.5 * amp * rv * exp(-0.5 * r2)
            return SVector{3,Float64}(ax_v, 0.0, 0.0)
        end
        return prim_fn, vecpot_fn, B0, true
    else
        # RMHDPlanarAlfven / RMHDVolumeAlfven: exact oblique relativistic Alfvén wave via uniform B0 + A_pert!
        amp = Float64(params[:rmhd_wave_amplitude])
        modes = init == "RMHDVolumeAlfven" ? Int.(get(params, :rmhd_volume_modes, [1, 1, 1])) :
            [Int.(get(params, :rmhd_planar_modes, [1, 1]))..., 0]
        kvec = SVector{3,Float64}(2.0 * pi * modes[1] / per_len[1], 2.0 * pi * modes[2] / per_len[2],
            length(modes) >= 3 && modes[3] != 0 ? 2.0 * pi * modes[3] / per_len[3] : 0.0)
        kmag = sqrt(sum(abs2, kvec))
        khat = kvec / kmag
        khat, e1, e2 = rmhd_face_orthonormal_frame(khat)
        enthalpy = RelativisticHydro.enthalpy_density(model.eos, rho0, p0)
        b2 = bx0 * bx0
        frac = b2 / (enthalpy + b2 * (1.0 + amp * amp))
        va = sqrt(2.0 * frac / (1.0 + sqrt(1.0 - (2.0 * amp * frac)^2)))
        k_pi = SVector{3,Float64}(2.0 * modes[1] / per_len[1], 2.0 * modes[2] / per_len[2],
            length(modes) >= 3 && modes[3] != 0 ? 2.0 * modes[3] / per_len[3] : 0.0)
        prim_fn = function (r::SVector{3,Float64})
            arg = dot(k_pi, r)
            c, s = cospi(arg), sinpi(arg)
            v = (-va * amp) * (c * e1 + s * e2)
            b = bx0 * khat + (amp * bx0) * (c * e1 + s * e2)
            return SVector{8,Float64}(rho0, v[1], v[2], v[3], p0, b[1], b[2], b[3])
        end
        vecpot_fn = function (r::SVector{3,Float64})
            arg = dot(k_pi, r)
            c, s = cospi(arg), sinpi(arg)
            return -(amp * bx0 / kmag) * (c * e1 + s * e2)
        end
        return prim_fn, vecpot_fn, bx0 * khat, true
    end
end

function _rmhd_hdf5_fallback_bc_code(bc::Symbol)
    bc === :periodic && return RMHD_BC_PERIODIC
    bc in (:outflow, :zero_gradient, :supersonic_outflow) && return RMHD_BC_OUTFLOW
    bc in (:reflecting, :symmetry, :slip_wall) && return RMHD_BC_REFLECTING
    bc in (:conducting_wall, :no_slip_wall, :isothermal_wall, :adiabatic_wall) && return RMHD_BC_CONDUCTING_WALL
    bc === :inflow && return RMHD_BC_INFLOW
    return _rmhd_bc_code(bc)
end

function initialize_rmhd_hdf5_configured!(case_state, config)
    mesh_path = isabspath(config.mesh.path) ? config.mesh.path :
        abspath(joinpath(case_state.project_root, config.mesh.path))
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)
    fallback_bcs = map(_rmhd_hdf5_fallback_bc_code, config.mesh.boundaries)
    topology, geometries, raw_coords = load_rmhd_multiblock_mesh(
        mesh_path; ghost=NG, rank, nprocs, fallback_boundaries=fallback_bcs,
    )
    model = RelativisticHydro.IdealMagnetofluid(RelativisticHydro.GammaLawEOS(Float64(config.physics.gamma)))
    params = Simflow.rmhd_case_parameter_values(config)
    inflow_by_block = Dict{Int,NTuple{6,SVector{8,Float64}}}()
    if haskey(params, :rmhd_inflow_state)
        qi = SVector{8,Float64}(ntuple(c -> Float64(params[:rmhd_inflow_state][c]), 8))
        for bid in topology.local_blocks
            inflow_by_block[bid] = ntuple(_ -> qi, 6)
        end
    end

    prim_fn, vecpot_fn, uniform_b, cell_avg = _rmhd_hdf5_initializer_functions(config, model, topology, raw_coords)
    run = initialize_rmhd_multiblock_run(
        topology, geometries, model, prim_fn;
        vecpot_fn, uniform_b, cell_average=cell_avg, inflow_by_block, comm,
    )
    if config.checkpoint.enabled || config.checkpoint.restart !== nothing
        run.checkpoint = _new_rmhd_checkpoint_owner(config, case_state.snapshot)
    end
    if config.checkpoint.restart !== nothing
        marker = abspath(joinpath(case_state.project_root, config.checkpoint.restart))
        restore_rmhd_multiblock_checkpoint!(run, config, marker)
    end
    return run
end

function advance_rmhd_hdf5_configured!(run::RMHDMultiblockRunState{Float64}, config; after_accept=nothing)
    method = Simflow.rmhd_algorithm_plan(config)
    params = Simflow.rmhd_case_parameter_values(config)
    cfl = Float64(config.numerics.cfl)
    cfl_mode = Symbol(get(params, :rmhd_cfl_mode, "wave_speed"))
    vrec = Symbol(get(params, :rmhd_velocity_reconstruction, "velocity"))
    riemann = config.numerics.riemann
    final_time = Float64(config.time.final_time)
    retries = 0
    while run.time < final_time && run.steps < config.time.max_steps
        rem = final_time - run.time
        dt = min(rmhd_multiblock_dt(run, cfl; cfl_mode), rem)
        res = advance_rmhd_multiblock_step_with_retry!(
            run; dt, cfl, spatial_order=method.spatial_order, riemann, velocity_reconstruction=vrec,
        )
        retries += res.rejected_attempts
        if dt == rem && res.rejected_attempts == 0
            run.time = final_time
        end
        if run.rank == 0 && (run.steps == 1 ||
                (config.time.output_interval > 0 && run.steps % config.time.output_interval == 0) ||
                run.time >= final_time || run.steps >= config.time.max_steps)
            Simflow.Printf.@printf("Step: %d Time: %.6e dt: %.6e\n", run.steps, run.time, run.last_dt)
            flush(stdout)
        end
        after_accept === nothing || after_accept(run)
    end
    diag = merge(rmhd_multiblock_diagnostics(run), (rejected_attempts=retries,))
    outcome = Simflow.run_outcome(;
        accepted_time=run.time, accepted_steps=run.steps, last_dt=run.last_dt,
        final_time=final_time, max_steps=config.time.max_steps,
    )
    return Simflow.with_run_outcome((
        blocks=[run.states[bid] for bid in sort(run.topology.local_blocks)],
        time=run.time, steps=run.steps,
        completed=run.time >= final_time || run.steps >= config.time.max_steps,
        reached_final_time=run.time >= final_time,
        diagnostics=diag,
        run_state=run,
    ), outcome)
end
