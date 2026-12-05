# Versioned multi-block curvilinear RMHD checkpoint write & strict validated restart.
# Preserves mesh/topology/geometry digests, model parameters, owned U[1:5] and owned
# CT face magnetic fluxes Phi_1..3 for exact resume on single-rank and multi-rank MPI.

import HDF5: h5open
import SHA, TOML, MPI

const RMHD_MULTIBLOCK_SNAPSHOT_SCHEMA_VERSION = 1

function _rmhd_mb_block_geometry_sha256(geom::RMHDCurvilinearGeometry{T}) where {T}
    g = geom.stage
    nx, ny, nz = g.dimensions
    io = IOBuffer()
    write(io, "RMHD_CURV_GEOM_V1\n", string(T), "\n", Int64(nx), Int64(ny), Int64(nz))
    owned_v = Array(@view g.inverse_volume[(NG + 1):(NG + nx), (NG + 1):(NG + ny), (NG + 1):(NG + nz)])
    write(io, reinterpret(UInt8, vec(owned_v)))
    for a in 1:3
        fdims = _rmhd_stage_face_dimensions(g.dimensions, a)
        off = 4 * (a - 1)
        for comp in 1:4
            arr = Array(@view g.metrics[off + comp][(NG + 1):(NG + fdims[1]), (NG + 1):(NG + fdims[2]), (NG + 1):(NG + fdims[3])])
            write(io, reinterpret(UInt8, vec(arr)))
        end
    end
    for c in 1:3
        nd = Array(@view geom.nodes[c][(NG + 1):(NG + nx + 1), (NG + 1):(NG + ny + 1), (NG + 1):(NG + nz + 1)])
        write(io, reinterpret(UInt8, vec(nd)))
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function _rmhd_mb_collect_geometry_digests(run::RMHDMultiblockRunState)
    topo = run.topology
    local_digests = Dict{Int,String}(bid => _rmhd_mb_block_geometry_sha256(run.geometries[bid]) for bid in topo.local_blocks)
    if run.comm !== nothing && run.nprocs > 1
        all_digests = Dict{Int,String}()
        for bid in 0:(topo.nblocks - 1)
            owner = topo.rank_of_block[bid + 1]
            s = run.rank == owner ? local_digests[bid] : ""
            all_digests[bid] = MPI.bcast(s, owner, run.comm)
        end
        return [all_digests[bid] for bid in 0:(topo.nblocks - 1)]
    end
    return [local_digests[bid] for bid in 0:(topo.nblocks - 1)]
end

function _rmhd_mb_write_atomic_marker(path::AbstractString, doc::AbstractDict)
    mkpath(dirname(path))
    tmp = path * ".tmp.$(getpid()).$(time_ns())"
    toml_str = sprint(io -> TOML.print(io, doc; sorted=true))
    h5open(tmp, "w") do f
        f["schema_version"] = Int64(doc["schema_version"])
        f["kind"] = String(doc["kind"])
        f["manifest_toml"] = toml_str
        f["accepted_steps"] = Int64(doc["epoch"]["accepted_steps"])
        f["accepted_time"] = Float64(doc["epoch"]["accepted_time"])
    end
    mv(tmp, path; force=true)
    return path
end

function _rmhd_mb_read_marker_doc(path::AbstractString)
    if endswith(lowercase(path), ".h5")
        toml_str = h5open(path, "r") do f
            haskey(f, "manifest_toml") || throw(ArgumentError("RMHD multi-block checkpoint marker missing manifest_toml: $path"))
            String(read(f["manifest_toml"]))
        end
        return TOML.parse(toml_str)
    end
    return TOML.parsefile(path)
end

"""
    write_rmhd_multiblock_checkpoint!(run, directory; spatial_order=2, riemann=:hll, velocity_reconstruction=:velocity) -> marker_path

Write a versioned multi-block curvilinear RMHD checkpoint under `directory`, returning
the manifest marker path. Supports both single-rank multi-block and multi-rank MPI.
"""
function write_rmhd_multiblock_checkpoint!(
    run::RMHDMultiblockRunState{T},
    directory::AbstractString;
    spatial_order::Int=2,
    riemann::Symbol=:hll,
    velocity_reconstruction::Symbol=:velocity,
) where {T<:AbstractFloat}
    T === Float64 || throw(ArgumentError("multi-block RMHD checkpoint requires Float64"))
    use_mpi = run.comm !== nothing && run.nprocs > 1
    topo = run.topology
    geom_digests = _rmhd_mb_collect_geometry_digests(run)
    step = run.steps
    dir = abspath(directory)
    if run.rank == 0
        mkpath(dir)
    end
    use_mpi && MPI.Barrier(run.comm)

    # Each block is written to its own HDF5 payload file `chk-<step>-b<bid>.h5` so restarts
    # work identically even when restarted on a different rank count!
    for bid in topo.local_blocks
        st = run.states[bid]
        dims = topo.block_dims[bid + 1]
        bpath = joinpath(dir, "chk-$(step)-b$(bid).h5")
        tmp = bpath * ".tmp.$(getpid()).$(time_ns())"
        h5open(tmp, "w") do f
            f["schema_version"] = Int64(RMHD_MULTIBLOCK_SNAPSHOT_SCHEMA_VERSION)
            f["block_id"] = Int64(bid)
            f["dimensions"] = Int64[dims[1], dims[2], dims[3]]
            f["U"] = Array(@view st.U[(NG + 1):(NG + dims[1]), (NG + 1):(NG + dims[2]), (NG + 1):(NG + dims[3]), 1:5])
            for (axis, name) in ((1, "CT_phi_x"), (2, "CT_phi_y"), (3, "CT_phi_z"))
                fdims = _rmhd_stage_face_dimensions(dims, axis)
                f[name] = Array(@view st.faces[axis][(NG + 1):(NG + fdims[1]), (NG + 1):(NG + fdims[2]), (NG + 1):(NG + fdims[3])])
            end
        end
        mv(tmp, bpath; force=true)
    end
    use_mpi && MPI.Barrier(run.comm)

    marker_path = joinpath(dir, "chk-$(step)-complete.h5")
    if run.rank == 0
        doc = Dict{String,Any}(
            "schema_version" => RMHD_MULTIBLOCK_SNAPSHOT_SCHEMA_VERSION,
            "kind" => "rmhd_curvilinear_multiblock",
            "model" => Dict{String,Any}(
                "system" => "RMHD",
                "closure" => "gamma_law_ideal_magnetofluid",
                "units" => "normalized_c1",
                "light_speed" => 1,
                "spacetime" => "MinkowskiCurvilinear",
                "gamma" => Float64(run.model.eos.gamma),
                "precision" => string(T),
            ),
            "mesh" => Dict{String,Any}(
                "nblocks" => topo.nblocks,
                "active_dimension" => topo.active_dimension,
                "block_dims" => [[d[1], d[2], d[3]] for d in topo.block_dims],
                "topology_sha256" => topo.topology_sha256,
                "geometry_sha256" => geom_digests,
            ),
            "algorithm" => Dict{String,Any}(
                "spatial_order" => spatial_order,
                "riemann" => String(riemann),
                "velocity_reconstruction" => String(velocity_reconstruction),
                "ghost_width" => NG,
                "strict_zero_floors" => true,
            ),
            "epoch" => Dict{String,Any}(
                "accepted_steps" => run.steps,
                "accepted_time" => Float64(run.time),
                "last_dt" => Float64(run.last_dt),
                "maximum_iterations" => run.maximum_iterations,
                "initial_integral" => Float64[run.initial_integral[c] for c in 1:8],
            ),
            "files" => Dict{String,Any}(
                "block_files" => ["chk-$(step)-b$(bid).h5" for bid in 0:(topo.nblocks - 1)],
            ),
        )
        _rmhd_mb_write_atomic_marker(marker_path, doc)
    end
    use_mpi && MPI.Barrier(run.comm)
    return marker_path
end

"""
    restore_rmhd_multiblock_checkpoint!(run, marker_path; rtol=32*eps(Float64), max_iterations=160)

Validate metadata, topology digest, per-block geometry digests, model, and precision,
then restore owned `U` and CT face fluxes `Phi_1..3` on every local block, recover
primitives strictly, synchronize ghosts, and restore epoch counters for exact resume.
"""
function restore_rmhd_multiblock_checkpoint!(
    run::RMHDMultiblockRunState{T},
    marker_path::AbstractString;
    rtol::T=T(32) * eps(T),
    max_iterations::Int=160,
) where {T<:AbstractFloat}
    isfile(marker_path) || throw(ArgumentError("RMHD multi-block checkpoint manifest not found: $marker_path"))
    doc = _rmhd_mb_read_marker_doc(marker_path)
    get(doc, "schema_version", 0) == RMHD_MULTIBLOCK_SNAPSHOT_SCHEMA_VERSION ||
        throw(ArgumentError("unsupported RMHD multi-block checkpoint schema_version"))
    get(doc, "kind", "") == "rmhd_curvilinear_multiblock" ||
        throw(ArgumentError("incompatible RMHD checkpoint kind: $(get(doc, "kind", ""))"))

    m_doc = doc["model"]
    get(m_doc, "system", "") == "RMHD" && get(m_doc, "precision", "") == string(T) &&
        Float64(get(m_doc, "gamma", NaN)) == Float64(run.model.eos.gamma) &&
        get(m_doc, "spacetime", "") == "MinkowskiCurvilinear" ||
        throw(ArgumentError("RMHD multi-block checkpoint model/precision mismatch"))

    mesh_doc = doc["mesh"]
    topo = run.topology
    expected_dims = [[d[1], d[2], d[3]] for d in topo.block_dims]
    Int(get(mesh_doc, "nblocks", -1)) == topo.nblocks &&
        get(mesh_doc, "block_dims", nothing) == expected_dims &&
        get(mesh_doc, "topology_sha256", "") == topo.topology_sha256 ||
        throw(ArgumentError("RMHD multi-block checkpoint mesh/topology mismatch"))

    geom_digests = _rmhd_mb_collect_geometry_digests(run)
    get(mesh_doc, "geometry_sha256", nothing) == geom_digests ||
        throw(ArgumentError("RMHD multi-block checkpoint geometry_sha256 mismatch (mesh coordinates/metrics changed)"))

    base_dir = dirname(abspath(marker_path))
    block_files = doc["files"]["block_files"]
    length(block_files) == topo.nblocks || throw(ArgumentError("malformed block_files list in checkpoint"))

    # Stage into candidate states first so failed restore never corrupts live run.states.
    staged = Dict{Int,RMHDStructuredStageState{T}}()
    for bid in topo.local_blocks
        bpath = joinpath(base_dir, block_files[bid + 1])
        isfile(bpath) || throw(ArgumentError("missing RMHD multi-block checkpoint payload: $bpath"))
        dims = topo.block_dims[bid + 1]
        st = RMHDStructuredStageState(run.geometries[bid].stage)
        h5open(bpath, "r") do f
            Int(read(f["block_id"])) == bid || throw(ArgumentError("checkpoint block_id mismatch in $bpath"))
            Tuple(Int.(read(f["dimensions"]))) == dims || throw(DimensionMismatch("checkpoint block dims mismatch in $bpath"))
            U_in = Array{T,4}(read(f["U"]))
            size(U_in) == (dims..., 5) && all(isfinite, U_in) ||
                throw(ArgumentError("invalid or nonfinite U dataset in $bpath"))
            @views st.U[(NG + 1):(NG + dims[1]), (NG + 1):(NG + dims[2]), (NG + 1):(NG + dims[3]), 1:5] .= U_in
            for (axis, name) in ((1, "CT_phi_x"), (2, "CT_phi_y"), (3, "CT_phi_z"))
                fdims = _rmhd_stage_face_dimensions(dims, axis)
                phi_in = Array{T,3}(read(f[name]))
                size(phi_in) == fdims && all(isfinite, phi_in) ||
                    throw(ArgumentError("invalid or nonfinite $name dataset in $bpath"))
                @views st.faces[axis][(NG + 1):(NG + fdims[1]), (NG + 1):(NG + fdims[2]), (NG + 1):(NG + fdims[3])] .= phi_in
            end
        end
        staged[bid] = st
    end

    rmhd_multiblock_sync_initial_phi!(staged, topo; comm=run.comm)
    for bid in topo.local_blocks
        ok, _, err = rmhd_curvilinear_recover_block!(staged[bid], run.model, run.geometries[bid], bid, 0; rtol, max_iterations)
        ok || throw(err)
    end
    rmhd_multiblock_exchange_ghosts!(staged, run.geometries, topo, run.model;
        comm=run.comm, inflow_by_block=run.inflow_by_block)

    # Atomic commit of restored state and epoch counters.
    for bid in topo.local_blocks
        _rmhd_copy_stage!(run.states[bid], staged[bid])
        _rmhd_copy_stage!(run.workspaces[bid].base, staged[bid])
        _rmhd_copy_stage!(run.workspaces[bid].candidate, staged[bid])
    end
    ep = doc["epoch"]
    run.steps = Int(ep["accepted_steps"])
    run.time = T(ep["accepted_time"])
    run.last_dt = T(ep["last_dt"])
    run.maximum_iterations = Int(ep["maximum_iterations"])
    init_v = ep["initial_integral"]
    run.initial_integral = SVector{8,T}(ntuple(c -> T(init_v[c]), Val(8)))
    return run
end

# Compatibility overload matching configured lifecycle signature `(run, config, marker)`.
restore_rmhd_multiblock_checkpoint!(run::RMHDMultiblockRunState, config, marker_path::AbstractString) =
    restore_rmhd_multiblock_checkpoint!(run, marker_path)

"""
    write_rmhd_multiblock_fields!(run, output_directory) -> manifest_path

Write per-block owned curvilinear cell centers, conserved `U[1:5]`, recovered
`primitive[1:8]`, CT face fluxes `CT_phi_{x,y,z}`, and discrete `divB` to HDF5 files.
"""
function write_rmhd_multiblock_fields!(
    run::RMHDMultiblockRunState{T},
    output_directory::AbstractString,
) where {T<:AbstractFloat}
    use_mpi = run.comm !== nothing && run.nprocs > 1
    dir = abspath(output_directory)
    if run.rank == 0
        mkpath(dir)
    end
    use_mpi && MPI.Barrier(run.comm)
    step = run.steps
    topo = run.topology
    for bid in topo.local_blocks
        st = run.states[bid]
        geom = run.geometries[bid]
        dims = topo.block_dims[bid + 1]
        nx, ny, nz = dims
        fpath = joinpath(dir, "rmhd_fields_step_$(step)_b$(bid).h5")
        tmp = fpath * ".tmp.$(getpid()).$(time_ns())"
        divb = Array{T,3}(undef, nx, ny, nz)
        f1, f2, f3 = st.faces
        inv_v = geom.stage.inverse_volume
        @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
            gi, gj, gk = i + NG, j + NG, k + NG
            divb[i, j, k] = ((f1[gi + 1, gj, gk] - f1[gi, gj, gk]) +
                             (f2[gi, gj + 1, gk] - f2[gi, gj, gk]) +
                             (f3[gi, gj, gk + 1] - f3[gi, gj, gk])) * inv_v[gi, gj, gk]
        end
        xc, yc, zc = geom.cell_centers
        h5open(tmp, "w") do f
            f["schema_version"] = Int64(RMHD_MULTIBLOCK_SNAPSHOT_SCHEMA_VERSION)
            f["block_id"] = Int64(bid)
            f["step"] = Int64(step)
            f["time"] = Float64(run.time)
            f["dimensions"] = Int64[nx, ny, nz]
            f["x_cell"] = Array(@view xc[(NG + 1):(NG + nx), (NG + 1):(NG + ny), (NG + 1):(NG + nz)])
            f["y_cell"] = Array(@view yc[(NG + 1):(NG + nx), (NG + 1):(NG + ny), (NG + 1):(NG + nz)])
            f["z_cell"] = Array(@view zc[(NG + 1):(NG + nx), (NG + 1):(NG + ny), (NG + 1):(NG + nz)])
            f["U"] = Array(@view st.U[(NG + 1):(NG + nx), (NG + 1):(NG + ny), (NG + 1):(NG + nz), 1:5])
            f["primitive"] = Array(@view st.primitive[(NG + 1):(NG + nx), (NG + 1):(NG + ny), (NG + 1):(NG + nz), 1:8])
            f["divB"] = divb
            for (axis, name) in ((1, "CT_phi_x"), (2, "CT_phi_y"), (3, "CT_phi_z"))
                fdims = _rmhd_stage_face_dimensions(dims, axis)
                f[name] = Array(@view st.faces[axis][(NG + 1):(NG + fdims[1]), (NG + 1):(NG + fdims[2]), (NG + 1):(NG + fdims[3])])
            end
        end
        mv(tmp, fpath; force=true)
    end
    use_mpi && MPI.Barrier(run.comm)
    return joinpath(dir, "rmhd_fields_step_$(step)_b0.h5")
end
