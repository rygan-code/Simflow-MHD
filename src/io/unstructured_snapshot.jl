# Float64/WORLD1 accepted snapshots for the existing unstructured SSP-RK3 path.
# CheckpointManager alone publishes/retains groups. This adapter does not run
# initialization, CT bootstrap/projection, or conservative reconstruction.
import SHA, TOML
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
import .Simflow: SnapshotManifest, snapshot_manifest_document,
    SnapshotRecoveryContract, assess_snapshot_recovery

const UNSTRUCTURED_SNAPSHOT_SCHEMA_VERSION = 1
const _UNSTRUCTURED_SNAPSHOT_OWNER = "unstructured/world-0/block-1"

mutable struct UnstructuredCheckpointState
    manager::CheckpointManager
    run_id::String
    recovery_parent::Any
    report::Any
    last_published_step::Union{Nothing,Int}
    last_published_marker::Union{Nothing,String}
end

function _new_unstructured_checkpoint_owner(config, snapshot)
    selection = config.checkpoint
    !selection.enabled && selection.restart === nothing && return nothing
    directory = abspath(joinpath(snapshot.project_root, selection.directory))
    return UnstructuredCheckpointState(
        CheckpointManager(directory; keep_num=selection.keep),
        "unstructured-$(getpid())-$(time_ns())", "none", nothing, nothing, nothing)
end

"""Detached accepted data. Its containers are read-only by contract."""
struct UnstructuredCommittedSnapshot
    epoch::Dict{String,Any}
    compatibility::Dict{String,Any}
    payloads::Dict{String,Any}
    specs::Dict{String,Any}
    provenance::Dict{String,Any}
end

_unstructured_snapshot_require(condition, message) = condition ||
    throw(ArgumentError("unstructured checkpoint: " * message))

function _unstructured_snapshot_scope!(state)
    _unstructured_snapshot_require(state.checkpoint isa UnstructuredCheckpointState,
        "no configured checkpoint owner")
    _unstructured_snapshot_require(EFFECTIVE_DEVICE in (:cpu, :cuda, :rocm) && FT === Float64,
        "this adapter supports explicit CPU/CUDA/ROCm Float64 only")
    _unstructured_snapshot_require(!state.config.parallel.enabled,
        "this adapter does not support configured parallel execution")
    _unstructured_snapshot_require(!MPI.Finalized() &&
        (!MPI.Initialized() || MPI.Comm_size(MPI.COMM_WORLD) == 1),
        "this adapter requires WORLD1")
    _unstructured_snapshot_require(state.comm === nothing || MPI.Comm_size(state.comm) == 1,
        "this adapter requires a single-rank communicator")
    block = state.block
    _unstructured_snapshot_require(block.U isa GPUArray{FT,2} && block.Q isa GPUArray{FT,2} &&
        block.partition === nothing && isempty(block.mpi_neighbors) &&
        isempty(block.mpi_send_list) && isempty(block.mpi_recv_list),
        "this adapter requires an unpartitioned native-backend block")
    _unstructured_snapshot_require(block.id == 1 && block.ncell > 0 &&
        block.ncell_tot == block.ncell + block.nghost && block.nface > 0,
        "invalid native block dimensions or identity")
    _unstructured_snapshot_require(size(block.U) == (block.ncell_tot, Ncons) &&
        size(block.Q) == (block.ncell_tot, Nprim), "invalid native state storage")
    _unstructured_snapshot_require(state.snapshot !== nothing && state.run_state !== nothing,
        "a configured snapshot and numeric control are required")
    Simflow.assert_execution_context!(state.lifecycle.execution_owner)
    Simflow.assert_transport_owner_reusable!(state.lifecycle.execution_owner;
        context=:unstructured_checkpoint)
    ledger = state.lifecycle.execution_owner.transport_ledger
    _unstructured_snapshot_require(ledger === nothing || isempty(ledger.active),
        "checkpoint requires all existing transport borrows to be complete")
    refs = block.ct === nothing ? (block.U, block.Q) :
        (block.U, block.Q, block.ct.phi_faces)
    Simflow.assert_transport_reusable!(refs; access=:host,
        context=:unstructured_checkpoint)
    return nothing
end

function _unstructured_snapshot_digest(document)
    encoding = sprint(io -> TOML.print(io, document; sorted=true))
    return bytes2hex(SHA.sha256(codeunits(encoding)))
end

# Shape/type/native byte order are part of this same-platform identity. These
# hashes read actual prepared arrays, not mesh filenames or requested counts.
function _unstructured_snapshot_array_identity(array)
    host = Array(array)
    io = IOBuffer()
    write(io, string(eltype(host)), '\n')
    write(io, Int64(ndims(host)))
    write(io, Int64.(collect(size(host))))
    write(io, reinterpret(UInt8, vec(host)))
    return Dict{String,Any}("type" => string(eltype(host)),
        "shape" => collect(size(host)), "sha256" => bytes2hex(SHA.sha256(take!(io))))
end

function _unstructured_snapshot_array_inventory(object, names)
    return Dict{String,Any}(String(name) =>
        _unstructured_snapshot_array_identity(getproperty(object, name)) for name in names)
end

function _unstructured_snapshot_compatibility(state; block=state.block)
    config, run = state.config, state.run_state
    _unstructured_snapshot_require(config.physics.ct ? block.ct !== nothing : block.ct === nothing,
        config.physics.ct ? "CT topology is absent" : "unexpected CT topology")
    read_arrays = _ -> begin
        geometry = _unstructured_snapshot_array_inventory(block, (
            :cell_vol, :cell_cx, :cell_cy, :cell_cz, :face_area,
            :face_nx, :face_ny, :face_nz, :face_cx, :face_cy, :face_cz,
            :node_x, :node_y, :node_z, :cn_dx, :cn_dy, :cn_dz, :cn_w))
        topology = _unstructured_snapshot_array_inventory(block, (
            :face_L, :face_R, :cell_face_offset, :cell_face_list, :cell_face_sign,
            :cn_offset, :cn_list, :face_bc_id, :face_bc_params,
            :periodic_ghost_cells, :periodic_source_cells,
            :periodic_face_primary, :periodic_face_partner, :face_node_offset, :face_node_list))
        counts = Dict("block_id" => block.id, "owned_cells" => block.ncell,
            "all_cells" => block.ncell_tot, "ghost_cells" => block.nghost,
            "faces" => block.nface, "nodes" => block.nnode)
        if config.physics.ct
            geometry["ct"] = _unstructured_snapshot_array_inventory(block.ct,
                (:edge_tx, :edge_ty, :edge_tz, :edge_length))
            topology["ct"] = _unstructured_snapshot_array_inventory(block.ct, (
                :edge_node_start, :edge_node_end, :face_edge_offset, :face_edge_list,
                :face_edge_sign, :edge_face_offset, :edge_face_list,
                :edge_cell_offset, :edge_cell_list, :periodic_edge_group_offset,
                :periodic_edge_group_list, :periodic_edge_group_sign))
            counts["edges"] = block.ct.nedge
        end
        return (; geometry, topology, counts, volumes=Array(block.cell_vol), areas=Array(block.face_area))
    end
    arrays = EFFECTIVE_DEVICE === :cpu ? read_arrays(nothing) :
        _unstructured_snapshot_device_operation!(read_arrays, state, :compatibility; refs=(block,))
    geometry, topology, counts = arrays.geometry, arrays.topology, arrays.counts
    _unstructured_snapshot_require(all(isfinite, arrays.volumes) &&
        all(>(zero(FT)), @view(arrays.volumes[1:block.ncell])) &&
        all(area -> isfinite(area) && area > zero(FT), arrays.areas),
        "invalid physical cell volumes or face areas")
    partition = Dict{String,Any}("counts" => counts, "partition" => "unpartitioned",
        "rank" => 0, "size" => 1, "index_bytes" => sizeof(Int),
        "native_endian_bom" => string(ENDIAN_BOM))
    model_parameters = Dict{String,Any}(
        "gamma" => FT(γ), "gas_constant" => FT(Rg),
        "viscous" => config.physics.viscous, "resistive" => config.physics.resistive,
        "resistivity" => config.physics.resistivity,
        "prandtl" => config.physics.prandtl, "wall_temperature" => config.physics.wall_temperature)
    if config.physics.viscous
        model_parameters["sutherland_constant"] = config.physics.sutherland_constant
        model_parameters["sutherland_temperature"] = config.physics.sutherland_temperature
    end
    config.physics.equations === :MHD && (model_parameters["mu0_SI"] = FT(MU0_SI))
    algorithm_parameters = Dict{String,Any}(
        "order" => run.order, "riemann_id" => Int(run.riemann_id), "cfl" => run.cfl,
        "ct" => config.physics.ct,
        "density_floor" => FT(density_floor), "pressure_floor" => FT(pressure_floor),
        "cr_glm" => FT(cr_glm))
    compatibility = Dict{String,Any}(
        "model" => Dict("system" => String(config.physics.equations), "closure" => "ideal_gas",
            "units" => config.physics.equations === :MHD ? "classical_SI" : "compressible_native_consistent",
            "parameters" => model_parameters),
        "mesh" => Dict("kind" => "unstructured_native", "dimension" => 3,
            "geometry_sha256" => _unstructured_snapshot_digest(geometry),
            "topology_sha256" => _unstructured_snapshot_digest(topology)),
        "layout" => Dict("id" => "unstructured_owned_cell_major", "version" => 1, "precision" => string(FT)),
        "algorithm" => Dict("id" => "unstructured_ssprk3", "version" => 1, "parameters" => algorithm_parameters),
        "partition" => Dict("identity" => _unstructured_snapshot_digest(partition),
            "rank_space" => "WORLD1/unpartitioned", "blocks" => ["block-1"]),
        "constraints" => Dict("same_partition_required" => true, "same_precision_required" => true,
            "geometry" => geometry, "topology" => topology, "partition_description" => partition))
    # The CPU schema remains unchanged. Device targets independently require
    # the same backend before the strict native CT arithmetic is considered.
    EFFECTIVE_DEVICE === :cpu ||
        (compatibility["constraints"]["checkpoint_backend"] = String(EFFECTIVE_DEVICE))
    return compatibility
end

function _unstructured_snapshot_spec(role, components, location, meaning, units, orientation, shape, precision)
    return Dict{String,Any}("role" => role, "schema_version" => 1,
        "representation" => Dict("components" => components, "location" => location,
            "meaning" => meaning, "units" => units, "orientation" => orientation,
            "ghost" => location == "cell" ? "owned cells 1:ncell; ghosts rebuilt from native BC maps" :
                location == "face" ? "all local physical faces; no MPI partition replicas" : "none"),
        "shape" => collect(shape), "precision" => precision, "owner" => _UNSTRUCTURED_SNAPSHOT_OWNER)
end

function _unstructured_snapshot_specs(state; block=state.block)
    components = ["rho", "rho_u", "rho_v", "rho_w", "total_energy"]
    state.config.physics.equations === :MHD && append!(components, ["Bx", "By", "Bz", "psi"])
    meaning = state.config.physics.ct ?
        "owned FV fluid averages and exact carried CT B/zero psi; face phi is magnetic evolution authority" :
        "owned finite-volume conservative cell averages including GLM psi when present"
    specs = Dict{String,Any}("U" => _unstructured_snapshot_spec("evolved", components, "cell", meaning,
        state.config.physics.equations === :MHD ?
            "SI: rho kg/m^3; momentum kg/(m^2 s); energy J/m^3; B tesla; psi tesla m/s" :
            "native consistent density/momentum/energy per volume; physical SI scale unknown",
        "Cartesian component order", (block.ncell, Ncons), string(FT)))
    if state.config.physics.ct
        specs["CT_phi_faces"] = _unstructured_snapshot_spec("evolved", ["phi"], "face",
            "area-integrated magnetic flux", "tesla m^2", "native face L to R normal",
            (block.nface,), string(FT))
    end
    time_units=state.config.physics.equations===:MHD ? "s" : "native_time; SI scale unknown"
    speed_units=state.config.physics.equations===:MHD ? "m/s" : "native_length/native_time; SI scale unknown"
    for (name, units, precision) in (("accepted_time", time_units, string(FT)),
            ("accepted_steps", "accepted-step index", "Int64"), ("last_dt", time_units, string(FT)),
            ("ch_glm", speed_units, string(FT)), ("last_observed_step", "accepted-step index", "Int64"))
        specs[name] = _unstructured_snapshot_spec("control", [name], "global",
            "accepted runtime control: " * name, units, "scalar", (1,), precision)
    end
    return specs
end

function _unstructured_snapshot_control!(control; state=nothing)
    step, observed = control.accepted_steps, control.last_observed_step
    _unstructured_snapshot_require(step isa Integer && !(step isa Bool) &&
        0 <= step <= typemax(Int) && observed isa Integer && !(observed isa Bool) && observed == step,
        "invalid accepted step or observer acknowledgement")
    _unstructured_snapshot_require(isfinite(control.accepted_time) && control.accepted_time >= zero(FT) &&
        isfinite(control.last_dt) && control.last_dt >= zero(FT) &&
        isfinite(control.ch_glm) && control.ch_glm >= zero(FT), "invalid accepted clock or GLM control")
    _unstructured_snapshot_require(step == 0 ?
        control.accepted_time == zero(FT) && control.last_dt == zero(FT) :
        control.accepted_time > zero(FT) && zero(FT) < control.last_dt <= control.accepted_time,
        "accepted step and physical clock disagree")
    if state !== nothing
        _unstructured_snapshot_require(state.run_state.max_steps >= step &&
            state.run_state.final_time >= control.accepted_time,
            "target time/step budget precedes saved accepted state")
    end
    return control
end

function _unstructured_snapshot_primitive(U)
    _unstructured_snapshot_require(U isa Matrix{FT} && size(U, 2) == Ncons && all(isfinite, U),
        "conservative payload has invalid storage or nonfinite values")
    Q = Matrix{FT}(undef, size(U, 1), Nprim)
    for cell in axes(U, 1)
        raw = _unstruct_raw_thermodynamics(U, cell)
        _unstructured_snapshot_require(all(isfinite, raw) &&
            !positivity_is_invalid(raw[1], raw[5]) && raw[6] > zero(FT),
            "invalid conservative thermodynamics at owned cell $cell; restore does not repair")
        _store_unstruct_primitive!(Q, U, cell, raw[1:6])
    end
    return Q
end

# Match the existing CPU scalar CT recovery exactly. No tolerance, projection,
# energy adjustment, U write or hidden repair is introduced by this check.
function _unstructured_snapshot_check_ct!(block, U, phi)
    _unstructured_snapshot_require(phi isa Vector{FT} && length(phi) == block.nface && all(isfinite, phi),
        "invalid CT face-flux payload")
    for cell in 1:block.ncell
        m11=zero(FT); m12=zero(FT); m13=zero(FT)
        m22=zero(FT); m23=zero(FT); m33=zero(FT)
        b1=zero(FT); b2=zero(FT); b3=zero(FT)
        for entry in block.cell_face_offset[cell]:block.cell_face_offset[cell+1]-1
            face = block.cell_face_list[entry]
            area = block.face_area[face]
            nx=block.face_nx[face]; ny=block.face_ny[face]; nz=block.face_nz[face]
            weight=area*area; normal_field=phi[face]/area
            m11+=weight*nx*nx; m12+=weight*nx*ny; m13+=weight*nx*nz
            m22+=weight*ny*ny; m23+=weight*ny*nz; m33+=weight*nz*nz
            b1+=weight*normal_field*nx; b2+=weight*normal_field*ny; b3+=weight*normal_field*nz
        end
        # The native solver deliberately returns zero on a singular matrix;
        # zero carried B must not turn that fallback into a restore guarantee.
        matrix_scale = max(abs(m11), abs(m22), abs(m33))
        _unstructured_snapshot_require(isfinite(matrix_scale) && matrix_scale > zero(FT),
            "invalid CT reconstruction geometry at cell $cell")
        a11=m11/matrix_scale; a12=m12/matrix_scale; a13=m13/matrix_scale
        a22=m22/matrix_scale; a23=m23/matrix_scale; a33=m33/matrix_scale
        determinant = a11*(a22*a33-a23*a23)-a12*(a12*a33-a13*a23)+
            a13*(a12*a23-a13*a22)
        _unstructured_snapshot_require(isfinite(determinant) && abs(determinant) > FT(100)*eps(FT),
            "singular CT reconstruction geometry at cell $cell")
        magnetic = _solve_ct_cell_field(m11,m12,m13,m22,m23,m33,b1,b2,b3)
        _unstructured_snapshot_require(all(isfinite, magnetic) &&
            all(axis -> magnetic[axis] == U[cell, 5+axis], 1:3) && iszero(U[cell, 9]),
            "CT carried cell B/psi disagrees with exact native face recovery at cell $cell")
    end
    for (primary, partner) in zip(block.periodic_face_primary, block.periodic_face_partner)
        _unstructured_snapshot_require(phi[partner] == -phi[primary], "CT periodic face orientation disagrees")
    end
    return nothing
end

Base.include(@__MODULE__, joinpath(@__DIR__, "unstructured_snapshot_device.jl"))

"""Capture accepted authority/control without retaining any solver array."""
function capture_unstructured_snapshot(state)
    _unstructured_partition_snapshot_requested(state) && return capture_unstructured_partition_snapshot(state)
    _unstructured_snapshot_scope!(state)
    run, block, owner = state.run_state, state.block, state.checkpoint
    _unstructured_snapshot_require(run.initialized && state.lifecycle.phase in (:ready, :advancing, :finished, :writing),
        "capture requires an initialized accepted boundary")
    control = _unstructured_snapshot_control!((accepted_time=run.accepted_time,
        accepted_steps=run.accepted_steps, last_dt=run.last_dt, ch_glm=run.ch_glm,
        last_observed_step=run.last_observed_step))
    compatibility = _unstructured_snapshot_compatibility(state)
    device_authority = EFFECTIVE_DEVICE === :cpu ? nothing :
        _unstructured_snapshot_device_capture(state)
    U = EFFECTIVE_DEVICE === :cpu ? copy(@view block.U[1:block.ncell, :]) : device_authority.U
    EFFECTIVE_DEVICE === :cpu && _unstructured_snapshot_primitive(U)
    payloads = Dict{String,Any}("U" => U, "accepted_time" => FT[control.accepted_time],
        "accepted_steps" => Int64[control.accepted_steps], "last_dt" => FT[control.last_dt],
        "ch_glm" => FT[control.ch_glm], "last_observed_step" => Int64[control.last_observed_step])
    if state.config.physics.ct
        phi = EFFECTIVE_DEVICE === :cpu ? copy(block.ct.phi_faces) : device_authority.phi
        EFFECTIVE_DEVICE === :cpu && _unstructured_snapshot_check_ct!(block, U, phi)
        payloads["CT_phi_faces"] = phi
    end
    epoch = Dict{String,Any}("run_id" => owner.run_id,
        "snapshot_id" => "$(owner.run_id)-$(control.accepted_steps)",
        "accepted_step" => control.accepted_steps, "time" => control.accepted_time,
        "dt" => control.last_dt, "state" => "accepted")
    provenance = Dict{String,Any}(
        "source" => Dict("identity" => "unknown", "reason" => "runtime source is not attested by this writer"),
        "effective_config" => Simflow.case_config_document(state.config),
        "environment" => Dict("julia" => string(VERSION), "precision" => string(FT),
            "device" => String(EFFECTIVE_DEVICE), "world_size" => 1,
            "captured" => Simflow.case_snapshot_recorded_environment(state.snapshot)),
        "external_inputs" => Dict("identity" => "unknown", "actual_mesh_fingerprints_recorded" => true),
        "recovery_parent" => deepcopy(owner.recovery_parent))
    return UnstructuredCommittedSnapshot(epoch, compatibility, payloads,
        _unstructured_snapshot_specs(state), provenance)
end

function _unstructured_snapshot_h5(operation, path, mode, manager)
    file = h5open(path, mode)
    result = try
        operation(file)
    catch
        _attempt_cleanup!(manager.latest_cleanup_failures, :unstructured_checkpoint_file_close,
            () -> close(file))
        rethrow()
    end
    close(file)
    return result
end

function _unstructured_snapshot_manifest(snapshot, stage, step)
    name = "chk-$step-b1.h5"
    members = Dict{String,Any}("block_1" => Dict{String,Any}("path" => name,
        "bytes" => filesize(joinpath(stage, name)), "sha256" => _checkpoint_file_sha256(joinpath(stage, name)),
        "owner" => _UNSTRUCTURED_SNAPSHOT_OWNER, "epoch" => deepcopy(snapshot.epoch)))
    payloads = Dict{String,Any}()
    for (id, spec) in snapshot.specs
        payload = deepcopy(spec)
        payload["member"] = "block_1"
        payload["dataset"] = id
        payloads[id] = payload
    end
    return SnapshotManifest(Dict{String,Any}("schema_version" => 1,
        "epoch" => snapshot.epoch, "compatibility" => snapshot.compatibility,
        "members" => members, "payloads" => payloads, "provenance" => snapshot.provenance))
end

"""Publish one detached accepted group through the sole checkpoint manager."""
function write_unstructured_checkpoint!(state; manager=state.checkpoint.manager)
    _unstructured_partition_snapshot_requested(state) && return write_unstructured_partition_checkpoint!(state;manager)
    snapshot = capture_unstructured_snapshot(state)
    owner = state.checkpoint
    _unstructured_snapshot_require(manager isa CheckpointManager, "invalid checkpoint manager")
    step = Int(snapshot.epoch["accepted_step"])
    marker = checkpoint_completion_path(manager, step)
    # An injected manager still inherits source protections; it cannot prune or
    # overwrite input merely because publication uses a different test service.
    if manager !== owner.manager
        union!(manager.protected_steps, owner.manager.protected_steps)
        protect_checkpoint_paths!(manager, collect(owner.manager.protected_paths))
    end
    names = ["chk-$step-b1.h5", "chk-$step-manifest.toml"]
    tx = begin_checkpoint!(manager, step, names)
    try
        _unstructured_snapshot_h5(joinpath(tx.staging_directory, names[1]), "w", manager) do file
            file["adapter_schema_version"] = Int32(UNSTRUCTURED_SNAPSHOT_SCHEMA_VERSION)
            file["run_id"] = snapshot.epoch["run_id"]
            file["snapshot_id"] = snapshot.epoch["snapshot_id"]
            for (id, data) in snapshot.payloads
                file[id] = data
            end
        end
        manifest = _unstructured_snapshot_manifest(snapshot, tx.staging_directory, step)
        doc = snapshot_manifest_document(manifest)
        open(joinpath(tx.staging_directory, names[2]), "w") do io
            TOML.print(io, doc; sorted=true)
        end
        precomputed = Dict{String,String}(
            String(entry["path"]) => String(entry["sha256"])
            for entry in values(doc["members"])
            if haskey(entry, "path") && haskey(entry, "sha256")
        )
        commit_checkpoint!(manager, tx, [1]; precomputed_digests=precomputed)
    catch
        if !(tx.status in (:committed, :aborted))
            _attempt_cleanup!(manager.latest_cleanup_failures, :unstructured_checkpoint_abort,
                () -> abort_checkpoint!(manager, tx))
        end
        rethrow()
    end
    owner.last_published_step = step
    owner.last_published_marker = marker
    retain_checkpoints!(manager; current_step=step)
    return marker
end

function _unstructured_snapshot_target(state; block=state.block)
    contract_id = EFFECTIVE_DEVICE === :cpu ? "unstructured-cpu-owned-v1" : "unstructured-device-owned-v1"
    return SnapshotRecoveryContract(id=contract_id, version=1,
        compatibility=_unstructured_snapshot_compatibility(state; block),
        required_payloads=_unstructured_snapshot_specs(state; block),
        required_members=Dict("block_1" => _UNSTRUCTURED_SNAPSHOT_OWNER))
end

function _unstructured_snapshot_read_payloads(state, marker, step, target; block=state.block)
    directory, manager = dirname(marker), state.checkpoint.manager
    expected_names = Set(["chk-$step-b1.h5", "chk-$step-manifest.toml"])
    group = try
        _checkpoint_manifest(directory, step)
    catch error
        throw(ArgumentError("unstructured checkpoint: damaged completion group: " * sprint(showerror, error)))
    end
    _unstructured_snapshot_require(group !== nothing && Set(group.files) == expected_names &&
        collect(group.block_ids) == [1], "missing, damaged or unexpected complete file group")
    for name in [collect(expected_names); basename(marker)]
        path = joinpath(directory, name)
        _unstructured_snapshot_require(isfile(path) && !islink(path), "linked or absent group member $name")
    end
    _unstructured_snapshot_h5(marker, "r", manager) do file
        _unstructured_snapshot_require(read(file["schema_version"]) == 2 && read(file["step"]) == step,
            "only completion schema 2 is supported; no legacy fallback")
    end
    manifest = SnapshotManifest(TOML.parsefile(joinpath(directory, "chk-$step-manifest.toml")))
    document = snapshot_manifest_document(manifest)
    plan = assess_snapshot_recovery(manifest, target)
    _unstructured_snapshot_require(plan.grade === :full_authoritative && isempty(plan.operations),
        "target compatibility rejected: " * join(plan.reasons, "; "))
    specs = _unstructured_snapshot_specs(state; block)
    _unstructured_snapshot_require(Set(keys(document["payloads"])) == Set(keys(specs)), "unexpected payload inventory")
    _unstructured_snapshot_require(document["epoch"]["accepted_step"] == step, "manifest epoch does not match group")
    member = document["members"]["block_1"]
    data_path = joinpath(directory, "chk-$step-b1.h5")
    _unstructured_snapshot_require(member["path"] == basename(data_path) &&
        member["bytes"] == filesize(data_path) && member["sha256"] == _checkpoint_file_sha256(data_path),
        "scientific member bytes disagree with completion group")
    payloads = _unstructured_snapshot_h5(data_path, "r", manager) do file
        _unstructured_snapshot_require(Set(keys(file)) == union(Set(keys(specs)),
            Set(["adapter_schema_version", "run_id", "snapshot_id"])), "unexpected HDF5 dataset inventory")
        _unstructured_snapshot_require(read(file["adapter_schema_version"]) == UNSTRUCTURED_SNAPSHOT_SCHEMA_VERSION &&
            read(file["run_id"]) == document["epoch"]["run_id"] &&
            read(file["snapshot_id"]) == document["epoch"]["snapshot_id"], "payload schema or epoch identity differs")
        data = Dict{String,Any}()
        for (id, spec) in specs
            claim = document["payloads"][id]
            _unstructured_snapshot_require(claim["member"] == "block_1" && claim["dataset"] == id,
                "payload address disagrees for $id")
            values = read(file[id])
            _unstructured_snapshot_require(values isa Array && collect(size(values)) == spec["shape"] &&
                string(eltype(values)) == spec["precision"], "payload storage disagrees for $id")
            data[id] = values
        end
        data
    end
    return (; document, plan, payloads)
end

"""
Restore only into an uninitialized configured native-backend state. All files, target
compatibility, storage, controls, thermodynamics and derived ghosts are checked
on detached data before authority/control writes. Successful copying does not
promise an atomic rollback after a subsequent runtime failure.
"""
function restore_unstructured_checkpoint!(state, marker_path)
    _unstructured_partition_snapshot_requested(state) && return restore_unstructured_partition_checkpoint!(state,marker_path)
    _unstructured_snapshot_scope!(state)
    run, block, owner = state.run_state, state.block, state.checkpoint
    _unstructured_snapshot_require(state.lifecycle.phase === :initializing && !run.initialized &&
        run.accepted_steps == 0 && iszero(run.accepted_time), "restore requires a fresh initializing state")
    marker = normpath(abspath(marker_path))
    matched = match(r"^chk-(\d+)-complete\.h5$", basename(marker))
    _unstructured_snapshot_require(matched !== nothing && isfile(marker) && !islink(marker),
        "restart must name an existing completion marker")
    step = tryparse(Int, matched.captures[1])
    _unstructured_snapshot_require(step !== nothing, "restart step is not representable")
    source_hash = _checkpoint_file_sha256(marker)
    # Pure topology construction allocates zero scratch only. It does not read
    # Q, initialize/project magnetic flux, recover B, or modify cell authority.
    # Build it on a shallow block clone so rejected files leave target CT and
    # the manager's input protections untouched as well as U/Q/control/report.
    target_block = if state.config.physics.ct && block.ct === nothing
        detached = UnstructBlock((getfield(block, name) for name in fieldnames(typeof(block)))...)
        if EFFECTIVE_DEVICE === :cpu
            build_unstruct_ct_topology!(detached)
        else
            _unstructured_snapshot_device_topology!(state, detached)
        end
        detached
    else
        block
    end
    target = _unstructured_snapshot_target(state; block=target_block)
    source = _unstructured_snapshot_read_payloads(state, marker, step, target; block=target_block)
    data, epoch = source.payloads, source.document["epoch"]
    control = _unstructured_snapshot_control!((accepted_time=only(data["accepted_time"]),
        accepted_steps=only(data["accepted_steps"]), last_dt=only(data["last_dt"]),
        ch_glm=only(data["ch_glm"]), last_observed_step=only(data["last_observed_step"])); state)
    _unstructured_snapshot_require(control.accepted_steps == epoch["accepted_step"] &&
        control.accepted_time == epoch["time"] && control.last_dt == epoch["dt"],
        "payload control and manifest epoch disagree")
    device_candidate = EFFECTIVE_DEVICE === :cpu ? nothing :
        _unstructured_snapshot_device_candidate(state, target_block, data)
    if EFFECTIVE_DEVICE === :cpu
        Q_owned = _unstructured_snapshot_primitive(data["U"])
        state.config.physics.ct && _unstructured_snapshot_check_ct!(target_block, data["U"], data["CT_phi_faces"])
        candidate_u = zeros(FT, size(block.U))
        candidate_q = zeros(FT, size(block.Q))
        candidate_u[1:block.ncell, :] .= data["U"]
        candidate_q[1:block.ncell, :] .= Q_owned
        # Only U/Q differ in this short-lived block. Native ghost fill reads shared
        # geometry and writes these detached arrays; it never writes owned cells.
        candidate = UnstructBlock((name === :U ? candidate_u : name === :Q ? candidate_q :
            getfield(target_block, name) for name in fieldnames(typeof(target_block)))...)
        validate_unstruct_boundary_support(candidate)
        fill_unstruct_ghost!(candidate)
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
        _unstructured_snapshot_require(all(isfinite, candidate_u) && all(isfinite, candidate_q) &&
            all(>(zero(FT)), @view(candidate_q[:, 1])) && all(>(zero(FT)), @view(candidate_q[:, 5])),
            "native ghost reconstruction produced an invalid candidate")
    end
    # Detect group changes during the read before the first target-state write.
    _unstructured_snapshot_require(checkpoint_completion_valid(dirname(marker), step) &&
        _checkpoint_file_sha256(marker) == source_hash,
        "source group changed during restore validation")
    recovery_parent = Dict{String,Any}("marker_path" => marker,
        "marker_sha256" => source_hash, "source_run_id" => epoch["run_id"],
        "source_snapshot_id" => epoch["snapshot_id"])
    report = (scope=:actual_restore, grade=:full_authoritative,
        contract_id=source.plan.contract_id, contract_version=source.plan.contract_version,
        source_marker=marker, source_marker_sha256=source_hash,
        accepted_steps=Int(control.accepted_steps), accepted_time=control.accepted_time,
        last_dt=control.last_dt, unknown_provenance=source.plan.unknown_provenance,
        same_partition=true, primitive_recovery=:raw_no_repair,
        magnetic_recovery=state.config.physics.ct ? :retained_exact_with_consistency_check : :not_ct)
    protect_checkpoint_inputs!(owner.manager, step; directory=dirname(marker))
    if EFFECTIVE_DEVICE === :cpu
        copyto!(block.U, candidate_u)
        copyto!(block.Q, candidate_q)
        state.config.physics.ct && block.ct === nothing && (block.ct = target_block.ct)
        state.config.physics.ct && copyto!(block.ct.phi_faces, data["CT_phi_faces"])
        gpu_sync()
        Simflow.mark_transport_synchronized!(; stream=:default)
    else
        _unstructured_snapshot_device_commit!(state, target_block, device_candidate)
        state.config.physics.ct && block.ct === nothing && (block.ct = target_block.ct)
    end
    run.accepted_time = control.accepted_time
    run.accepted_steps = Int(control.accepted_steps)
    run.last_dt = control.last_dt
    run.ch_glm = control.ch_glm
    run.last_observed_step = Int(control.last_observed_step)
    run.initialized = true
    owner.recovery_parent = recovery_parent
    owner.report = report
    # The borrowed durable epoch is already published. A terminal run with no
    # new step reuses it; it must not copy/overwrite a protected input step.
    owner.last_published_step = Int(control.accepted_steps)
    owner.last_published_marker = marker
    return owner.report
end

include(joinpath(@__DIR__, "unstructured_partition_snapshot.jl"))
