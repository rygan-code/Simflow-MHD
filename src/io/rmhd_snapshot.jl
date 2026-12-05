# Accepted snapshots for configured periodic RMHD in WORLD1.
# These are c=1 RMHD densities/area-integrated CT fluxes, never classical U5/B.
# CheckpointManager alone owns publication, source protection and retention.
import SHA, TOML
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
import .Simflow: SnapshotManifest, snapshot_manifest_document,
    SnapshotRecoveryContract, assess_snapshot_recovery

const RMHD_SNAPSHOT_SCHEMA_VERSION = 1
const _RMHD_SNAPSHOT_OWNER = "rmhd/world-0/block-1"
const _RMHD_SNAPSHOT_FACE_IDS = ("CT_phi_x", "CT_phi_y", "CT_phi_z")
const _RMHD_SNAPSHOT_RECOVERY_ITERATIONS = 160

mutable struct RMHDCheckpointState
    manager::CheckpointManager
    run_id::String
    recovery_parent::Any
    report::Any
    last_published_step::Union{Nothing,Int}
    last_published_marker::Union{Nothing,String}
    cached_contract::Any
    cached_contract_key::Any
    cached_compatibility::Any
    cached_compatibility_key::Any
end
function RMHDCheckpointState(manager::CheckpointManager,run_id::String,recovery_parent,
        report,last_published_step::Union{Nothing,Int},last_published_marker::Union{Nothing,String})
    return RMHDCheckpointState(manager,run_id,recovery_parent,report,
        last_published_step,last_published_marker,nothing,nothing,nothing,nothing)
end

function _new_rmhd_checkpoint_owner(config, snapshot)
    if isdefined(@__MODULE__, :_RMHD_OUTPUT_ROOT)
        getfield(@__MODULE__, :_RMHD_OUTPUT_ROOT)[] = snapshot.project_root
    end
    selection = config.checkpoint
    !selection.enabled && selection.restart === nothing && return nothing
    directory = abspath(joinpath(snapshot.project_root, selection.directory))
    return RMHDCheckpointState(CheckpointManager(directory; keep_num=selection.keep),
        "rmhd-$(getpid())-$(time_ns())", "none", nothing, nothing, nothing)
end

"""Detached accepted data. Its containers are read-only by contract."""
struct RMHDCommittedSnapshot
    epoch::Dict{String,Any}
    compatibility::Dict{String,Any}
    payloads::Dict{String,Any}
    specs::Dict{String,Any}
    provenance::Dict{String,Any}
end

_rmhd_snapshot_require(condition, message) = condition ||
    throw(ArgumentError("RMHD checkpoint: " * message))
_rmhd_snapshot_rtol() = FT(32)*eps(FT)
_rmhd_snapshot_cell_ranges(run) = ntuple(axis -> (NG+1):(NG+run.geometry.dimensions[axis]), 3)
_rmhd_snapshot_face_ranges(run, axis) = ntuple(direction ->
    (NG+1):(NG+_rmhd_stage_face_dimensions(run.geometry.dimensions, axis)[direction]), 3)

function _rmhd_snapshot_scope!(case_state, run; capture::Bool)
    _rmhd_snapshot_require(run isa RMHDConfiguredRunState &&
        run.checkpoint isa RMHDCheckpointState, "no configured RMHD checkpoint owner")
    config = case_state.config
    _rmhd_snapshot_require(EFFECTIVE_DEVICE in (:cpu,:cuda,:rocm) && FT in (Float32,Float64) &&
        config.backend.device === EFFECTIVE_DEVICE &&
        ((FT === Float64 && config.structured.precision === :float64) ||
         (FT === Float32 && config.structured.precision === :float32 &&
          EFFECTIVE_DEVICE in (:cpu,:cuda) && _rmhd_wave_dimension(run.wave) == 1)),
        "this adapter requires an explicit CPU, CUDA or ROCm Float64 backend (or single-rank 1D CPU/CUDA Float32)")
    _rmhd_snapshot_require(config.physics.equations === :RMHD && config.physics.ct &&
        !config.parallel.enabled && !config.parallel.gpu_aware,
        "this adapter requires configured single-rank ideal RMHD CT")
    Simflow.validate_rmhd_case_options(config)
    _rmhd_snapshot_require(!MPI.Finalized() && MPI.Initialized() &&
        MPI.Comm_size(MPI.COMM_WORLD) == 1, "this adapter requires initialized WORLD1")
    _rmhd_snapshot_require(run.model isa RelativisticHydro.GammaLawRMHD{FT} &&
        run.model.eos.gamma == FT(config.physics.gamma), "invalid configured RMHD model")
    _rmhd_snapshot_require(run.geometry.dimensions == config.mesh.cells && NG == config.structured.ghost_width &&
        _rmhd_wave_dimension(run.wave) == Simflow._rmhd_dimension(config),
        "configured RMHD geometry and wave layout disagree")
    _rmhd_snapshot_require(run.state.U isa Array{FT,4} &&
        run.state.primitive isa Array{FT,4} &&
        all(face -> face isa Array{FT,3}, run.state.faces), "RMHD storage must be native host arrays")
    _rmhd_validate_stage_inputs(run.state, run.workspace, run.geometry)
    line = _rmhd_base_wave(run.wave)
    _rmhd_snapshot_require(all(value -> isfinite(value) && value > zero(FT), run.spacing) &&
        all(isfinite, (line.density, line.pressure, line.longitudinal_field,
            line.amplitude, line.speed, line.lower, line.length)),
        "invalid configured geometry or wave parameters")
    _rmhd_snapshot_require(case_state.snapshot !== nothing,
        "a prepared configuration snapshot is required")
    owner = case_state.lifecycle.execution_owner
    Simflow.assert_transport_owner_reusable!(owner; context=:rmhd_checkpoint)
    _rmhd_snapshot_require(owner.transport_ledger === nothing || isempty(owner.transport_ledger.active),
        "checkpoint requires all transport borrows to be completed")
    if capture
        published=EFFECTIVE_DEVICE in (:cuda,:rocm) ? case_state.run_state.host : case_state.run_state
        _rmhd_snapshot_require(published === run,
            "capture requires this case's published run state")
        Simflow.execution_domain(owner)
        Simflow.assert_execution_context!(owner)
    end
    return nothing
end

function _rmhd_snapshot_digest(document)
    encoding = sprint(io -> TOML.print(io, document; sorted=true))
    return bytes2hex(SHA.sha256(codeunits(encoding)))
end

function _rmhd_snapshot_array_identity(array)
    host = Array(array)
    io = IOBuffer()
    write(io, string(eltype(host)), '\n')
    write(io, Int64(ndims(host)))
    write(io, Int64.(collect(size(host))))
    write(io, reinterpret(UInt8, vec(host)))
    return Dict{String,Any}("type" => string(eltype(host)), "shape" => collect(size(host)),
        "sha256" => bytes2hex(SHA.sha256(take!(io))))
end

function _rmhd_snapshot_toml_normalize(value)
    value isa AbstractFloat && return Float64(value)
    value isa AbstractDict && return Dict{String,Any}(String(k) => _rmhd_snapshot_toml_normalize(v) for (k, v) in value)
    value isa AbstractVector && return [_rmhd_snapshot_toml_normalize(v) for v in value]
    value isa Tuple && return [_rmhd_snapshot_toml_normalize(v) for v in value]
    return deepcopy(value)
end

function _rmhd_snapshot_compatibility(case_state, run)
    config, geometry = case_state.config, run.geometry
    dimension = _rmhd_wave_dimension(run.wave)
    wave = _rmhd_base_wave(run.wave)
    geometry_description = Dict{String,Any}(
        "dimensions" => collect(geometry.dimensions), "spacing" => Float64.(collect(run.spacing)),
        "lower" => Float64.(collect(config.mesh.lower)), "upper" => Float64.(collect(config.mesh.upper)),
        "inverse_volume" => _rmhd_snapshot_array_identity(geometry.inverse_volume),
        "metrics" => Dict(string(component) => _rmhd_snapshot_array_identity(geometry.metrics[component])
            for component in 1:12))
    periodic_vec = [d > dimension ? true : config.structured.periodic[d] for d in 1:3]
    topology = Dict{String,Any}("kind" => "single_cartesian_block", "periodic" => periodic_vec,
        "dimensions" => collect(geometry.dimensions), "ghost_width" => NG,
        "cell_storage" => collect(size(run.state.U)),
        "primitive_storage" => collect(size(run.state.primitive)),
        "face_storage" => [collect(size(face)) for face in run.state.faces],
        "physical_faces" => [collect(_rmhd_stage_face_dimensions(geometry.dimensions, axis)) for axis in 1:3],
        "face_orientation" => "positive logical axis; both periodic endpoint replicas retained")
    all(==(:periodic), config.mesh.boundaries) || (topology["boundaries"] = String.(collect(config.mesh.boundaries)))
    if dimension>1
        topology["active_dimension"] = dimension
        topology["physical_edges"] = [collect(ntuple(d -> geometry.dimensions[d]+Int(d!=axis),3)) for axis in 1:3]
        topology["edge_storage"] = collect(geometry.dimensions .+ 1)
        topology["edge_orientation"] = "positive logical axis; line integral rebuilt at each RK stage"
    end
    partition = Dict{String,Any}("rank" => 0, "size" => 1, "blocks" => [1],
        "dimensions" => collect(geometry.dimensions), "ghost_width" => NG,
        "index_bytes" => sizeof(Int), "native_endian_bom" => string(ENDIAN_BOM))
    wave_description = Dict{String,Any}("initializer" => config.initializer,
        "density" => Float64(wave.density), "pressure" => Float64(wave.pressure),
        "longitudinal_field" => Float64(wave.longitudinal_field), "amplitude" => Float64(wave.amplitude),
        "speed" => Float64(wave.speed), "lower" => Float64(wave.lower), "length" => Float64(wave.length))
    if dimension==3
        wave_description["frame"] = [Float64.(collect(run.wave.normal)),Float64.(collect(run.wave.tangent)),Float64.(collect(run.wave.binormal))]
        wave_description["cycles_per_length"] = Float64.(collect(run.wave.cycles_per_length))
    end
    layout_id = ("rmhd_cell_D_S_tau_and_area_integrated_CT","rmhd_planar_D_S_tau_and_area_integrated_CT",
        "rmhd_volume_D_S_tau_and_area_integrated_CT")[dimension]
    compatibility=Dict{String,Any}(
        "model" => Dict("system" => "RMHD", "closure" => "gamma_law_ideal_magnetofluid",
            "units" => "normalized_c1_electromagnetic_energy_half_B2_plus_E2; SI scales unknown",
            "parameters" => Dict("gamma" => Float64(run.model.eos.gamma), "light_speed" => 1.0,
                "spacetime" => "MinkowskiCartesian", "rest_mass_energy_subtracted" => true)),
        # Preserve schema v1 compatibility for single-rank 1D RMHD runs (treated as 3D strip).
        "mesh" => Dict("kind" => "rmhd_cartesian_native", "dimension" => dimension==2 ? 2 : 3,
            "geometry_sha256" => _rmhd_snapshot_digest(geometry_description),
            "topology_sha256" => _rmhd_snapshot_digest(topology)),
        "layout" => Dict("id" => layout_id, "version" => 1,
            "precision" => string(FT)),
        "algorithm" => Dict("id" => "configured_rmhd_periodic_hll_ssprk3_ct", "version" => 1,
            "parameters" => Dict("spatial_order" => config.numerics.order,
                "riemann" => String(config.numerics.riemann), "cfl" => Float64(config.numerics.cfl),
                "density_floor" => Float64(config.numerics.density_floor),
                "pressure_floor" => Float64(config.numerics.pressure_floor),
                "recovery_rtol" => Float64(_rmhd_snapshot_rtol()),
                "recovery_max_iterations" => _RMHD_SNAPSHOT_RECOVERY_ITERATIONS,
                "wave" => wave_description)),
        "partition" => Dict("identity" => _rmhd_snapshot_digest(partition),
            "rank_space" => "WORLD1/single-block", "blocks" => ["block-1"]),
        "constraints" => Dict("same_partition_required" => true, "same_precision_required" => true,
            "geometry" => geometry_description, "topology" => topology,
            "partition_description" => partition, "SI_mapping" => "unknown"))
    if run.services!==nothing
        algorithm=compatibility["algorithm"]
        algorithm["id"]=run.services.method.checkpoint_id
        algorithm["parameters"]["initial_projection"]=_rmhd_snapshot_toml_normalize(Simflow.rmhd_algorithm_plan_document(config)["initial_projection"])
        algorithm["parameters"]["initial_parameters"]=Dict(String(k)=>_rmhd_snapshot_toml_normalize(v) for (k,v) in Simflow.rmhd_case_parameter_values(config))
        algorithm["parameters"]["providers"]=_rmhd_snapshot_toml_normalize(run.services.manifest)
    end
    EFFECTIVE_DEVICE in (:cuda,:rocm) && (compatibility["constraints"]["execution_backend"]=String(EFFECTIVE_DEVICE))
    return compatibility
end

function _rmhd_snapshot_spec(role, components, location, meaning, units, orientation, ghost, shape, precision)
    return Dict{String,Any}("role" => role, "schema_version" => 1,
        "representation" => Dict("components" => components, "location" => location,
            "meaning" => meaning, "units" => units, "orientation" => orientation, "ghost" => ghost),
        "shape" => collect(shape), "precision" => precision, "owner" => _RMHD_SNAPSHOT_OWNER)
end

function _rmhd_snapshot_specs(run)
    specs = Dict{String,Any}("U" => _rmhd_snapshot_spec("evolved", ["D","Sx","Sy","Sz","tau"],
        "cell", "finite-volume conserved density; tau excludes D rest-mass energy and includes electromagnetic energy",
        "normalized RMHD c=1 density/momentum/energy density; SI scales unknown", "Cartesian component order",
        "physical cells only; periodic ghosts rebuilt", (run.geometry.dimensions...,5), string(FT)))
    for axis in 1:3
        specs[_RMHD_SNAPSHOT_FACE_IDS[axis]] = _rmhd_snapshot_spec("evolved", ["Phi"], "face",
            "authoritative area-integrated magnetic flux (B dot n) A",
            "normalized B times normalized length squared; c=1; SI scales unknown", "positive logical axis $axis",
            "physical face extent including both periodic endpoint replicas; halo rebuilt",
            _rmhd_stage_face_dimensions(run.geometry.dimensions,axis), string(FT))
    end
    for (name, units, precision) in (("accepted_time", "normalized time; c=1; SI scale unknown", string(FT)),
            ("accepted_steps", "accepted-step index", "Int64"),
            ("last_dt", "normalized time; c=1; SI scale unknown", string(FT)))
        specs[name] = _rmhd_snapshot_spec("control", [name], "global", "accepted runtime control: " * name,
            units, "scalar", "none", (1,), precision)
    end
    specs["initial_integral"] = _rmhd_snapshot_spec("observation", ["D","Sx","Sy","Sz","tau","Bx","By","Bz"],
        "global", "original run initial volume integral; retained diagnostic baseline, not a new initial condition",
        "normalized C8 component density times normalized volume; SI scales unknown", "C8 component order", "none", (8,), string(FT))
    specs["maximum_iterations"] = _rmhd_snapshot_spec("observation", ["maximum_iterations"], "global",
        "maximum primitive recovery iterations of accepted historical steps", "iteration count", "scalar", "none", (1,), "Int64")
    if run.services!==nothing
        specs["source_integral"]=_rmhd_snapshot_spec("observation",["D","Sx","Sy","Sz","tau"],"global",
            "cumulative actual accepted SSP-RK source contribution", "c1 component density times normalized volume",
            "C5 component order","none",(5,),string(FT))
        for name in ("minimum_theta","limited_cells","source_calls")
            specs[name]=_rmhd_snapshot_spec("observation",[name],"global",
                "accepted RMHD method history: "*name,name=="minimum_theta" ? "dimensionless limiter" : "per-stage iteration count",
                "scalar","none",(1,),name=="minimum_theta" ? string(FT) : "Int64")
        end
    end
    return specs
end

function _rmhd_snapshot_control!(control; case_state=nothing)
    step, iterations = control.accepted_steps, control.maximum_iterations
    _rmhd_snapshot_require(step isa Integer && !(step isa Bool) && 0 <= step <= typemax(Int) &&
        iterations isa Integer && !(iterations isa Bool) && 0 <= iterations <= _RMHD_SNAPSHOT_RECOVERY_ITERATIONS,
        "invalid accepted step or historical recovery iteration count")
    _rmhd_snapshot_require(isfinite(control.accepted_time) && control.accepted_time >= zero(FT) &&
        isfinite(control.last_dt) && control.last_dt >= zero(FT), "invalid accepted clock")
    _rmhd_snapshot_require(step == 0 ?
        iszero(control.accepted_time) && iszero(control.last_dt) && iszero(iterations) :
        control.accepted_time > zero(FT) && zero(FT) < control.last_dt <= control.accepted_time && iterations > 0,
        "accepted clock or iteration history disagrees with accepted step")
    _rmhd_snapshot_require(length(control.initial_integral) == 8 && all(isfinite, control.initial_integral) &&
        control.initial_integral[1] > zero(FT) && control.initial_integral[5] > zero(FT),
        "invalid original diagnostic integral")
    if case_state !== nothing
        _rmhd_snapshot_require(case_state.config.time.max_steps >= step &&
            FT(case_state.config.time.final_time) >= control.accepted_time,
            "target time/step budget precedes saved accepted state")
    end
    return control
end

function _rmhd_snapshot_check_periodic_faces!(state, geometry; periodic::NTuple{3,Bool}=(true,true,true))
    for axis in 1:3
        extent = _rmhd_stage_face_dimensions(geometry.dimensions, axis)
        ranges = ntuple(direction -> (NG+1):(NG+extent[direction]), 3)
        _rmhd_snapshot_require(all(isfinite, view(state.faces[axis], ranges...)), "nonfinite physical CT face flux")
        periodic[axis] || continue
        lower_extent = ntuple(direction -> direction == axis ? 1 : geometry.dimensions[direction], 3)
        for location in CartesianIndices(lower_extent)
            low = location+CartesianIndex(NG,NG,NG)
            high = low+CartesianIndex(ntuple(direction -> direction == axis ? geometry.dimensions[axis] : 0, 3))
            _rmhd_snapshot_require(isequal(state.faces[axis][low], state.faces[axis][high]),
                "periodic CT endpoint fluxes disagree on axis $axis")
        end
    end
    return nothing
end

# Recover only P/ghosts on detached data. Never rewrite tau, project Phi, apply a
# floor, or use an analytic wave as the restored initial condition.
function _rmhd_snapshot_candidate_authority(run,payloads;periodic::NTuple{3,Bool}=(true,true,true))
    cells = run.geometry.dimensions .+ 2NG
    candidate = RMHDStructuredStageState(fill(FT(NaN),cells...,5), fill(FT(NaN),cells...,8),
        ntuple(_ -> fill(FT(NaN),(cells .+ 1)...), 3))
    view(candidate.U, _rmhd_snapshot_cell_ranges(run)..., :) .= payloads["U"]
    _rmhd_snapshot_require(all(isfinite, payloads["U"]), "nonfinite conservative authority")
    for axis in 1:3
        view(candidate.faces[axis], _rmhd_snapshot_face_ranges(run,axis)...) .= payloads[_RMHD_SNAPSHOT_FACE_IDS[axis]]
    end
    _rmhd_snapshot_check_periodic_faces!(candidate,run.geometry;periodic)
    return candidate
end

function _rmhd_snapshot_candidate(run,payloads;config=nothing)
    bc = config===nothing ? nothing : rmhd_boundary_spec(config,FT)
    periodic = bc===nothing ? (true,true,true) : bc.periodic
    candidate=_rmhd_snapshot_candidate_authority(run,payloads;periodic)
    if bc !== nothing
        rmhd_stage_boundary_ghosts!(candidate,run.geometry,0,zero(FT),:faces,bc,run.model)
        recovery_iterations = _rmhd_recover_stage!(candidate,run.model,run.geometry,0;
            rtol=_rmhd_snapshot_rtol(),max_iterations=_RMHD_SNAPSHOT_RECOVERY_ITERATIONS)
        rmhd_stage_boundary_ghosts!(candidate,run.geometry,0,zero(FT),:primitive,bc,run.model)
    else
        rmhd_periodic_stage_ghosts!(candidate,run.geometry,0,zero(FT),:faces)
        # Preserve the original RMHDStageRecoveryFailure and its stage/cell/result.
        recovery_iterations = _rmhd_recover_stage!(candidate,run.model,run.geometry,0;
            rtol=_rmhd_snapshot_rtol(),max_iterations=_RMHD_SNAPSHOT_RECOVERY_ITERATIONS)
        rmhd_periodic_stage_ghosts!(candidate,run.geometry,0,zero(FT),:primitive)
    end
    _rmhd_validate_initial_state(candidate,run.model,run.geometry,_rmhd_snapshot_rtol())
    _rmhd_snapshot_require(all(buffer -> all(isfinite,buffer), _rmhd_stage_arrays(candidate)),
        "periodic primitive/ghost recovery produced nonfinite data")
    return (; state=candidate, recovery_iterations)
end

function _rmhd_snapshot_cached_metadata(case_state,run)
    owner = run.checkpoint
    key = (objectid(case_state.config),objectid(run.geometry),objectid(run.model),run.spacing,
        objectid(run.wave),run.services === nothing ? nothing : objectid(run.services.manifest),
        EFFECTIVE_DEVICE)
    if owner isa RMHDCheckpointState && owner.cached_compatibility_key == key && owner.cached_compatibility !== nothing
        return owner.cached_compatibility
    end
    cached = (compatibility = _rmhd_snapshot_compatibility(case_state,run),specs = _rmhd_snapshot_specs(run))
    if owner isa RMHDCheckpointState
        owner.cached_compatibility_key = key
        owner.cached_compatibility = cached
    end
    return cached
end

"""Copy accepted authority/control into detached storage without file I/O."""
function capture_rmhd_snapshot(case_state; run=case_state.run_state)
    _rmhd_snapshot_scope!(case_state,run;capture=true)
    _rmhd_snapshot_require(case_state.lifecycle.phase in (:ready,:advancing,:finished,:writing),
        "capture requires an accepted initialized case boundary")
    owner = run.checkpoint
    control = _rmhd_snapshot_control!((accepted_time=run.time,accepted_steps=run.steps,
        last_dt=run.last_dt,initial_integral=run.initial_integral,maximum_iterations=run.maximum_iterations))
    _rmhd_validate_initial_state(run.state,run.model,run.geometry,_rmhd_snapshot_rtol())
    payloads = Dict{String,Any}("U" => copy(view(run.state.U,_rmhd_snapshot_cell_ranges(run)...,:)),
        "accepted_time" => FT[control.accepted_time], "accepted_steps" => Int64[control.accepted_steps],
        "last_dt" => FT[control.last_dt], "initial_integral" => collect(control.initial_integral),
        "maximum_iterations" => Int64[control.maximum_iterations])
    if run.services!==nothing
        payloads["source_integral"]=collect(run.services.source_integral)
        payloads["minimum_theta"]=FT[run.services.minimum_theta]
        payloads["limited_cells"]=Int64[run.services.limited_cells]
        payloads["source_calls"]=Int64[run.services.source_calls]
    end
    for axis in 1:3
        payloads[_RMHD_SNAPSHOT_FACE_IDS[axis]] = copy(view(run.state.faces[axis],_rmhd_snapshot_face_ranges(run,axis)...))
    end
    dim = _rmhd_wave_dimension(run.wave)
    periodic = ntuple(d -> d > dim ? true : case_state.config.structured.periodic[d], 3)
    verified=if EFFECTIVE_DEVICE in (:cuda,:rocm)
        _rmhd_snapshot_check_periodic_faces!(run.state,run.geometry;periodic)
        run.state
    else
        _rmhd_snapshot_candidate(run,payloads;config=case_state.config).state
    end
    if iszero(control.accepted_steps)
        _rmhd_snapshot_require(isequal(rmhd_configured_integral(verified,run.geometry),control.initial_integral),
            "initial diagnostic integral disagrees with the initial authority")
    end
    epoch = Dict{String,Any}("run_id" => owner.run_id,
        "snapshot_id" => "$(owner.run_id)-$(control.accepted_steps)", "accepted_step" => control.accepted_steps,
        "time" => Float64(control.accepted_time), "dt" => Float64(control.last_dt), "state" => "accepted")
    provenance = Dict{String,Any}(
        "source" => Dict("identity" => "unknown", "reason" => "runtime source is not attested by this writer"),
        "effective_config" => Simflow.case_config_document(case_state.snapshot.config),
        "environment" => Dict("julia" => string(VERSION), "precision" => string(FT), "device" => String(EFFECTIVE_DEVICE),
            "world_size" => 1, "captured" => Simflow.case_snapshot_recorded_environment(case_state.snapshot)),
        "external_inputs" => Dict("identity" => "unknown", "actual_geometry_fingerprints_recorded" => true),
        "recovery_parent" => deepcopy(owner.recovery_parent))
    meta = _rmhd_snapshot_cached_metadata(case_state,run)
    return RMHDCommittedSnapshot(epoch,deepcopy(meta.compatibility),payloads,
        deepcopy(meta.specs),provenance)
end

function _rmhd_snapshot_h5(operation,path,mode,manager)
    file = h5open(path,mode)
    result = try
        operation(file)
    catch
        _attempt_cleanup!(manager.latest_cleanup_failures,:rmhd_checkpoint_file_close,() -> close(file))
        rethrow()
    end
    close(file)
    return result
end

function _rmhd_snapshot_manifest(snapshot,stage,step)
    name = "chk-$step-b1.h5"
    members = Dict{String,Any}("block_1" => Dict{String,Any}("path" => name,
        "bytes" => filesize(joinpath(stage,name)), "sha256" => _checkpoint_file_sha256(joinpath(stage,name)),
        "owner" => _RMHD_SNAPSHOT_OWNER, "epoch" => deepcopy(snapshot.epoch)))
    payloads = Dict{String,Any}()
    for (id,spec) in snapshot.specs
        payload = deepcopy(spec)
        payload["member"] = "block_1"
        payload["dataset"] = id
        payloads[id] = payload
    end
    return SnapshotManifest(Dict{String,Any}("schema_version" => 1,"epoch" => snapshot.epoch,
        "compatibility" => snapshot.compatibility,"members" => members,"payloads" => payloads,
        "provenance" => snapshot.provenance))
end

"""Publish one accepted group through the sole CheckpointManager."""
function write_rmhd_checkpoint!(case_state;run=case_state.run_state,manager=run.checkpoint.manager)
    snapshot = capture_rmhd_snapshot(case_state;run)
    owner = run.checkpoint
    _rmhd_snapshot_require(manager isa CheckpointManager,"invalid checkpoint manager")
    step = Int(snapshot.epoch["accepted_step"])
    marker = checkpoint_completion_path(manager,step)
    if manager !== owner.manager
        union!(manager.protected_steps,owner.manager.protected_steps)
        protect_checkpoint_paths!(manager,collect(owner.manager.protected_paths))
    end
    names = ["chk-$step-b1.h5","chk-$step-manifest.toml"]
    tx = begin_checkpoint!(manager,step,names)
    try
        _rmhd_snapshot_h5(joinpath(tx.staging_directory,names[1]),"w",manager) do file
            file["adapter_schema_version"] = Int32(RMHD_SNAPSHOT_SCHEMA_VERSION)
            file["run_id"] = snapshot.epoch["run_id"]
            file["snapshot_id"] = snapshot.epoch["snapshot_id"]
            for (id,data) in snapshot.payloads
                file[id] = data
            end
        end
        manifest = _rmhd_snapshot_manifest(snapshot,tx.staging_directory,step)
        doc = snapshot_manifest_document(manifest)
        open(joinpath(tx.staging_directory,names[2]),"w") do io
            TOML.print(io,doc;sorted=true)
        end
        precomputed = Dict{String,String}(
            String(entry["path"]) => String(entry["sha256"])
            for entry in values(doc["members"])
            if haskey(entry,"path") && haskey(entry,"sha256")
        )
        commit_checkpoint!(manager,tx,[1]; precomputed_digests=precomputed)
    catch
        if !(tx.status in (:committed,:aborted))
            _attempt_cleanup!(manager.latest_cleanup_failures,:rmhd_checkpoint_abort,() -> abort_checkpoint!(manager,tx))
        end
        rethrow()
    end
    owner.last_published_step = step
    owner.last_published_marker = marker
    retain_checkpoints!(manager;current_step=step)
    return marker
end

function _rmhd_snapshot_target(case_state,run)
    meta = _rmhd_snapshot_cached_metadata(case_state,run)
    return SnapshotRecoveryContract(id="configured-rmhd-$(EFFECTIVE_DEVICE)-owned-v1",version=1,
        compatibility=meta.compatibility,required_payloads=meta.specs,
        required_members=Dict("block_1" => _RMHD_SNAPSHOT_OWNER))
end

function _rmhd_snapshot_read_payloads(case_state,run,marker,step,target)
    directory,manager = dirname(marker),run.checkpoint.manager
    expected_names = Set(["chk-$step-b1.h5","chk-$step-manifest.toml"])
    group = try
        _checkpoint_manifest(directory,step)
    catch error
        throw(ArgumentError("RMHD checkpoint: damaged completion group: " * sprint(showerror,error)))
    end
    _rmhd_snapshot_require(group !== nothing && Set(group.files) == expected_names && collect(group.block_ids) == [1],
        "missing, damaged or unexpected complete file group")
    for name in [collect(expected_names);basename(marker)]
        path = joinpath(directory,name)
        _rmhd_snapshot_require(isfile(path) && !islink(path),"linked or absent group member $name")
    end
    _rmhd_snapshot_h5(marker,"r",manager) do file
        schema,stored_step = read(file["schema_version"]),read(file["step"])
        _rmhd_snapshot_require(schema isa Integer && !(schema isa Bool) && schema == 2 &&
            stored_step isa Integer && !(stored_step isa Bool) && stored_step == step,
            "only completion schema 2 is supported; no legacy fallback")
    end
    manifest = SnapshotManifest(TOML.parsefile(joinpath(directory,"chk-$step-manifest.toml")))
    document = snapshot_manifest_document(manifest)
    plan = assess_snapshot_recovery(manifest,target)
    _rmhd_snapshot_require(plan.grade === :full_authoritative && isempty(plan.operations),
        "target compatibility rejected: " * join(plan.reasons,"; "))
    specs = _rmhd_snapshot_specs(run)
    _rmhd_snapshot_require(Set(keys(document["payloads"])) == Set(keys(specs)),"unexpected payload inventory")
    _rmhd_snapshot_require(document["epoch"]["accepted_step"] == step,"manifest epoch does not match group")
    member = document["members"]["block_1"]
    data_path = joinpath(directory,"chk-$step-b1.h5")
    _rmhd_snapshot_require(member["path"] == basename(data_path) && member["bytes"] == filesize(data_path) &&
        member["sha256"] == _checkpoint_file_sha256(data_path),"scientific member bytes disagree with completion group")
    payloads = _rmhd_snapshot_h5(data_path,"r",manager) do file
        _rmhd_snapshot_require(Set(keys(file)) == union(Set(keys(specs)),Set(["adapter_schema_version","run_id","snapshot_id"])),
            "unexpected HDF5 dataset inventory")
        schema = read(file["adapter_schema_version"])
        _rmhd_snapshot_require(schema isa Integer && !(schema isa Bool) && schema == RMHD_SNAPSHOT_SCHEMA_VERSION &&
            read(file["run_id"]) == document["epoch"]["run_id"] &&
            read(file["snapshot_id"]) == document["epoch"]["snapshot_id"],"payload schema or epoch identity differs")
        data = Dict{String,Any}()
        for (id,spec) in specs
            claim = document["payloads"][id]
            _rmhd_snapshot_require(claim["member"] == "block_1" && claim["dataset"] == id,
                "payload address disagrees for $id")
            values = read(file[id])
            _rmhd_snapshot_require(values isa Array && collect(size(values)) == spec["shape"] &&
                string(eltype(values)) == spec["precision"],"payload storage disagrees for $id")
            data[id] = values
        end
        data
    end
    return (;document,plan,payloads)
end

"""
Validate and restore into an unpublished, allocated run. No initializer,
bootstrap, tau repair or face projection is executed. Authority/control/source
protection are untouched until the detached strict recovery has succeeded.
"""
function restore_rmhd_checkpoint!(case_state,marker_path;run)
    _rmhd_snapshot_require(EFFECTIVE_DEVICE===:cpu,"GPU device restore requires a detached device candidate")
    return _restore_rmhd_checkpoint!(case_state,marker_path,run,
        (run,data,_) -> _rmhd_snapshot_candidate(run,data;config=case_state.config),_rmhd_copy_stage!)
end

function _restore_rmhd_checkpoint!(case_state,marker_path,run,rebuild,publish!)
    _rmhd_snapshot_scope!(case_state,run;capture=false)
    owner = run.checkpoint
    _rmhd_snapshot_require(case_state.lifecycle.phase === :initializing && case_state.run_state === nothing &&
        run.steps == 0 && iszero(run.time) && iszero(run.last_dt) &&
        owner.report === nothing && owner.last_published_step === nothing,
        "restore requires a fresh unpublished initializing run")
    marker = normpath(abspath(marker_path))
    matched = match(r"^chk-(\d+)-complete\.h5$",basename(marker))
    _rmhd_snapshot_require(matched !== nothing && isfile(marker) && !islink(marker),
        "restart must name an existing completion marker")
    step = tryparse(Int,matched.captures[1])
    _rmhd_snapshot_require(step !== nothing,"restart step is not representable")
    _rmhd_snapshot_require(basename(marker) == "chk-$step-complete.h5",
        "restart completion marker must use the canonical accepted-step name")
    source_hash = _checkpoint_file_sha256(marker)
    source = _rmhd_snapshot_read_payloads(case_state,run,marker,step,_rmhd_snapshot_target(case_state,run))
    data,epoch = source.payloads,source.document["epoch"]
    initial_integral = SVector{8,FT}(data["initial_integral"])
    control = _rmhd_snapshot_control!((accepted_time=only(data["accepted_time"]),
        accepted_steps=only(data["accepted_steps"]),last_dt=only(data["last_dt"]),initial_integral=initial_integral,
        maximum_iterations=only(data["maximum_iterations"]));case_state)
    service_history=if run.services===nothing
        nothing
    else
        integral=SVector{5,FT}(data["source_integral"]);theta=only(data["minimum_theta"])
        limited=only(data["limited_cells"]);calls=only(data["source_calls"])
        _rmhd_snapshot_require(all(isfinite,integral) && isfinite(theta) && 0<=theta<=1 &&
            limited>=0 && calls>=0,"invalid accepted RMHD source/reconstruction history")
        if control.accepted_steps==0
            _rmhd_snapshot_require(iszero(integral) && theta==1 && limited==0 && calls==0,
                "step-zero source/reconstruction history must be unconsumed")
        end
        (;integral,theta,limited,calls)
    end
    _rmhd_snapshot_require(control.accepted_steps == epoch["accepted_step"] &&
        control.accepted_time == epoch["time"] && control.last_dt == epoch["dt"],
        "payload control and manifest epoch disagree")
    rebuilt = rebuild(run,data,Int(control.accepted_steps))
    if iszero(control.accepted_steps)
        _rmhd_snapshot_require(isequal(rmhd_configured_integral(rebuilt.state,run.geometry),initial_integral),
            "initial diagnostic integral disagrees with the initial authority")
    end
    _rmhd_snapshot_require(checkpoint_completion_valid(dirname(marker),step) &&
        _checkpoint_file_sha256(marker) == source_hash,"source group changed during restore validation")
    recovery_parent = Dict{String,Any}("marker_path" => marker,"marker_sha256" => source_hash,
        "source_run_id" => epoch["run_id"],"source_snapshot_id" => epoch["snapshot_id"])
    report = (scope=:actual_restore,grade=:full_authoritative,contract_id=source.plan.contract_id,
        contract_version=source.plan.contract_version,source_marker=marker,source_marker_sha256=source_hash,
        accepted_steps=Int(control.accepted_steps),accepted_time=control.accepted_time,last_dt=control.last_dt,
        unknown_provenance=source.plan.unknown_provenance,same_partition=true,
        primitive_recovery=:strict_c1_no_repair,magnetic_recovery=:retained_exact_faces,
        recovery_maximum_iterations=rebuilt.recovery_iterations)
    protect_checkpoint_inputs!(owner.manager,step;directory=dirname(marker))
    publish!(run.state,rebuilt.state)
    run.initial_integral = initial_integral
    run.time = control.accepted_time
    run.steps = Int(control.accepted_steps)
    run.maximum_iterations = Int(control.maximum_iterations)
    run.last_dt = control.last_dt
    if service_history!==nothing
        run.services.source_integral=service_history.integral
        run.services.minimum_theta=service_history.theta
        run.services.limited_cells=Int(service_history.limited)
        run.services.source_calls=Int(service_history.calls)
    end
    owner.recovery_parent = recovery_parent
    owner.report = report
    # A restored terminal epoch already has a durable source group. Final write
    # without a new step must reuse it rather than overwrite protected input.
    owner.last_published_step = Int(control.accepted_steps)
    owner.last_published_marker = marker
    return owner.report
end
