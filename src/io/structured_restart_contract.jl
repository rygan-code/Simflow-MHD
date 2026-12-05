# Target-owned recovery policy for the existing structured reader. The input
# manifest never supplies or reduces the target's required state.
const STRUCTURED_RESTART_POLICY_VERSION = 1
const _RESTART_RUN_PARAMETERS = (
    "restart", "Time", "maxStep", "step_plt", "plt_out", "step_chk", "chk_out",
    "keep_chk_num", "checkpoint_dir", "plot_directory", "average_directory",
    "save_rpo_path", "debug_nan", "debug_sync", "profiling", "gpu_aware_mpi",
)

"""Version-1 allowlist: run limits, device/transport targets, output locations/cadence and debugging."""
function _restart_effective_projection(document)
    projected = deepcopy(document)
    pop!(projected,"name",nothing)
    pop!(projected,"modules",nothing)
    # Mesh paths may relocate; the actual geometry/topology is compared below.
    haskey(projected,"mesh") && pop!(projected["mesh"],"path",nothing)
    for (table,keys) in (("time",("final_time","max_steps","output_interval")),
                         ("output",("directory","write")),
                         ("backend",("device",)),
                         ("parallel",("gpu_aware",)))
        values = get(projected,table,Dict())
        for key in keys
            pop!(values,key,nothing)
        end
        isempty(values) && pop!(projected,table,nothing)
    end
    parameters = get(get(projected,"structured",Dict()),"parameters",Dict())
    for key in _RESTART_RUN_PARAMETERS
        pop!(parameters,key,nothing)
    end
    env = get(projected, "environment", nothing)
    if env isa AbstractDict
        pop!(env, "OPENCFD_DEVICE", nothing)
        isempty(env) && pop!(projected, "environment", nothing)
    end
    return projected
end

function _validate_restart_compatibility!(document,target)
    saved = document["compatibility"]
    for key in ("model","mesh","layout","partition","constraints")
        saved[key] == target[key] || error("Checkpoint incompatible target $key")
    end
    algorithm = saved["algorithm"]
    algorithm["id"] == target["algorithm"]["id"] &&
        algorithm["version"] == target["algorithm"]["version"] ||
        error("Checkpoint incompatible algorithm identity/version")
    Set(keys(algorithm["parameters"])) == Set(("effective_config_sha256","ct_metadata")) ||
        error("Checkpoint unsupported algorithm parameters")
    algorithm["parameters"]["ct_metadata"] == target["algorithm"]["parameters"]["ct_metadata"] ||
        error("Checkpoint incompatible CT representation metadata")
    effective = document["provenance"]["effective_config"]
    _snapshot_digest(effective) == algorithm["parameters"]["effective_config_sha256"] ||
        error("Checkpoint effective configuration digest is inconsistent")
    get(effective,"identity",nothing)=="unknown" &&
        error("Scientific checkpoint has no attested effective configuration; compatibility cannot be established")
    get(target["effective_config"],"identity",nothing)=="unknown" &&
        error("Restart target has no effective configuration; compatibility cannot be established")
    _restart_effective_projection(effective) == _restart_effective_projection(target["effective_config"]) ||
        error("Checkpoint incompatible physical/numerical effective configuration (policy v1)")
    return nothing
end

# Only geometry/layout metadata is read here; do not capture uninitialized
# physical arrays, controls or POINT6 anchors to construct recovery requirements.
function _restart_local_target(run_state)
    descriptors = Dict{String,Any}[]
    for bid in sort!(collect(keys(run_state.blocks)))
        b = run_state.blocks[bid]
        dims = _restart_block_dimensions(b)
        layout = (;id=Int(b.id),Nx=Int(b.Nx),Ny=Int(b.Ny),Nz=Int(b.Nz),
            ox=Int(b.ox),oy=Int(b.oy),oz=Int(b.oz),ng=Int(NG),
            Nx_b=dims[1],Ny_b=dims[2],Nz_b=dims[3])
        metadata = equation_type==:MHD && ct_mode ? _ct_checkpoint_metadata_values() : nothing
        payload = (;layout,geometry_identity=_checkpoint_geometry_identity(b),ct_metadata=metadata)
        push!(descriptors,_checkpoint_capture_descriptor(payload,run_state.block_comms[bid],run_state.world_rank))
    end
    return (;descriptors,topology=_checkpoint_topology(run_state.connectivity,run_state.face_bc),
        effective=_checkpoint_effective_document())
end

function _restart_global_target(run_state,local_target)
    topology_hash = effective_hash = nothing
    failure = try
        topology_hash = _snapshot_digest(local_target.topology)
        effective_hash = _snapshot_digest(local_target.effective)
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint target encoding failed")
    reference = MPI.bcast((topology_hash,effective_hash),0,MPI.COMM_WORLD)
    _checkpoint_collective_check(reference==(topology_hash,effective_hash) ? nothing :
        ErrorException("restart target topology/effective configuration differs between ranks"),
        "Checkpoint target agreement failed")
    gathered = Simflow._mpi_gather_objects(MPI,local_target.descriptors,MPI.COMM_WORLD;root=0)
    target = nothing
    failure = try
        if run_state.world_rank==0
            descriptors = reduce(vcat,gathered;init=Dict{String,Any}[])
            sort!(descriptors;by=d->(d["partition"]["block"],d["partition"]["world_rank"]))
            expected = collect(0:length(run_state.Block_Nprocs)-1)
            for bid in expected
                peers = filter(d->d["partition"]["block"]==bid,descriptors)
                length(peers)==prod(run_state.Block_Nprocs[bid+1]) ||
                    error("Checkpoint target block $bid owner count mismatch")
                all(d->d["ct_metadata"]==first(peers)["ct_metadata"],peers) ||
                    error("Checkpoint target CT metadata differs within block $bid")
            end
            partition = Dict("rank_space"=>"MPI.COMM_WORLD",
                "decomposition"=>[collect(x) for x in run_state.Block_Nprocs],
                "owners"=>[d["partition"] for d in descriptors])
            geometry = Dict("owners"=>[Dict("partition"=>d["partition"],"geometry"=>d["geometry"]) for d in descriptors])
            parameters = Dict{String,Any}()
            for key in (:γ,:Rg,:isothermal_temperature,:MU0_SI)
                value = _structured_config_value(key,nothing)
                value isa Real && isfinite(value) && (parameters[String(key)]=value)
            end
            target = Dict{String,Any}(
                "model"=>Dict("system"=>string(equation_type),
                    "closure"=>Bool(_structured_config_value(:isothermal_mhd,false)) ? "isothermal" : "ideal_gas",
                    "units"=>equation_type==:MHD ? "classical_SI" : "compressible_dimensional_SI","parameters"=>parameters),
                "mesh"=>Dict("kind"=>"structured_multiblock","dimension"=>3,
                    "geometry_sha256"=>_snapshot_digest(geometry),"topology_sha256"=>topology_hash),
                "layout"=>Dict("id"=>"structured_chk_existing","version"=>1,"precision"=>string(FT)),
                "algorithm"=>Dict("id"=>_structured_snapshot_algorithm_id(),
                    "version"=>1,"parameters"=>Dict("ct_metadata"=>[d["ct_metadata"] for d in descriptors])),
                "partition"=>Dict("identity"=>_snapshot_digest(partition),"rank_space"=>"MPI.COMM_WORLD",
                    "blocks"=>unique(["block-$(d["partition"]["block"])" for d in descriptors])),
                "constraints"=>Dict("same_partition_required"=>true,"same_precision_required"=>true,
                    "geometry_identity"=>geometry,"partition_description"=>partition,"topology"=>local_target.topology),
                "effective_config"=>local_target.effective)
        end
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint target construction failed")
    return MPI.bcast(target,0,MPI.COMM_WORLD)
end

function _restart_expected_members(step,target)
    names = Set("chk-$step-b$(owner["block"]).h5" for owner in target["constraints"]["partition_description"]["owners"])
    if equation_type==:MHD && ct_mode && Int(_structured_config_value(:ct_primitive_recovery,0))==6
        for owner in target["constraints"]["partition_description"]["owners"]
            push!(names,"chk-$step-b$(owner["block"])-r$(owner["block_rank"])-ctanchor.h5")
        end
    end
    return names
end

"""Validate all local inputs and common metadata before the first restore write.

This is an input preflight, not an atomic restore or protection against external
modification of files after validation. The caller retains original input locks.
"""
function _preflight_structured_restart!(run_state,step)
    directory = structured_checkpoint_dir()
    document = nothing
    inspections = Dict{Int,Any}()
    local_target = nothing
    failure = try
        path = checkpoint_scientific_manifest_path(directory,step)
        marker_path = checkpoint_completion_path(directory,step)
        _checkpoint_exists(path) && _checkpoint_exists(marker_path) || error(
            "Structured restart at step $step requires schema_version=2 checkpoint metadata " *
            "(chk-$step-manifest.toml and chk-$step-complete.h5). " *
            "Migrate legacy v1/unmarked checkpoints offline using scripts/migrate_checkpoint_v1_to_v2.jl.",
        )
        checkpoint_completion_valid(directory,step) || error("Scientific checkpoint requires a valid published completion marker")
        h5open(marker_path,"r") do marker
            Int(_read_h5_scalar(marker["schema_version"]))==2 || error(
                "Scientific checkpoint requires marker schema_version=2; " *
                "migrate legacy v1 checkpoints offline using scripts/migrate_checkpoint_v1_to_v2.jl",
            )
        end
        document = snapshot_manifest_document(SnapshotManifest(TOML.parsefile(path)))
        document["epoch"]["accepted_step"]==step || error("Checkpoint selected step differs from manifest epoch")
        _validate_structured_manifest_files!(document,directory,step)
        local_target = _restart_local_target(run_state)
        for (bid,b) in run_state.blocks
            path = joinpath(directory,"chk-$step-b$bid.h5")
            inspections[bid] = _inspect_structured_restart_block(path,b,run_state.block_comms[bid],step;
                manifest=document,bc_params=run_state.bc_params,face_bc=run_state.face_bc)
        end
        nothing
    catch error
        error
    end
    has_migration_hint = failure !== nothing && occursin("migrate_checkpoint_v1_to_v2.jl", sprint(showerror, failure))
    any_migration_hint = MPI.Allreduce(has_migration_hint ? 1 : 0, max, MPI.COMM_WORLD) > 0
    preflight_context = any_migration_hint ?
        "Checkpoint recovery preflight failed: schema_version=2 checkpoint with chk-$step-manifest.toml required; migrate v1 checkpoints offline using scripts/migrate_checkpoint_v1_to_v2.jl" :
        "Checkpoint recovery preflight failed"
    _checkpoint_collective_check(failure, preflight_context)
    identity = nothing
    failure = try
        identity = _snapshot_digest(document)
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint source identity encoding failed")
    reference = MPI.bcast(identity,0,MPI.COMM_WORLD)
    _checkpoint_collective_check(identity==reference ? nothing :
        ErrorException("Checkpoint scientific manifests differ between ranks"),
        "Checkpoint source identity agreement failed")
    target = _restart_global_target(run_state,local_target)
    failure = try
        _validate_restart_compatibility!(document,target)
        Set(keys(document["members"]))==_restart_expected_members(step,target) ||
            error("Checkpoint member inventory differs from target owners")
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint target compatibility failed")
    # Compare all blocks/ranks, not just the first local HDF5 file. Outlets are
    # block-local, while one forcing controller and physical clock are shared.
    local_summary = [(;step=i.step,time=i.time,time_from_config=i.time_from_config,
        dt=i.current_dt,history=i.history_valid,previous_dt=i.previous_dt,
        ct=i.ct_complete,controller=i.controller===nothing || i.controller.name===nothing ? nothing :
            (i.controller.name,i.controller.controller_values),grade=i.grade,
        expects_q_avg=i.expects_q_avg,q_avg_present=i.q_avg_present,q_avg_count=i.q_avg_count,
        q_avg_legacy=i.q_avg_legacy,
        operations=Tuple(i.operations),unknown=Tuple(i.unknown)) for i in values(inspections)]
    gathered = Simflow._mpi_gather_objects(MPI,local_summary,MPI.COMM_WORLD;root=0)
    report = nothing
    failure = try
        if run_state.world_rank==0
            summaries = reduce(vcat,gathered)
            isempty(summaries) && error("Checkpoint restart has no owned blocks")
            first_state = first(summaries)
            all(i->(i.step,i.time,i.dt)==(first_state.step,first_state.time,first_state.dt),summaries) ||
                error("Checkpoint step/time/dt differs across blocks/ranks")
            all(i->i.controller==first_state.controller,summaries) || error("Checkpoint controller differs across blocks/ranks")
            ct_states = [i.ct for i in summaries if i.ct!==nothing]
            isempty(ct_states) || all(==(first(ct_states)),ct_states) || error("Checkpoint has mixed restored/bootstrap CT face state")
            avg_states = [(i.q_avg_present, i.q_avg_count, i.q_avg_legacy) for i in summaries if i.expects_q_avg || i.q_avg_present]
            if !isempty(avg_states)
                all(s->s[1]==first(avg_states)[1],avg_states) ||
                    error("Incomplete time-average checkpoint state across blocks")
                if first(avg_states)[1]
                    all(s->s[3]==first(avg_states)[3],avg_states) ||
                        error("Inconsistent avg_density_weighted tagging across checkpoint blocks")
                    all(s->s[2]==first(avg_states)[2],avg_states) ||
                        error("Inconsistent global_avg_count across checkpoint blocks")
                end
            end
            grade = any(i->i.grade==:bootstrap,summaries) ? :bootstrap :
                any(i->i.grade==:reconstructed,summaries) ? :reconstructed : :full_authoritative
            operations = unique(String[op for i in summaries for op in i.operations])
            if Bool(_structured_config_value(:dual_time,false)) && !all(i->i.history,summaries)
                grade=:bootstrap
                push!(operations,"bdf_history_bootstrap@1")
            elseif Bool(_structured_config_value(:dual_time,false))
                all(i->i.previous_dt==first_state.previous_dt,summaries) ||
                    error("Checkpoint accepted BDF2 dt differs across blocks/ranks")
            end
            unknown = String[x for i in summaries for x in i.unknown]
            append!(unknown,sort!([key for (key,value) in document["provenance"] if Simflow._snapshot_unknown(value)]))
            report = (;policy_version=STRUCTURED_RESTART_POLICY_VERSION,scope=:validated_input,
                grade,format=:scientific,
                step=first_state.step,time=first_state.time,
                time_from_config=first_state.time_from_config,
                restore_time=_restart_restore_time(first_state.step,first_state.time,
                    first_state.time_from_config,_structured_config_value(:dt,nothing)),
                current_dt=first_state.dt,
                operations=Tuple(unique(operations)),unknown_provenance=Tuple(unique(unknown)))
        end
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint group state agreement failed")
    report = MPI.bcast(report,0,MPI.COMM_WORLD)
    return (;report,inspections)
end
