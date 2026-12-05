# Accepted capture and scientific inventory for the existing structured CHK.
# No reader migration or new numerical representation is introduced here.
import TOML
if !isdefined(@__MODULE__,:Simflow)
    import Simflow
end
import .Simflow: SnapshotManifest, snapshot_manifest_document

struct AcceptedStructuredCheckpointEpoch{T<:AbstractFloat}
    step::Int
    time::T
    dt::T
    function AcceptedStructuredCheckpointEpoch(step::Integer, time::T, dt::T) where {T<:AbstractFloat}
        step >= 0 && isfinite(time) && time >= 0 && isfinite(dt) &&
            (step == 0 ? dt >= 0 : dt > 0) ||
            throw(ArgumentError("invalid accepted checkpoint epoch"))
        new{T}(Int(step),time,dt)
    end
end

# Legacy control may combine Float64 time with FT dt. Preserve the values,
# using promotion for the handoff rather than narrowing the persistent clock.
AcceptedStructuredCheckpointEpoch(step::Integer,time::Real,dt::Real) =
    AcceptedStructuredCheckpointEpoch(step,promote(float(time),float(dt))...)


function _checkpoint_agree_epoch(epoch::AcceptedStructuredCheckpointEpoch)
    reference = (epoch.step,epoch.time,epoch.dt)
    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        reference = MPI.bcast(reference,0,MPI.COMM_WORLD)
    end
    _checkpoint_collective_check(reference == (epoch.step,epoch.time,epoch.dt) ? nothing :
        ArgumentError("checkpoint ranks disagree on accepted epoch"),"Checkpoint epoch agreement failed")
    return epoch
end

"""Validate post intent before the persistent clock is advanced (CHK steps only)."""
function _prepare_structured_checkpoint_acceptance(run_state, post)
    intent = false
    intent_error = try
        value = get(post,:checkpoint_intent,false)
        value isa Bool || throw(ArgumentError("checkpoint intent must be Bool"))
        intent = value
        nothing
    catch error
        error
    end
    if Bool(_structured_config_value(:chk_out,false))
        _checkpoint_collective_check(intent_error,"Checkpoint intent capture failed")
    elseif intent_error!==nothing
        throw(intent_error)
    end
    # chk_out and cadence are frozen run configuration. When CHK is enabled,
    # every successful post participates, including a rank missing its intent.
    if Bool(_structured_config_value(:chk_out,false)) && MPI.Comm_size(MPI.COMM_WORLD)>1
        enabled = Int(intent)
        MPI.Allreduce(enabled,min,MPI.COMM_WORLD)==MPI.Allreduce(enabled,max,MPI.COMM_WORLD) ||
            error("checkpoint intent differs between ranks")
    end
    intent || return nothing
    epoch = nothing
    failure = try
        expected_time = run_state.activeTime + run_state.current_dt
        get(post,:tt,nothing) == run_state.tt &&
            get(post,:committed_time,nothing) == expected_time &&
            get(post,:current_dt,nothing) == run_state.current_dt ||
            error("checkpoint intent does not describe the completing physical step")
        epoch = AcceptedStructuredCheckpointEpoch(run_state.tt,expected_time,run_state.current_dt)
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint acceptance preparation failed")
    return _checkpoint_agree_epoch(epoch)
end

function _publish_accepted_structured_checkpoint!(run_state, epoch::AcceptedStructuredCheckpointEpoch)
    topology = nothing
    failure = try
        run_state.activeTime == epoch.time || error("checkpoint capture requires committed physical clock")
        topology = _checkpoint_topology(run_state.connectivity,run_state.face_bc)
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint accepted owner capture failed")
    checkpointFile(epoch.step,epoch.time,run_state.blocks,run_state.world_rank,
        run_state.Block_Nprocs,run_state.block_comms;
        current_dt=epoch.dt,accepted_epoch=epoch,
        snapshot_topology=topology,
        ct_point6_temporal_anchors=run_state.ct_point6_temporal_anchors,
        bdf2_history_valid=dual_time && run_state.bdf2_previous_dt !== nothing,
        bc_params=run_state.bc_params,face_bc=run_state.face_bc,
        metadata_failure_owner=run_state.communicator_resources,
        avg_count=(hasproperty(run_state, :global_avg_count) && run_state.global_avg_count !== nothing ?
            Int(run_state.global_avg_count) : 0),
        run_state=run_state)
    return nothing
end

# TOML's sorted encoding is the stable identity encoding, not repr(Dict).
_snapshot_encoding(document) = sprint(io -> TOML.print(io,document;sorted=true))
_snapshot_digest(document) = bytes2hex(SHA.sha256(codeunits(_snapshot_encoding(document))))

function _checkpoint_topology_value(value)
    if value isa Symbol
        return String(value)
    elseif value isa Number || value isa AbstractString
        return value
    elseif value isa Tuple || value isa AbstractVector
        return [_checkpoint_topology_value(x) for x in value]
    end
    value === nothing && error("topology cannot contain unknown values")
    return Dict(String(k)=>_checkpoint_topology_value(getproperty(value,k)) for k in propertynames(value))
end

function _checkpoint_topology(connectivity,face_bc)
    return Dict("connections"=>[Dict("endpoint"=>collect(key),"mapping"=>_checkpoint_topology_value(connectivity[key]))
            for key in sort!(collect(keys(connectivity)))],
        "boundaries"=>[Dict("endpoint"=>collect(key),"type"=>Int(face_bc[key])) for key in sort!(collect(keys(face_bc)))])
end

function _checkpoint_effective_document()
    isdefined(@__MODULE__,:CASE_SNAPSHOT) || return Dict("identity"=>"unknown",
        "reason"=>"legacy entry has no prepared CASE_SNAPSHOT")
    snapshot = getfield(@__MODULE__,:CASE_SNAPSHOT)
    document = Simflow.case_config_document(snapshot.config)
    parameters = Dict{String,Any}()
    for key in Simflow.STRUCTURED_PARAMETER_KEYS
        isdefined(@__MODULE__, key) || continue
        val = getfield(@__MODULE__, key)
        if val isa Function
            haskey(snapshot.config.structured.parameters, key) &&
                (parameters[String(key)] = Simflow._case_document_value(snapshot.config.structured.parameters[key]))
        else
            parameters[String(key)] = Simflow._case_document_value(val)
        end
    end
    for (key,binding) in (("ct_em_flux_capture",:CT_EM_FLUX_CAPTURE),
        ("ct_producer_flux_capture",:CT_PRODUCER_FLUX_CAPTURE),("ct_em_final_write_report",:CT_EM_FINAL_WRITE_REPORT))
        parameters[key] = getfield(@__MODULE__,binding)
    end
    document["structured"]["parameters"] = parameters
    document["backend"]["device"] = String(getfield(@__MODULE__,:EFFECTIVE_DEVICE))
    document["environment"] = Simflow.case_snapshot_recorded_environment(snapshot;environment=getfield(@__MODULE__,:ENV))
    return document
end

function _checkpoint_capture_descriptor(payload,comm,world_rank)
    layout = payload.layout
    payload.geometry_identity["available"] || error("accepted checkpoint requires complete geometry identity")
    partition = Dict{String,Any}("block"=>layout.id,"world_rank"=>world_rank,
        "block_rank"=>MPI.Comm_rank(comm),"block_size"=>MPI.Comm_size(comm),
        "offset"=>[layout.ox,layout.oy,layout.oz],"cells"=>[layout.Nx,layout.Ny,layout.Nz],
        "global_cells"=>[layout.Nx_b,layout.Ny_b,layout.Nz_b],"ghost_width"=>layout.ng)
    return Dict{String,Any}("partition"=>partition,"geometry"=>payload.geometry_identity,
        "ct_metadata"=>payload.ct_metadata === nothing ? Dict{String,Any}() :
            Dict{String,Any}(String(k)=>v for (k,v) in pairs(payload.ct_metadata)))
end

function _checkpoint_snapshot_context(epoch,payloads,comms,world_rank,Block_Nprocs,topology; run_state=nothing, run_id=nothing)
    local_descriptors = nothing
    topology_hash = nothing
    effective_hash = nothing
    config = nothing
    descriptor_error = try
        topology isa AbstractDict || error("accepted checkpoint requires frozen topology")
        topology_hash = _snapshot_digest(topology)
        config = _checkpoint_effective_document()
        effective_hash = _snapshot_digest(config)
        local_descriptors = [_checkpoint_capture_descriptor(payloads[bid],comms[bid],world_rank)
            for bid in sort!(collect(keys(payloads)))]
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(descriptor_error,"Checkpoint local identity capture failed")
    agreed_hash = MPI.Comm_size(MPI.COMM_WORLD)==1 ? topology_hash : MPI.bcast(topology_hash,0,MPI.COMM_WORLD)
    _checkpoint_collective_check(topology_hash==agreed_hash ? nothing : ErrorException("topology differs between ranks"),
        "Checkpoint topology agreement failed")
    agreed_effective = MPI.Comm_size(MPI.COMM_WORLD)==1 ? effective_hash : MPI.bcast(effective_hash,0,MPI.COMM_WORLD)
    _checkpoint_collective_check(effective_hash==agreed_effective ? nothing : ErrorException("effective configuration differs between ranks"),
        "Checkpoint effective configuration agreement failed")
    gathered = MPI.Comm_size(MPI.COMM_WORLD)==1 ? [local_descriptors] :
        Simflow._mpi_gather_objects(MPI,local_descriptors,MPI.COMM_WORLD;root=0)
    context = nothing
    failure = try
        if world_rank==0
            descriptors = reduce(vcat,gathered;init=Dict{String,Any}[])
            sort!(descriptors;by=d->(d["partition"]["block"],d["partition"]["world_rank"]))
            for bid in unique(d["partition"]["block"] for d in descriptors)
                peers=filter(d->d["partition"]["block"]==bid,descriptors)
                all(d->d["ct_metadata"]==first(peers)["ct_metadata"],peers) ||
                    error("Checkpoint CT representation differs between ranks of block $bid")
            end
            if run_id === nothing
                if run_state !== nothing
                    run_state.checkpoint_run_id === nothing &&
                        (run_state.checkpoint_run_id = "structured-$(getpid())-$(time_ns())")
                    run_id = run_state.checkpoint_run_id
                else
                    run_id = "structured-$(getpid())-$(time_ns())"
                end
            end
            epoch_document = Dict{String,Any}("run_id"=>run_id,"snapshot_id"=>"$run_id-$(epoch.step)",
                "accepted_step"=>epoch.step,"time"=>Float64(epoch.time),"dt"=>Float64(epoch.dt),"state"=>"accepted")
            partition = Dict{String,Any}("rank_space"=>"MPI.COMM_WORLD",
                "decomposition"=>[collect(x) for x in Block_Nprocs],
                "owners"=>[d["partition"] for d in descriptors])
            geometry = Dict("owners"=>[Dict("partition"=>d["partition"],"geometry"=>d["geometry"]) for d in descriptors])
            parameters = Dict{String,Any}()
            for name in (:γ,:Rg,:isothermal_temperature,:MU0_SI)
                value = _structured_config_value(name,nothing)
                value isa Real && isfinite(value) && (parameters[String(name)]=value)
            end
            model = Dict("system"=>string(equation_type),
                "closure"=>Bool(_structured_config_value(:isothermal_mhd,false)) ? "isothermal" : "ideal_gas",
                "units"=>equation_type==:MHD ? "classical_SI" : "compressible_dimensional_SI","parameters"=>parameters)
            context = (;epoch=epoch_document,descriptors,partition,geometry,config,model,topology=deepcopy(topology))
        end
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(failure,"Checkpoint snapshot identity failed")
    return context
end

function _checkpoint_payload_semantics(name,shape,ct_metadata; padded=false,has_u=false,
        avg_density_weighted::Bool=Bool(get(ct_metadata,"avg_density_weighted",
            isdefined((@__MODULE__), :avg_density_weighted) && Bool((@__MODULE__).avg_density_weighted))))
    base = replace(name,"_committed"=>"")
    leaf = last(split(base,'/'))
    favre_q_avg = leaf=="Q_avg" && avg_density_weighted
    role,location,meaning,units,orientation = if startswith(leaf,"B0")
        ("geometry",occursin("face",leaf) ? "face" : "cell","prescribed magnetic background","SI tesla","positive logical axis")
    elseif occursin("_face",leaf)
        ("evolved","face","area integrated magnetic flux","SI tesla times square meter","positive logical axis")
    elseif leaf in ("Q","Q_point_anchor")
        (leaf=="Q" && has_u ? "derived" : "evolved","cell",
            leaf=="Q_point_anchor" ? "POINT6 temporal point anchor" : "primitive state; conservative reconstruction required when U absent",
            "classical SI: rho kg/m^3, velocity m/s, pressure Pa, temperature K, B tesla","component order recorded below")
    elseif leaf=="Q_avg"
        favre_q_avg ?
            ("derived","cell","Favre density-weighted running mean over global_avg_count samples; slots 2-4 store <rho*u_i>",
                "classical SI: rho kg/m^3, momentum flux <rho*u_i> kg/(m^2 s), pressure Pa, temperature K, B tesla","component order recorded below") :
            ("derived","cell","time-averaged primitive state (running mean over global_avg_count samples)",
                "classical SI: rho kg/m^3, velocity m/s, pressure Pa, temperature K, B tesla","component order recorded below")
    elseif leaf in ("U","Un","U_nm1","sponge_U_target")
        (leaf in ("Un","U_nm1") ? "history" : leaf=="sponge_U_target" ? "control" : "evolved",
            "cell","finite volume conservative density cell average; isothermal slot 5 is a compatibility carrier",
            "SI: density kg/m^3, momentum kg/(m^2 s), energy J/m^3, magnetic field tesla","component order recorded below")
    elseif leaf=="rho_e_aux"
        ("evolved","cell",get(ct_metadata,"rho_e_aux_representation","none"),"internal energy J/m^3 or entropy-density carrier per recorded convention","scalar")
    elseif leaf=="E_pert"
        ("evolved","cell",get(ct_metadata,"epert_representation","none"),"J/m^3","scalar")
    else
        ("control","global","accepted runtime or representation control: $name","SI or index units as named","scalar/index order")
    end
    width = location=="cell" && length(shape)==4 ? shape[4] : 1
    primitive = ["rho","u","v","w","pressure","temperature","Bx","By","Bz","psi"]
    conservative = ["rho","rho_u","rho_v","rho_w","total_energy","Bx","By","Bz","psi"]
    labels = leaf in ("Q","Q_point_anchor","Q_avg") ? primitive : conservative
    components = if leaf=="B0_cell"
        ["B0x","B0y","B0z"]
    elseif width==1
        [leaf]
    elseif favre_q_avg && width>=4
        avg_labels = copy(primitive)
        avg_labels[2] = "rho_u_avg"; avg_labels[3] = "rho_v_avg"; avg_labels[4] = "rho_w_avg"
        width<=length(avg_labels) ? avg_labels[1:width] : ["component_$i" for i in 1:width]
    else
        width<=length(labels) ? labels[1:width] : ["component_$i" for i in 1:width]
    end
    if leaf in ("U","Un","U_nm1","sponge_U_target") && width>=5 &&
        Bool(get(ct_metadata,"isothermal",false))
        components[5]="isothermal_compatibility_carrier"
    end
    "psi" in components && (units *= "; GLM psi tesla m/s")
    if leaf=="B0_cell"
        orientation="Cartesian components"
    elseif startswith(leaf,"B0") && occursin("face",leaf)
        meaning="prescribed area integrated magnetic background flux"
        units="SI tesla times square meter"
    elseif leaf=="Q"
        meaning="recovered primitive at cell; not a primitive volume average; Q-only requires conservative reconstruction"
    end
    return Dict{String,Any}("role"=>role,"schema_version"=>1,
        "representation"=>Dict("components"=>components,"location"=>location,"meaning"=>meaning,
            "units"=>units,"orientation"=>orientation,
            "ghost"=>padded && location!="global" ? "full rank-local padded extent; same partition required" : "physical extent; no ghosts"))
end

function _checkpoint_inventory!(payloads,group,member,owner,ct_metadata;prefix="",padded=false,has_u=false,
        avg_density_weighted::Bool=Bool(get(ct_metadata,"avg_density_weighted",
            isdefined((@__MODULE__), :avg_density_weighted) && Bool((@__MODULE__).avg_density_weighted))))
    for name in keys(group)
        path = isempty(prefix) ? name : "$prefix/$name"
        object = group[name]
        try
            if object isa HDF5.Group
                _checkpoint_inventory!(payloads,object,member,owner,ct_metadata;prefix=path,padded,has_u,avg_density_weighted)
            else
                storage = string(eltype(object))
                storage in Simflow._SNAPSHOT_STORAGE_TYPES || continue
                shape = collect(size(object))
                isempty(shape) && (shape=[1])
                any(iszero,shape) && continue # Empty outlet arrays are recorded by the config/control metadata.
                spec = _checkpoint_payload_semantics(path,shape,ct_metadata;padded,has_u,avg_density_weighted)
                payloads["$member/$path"] = merge(spec,Dict("member"=>member,"dataset"=>path,
                    "shape"=>shape,"precision"=>storage,"owner"=>owner))
            end
        finally
            close(object)
        end
    end
end

function _structured_snapshot_algorithm_id()
    Bool(_structured_config_value(:dual_time, false)) && return "structured_dual_time"
    Bool(_structured_config_value(:implicit, false)) && return "structured_implicit"
    return "structured_explicit_rk"
end

"""Hash final closed members, validate B1 schema, write one staged scientific manifest."""
function _write_structured_snapshot_manifest!(stage,step,names,context; precomputed_digests=nothing)
    manifest_name = "chk-$step-manifest.toml"
    manifest_name in names || error("scientific manifest missing from manager inventory")
    members,payloads = Dict{String,Any}(),Dict{String,Any}()
    for name in names
        name==manifest_name && continue # Never self hash. The manager hashes this TOML.
        match_result = match(r"^chk-\d+-b(\d+)(?:-r(\d+)-ctanchor)?\.h5$",name)
        match_result===nothing && error("unsupported scientific snapshot member $name")
        bid = parse(Int,match_result.captures[1])
        sidecar_rank = match_result.captures[2]
        owner = "block-$bid" * (sidecar_rank===nothing ? "/collective" : "/block-rank-$sidecar_rank")
        sha = (precomputed_digests !== nothing && haskey(precomputed_digests, name) &&
               _is_valid_sha256_hex(precomputed_digests[name])) ?
            String(precomputed_digests[name]) :
            _checkpoint_file_sha256(joinpath(stage, name))
        members[name] = Dict("path"=>name,"bytes"=>filesize(joinpath(stage,name)),
            "sha256"=>sha,"owner"=>owner,"epoch"=>context.epoch)
        descriptor = first(d for d in context.descriptors if d["partition"]["block"]==bid)
        st_cfg = get(context.config, "structured", Dict{String,Any}())
        params_cfg = st_cfg isa AbstractDict ? get(st_cfg, "parameters", Dict{String,Any}()) : Dict{String,Any}()
        fallback_dw = isdefined((@__MODULE__), :avg_density_weighted) &&
            Bool((@__MODULE__).avg_density_weighted)
        avg_dw = Bool(get(descriptor["ct_metadata"], "avg_density_weighted",
            params_cfg isa AbstractDict && haskey(params_cfg, "avg_density_weighted") ?
                params_cfg["avg_density_weighted"] : fallback_dw))
        h5open(joinpath(stage,name),"r") do file
            _checkpoint_inventory!(payloads,file,name,owner,descriptor["ct_metadata"];
                padded=sidecar_rank!==nothing,has_u=haskey(file,"U") || haskey(file,"U_committed"),
                avg_density_weighted=avg_dw)
        end
    end
    compatibility = Dict{String,Any}(
        "model"=>context.model,
        "mesh"=>Dict("kind"=>"structured_multiblock","dimension"=>3,
            "geometry_sha256"=>_snapshot_digest(context.geometry),"topology_sha256"=>_snapshot_digest(context.topology)),
        "layout"=>Dict("id"=>"structured_chk_existing","version"=>1,"precision"=>string(FT)),
        "algorithm"=>Dict("id"=>_structured_snapshot_algorithm_id(),
            "version"=>1,"parameters"=>Dict("effective_config_sha256"=>_snapshot_digest(context.config),
                "ct_metadata"=>[d["ct_metadata"] for d in context.descriptors])),
        "partition"=>Dict("identity"=>_snapshot_digest(context.partition),"rank_space"=>"MPI.COMM_WORLD",
            "blocks"=>["block-$(d["partition"]["block"])" for d in context.descriptors] |> unique),
        "constraints"=>Dict("same_partition_required"=>true,"same_precision_required"=>true,
            "geometry_identity"=>context.geometry,"partition_description"=>context.partition,"topology"=>context.topology))
    parent = string(_structured_config_value(:restart,"0"))
    document = Dict{String,Any}("schema_version"=>1,"epoch"=>context.epoch,"compatibility"=>compatibility,
        "members"=>members,"payloads"=>payloads,
        "provenance"=>Dict("source"=>Dict("identity"=>"unknown","reason"=>"runtime source revision is not attested by writer"),
            "effective_config"=>context.config,
            "environment"=>Dict("julia"=>string(VERSION),"precision"=>string(FT),"world_size"=>MPI.Comm_size(MPI.COMM_WORLD)),
            "external_inputs"=>Dict("identity"=>"unknown","geometry_fingerprint_recorded"=>true),
            "recovery_parent"=>Dict("requested_source"=>parent,"identity"=>"unknown")))
    manifest = SnapshotManifest(document)
    ispath(joinpath(stage,manifest_name)) && error("scientific manifest destination already exists")
    open(joinpath(stage,manifest_name),"w") do io
        TOML.print(io,snapshot_manifest_document(manifest);sorted=true)
    end
    return manifest
end
