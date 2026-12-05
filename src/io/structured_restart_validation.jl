# Read-only preflight for the existing structured CHK reader. These helpers do
# not mutate a Block, controller, boundary dictionary, or persistent clock, and
# contain no collectives. The caller owns cross-rank agreement and publication.

function _restart_dataset_shape(file, name, expected; exact_precision::Bool, conversions=nothing)
    haskey(file, name) || error("Checkpoint is missing required dataset $name")
    dataset = file[name]
    try
        dataset isa HDF5.Dataset || error("Checkpoint entry $name is not a dataset")
        eltype(dataset) in (Float32, Float64) ||
            error("Checkpoint dataset $name must contain floating-point state")
        !exact_precision || eltype(dataset) === FT || error(
            "Checkpoint dataset $name precision $(eltype(dataset)) differs from $FT",
        )
        if !exact_precision && conversions!==nothing && eltype(dataset)!==FT
            push!(conversions,"convert_$(eltype(dataset))_to_$(FT):$name@1")
        end
        size(dataset) == Tuple(expected) || error(
            "Checkpoint dataset $name shape $(size(dataset)) differs from $(Tuple(expected))",
        )
    finally
        close(dataset)
    end
    return nothing
end

function _restart_scalar(file, name; exact_type=nothing)
    dataset = file[name]
    value = try
        dataset isa HDF5.Dataset || error("Checkpoint entry $name is not a dataset")
        if exact_type !== nothing
            eltype(dataset) === exact_type && isempty(size(dataset)) ||
                error("Scientific checkpoint $name has incompatible scalar storage")
        end
        _read_h5_scalar(dataset)
    finally
        close(dataset)
    end
    value isa Real && !(value isa Bool) && isfinite(value) ||
        error("Checkpoint $name must be a finite real scalar")
    return value
end

# Convert saved scientific clock time to target precision FT.
_restart_restore_time(step, saved_time, time_from_config::Bool=false, configured_dt=nothing) =
    FT(saved_time)

function _restart_exact_storage(file, name, storage, shape)
    haskey(file,name) || error("Scientific checkpoint is missing $name")
    dataset = file[name]
    try
        dataset isa HDF5.Dataset && eltype(dataset) === storage && size(dataset) == shape ||
            error("Scientific checkpoint $name has incompatible storage type or shape")
    finally
        close(dataset)
    end
    return nothing
end

function _restart_control_storage(file, controls)
    _restart_exact_storage(file,"runtime_controls/schema_version",Int32,())
    _restart_exact_storage(file,"runtime_controls/outlet_faces",Int32,(length(controls.faces),))
    _restart_exact_storage(file,"runtime_controls/outlet_pressure",Float64,(length(controls.anchors),))
    for (field,value) in pairs(controls.controller_values)
        _restart_exact_storage(file,"runtime_controls/$(String(field))",value isa Bool ? Int8 : Float64,())
    end
    return nothing
end

function _restart_block_dimensions(b)
    if isdefined(@__MODULE__, :Nx_b) && length(getfield(@__MODULE__, :Nx_b)) >= b.id + 1
        return (Int(getfield(@__MODULE__, :Nx_b)[b.id+1]),
                Int(getfield(@__MODULE__, :Ny_b)[b.id+1]),
                Int(getfield(@__MODULE__, :Nz_b)[b.id+1]))
    elseif isdefined(@__MODULE__, :cebl_Nx) && isdefined(@__MODULE__, :Ny_b) &&
           b.id >= (isdefined(@__MODULE__, :_cebl_main_block_count) ? _cebl_main_block_count() : 5)
        cebl_main = isdefined(@__MODULE__, :_cebl_main_block_count) ? _cebl_main_block_count() : 5
        return (Int(getfield(@__MODULE__, :cebl_Nx)),
                Int(getfield(@__MODULE__, :Ny_b)[b.id - cebl_main + 1]),
                Int(getfield(@__MODULE__, :Nz_b)[b.id - cebl_main + 1]))
    end
    return (Int(b.Nx), Int(b.Ny), Int(b.Nz))
end

function _restart_ct_metadata()
    equation_type == :MHD && ct_mode || return Dict{String,Any}()
    return Dict{String,Any}(String(key) => value for (key,value) in pairs(_ct_checkpoint_metadata_values()))
end

function _restart_expected_scalar(file, name, expected)
    haskey(file,name) || error("Scientific checkpoint is missing $name")
    dataset = file[name]
    try
        dataset isa HDF5.Dataset && isempty(size(dataset)) ||
            error("Scientific metadata $name must be a scalar dataset")
        actual = read(dataset)
        typeof(actual) === typeof(expected) && isequal(actual,expected) ||
            error("Scientific metadata $name differs from its target representation")
    finally
        close(dataset)
    end
    return nothing
end

# Numeric inventory intentionally omits strings. The scientific reader must
# still compare the real file's complete CT metadata against the target, rather
# than trusting the copy in compatibility or inheriting legacy missing markers.
function _restart_scientific_ct_metadata(file)
    metadata = _ct_checkpoint_metadata_values()
    entries = (
        "ct_state_schema_version" => metadata.schema_version,
        "ct_isothermal_mhd" => metadata.isothermal,
        "ct_gamma" => metadata.gamma,
        "ct_gas_constant" => metadata.gas_constant,
        "ct_isothermal_temperature" => metadata.isothermal_temperature,
        "ct_background_split" => metadata.background_split,
        "ct_lowbeta_conditioning" => metadata.lowbeta_conditioning,
        "ct_dual_internal_energy" => metadata.dual_internal_energy,
        "ct_epert_representation" => metadata.epert_representation,
        "ct_rho_e_aux_representation" => metadata.rho_e_aux_representation,
        "ct_point6_temporal_anchor" => metadata.point6_temporal_anchor,
        "ct_point6_anchor_representation" => metadata.point6_anchor_representation,
        "structured_metric_algorithm_version" => metadata.metric_algorithm_version,
        "structured_metric_mode" => metadata.metric_mode,
        "structured_metric_local_chart_order" => metadata.metric_local_chart_order,
        "structured_metric_signature" => metadata.metric_signature,
    )
    for (name,expected) in entries
        _restart_expected_scalar(file,name,expected)
    end
    if hasproperty(metadata,:resistive_ledger_time_work_version)
        _restart_expected_scalar(file,"ct_rkl2_ledger_time_work_version",
            metadata.resistive_ledger_time_work_version)
    end
    return nothing
end

"""Validate declared scientific members and their real numeric dataset inventory.

The current target supplies interpretation metadata. Input presence cannot waive
the block validator's required state. This check is intentionally separate from
the manager's marker-last/file-group publication check and target compatibility.
"""
function _validate_structured_manifest_files!(input, directory, step)
    document = snapshot_manifest_document(input isa SnapshotManifest ? input : SnapshotManifest(input))
    document["epoch"]["accepted_step"] == step || error("Scientific manifest step differs from requested restart")
    actual = Dict{String,Any}()
    metadata = _restart_ct_metadata()
    for (member,specification) in document["members"]
        name = specification["path"]
        member == name && basename(name) == name ||
            error("Structured scientific member must use its checkpoint filename as identity")
        matched = match(r"^chk-(\d+)-b(\d+)(?:-r(\d+)-ctanchor)?\.h5$", name)
        matched !== nothing && parse(Int,matched.captures[1]) == step ||
            error("Scientific manifest contains an unsupported member $name")
        block = parse(Int,matched.captures[2])
        rank = matched.captures[3]
        expected_owner = "block-$block" * (rank === nothing ? "/collective" : "/block-rank-$(parse(Int,rank))")
        specification["owner"] == expected_owner || error("Scientific member $name has an invalid owner")
        path = joinpath(directory,name)
        isfile(path) && !islink(path) || error("Scientific member $name is missing or is a symbolic link")
        filesize(path) == specification["bytes"] || error("Scientific member $name byte count differs")
        _checkpoint_file_sha256(path) == specification["sha256"] || error("Scientific member $name SHA256 differs")
        h5open(path,"r") do file
            _checkpoint_inventory!(actual,file,member,expected_owner,metadata;
                padded=rank !== nothing,has_u=haskey(file,"U") || haskey(file,"U_committed"))
        end
    end
    actual == document["payloads"] || error(
        "Scientific manifest dataset inventory/representation differs from the actual checkpoint files and target",
    )
    return nothing
end

"""Inspect one local block without publishing any restored state.

Structured restarts require the strict `schema_version = 2` scientific format
with a non-`nothing` `manifest`. Missing clock/state fallback and legacy rank-local
layouts are rejected; BDF startup when `bdf2_history_valid == 0` remains an
explicit `:bootstrap` operation.
"""
function _inspect_structured_restart_block(path, b, comm, step;
        manifest=nothing, bc_params=nothing, face_bc=nothing)
    step isa Integer && !(step isa Bool) && step >= 0 || error("Restart step must be a nonnegative integer")
    manifest !== nothing || error(
        "Structured restart block inspection requires a schema_version=2 scientific manifest; " *
        "migrate legacy v1/unmarked checkpoints offline using scripts/migrate_checkpoint_v1_to_v2.jl.",
    )
    operations = String[]
    unknown = String[]
    grade = :full_authoritative
    global_cells = _restart_block_dimensions(b)
    all(>(0),global_cells) || error("Restart target has invalid global dimensions")
    all(1 <= lo <= hi <= total for (lo,hi,total) in zip(
        (b.ox+1,b.oy+1,b.oz+1), (b.ox+b.Nx,b.oy+b.Ny,b.oz+b.Nz), global_cells)) ||
        error("Restart target block lies outside its global dimensions")
    point6_enabled = equation_type == :MHD && ct_mode &&
        Int(_structured_config_value(:ct_primitive_recovery,0)) == 6
    ct_enabled = equation_type == :MHD && ct_mode
    result = h5open(path,"r") do file
        # Q is consumed by every current reader path, even when U later replaces
        # its reconstruction. Required components are target-owned.
        haskey(file,"Q") || error(
            "Checkpoint $path is missing required global dataset Q; " *
            "migrate legacy checkpoints offline using scripts/migrate_checkpoint_v1_to_v2.jl",
        )
        _restart_dataset_shape(file,"Q",(global_cells...,Int(Nprim));exact_precision=true,conversions=operations)
        q_format, q_dataset = (:global,"Q")
        haskey(file,"step") || error("Scientific checkpoint $path is missing step")
        saved_step_val = _restart_scalar(file,"step";exact_type=Int64)
        isinteger(saved_step_val) && saved_step_val == step || error("Checkpoint $path step differs from requested restart")
        saved_step = Int(saved_step_val)
        time_from_config = false
        haskey(file,"time") || error("Scientific checkpoint $path is missing time")
        saved_time = _restart_scalar(file,"time";exact_type=Float64)
        saved_time >= 0 || error("Checkpoint $path time must be nonnegative")
        haskey(file,"current_dt") || error("Scientific checkpoint $path is missing accepted current_dt")
        saved_dt = _restart_scalar(file,"current_dt";exact_type=Float64)
        (saved_step == 0 ? saved_dt >= 0 : saved_dt > 0) ||
            error("Checkpoint $path current_dt is invalid for its accepted step")
        isfinite(FT(saved_time)) || error("Checkpoint time is not finite in target precision")
        converted_dt = FT(saved_dt)
        isfinite(converted_dt) && (saved_step == 0 ? converted_dt >= 0 : converted_dt > 0) ||
            error("Checkpoint current_dt is not valid in target precision")
        document = manifest isa SnapshotManifest ? snapshot_manifest_document(manifest) : manifest
        epoch = document["epoch"]
        (saved_step,saved_time,saved_dt) == (epoch["accepted_step"],epoch["time"],epoch["dt"]) ||
            error("Checkpoint $path clock differs from its scientific manifest epoch")
        haskey(file,"runtime_controls") ||
            error("Scientific checkpoint is missing its runtime_controls schema")
        controls = _read_structured_control_checkpoint(file,b.id,bc_params,face_bc)
        _restart_control_storage(file,controls)
        Set(controls.faces)==Set(_checkpoint_dynamic_outlet_faces(b.id,face_bc)) ||
            error("Scientific checkpoint outlet anchors differ from the target active faces")
        if hasproperty(b,:sponge_U_target) && b.sponge_U_target !== nothing
            _restart_dataset_shape(file,"sponge_U_target",
                (global_cells...,size(b.sponge_U_target,4));exact_precision=true,conversions=operations)
        end
        expects_q_avg = hasproperty(b,:Q_avg) && b.Q_avg !== nothing
        has_q_avg = haskey(file,"Q_avg")
        has_avg_count = haskey(file,"global_avg_count")
        q_avg_present = false
        q_avg_count = nothing
        q_avg_legacy = false
        if expects_q_avg || has_q_avg || has_avg_count
            has_q_avg == has_avg_count || error(
                "Checkpoint $path has incomplete time-average state " *
                "(Q_avg=$(has_q_avg), global_avg_count=$(has_avg_count))",
            )
            if has_q_avg
                expected_avg_shape = expects_q_avg ?
                    (global_cells...,size(b.Q_avg,4)) :
                    (global_cells...,Int(Nprim))
                _restart_dataset_shape(file,"Q_avg",expected_avg_shape;
                    exact_precision=true,conversions=expects_q_avg ? operations : nothing)
                count_val = _restart_scalar(file,"global_avg_count";
                    exact_type=Int64)
                isinteger(count_val) && count_val >= 0 || error(
                    "Checkpoint $path has invalid global_avg_count=$count_val",
                )
                if expects_q_avg
                    expected_dw = isdefined((@__MODULE__), :avg_density_weighted) &&
                        Bool((@__MODULE__).avg_density_weighted)
                    if haskey(file, "avg_density_weighted")
                        dw_dset = file["avg_density_weighted"]
                        raw_dw = try
                            dw_dset isa HDF5.Dataset && isempty(size(dw_dset)) ||
                                error("Checkpoint $path avg_density_weighted must be a scalar dataset")
                            _read_h5_scalar(dw_dset)
                        finally
                            close(dw_dset)
                        end
                        stored_dw = if raw_dw isa Bool
                            raw_dw
                        elseif raw_dw isa Real && !(raw_dw isa Bool) && isinteger(raw_dw) && raw_dw in (0, 1)
                            raw_dw != 0
                        else
                            error("Checkpoint $path has invalid avg_density_weighted=$raw_dw")
                        end
                        stored_dw == expected_dw || error(
                            "Checkpoint $path time-average weighting avg_density_weighted=$stored_dw " *
                            "does not match target configuration avg_density_weighted=$expected_dw",
                        )
                    else
                        q_avg_legacy = true
                        push!(operations,"reset_legacy_untagged_q_avg@1")
                        push!(unknown,"checkpoint Q_avg lacks avg_density_weighted metadata and will reset to 0")
                    end
                end
                q_avg_present = true
                q_avg_count = Int(count_val)
            end
        end

        history_valid = false
        history_dt = nothing
        if Bool(_structured_config_value(:dual_time,false))
            all(name -> hasproperty(b,name) && getproperty(b,name) !== nothing,
                (:Un,:U_nm1)) || error("Implicit restart target lacks its required history state")
            _restart_exact_storage(file,"implicit_history_schema_version",Int32,())
            _restart_exact_storage(file,"bdf2_history_valid",Int8,())
            _restart_scalar(file,"implicit_history_schema_version";exact_type=Int32) == 1 ||
                error("Unsupported scientific implicit checkpoint history schema")
            _restart_scalar(file,"bdf2_history_valid";exact_type=Int8) in (0,1) ||
                error("Scientific BDF2 history flag must be zero or one")
            # The current writer owns all three arrays even before history
            # becomes usable. A false flag permits BE startup, not a partial
            # scientific inventory or a fallback to an older layout.
            for name in ("U","Un","U_nm1")
                _restart_dataset_shape(file,name,(global_cells...,Int(Ncell_cons));exact_precision=true)
            end
            history_dt = checkpoint_bdf2_previous_dt(file)
            if history_dt === nothing
                push!(operations,"backward_euler_history_bootstrap@1")
                grade = :bootstrap
            else
                history_valid = true
                push!(operations,"restore_bdf2_history@1")
            end
        end

        ct_state = false
        if ct_enabled
            all(name -> hasproperty(b,name) && getproperty(b,name) !== nothing,
                (:Bx_face,:By_face,:Bz_face)) || error("CT restart target lacks its required face state")
            background = Bool(_structured_config_value(:external_magnetic_background_splitting,false))
            lowbeta = background && Bool(_structured_config_value(:CT_LOWBETA_CONDITIONING,false))
            dual = Bool(_structured_config_value(:CT_DUAL_INTERNAL_ENERGY,false))
            dual_bootstrap_requested = Bool(_structured_config_value(:CT_DUAL_ENERGY_BOOTSTRAP_RESTART,false))
            if background
                all(name -> hasproperty(b,name) && getproperty(b,name) !== nothing,
                    (:B0x_face,:B0y_face,:B0z_face)) || error("CT restart target lacks its required background state")
            end
            lowbeta && !(hasproperty(b,:E_pert) && b.E_pert !== nothing) &&
                error("CT restart target lacks its evolved E_pert")
            dual && !(hasproperty(b,:rho_e_aux) && b.rho_e_aux !== nothing) &&
                error("CT restart target lacks its evolved rho_e_aux")
            base = background ? ("U","Bx_face","By_face","Bz_face","B0x_face","B0y_face","B0z_face") :
                                ("U","Bx_face","By_face","Bz_face")
            lowbeta && !haskey(file,"E_pert") && error("Checkpoint is missing evolved E_pert")
            dual && !haskey(file,"rho_e_aux") && error("Checkpoint is missing evolved rho_e_aux")
            all(name -> haskey(file,name),base) ||
                error("Scientific checkpoint is missing target-required CT authority")
            validate_ct_checkpoint_metadata!(file,path)
            _restart_scientific_ct_metadata(file)
            u_dataset = file["U"]
            u_shape = try
                size(u_dataset)
            finally
                close(u_dataset)
            end
            length(u_shape) == 4 && u_shape[1:3] == global_cells ||
                error("Checkpoint U has an incompatible cell extent")
            u_shape[4] == Ncell_cons ||
                error("Checkpoint U has an incompatible conservative component count")
            _restart_dataset_shape(file,"U",u_shape;exact_precision=true,conversions=operations)
            for (name,axis) in (("Bx_face",1),("By_face",2),("Bz_face",3),
                                ("B0x_face",1),("B0y_face",2),("B0z_face",3))
                startswith(name,"B0") && !background && continue
                shape = ntuple(d -> global_cells[d] + (d==axis),3)
                _restart_dataset_shape(file,name,shape;exact_precision=true,conversions=operations)
            end
            lowbeta && _restart_dataset_shape(file,"E_pert",global_cells;exact_precision=true,conversions=operations)
            dual && _restart_dataset_shape(file,"rho_e_aux",global_cells;exact_precision=true,conversions=operations)
            ct_state = true
            push!(operations,"restore_ct_authority@1")
            if dual && dual_bootstrap_requested
                # An explicit bootstrap request still rebuilds the carrier on
                # startup even though the scientific checkpoint supplies it.
                push!(operations,"explicit_dual_energy_bootstrap@1")
                grade = :bootstrap
            end
        end
        if !ct_state && !history_valid
            push!(operations,"primitive_to_conservative@1")
            grade == :full_authoritative && (grade = :reconstructed)
        end
        return (;step=saved_step,time=saved_time,time_from_config,current_dt=saved_dt,
            history_valid,history_dt,previous_dt=history_dt,controls,
            controller=controls,ct_state,ct_complete=ct_enabled ? ct_state : nothing,q_format,q_dataset,
            expects_q_avg,q_avg_present,q_avg_count,q_avg_legacy)
    end
    # The existing POINT6 reader validates all full padded shapes, decomposition,
    # representation strings and enabled background/carrier requirements.
    point6 = if point6_enabled
        sidecar = _ct_checkpoint_rank_state_path(step,b,comm;directory=dirname(path))
        expected = _ct_checkpoint_rank_state_path(step,b,comm)
        normpath(abspath(sidecar)) == normpath(abspath(expected)) ||
            error("POINT6 preflight directory differs from the configured checkpoint source")
        h5open(sidecar,"r") do file
            _restart_expected_scalar(file,"representation",CT_POINT6_ANCHOR_REPRESENTATION)
            _restart_expected_scalar(file,"ct_state_schema_version",CT_CHECKPOINT_STATE_SCHEMA_VERSION)
            _restart_expected_scalar(file,"block_id",Int64(b.id))
            _restart_expected_scalar(file,"ng",Int64(NG))
            _restart_exact_storage(file,"offset",Int64,(3,))
            _restart_exact_storage(file,"local_dims",Int64,(3,))
            for (name,field) in (("Q_point_anchor",b.Q),("Q_committed",b.Q),("U_committed",b.U),
                    ("Bx_face_committed",b.Bx_face),("By_face_committed",b.By_face),("Bz_face_committed",b.Bz_face))
                _restart_dataset_shape(file,name,size(field);exact_precision=true)
            end
            for (name,field) in (("B0x_face_committed",:B0x_face),("B0y_face_committed",:B0y_face),
                    ("B0z_face_committed",:B0z_face),("B0_cell_committed",:B0_cell),
                    ("E_pert_committed",:E_pert),("rho_e_aux_committed",:rho_e_aux))
                hasproperty(b,field) && getproperty(b,field) !== nothing || continue
                _restart_dataset_shape(file,name,size(getproperty(b,field));exact_precision=true)
            end
        end
        value = _read_ct_point6_anchor_sidecar(step,b,comm)
        push!(operations,"restore_point6_committed_rank_state@1")
        value
    else
        nothing
    end
    return merge(result,(;point6,grade,operations=Tuple(operations),unknown=Tuple(unknown)))
end
