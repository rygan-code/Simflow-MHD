#!/usr/bin/env julia

using HDF5
using MPI
using SHA
using Simflow
using TOML

function _parse_migration_cli(args::AbstractVector{<:AbstractString})
    input_dir = nothing
    output_dir = nothing
    step = nothing
    case_dir = nothing
    link_mode = :hardlink
    inplace = false
    target_device = nothing
    fallback_dt = nothing
    project_root = abspath(joinpath(@__DIR__, ".."))

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--input-dir"
            i += 1
            i <= length(args) || throw(ArgumentError("--input-dir requires a path"))
            input_dir = String(args[i])
        elseif arg == "--output-dir"
            i += 1
            i <= length(args) || throw(ArgumentError("--output-dir requires a path"))
            output_dir = String(args[i])
        elseif arg == "--step"
            i += 1
            i <= length(args) || throw(ArgumentError("--step requires a nonnegative integer"))
            parsed = tryparse(Int, args[i])
            (parsed !== nothing && parsed >= 0) ||
                throw(ArgumentError("invalid --step value $(args[i]); expected a nonnegative integer"))
            step = parsed
        elseif arg == "--case-dir"
            i += 1
            i <= length(args) || throw(ArgumentError("--case-dir requires a directory path"))
            case_dir = String(args[i])
        elseif arg == "--link-mode"
            i += 1
            i <= length(args) || throw(ArgumentError("--link-mode requires hardlink or copy"))
            mode_str = lowercase(strip(args[i]))
            if mode_str == "hardlink"
                link_mode = :hardlink
            elseif mode_str == "copy"
                link_mode = :copy
            else
                throw(ArgumentError("invalid --link-mode $(args[i]); expected hardlink or copy"))
            end
        elseif arg == "--inplace"
            inplace = true
        elseif arg == "--device"
            i += 1
            i <= length(args) || throw(ArgumentError("--device requires cpu, cuda, or rocm"))
            dev_str = lowercase(strip(args[i]))
            dev_str in ("cpu", "cuda", "rocm") ||
                throw(ArgumentError("invalid --device $(args[i]); expected cpu, cuda, or rocm"))
            target_device = dev_str
        elseif arg == "--dt"
            i += 1
            i <= length(args) || throw(ArgumentError("--dt requires a positive number"))
            val = tryparse(Float64, args[i])
            (val !== nothing && isfinite(val) && val > 0) ||
                throw(ArgumentError("invalid --dt value $(args[i]); expected positive finite Float64"))
            fallback_dt = val
        elseif arg == "--project-root"
            i += 1
            i <= length(args) || throw(ArgumentError("--project-root requires a path"))
            project_root = abspath(String(args[i]))
        else
            throw(ArgumentError(
                "unknown argument: $arg\n" *
                "usage: migrate_checkpoint_v1_to_v2.jl --input-dir <dir> [--output-dir <dir>] " *
                "--step <step> --case-dir <dir> [--link-mode hardlink|copy] [--inplace] " *
                "[--device cpu|cuda|rocm] [--dt <positive_float>] [--project-root <dir>]",
            ))
        end
        i += 1
    end

    input_dir === nothing && throw(ArgumentError("--input-dir is required"))
    step === nothing && throw(ArgumentError("--step is required"))
    case_dir === nothing && throw(ArgumentError("--case-dir is required"))
    if inplace
        if output_dir === nothing
            output_dir = input_dir
        elseif normpath(abspath(output_dir)) != normpath(abspath(input_dir))
            throw(ArgumentError("--inplace cannot be combined with a distinct --output-dir"))
        end
    else
        output_dir === nothing && throw(ArgumentError("--output-dir is required unless --inplace is set"))
        if normpath(abspath(output_dir)) == normpath(abspath(input_dir))
            throw(ArgumentError("--output-dir matches --input-dir; pass --inplace explicitly to migrate in place"))
        end
    end

    return (;
        input_dir=abspath(input_dir),
        output_dir=abspath(output_dir),
        step,
        case_dir=abspath(case_dir),
        link_mode,
        inplace,
        target_device,
        fallback_dt,
        project_root,
    )
end

_mig_file_sha256(path::AbstractString) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

_mig_binding(runtime::Module, name::Symbol) = Base.invokelatest(getfield, runtime, name)
_mig_isdefined(runtime::Module, name::Symbol) = Base.invokelatest(isdefined, runtime, name)

function _mig_read_scalar_info(file, name::AbstractString)
    dset = file[name]
    try
        dset isa HDF5.Dataset || error("Checkpoint entry $name in $(file.filename) is not a dataset")
        raw = read(dset)
        is_scalar = isempty(size(dset))
        val = raw isa AbstractArray ? (length(raw) == 1 ? only(raw) : error("Expected scalar dataset $name")) : raw
        return (; value=val, eltype=eltype(dset), is_scalar)
    finally
        close(dset)
    end
end

function _mig_check_float_array(file, name::AbstractString, expected_shape::Tuple, ::Type{FT}) where {FT}
    haskey(file, name) || error("Checkpoint $(file.filename) is missing required dataset $name")
    dset = file[name]
    try
        dset isa HDF5.Dataset || error("Checkpoint entry $name in $(file.filename) is not a dataset")
        eltype(dset) === FT || error(
            "Checkpoint $(file.filename) dataset $name has precision $(eltype(dset)); expected target precision $FT",
        )
        size(dset) == expected_shape || error(
            "Checkpoint $(file.filename) dataset $name has shape $(size(dset)); expected $expected_shape",
        )
        data = read(dset)
        all(isfinite, data) || error("Checkpoint $(file.filename) dataset $name contains non-finite values")
    finally
        close(dset)
    end
    return nothing
end

function _mig_validate_ct_metadata!(file, req, path::AbstractString)
    haskey(file, "ct_state_schema_version") || error(
        "CT checkpoint $path is missing ct_state_schema_version; cannot verify schema compatibility",
    )
    retired_key = "ct_magnetic_energy_mode"
    retired_present = haskey(file, retired_key)
    if retired_present
        mode = String(_mig_read_scalar_info(file, retired_key).value)
        mode == "legacy_lsq" || error(
            "CT checkpoint $path uses retired ct_magnetic_energy_mode=$(repr(mode)); only \"legacy_lsq\" is compatible",
        )
    end

    needs_rewrite = retired_present
    meta = req.ct_metadata
    scalar_checks = (
        ("ct_state_schema_version", meta["schema_version"], Int32),
        ("ct_isothermal_mhd", meta["isothermal"], Int8),
        ("ct_gamma", meta["gamma"], Float64),
        ("ct_gas_constant", meta["gas_constant"], Float64),
        ("ct_isothermal_temperature", meta["isothermal_temperature"], Float64),
        ("ct_background_split", meta["background_split"], Int8),
        ("ct_lowbeta_conditioning", meta["lowbeta_conditioning"], Int8),
        ("ct_dual_internal_energy", meta["dual_internal_energy"], Int8),
        ("ct_epert_representation", meta["epert_representation"], String),
        ("ct_rho_e_aux_representation", meta["rho_e_aux_representation"], String),
        ("ct_point6_temporal_anchor", meta["point6_temporal_anchor"], Int8),
        ("ct_point6_anchor_representation", meta["point6_anchor_representation"], String),
        ("structured_metric_algorithm_version", meta["metric_algorithm_version"], Int32),
        ("structured_metric_mode", meta["metric_mode"], String),
        ("structured_metric_local_chart_order", meta["metric_local_chart_order"], Int32),
        ("structured_metric_signature", meta["metric_signature"], String),
    )
    for (name, expected, expected_T) in scalar_checks
        haskey(file, name) || error("CT checkpoint $path is missing required metadata $name")
        info = _mig_read_scalar_info(file, name)
        converted = try
            expected_T === String ? String(info.value) : convert(expected_T, info.value)
        catch
            error("CT checkpoint $path metadata $name=$(repr(info.value)) cannot convert to $expected_T")
        end
        isequal(converted, expected) || error(
            "CT checkpoint $path metadata $name=$(repr(converted)) differs from target $(repr(expected))",
        )
        (!info.is_scalar || typeof(info.value) !== expected_T) && (needs_rewrite = true)
    end
    if haskey(meta, "resistive_ledger_time_work_version")
        key = "ct_rkl2_ledger_time_work_version"
        expected = meta["resistive_ledger_time_work_version"]
        if haskey(file, key)
            info = _mig_read_scalar_info(file, key)
            converted = convert(Int32, info.value)
            isequal(converted, expected) || error(
                "CT checkpoint $path metadata $key=$converted differs from target $expected",
            )
            (!info.is_scalar || typeof(info.value) !== Int32) && (needs_rewrite = true)
        elseif expected == 1
            needs_rewrite = true
        else
            error("CT checkpoint $path is missing $key=$expected")
        end
    end
    return needs_rewrite
end

function _mig_validate_block(
    path::AbstractString,
    step::Int,
    req,
    ::Type{FT},
    fallback_dt,
) where {FT}
    (isfile(path) && !islink(path)) || error("Checkpoint block file $path is missing or is a symbolic link")
    needs_rewrite = false
    overrides = Dict{String,Any}()
    strip_keys = Set{String}()

    saved_time = nothing
    saved_dt = nothing
    synthesize_controls = false

    h5open(path, "r") do file
        # 1. Primitive state Q
        _mig_check_float_array(file, "Q", (req.global_cells..., Int(req.nprim)), FT)

        # 2. Step scalar
        if haskey(file, "step")
            info = _mig_read_scalar_info(file, "step")
            (info.value isa Integer && !(info.value isa Bool) && Int(info.value) == step) ||
                error("Checkpoint $path step=$(info.value) differs from --step=$step")
            if !info.is_scalar || info.eltype !== Int64
                needs_rewrite = true
                overrides["step"] = Int64(step)
            end
        else
            needs_rewrite = true
            overrides["step"] = Int64(step)
        end

        # 3. Time scalar
        haskey(file, "time") || error("Checkpoint $path is missing required time scalar")
        time_info = _mig_read_scalar_info(file, "time")
        (time_info.value isa Real && !(time_info.value isa Bool) && isfinite(time_info.value) && time_info.value >= 0) ||
            error("Checkpoint $path time must be a finite nonnegative real scalar")
        saved_time = Float64(time_info.value)
        isfinite(FT(saved_time)) || error("Checkpoint $path time overflows target precision $FT")
        if !time_info.is_scalar || time_info.eltype !== Float64
            needs_rewrite = true
            overrides["time"] = saved_time
        end

        # 4. Accepted current_dt scalar
        if haskey(file, "current_dt")
            dt_info = _mig_read_scalar_info(file, "current_dt")
            (dt_info.value isa Real && !(dt_info.value isa Bool) && isfinite(dt_info.value)) ||
                error("Checkpoint $path current_dt must be finite")
            saved_dt = Float64(dt_info.value)
            (step == 0 ? saved_dt >= 0 : saved_dt > 0) ||
                error("Checkpoint $path current_dt=$saved_dt is invalid for step=$step")
            if !dt_info.is_scalar || dt_info.eltype !== Float64
                needs_rewrite = true
                overrides["current_dt"] = saved_dt
            end
        elseif req.point6_enabled
            error("POINT6 checkpoint $path is missing required current_dt")
        elseif fallback_dt !== nothing
            saved_dt = Float64(fallback_dt)
            needs_rewrite = true
            overrides["current_dt"] = saved_dt
        elseif req.configured_dt !== nothing && isfinite(req.configured_dt) && req.configured_dt > 0
            saved_dt = Float64(req.configured_dt)
            @warn "Checkpoint $path lacks current_dt; recording configured target dt=$saved_dt"
            needs_rewrite = true
            overrides["current_dt"] = saved_dt
        else
            error("Checkpoint $path is missing current_dt; pass --dt <positive_float> to migrate")
        end
        isfinite(FT(saved_dt)) && (step == 0 ? FT(saved_dt) >= 0 : FT(saved_dt) > 0) ||
            error("Checkpoint $path current_dt is not valid in target precision $FT")

        # 5. runtime_controls
        if haskey(file, "runtime_controls")
            grp = file["runtime_controls"]
            try
                grp isa HDF5.Group || error("Checkpoint $path runtime_controls is not an HDF5 group")
                haskey(grp, "schema_version") || error("Checkpoint $path runtime_controls missing schema_version")
                sc = _mig_read_scalar_info(grp, "schema_version")
                Int(sc.value) == 1 || error("Unsupported runtime_controls schema_version $(sc.value) in $path")
                (!sc.is_scalar || sc.eltype !== Int32) && (needs_rewrite = true)
                cname = String(_mig_read_scalar_info(grp, "controller_name").value)
                expected_cname = req.controller_name === nothing ? "none" : String(req.controller_name)
                cname == expected_cname || error(
                    "Checkpoint $path controller_name=$cname disagrees with target $expected_cname",
                )
                for (fname, ftype_sym) in req.controller_fields
                    haskey(grp, fname) || error("Checkpoint $path runtime_controls missing $fname")
                    finfo = _mig_read_scalar_info(grp, fname)
                    (finfo.value isa Real && isfinite(finfo.value)) ||
                        error("Checkpoint $path runtime_controls/$fname is non-finite")
                    expected_st = ftype_sym === :Bool ? Int8 : Float64
                    if ftype_sym === :Bool
                        finfo.value in (0, 1, false, true) || error("Invalid flag $fname in $path")
                    end
                    (!finfo.is_scalar || finfo.eltype !== expected_st) && (needs_rewrite = true)
                end
                haskey(grp, "outlet_faces") && haskey(grp, "outlet_pressure") ||
                    error("Checkpoint $path runtime_controls missing outlet_faces or outlet_pressure")
                faces = read(grp["outlet_faces"])
                anchors = read(grp["outlet_pressure"])
                length(faces) == length(anchors) && all(f -> f in 1:6, faces) && all(isfinite, anchors) ||
                    error("Checkpoint $path runtime_controls contains invalid outlet anchors")
                Set(Int.(faces)) == Set(req.dynamic_outlet_faces) || error(
                    "Checkpoint $path outlet faces $(Int.(faces)) differ from target $(req.dynamic_outlet_faces)",
                )
                (eltype(grp["outlet_faces"]) !== Int32 || eltype(grp["outlet_pressure"]) !== Float64) &&
                    (needs_rewrite = true)
            finally
                close(grp)
            end
        elseif req.controller_name === nothing && isempty(req.dynamic_outlet_faces)
            synthesize_controls = true
            needs_rewrite = true
        else
            error("Checkpoint $path is missing runtime_controls required by active controller/outlet anchors")
        end

        # 6. Sponge target
        if req.expects_sponge
            _mig_check_float_array(file, "sponge_U_target", (req.global_cells..., req.sponge_width), FT)
        end

        # 7. Time-averaged state (optional paired validation)
        has_q_avg = haskey(file, "Q_avg")
        has_avg_count = haskey(file, "global_avg_count")
        has_q_avg == has_avg_count || error("Checkpoint $path has unpaired Q_avg / global_avg_count")
        if has_q_avg
            avg_shape = req.expects_q_avg ? (req.global_cells..., req.q_avg_width) : (req.global_cells..., Int(req.nprim))
            _mig_check_float_array(file, "Q_avg", avg_shape, FT)
            cnt_info = _mig_read_scalar_info(file, "global_avg_count")
            (cnt_info.value isa Integer && !(cnt_info.value isa Bool) && cnt_info.value >= 0) ||
                error("Checkpoint $path has invalid global_avg_count=$(cnt_info.value)")
            if !cnt_info.is_scalar || cnt_info.eltype !== Int64
                needs_rewrite = true
                overrides["global_avg_count"] = Int64(cnt_info.value)
            end
            if req.expects_q_avg && haskey(file, "avg_density_weighted")
                dw_info = _mig_read_scalar_info(file, "avg_density_weighted")
                raw_dw = dw_info.value
                stored_dw = raw_dw isa Bool ? raw_dw :
                    (raw_dw isa Real && isinteger(raw_dw) && raw_dw in (0, 1)) ? (raw_dw != 0) :
                    error("Checkpoint $path has invalid avg_density_weighted=$raw_dw")
                stored_dw == req.avg_density_weighted || error(
                    "Checkpoint $path avg_density_weighted=$stored_dw disagrees with target $(req.avg_density_weighted)",
                )
                if !dw_info.is_scalar || dw_info.eltype !== Int8
                    needs_rewrite = true
                    overrides["avg_density_weighted"] = Int8(stored_dw ? 1 : 0)
                end
            end
        end

        # 8. Dual-time implicit history
        if req.dual_time
            for name in ("U", "Un", "U_nm1")
                _mig_check_float_array(file, name, (req.global_cells..., Int(req.ncell_cons)), FT)
            end
            for (name, exact_T, allowed) in (("implicit_history_schema_version", Int32, (1,)),
                                             ("bdf2_history_valid", Int8, (0, 1)))
                haskey(file, name) || error("Implicit checkpoint $path is missing $name")
                info = _mig_read_scalar_info(file, name)
                val = Int(info.value)
                val in allowed || error("Implicit checkpoint $path $name=$val invalid")
                if !info.is_scalar || info.eltype !== exact_T
                    needs_rewrite = true
                    overrides[name] = exact_T(val)
                end
            end
        end

        # 9. CT MHD state and metadata
        if req.ct_enabled
            _mig_check_float_array(file, "U", (req.global_cells..., Int(req.ncell_cons)), FT)
            nx, ny, nz = req.global_cells
            _mig_check_float_array(file, "Bx_face", (nx + 1, ny, nz), FT)
            _mig_check_float_array(file, "By_face", (nx, ny + 1, nz), FT)
            _mig_check_float_array(file, "Bz_face", (nx, ny, nz + 1), FT)
            if req.background_split
                _mig_check_float_array(file, "B0x_face", (nx + 1, ny, nz), FT)
                _mig_check_float_array(file, "B0y_face", (nx, ny + 1, nz), FT)
                _mig_check_float_array(file, "B0z_face", (nx, ny, nz + 1), FT)
            end
            req.lowbeta && _mig_check_float_array(file, "E_pert", req.global_cells, FT)
            req.dual_energy && _mig_check_float_array(file, "rho_e_aux", req.global_cells, FT)
            if _mig_validate_ct_metadata!(file, req, path)
                needs_rewrite = true
                push!(strip_keys, "ct_magnetic_energy_mode")
                for (mkey, mval) in req.ct_metadata
                    h5name = mkey == "schema_version" ? "ct_state_schema_version" :
                             mkey == "isothermal" ? "ct_isothermal_mhd" :
                             mkey == "gamma" ? "ct_gamma" :
                             mkey == "gas_constant" ? "ct_gas_constant" :
                             mkey == "isothermal_temperature" ? "ct_isothermal_temperature" :
                             mkey == "background_split" ? "ct_background_split" :
                             mkey == "lowbeta_conditioning" ? "ct_lowbeta_conditioning" :
                             mkey == "dual_internal_energy" ? "ct_dual_internal_energy" :
                             mkey == "epert_representation" ? "ct_epert_representation" :
                             mkey == "rho_e_aux_representation" ? "ct_rho_e_aux_representation" :
                             mkey == "point6_temporal_anchor" ? "ct_point6_temporal_anchor" :
                             mkey == "point6_anchor_representation" ? "ct_point6_anchor_representation" :
                             mkey == "metric_algorithm_version" ? "structured_metric_algorithm_version" :
                             mkey == "metric_mode" ? "structured_metric_mode" :
                             mkey == "metric_local_chart_order" ? "structured_metric_local_chart_order" :
                             mkey == "metric_signature" ? "structured_metric_signature" :
                             mkey == "resistive_ledger_time_work_version" ? "ct_rkl2_ledger_time_work_version" : mkey
                    if haskey(file, h5name) || h5name == "ct_rkl2_ledger_time_work_version"
                        overrides[h5name] = h5name == "ct_rkl2_ledger_time_work_version" ? Int32(mval) : mval
                    end
                end
            end
        end
    end

    controller_field_types = Dict{String,DataType}(
        String(fname) => (ftype_sym === :Bool ? Int8 : Float64)
        for (fname, ftype_sym) in req.controller_fields
    )

    return (;
        saved_time,
        saved_dt,
        needs_rewrite,
        overrides,
        strip_keys,
        synthesize_controls,
        controller_field_types,
    )
end

function _mig_validate_point6_sidecar(path::AbstractString, owner, req, ::Type{FT}) where {FT}
    (isfile(path) && !islink(path)) || error("Missing POINT6 sidecar file $path")
    padded_cells = Tuple(Int.(owner["cells"]) .+ 2 * Int(owner["ghost_width"]))
    h5open(path, "r") do file
        for (name, expected, expected_T) in (
            ("representation", req.ct_metadata["point6_anchor_representation"], String),
            ("ct_state_schema_version", req.ct_metadata["schema_version"], Int32),
            ("block_id", Int64(owner["block"]), Int64),
            ("ng", Int64(owner["ghost_width"]), Int64),
        )
            haskey(file, name) || error("POINT6 sidecar $path is missing $name")
            info = _mig_read_scalar_info(file, name)
            info.is_scalar && typeof(info.value) === expected_T && isequal(info.value, expected) ||
                error("POINT6 sidecar $path metadata $name disagrees with target")
        end
        Tuple(Int.(read(file["offset"]))) == Tuple(Int.(owner["offset"])) ||
            error("POINT6 sidecar $path offset disagrees with target partition")
        Tuple(Int.(read(file["local_dims"]))) == Tuple(Int.(owner["cells"])) ||
            error("POINT6 sidecar $path local_dims disagrees with target partition")
        _mig_check_float_array(file, "Q_point_anchor", (padded_cells..., Int(req.nprim)), FT)
        _mig_check_float_array(file, "Q_committed", (padded_cells..., Int(req.nprim)), FT)
        _mig_check_float_array(file, "U_committed", (padded_cells..., Int(req.ncell_cons)), FT)
        face_padded = padded_cells .+ 1
        for fname in ("Bx_face_committed", "By_face_committed", "Bz_face_committed")
            _mig_check_float_array(file, fname, face_padded, FT)
        end
        if req.background_split
            for fname in ("B0x_face_committed", "B0y_face_committed", "B0z_face_committed")
                _mig_check_float_array(file, fname, face_padded, FT)
            end
            _mig_check_float_array(file, "B0_cell_committed", (padded_cells..., 3), FT)
        end
        req.lowbeta && _mig_check_float_array(file, "E_pert_committed", padded_cells, FT)
        req.dual_energy && _mig_check_float_array(file, "rho_e_aux_committed", padded_cells, FT)
    end
    return nothing
end

function _mig_copy_h5_group!(dst_group, src_group, strip_keys, overrides, prefix::AbstractString="")
    for name in keys(src_group)
        full_path = isempty(prefix) ? name : "$prefix/$name"
        full_path in strip_keys && continue
        obj = src_group[name]
        try
            if obj isa HDF5.Group
                sub = create_group(dst_group, name)
                try
                    _mig_copy_h5_group!(sub, obj, strip_keys, overrides, full_path)
                finally
                    close(sub)
                end
            elseif haskey(overrides, full_path)
                dst_group[name] = overrides[full_path]
            else
                dst_group[name] = read(obj)
            end
        finally
            close(obj)
        end
    end
    return nothing
end

function _mig_write_normalized_block!(src::AbstractString, tmp_dst::AbstractString, validation)
    h5open(src, "r") do sfile
        h5open(tmp_dst, "w") do dfile
            _mig_copy_h5_group!(dfile, sfile, validation.strip_keys, validation.overrides)
            for (key, val) in validation.overrides
                contains(key, "/") && continue
                haskey(dfile, key) || (dfile[key] = val)
            end
            if validation.synthesize_controls && !haskey(dfile, "runtime_controls")
                grp = create_group(dfile, "runtime_controls")
                try
                    grp["schema_version"] = Int32(1)
                    grp["controller_name"] = "none"
                    grp["outlet_faces"] = Int32[]
                    grp["outlet_pressure"] = Float64[]
                finally
                    close(grp)
                end
            elseif haskey(dfile, "runtime_controls")
                grp = dfile["runtime_controls"]
                try
                    if eltype(grp["schema_version"]) !== Int32 || !isempty(size(grp["schema_version"]))
                        val = Int32(_mig_read_scalar_info(grp, "schema_version").value)
                        delete_object(grp, "schema_version")
                        grp["schema_version"] = val
                    end
                    if eltype(grp["outlet_faces"]) !== Int32
                        vals = Int32.(read(grp["outlet_faces"]))
                        delete_object(grp, "outlet_faces")
                        grp["outlet_faces"] = vals
                    end
                    if eltype(grp["outlet_pressure"]) !== Float64
                        vals = Float64.(read(grp["outlet_pressure"]))
                        delete_object(grp, "outlet_pressure")
                        grp["outlet_pressure"] = vals
                    end
                    for name in keys(grp)
                        name in ("schema_version", "controller_name", "outlet_faces", "outlet_pressure") && continue
                        info = _mig_read_scalar_info(grp, name)
                        target_T = get(validation.controller_field_types, name, Float64)
                        if !info.is_scalar || info.eltype !== target_T
                            val = target_T(info.value)
                            delete_object(grp, name)
                            grp[name] = val
                        end
                    end
                finally
                    close(grp)
                end
            end
        end
    end
    return nothing
end

function _mig_transfer_file!(src::AbstractString, dst::AbstractString, link_mode::Symbol, inplace::Bool)
    if link_mode === :hardlink && !inplace
        try
            Base.Filesystem.hardlink(src, dst)
            return :hardlink
        catch err
            if err isa Base.IOError
                @warn "Hardlink failed (falling back to copy): $src -> $dst" exception=err
                cp(src, dst; force=false)
                return :copy
            end
            rethrow()
        end
    else
        cp(src, dst; force=false)
        return :copy
    end
end

function _mig_collect_target_state(compute_config::Simflow.CaseConfig, project_root::AbstractString)
    MPI.Initialized() || MPI.Init()
    world = MPI.COMM_WORLD
    rank = MPI.Comm_rank(world)
    state = Simflow.prepare_case(compute_config; project_root)
    runtime = state.runtime
    run_state = nothing
    target = nothing
    local_reqs = Any[]
    try
        partitions = _mig_binding(runtime, :Block_Nprocs)
        run_state = Base.invokelatest(_mig_binding(runtime, :StructuredSolverState);
            world_rank=rank, comm_cart=world, Block_Nprocs=partitions)
        run_state.execution_owner = state.lifecycle.execution_owner
        run_state.communicator_resources = Simflow.CommunicatorResources()
        Base.invokelatest(_mig_binding(runtime, :initialize_structured_execution_domain!), run_state)
        Base.invokelatest(_mig_binding(runtime, :validate_structured_solver!), run_state)
        Base.invokelatest(_mig_binding(runtime, :prepare_structured_case_extensions!), run_state)
        Base.invokelatest(_mig_binding(runtime, :initialize_structured_mesh!), run_state)
        Base.invokelatest(_mig_binding(runtime, :synchronize_initial_structured_metrics!), run_state)

        local_target = Base.invokelatest(_mig_binding(runtime, :_restart_local_target), run_state)
        target = Base.invokelatest(_mig_binding(runtime, :_restart_global_target), run_state, local_target)

        eq = _mig_binding(runtime, :equation_type)
        ct_m = _mig_binding(runtime, :ct_mode)
        ct_enabled = (eq == :MHD) && Bool(ct_m)
        dual_time_on = Bool(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :dual_time, false))
        bg_split = ct_enabled && Bool(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :external_magnetic_background_splitting, false))
        lowbeta = ct_enabled && bg_split && Bool(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :CT_LOWBETA_CONDITIONING, false))
        dual_energy = ct_enabled && Bool(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :CT_DUAL_INTERNAL_ENERGY, false))
        point6 = ct_enabled && Int(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :ct_primitive_recovery, 0)) == 6
        configured_dt = Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :dt, nothing)
        nprim = Int(_mig_binding(runtime, :Nprim))
        ncell_cons = Int(_mig_binding(runtime, :Ncell_cons))
        cname = Base.invokelatest(_mig_binding(runtime, :_checkpoint_controller_name))
        cfields = Tuple{String,Symbol}[]
        if cname !== nothing
            cobj = _mig_binding(runtime, cname)
            for f in fieldnames(typeof(cobj))
                push!(cfields, (String(f), fieldtype(typeof(cobj), f) === Bool ? :Bool : :Float64))
            end
        end
        raw_ct_meta = ct_enabled ? Base.invokelatest(_mig_binding(runtime, :_ct_checkpoint_metadata_values)) : nothing
        ct_metadata = raw_ct_meta === nothing ? Dict{String,Any}() :
            Dict{String,Any}(String(k) => v for (k, v) in pairs(raw_ct_meta))
        avg_dw = _mig_isdefined(runtime, :avg_density_weighted) && Bool(_mig_binding(runtime, :avg_density_weighted))
        carrier_entropy = _mig_isdefined(runtime, :CT_DUAL_ENERGY_CARRIER_ENTROPY) &&
            Bool(_mig_binding(runtime, :CT_DUAL_ENERGY_CARRIER_ENTROPY))
        rkl2_work_ver = _mig_isdefined(runtime, :CT_RKL2_LEDGER_WORK_VERSION) ?
            Int(_mig_binding(runtime, :CT_RKL2_LEDGER_WORK_VERSION)) : 1
        isothermal_mhd = Bool(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :isothermal_mhd, false))
        isothermal_temperature = Float64(Base.invokelatest(_mig_binding(runtime, :_structured_config_value), :isothermal_temperature, NaN))

        for bid in sort!(collect(keys(run_state.blocks)))
            b = run_state.blocks[bid]
            dims = Base.invokelatest(_mig_binding(runtime, :_restart_block_dimensions), b)
            expects_sponge = hasproperty(b, :sponge_U_target) && b.sponge_U_target !== nothing
            sponge_w = expects_sponge ? size(b.sponge_U_target, 4) : 0
            expects_q_avg = hasproperty(b, :Q_avg) && b.Q_avg !== nothing
            q_avg_w = expects_q_avg ? size(b.Q_avg, 4) : 0
            dyn_faces = Base.invokelatest(_mig_binding(runtime, :_checkpoint_dynamic_outlet_faces), b.id, run_state.face_bc)
            push!(local_reqs, (
                bid=Int(b.id),
                global_cells=dims,
                nprim=nprim,
                ncell_cons=ncell_cons,
                configured_dt=configured_dt === nothing ? nothing : Float64(configured_dt),
                expects_sponge=expects_sponge,
                sponge_width=sponge_w,
                expects_q_avg=expects_q_avg,
                q_avg_width=q_avg_w,
                avg_density_weighted=avg_dw,
                carrier_entropy=carrier_entropy,
                rkl2_work_version=rkl2_work_ver,
                isothermal_mhd=isothermal_mhd,
                isothermal_temperature=isothermal_temperature,
                dual_time=dual_time_on,
                ct_enabled=ct_enabled,
                background_split=bg_split,
                lowbeta=lowbeta,
                dual_energy=dual_energy,
                point6_enabled=point6,
                controller_name=cname,
                controller_fields=Tuple(cfields),
                dynamic_outlet_faces=Int.(dyn_faces),
                ct_metadata=ct_metadata,
            ))
        end

        gathered_reqs = MPI.Comm_size(world) == 1 ? [local_reqs] :
            Simflow._mpi_gather_objects(MPI, local_reqs, world; root=0)
        FT_sym = _mig_binding(runtime, :FT) === Float32 ? :Float32 : :Float64
        all_reqs = rank == 0 ? Dict{Int,Any}(r.bid => r for chunk in gathered_reqs for r in chunk) : Dict{Int,Any}()

        inventory_fn = _mig_binding(runtime, :_checkpoint_inventory!)
        return (; target, all_reqs, FT_sym, world_size=MPI.Comm_size(world), inventory_fn,
                restart_ct_meta=Base.invokelatest(_mig_binding(runtime, :_restart_ct_metadata)),
                snapshot_digest=_mig_binding(runtime, :_snapshot_digest))
    finally
        if run_state !== nothing
            run_state.communicator_resources !== nothing &&
                Simflow._communicators_completed!(run_state.communicator_resources)
            Base.invokelatest(_mig_binding(runtime, :gpu_sync))
            Base.invokelatest(_mig_binding(runtime, :finalize_structured_solver!), run_state)
        end
        Simflow.finalize_backend_case!(Simflow.StructuredBackend(), state)
    end
end

"""
    migrate_checkpoint_v1_to_v2(; input_dir, output_dir, step, case_dir=nothing,
                                  case_config=nothing, link_mode=:hardlink,
                                  inplace=false, target_device=nothing,
                                  fallback_dt=nothing, project_root=abspath(joinpath(@__DIR__, "..")))

Convert a structured legacy v1 (or unmarked) HDF5 checkpoint at `step` into a strict
`schema_version = 2` scientific checkpoint directory containing `chk-<step>-manifest.toml`
and SHA-256 certified `chk-<step>-complete.h5`.
"""
function migrate_checkpoint_v1_to_v2(;
    input_dir::AbstractString,
    output_dir::AbstractString=input_dir,
    step::Integer,
    case_dir::Union{Nothing,AbstractString}=nothing,
    case_config::Union{Nothing,Simflow.CaseConfig}=nothing,
    link_mode::Symbol=:hardlink,
    inplace::Bool=false,
    target_device::Union{Nothing,AbstractString}=nothing,
    fallback_dt::Union{Nothing,Real}=nothing,
    project_root::AbstractString=abspath(joinpath(@__DIR__, "..")),
)
    link_mode in (:hardlink, :copy) || throw(ArgumentError("link_mode must be :hardlink or :copy"))
    Int(step) >= 0 || throw(ArgumentError("step must be a nonnegative integer"))
    step_i = Int(step)
    in_abs = abspath(input_dir)
    out_abs = abspath(inplace ? in_abs : output_dir)
    isdir(in_abs) || error("Input checkpoint directory does not exist: $in_abs")
    if !inplace && normpath(in_abs) == normpath(out_abs)
        throw(ArgumentError("output_dir matches input_dir; pass inplace=true to migrate in place"))
    end

    raw_config = case_config !== nothing ? case_config : begin
        case_dir === nothing && throw(ArgumentError("case_dir or case_config is required"))
        Simflow.load_case_config(abspath(case_dir))
    end
    raw_config.backend.mesh_type == :structured ||
        throw(ArgumentError("migrate_checkpoint_v1_to_v2 only supports structured mesh cases"))

    resolved_device = target_device !== nothing ? lowercase(strip(String(target_device))) :
        String(raw_config.backend.device)
    resolved_device in ("cpu", "cuda", "rocm") ||
        throw(ArgumentError("target_device must be \"cpu\", \"cuda\", or \"rocm\" (got $(repr(resolved_device)))"))
    fallback_dt === nothing || (fallback_dt isa Real && !(fallback_dt isa Bool) && isfinite(fallback_dt) && fallback_dt > 0) ||
        throw(ArgumentError("fallback_dt must be a positive finite real number (got $(repr(fallback_dt)))"))

    compute_doc = Simflow.case_config_document(raw_config)
    compute_doc["backend"]["device"] = "cpu"
    compute_doc["parallel"]["gpu_aware"] = false
    if haskey(compute_doc, "structured") && haskey(compute_doc["structured"], "parameters")
        compute_doc["structured"]["parameters"]["restart"] = "none"
        if haskey(compute_doc["structured"]["parameters"], "gpu_aware_mpi")
            compute_doc["structured"]["parameters"]["gpu_aware_mpi"] = false
        end
    end
    if haskey(compute_doc, "environment") && haskey(compute_doc["environment"], "OPENCFD_DEVICE")
        compute_doc["environment"]["OPENCFD_DEVICE"] = "cpu"
    end
    compute_config = Simflow.case_config_from_document(compute_doc; default_name=raw_config.name)

    MPI.Initialized() || MPI.Init()
    rank = MPI.Comm_rank(MPI.COMM_WORLD)
    rank_count = MPI.Comm_size(MPI.COMM_WORLD)
    if !isempty(raw_config.structured.rank_layout) && sum(prod, raw_config.structured.rank_layout) != rank_count
        error(
            "Target case rank_layout $(raw_config.structured.rank_layout) requires " *
            "$(sum(prod, raw_config.structured.rank_layout)) MPI ranks, but migration is running with $rank_count ranks. " *
            "Launch with mpiexec -n $(sum(prod, raw_config.structured.rank_layout)) to compute exact partition geometry.",
        )
    end

    collected = _mig_collect_target_state(compute_config, abspath(project_root))

    result = nothing
    failure_bt = nothing
    failure = try
        if rank == 0
            FT_type = collected.FT_sym === :Float32 ? Float32 : Float64
            target = collected.target
            all_reqs = collected.all_reqs
            owners = target["constraints"]["partition_description"]["owners"]
            block_ids = sort!(unique(Int[owner["block"] for owner in owners]))
            point6_enabled = any(req -> req.point6_enabled, values(all_reqs))

            manifest_name = "chk-$(step_i)-manifest.toml"
            marker_name = "chk-$(step_i)-complete.h5"
            in_manifest = joinpath(in_abs, manifest_name)
            in_marker = joinpath(in_abs, marker_name)

            source_schema_version = 0
            if isfile(in_marker)
                source_schema_version = h5open(in_marker, "r") do f
                    haskey(f, "schema_version") ? Int(_mig_read_scalar_info(f, "schema_version").value) : 0
                end
            end
            if inplace && (isfile(in_manifest) || source_schema_version == 2)
                error("Checkpoint at step $step_i in $in_abs already has schema_version=$source_schema_version / manifest; refusing in-place overwrite")
            end

            payload_names = String[]
            for bid in block_ids
                push!(payload_names, "chk-$(step_i)-b$(bid).h5")
            end
            if point6_enabled
                for owner in owners
                    push!(payload_names, "chk-$(step_i)-b$(owner["block"])-r$(owner["block_rank"])-ctanchor.h5")
                end
            end
            sort!(payload_names)

            mkpath(out_abs)
            if !inplace
                for name in vcat(payload_names, [manifest_name, marker_name])
                    dst = joinpath(out_abs, name)
                    (ispath(dst) || islink(dst)) && error("Destination $dst already exists; refusing to overwrite")
                end
            end

            # Validate every source block & sidecar before touching destination files.
            block_validations = Dict{Int,Any}()
            for bid in block_ids
                req = all_reqs[bid]
                src_path = joinpath(in_abs, "chk-$(step_i)-b$(bid).h5")
                block_validations[bid] = _mig_validate_block(src_path, step_i, req, FT_type, fallback_dt)
            end
            times = [v.saved_time for v in values(block_validations)]
            dts = [v.saved_dt for v in values(block_validations)]
            all(==(first(times)), times) || error("Checkpoint time differs across blocks in $in_abs: $times")
            all(==(first(dts)), dts) || error("Checkpoint current_dt differs across blocks in $in_abs: $dts")
            saved_time = first(times)
            saved_dt = first(dts)

            if point6_enabled
                for owner in owners
                    bid = Int(owner["block"])
                    brank = Int(owner["block_rank"])
                    spath = joinpath(in_abs, "chk-$(step_i)-b$(bid)-r$(brank)-ctanchor.h5")
                    _mig_validate_point6_sidecar(spath, owner, all_reqs[bid], FT_type)
                end
            end

            # Build authoritative effective_config targeting target device + effective gpu_aware + clean env.
            effective_config = deepcopy(target["effective_config"])
            effective_config["backend"]["device"] = resolved_device
            effective_gpu_aware = resolved_device == "cpu" ? false : raw_config.parallel.gpu_aware
            effective_config["parallel"]["gpu_aware"] = effective_gpu_aware
            if haskey(effective_config, "structured") && haskey(effective_config["structured"], "parameters")
                if haskey(effective_config["structured"]["parameters"], "gpu_aware_mpi")
                    effective_config["structured"]["parameters"]["gpu_aware_mpi"] = effective_gpu_aware
                end
                if haskey(raw_config.structured.parameters, :restart)
                    effective_config["structured"]["parameters"]["restart"] =
                        Simflow._case_document_value(raw_config.structured.parameters[:restart])
                else
                    pop!(effective_config["structured"]["parameters"], "restart", nothing)
                end
            end
            env_doc = Dict{String,Any}(String(k) => String(v) for (k, v) in get(effective_config, "environment", Dict{String,Any}()))
            if haskey(raw_config.environment, "OPENCFD_DEVICE")
                env_doc["OPENCFD_DEVICE"] = raw_config.environment["OPENCFD_DEVICE"]
            else
                delete!(env_doc, "OPENCFD_DEVICE")
            end
            effective_config["environment"] = env_doc

            # Transfer / normalize payload HDF5 files via temp staging in out_abs.
            created_temps = String[]
            created_outputs = String[]
            inplace_backups = Tuple{String,String}[]
            transferred_modes = Dict{String,Symbol}()
            try
                staged_rewrites = Tuple{String,String,String}[]
                for bid in block_ids
                    name = "chk-$(step_i)-b$(bid).h5"
                    src = joinpath(in_abs, name)
                    dst = joinpath(out_abs, name)
                    val = block_validations[bid]
                    if val.needs_rewrite
                        tmp = joinpath(out_abs, ".migrate-$(step_i)-$(name).tmp")
                        push!(created_temps, tmp)
                        _mig_write_normalized_block!(src, tmp, val)
                        push!(staged_rewrites, (tmp, dst, name))
                    end
                end
                for (tmp, dst, name) in staged_rewrites
                    if inplace
                        bak = joinpath(out_abs, ".migrate-$(step_i)-$(name).bak")
                        mv(dst, bak; force=true)
                        push!(inplace_backups, (bak, dst))
                    else
                        push!(created_outputs, dst)
                    end
                    mv(tmp, dst; force=false)
                    transferred_modes[name] = :rewritten
                end
                for bid in block_ids
                    name = "chk-$(step_i)-b$(bid).h5"
                    haskey(transferred_modes, name) && continue
                    src = joinpath(in_abs, name)
                    dst = joinpath(out_abs, name)
                    if !inplace
                        push!(created_outputs, dst)
                        transferred_modes[name] = _mig_transfer_file!(src, dst, link_mode, inplace)
                    else
                        transferred_modes[name] = :inplace_kept
                    end
                end
                if point6_enabled
                    for owner in owners
                        name = "chk-$(step_i)-b$(owner["block"])-r$(owner["block_rank"])-ctanchor.h5"
                        src = joinpath(in_abs, name)
                        dst = joinpath(out_abs, name)
                        if !inplace
                            push!(created_outputs, dst)
                            transferred_modes[name] = _mig_transfer_file!(src, dst, link_mode, inplace)
                        else
                            transferred_modes[name] = :inplace_kept
                        end
                    end
                end

                epoch = Dict{String,Any}(
                    "run_id" => "migrated-v1-$(step_i)",
                    "snapshot_id" => "migrated-v1-$(step_i)-$(step_i)",
                    "accepted_step" => step_i,
                    "time" => Float64(saved_time),
                    "dt" => Float64(saved_dt),
                    "state" => "accepted",
                )
                members = Dict{String,Any}()
                payloads = Dict{String,Any}()
                ct_meta_map = Dict{Int,Dict{String,Any}}(bid => all_reqs[bid].ct_metadata for bid in block_ids)
                for name in payload_names
                    m = match(r"^chk-\d+-b(\d+)(?:-r(\d+)-ctanchor)?\.h5$", name)
                    bid = parse(Int, m.captures[1])
                    sidecar_rank = m.captures[2]
                    owner = "block-$bid" * (sidecar_rank === nothing ? "/collective" : "/block-rank-$sidecar_rank")
                    fpath = joinpath(out_abs, name)
                    members[name] = Dict{String,Any}(
                        "path" => name,
                        "bytes" => filesize(fpath),
                        "sha256" => _mig_file_sha256(fpath),
                        "owner" => owner,
                        "epoch" => epoch,
                    )
                    avg_dw = all_reqs[bid].avg_density_weighted
                    h5open(fpath, "r") do file
                        Base.invokelatest(
                            collected.inventory_fn,
                            payloads, file, name, owner, ct_meta_map[bid];
                            padded=sidecar_rank !== nothing,
                            has_u=haskey(file, "U") || haskey(file, "U_committed"),
                            avg_density_weighted=avg_dw,
                        )
                    end
                end

                compatibility = deepcopy(target)
                pop!(compatibility, "effective_config", nothing)
                algo_params = Dict{String,Any}(
                    string(k) => v for (k, v) in compatibility["algorithm"]["parameters"]
                )
                algo_params["effective_config_sha256"] =
                    Base.invokelatest(collected.snapshot_digest, effective_config)
                compatibility["algorithm"]["parameters"] = algo_params

                document = Dict{String,Any}(
                    "schema_version" => 1,
                    "epoch" => epoch,
                    "compatibility" => compatibility,
                    "members" => members,
                    "payloads" => payloads,
                    "provenance" => Dict{String,Any}(
                        "source" => Dict{String,Any}(
                            "identity" => "migrated_from_schema_v1",
                            "source_schema_version" => source_schema_version,
                            "source_directory" => in_abs,
                        ),
                        "effective_config" => effective_config,
                        "environment" => Dict{String,Any}(
                            "julia" => string(VERSION),
                            "precision" => String(collected.FT_sym),
                            "world_size" => collected.world_size,
                        ),
                        "external_inputs" => Dict{String,Any}(
                            "identity" => "migrated_from_schema_v1",
                            "geometry_fingerprint_recorded" => true,
                        ),
                        "recovery_parent" => Dict{String,Any}(
                            "requested_source" => string(step_i),
                            "identity" => "migrated_from_schema_v1",
                        ),
                    ),
                )
                manifest = Simflow.SnapshotManifest(document)
                manifest_path = joinpath(out_abs, manifest_name)
                manifest_tmp = joinpath(out_abs, ".migrate-$(step_i)-$(manifest_name).tmp")
                push!(created_temps, manifest_tmp)
                open(manifest_tmp, "w") do io
                    TOML.print(io, Simflow.snapshot_manifest_document(manifest); sorted=true)
                end

                all_members = vcat(payload_names, [manifest_name])
                # Compute manifest digest/size on staged TOML before publishing.
                manifest_sz = filesize(manifest_tmp)
                manifest_hex = _mig_file_sha256(manifest_tmp)
                sizes = Int64[name == manifest_name ? manifest_sz : filesize(joinpath(out_abs, name)) for name in all_members]
                digests = String[name == manifest_name ? manifest_hex : _mig_file_sha256(joinpath(out_abs, name)) for name in all_members]
                marker_path = joinpath(out_abs, marker_name)
                marker_tmp = joinpath(out_abs, ".migrate-$(step_i)-$(marker_name).tmp")
                push!(created_temps, marker_tmp)
                h5open(marker_tmp, "w") do f
                    f["schema_version"] = Int32(2)
                    f["step"] = Int64(step_i)
                    f["block_ids"] = Int64.(block_ids)
                    f["files"] = String.(all_members)
                    f["sizes"] = sizes
                    f["sha256"] = digests
                end

                # Self-verify using production strict manifest & completion validators.
                ref_req = all_reqs[first(block_ids)]
                verify_mpi = Module(:VerifyMPI)
                Core.eval(verify_mpi, quote
                    Comm_size(::Any) = 1
                    Comm_rank(::Any) = 0
                    const COMM_WORLD = nothing
                end)
                verify_mod = Module(gensym(:MigVerify))
                Core.eval(verify_mod, :(const MPI = $verify_mpi))
                Core.eval(verify_mod, quote
                    using HDF5, Printf, TOML
                    import Simflow
                    include(p::AbstractString) = Base.include(@__MODULE__, p)
                    include(f::Function, p::AbstractString) = Base.include(f, @__MODULE__, p)
                    const FT = $FT_type
                    const NG = $(raw_config.structured.ghost_width)
                    const equation_type = $(QuoteNode(raw_config.physics.equations))
                    const ct_mode = $(raw_config.physics.ct)
                    const resistive_mhd = $(raw_config.physics.resistive)
                    const Nprim = $(ref_req.nprim)
                    const Ncell_cons = $(ref_req.ncell_cons)
                    const STRUCTURED_METRIC_ALGORITHM_VERSION = $(_mig_binding_safe(ref_req.ct_metadata, "metric_algorithm_version", -1))
                    const STRUCTURED_METRIC_LOCAL_CHART_POINTS = $(_mig_binding_safe(ref_req.ct_metadata, "metric_local_chart_order", 6))
                    const structured_metric_mode = $(QuoteNode(Symbol(_mig_binding_safe(ref_req.ct_metadata, "metric_mode", "cmd6_topology_ghost"))))
                    const external_magnetic_background_splitting = $(ref_req.background_split)
                    const CT_LOWBETA_CONDITIONING = $(ref_req.lowbeta)
                    const CT_DUAL_INTERNAL_ENERGY = $(ref_req.dual_energy)
                    const CT_DUAL_ENERGY_CARRIER_ENTROPY = $(ref_req.carrier_entropy)
                    const CT_RKL2_LEDGER_WORK_VERSION = Int32($(ref_req.rkl2_work_version))
                    const avg_density_weighted = $(ref_req.avg_density_weighted)
                    const isothermal_mhd = $(raw_config.physics.equations == :MHD && ref_req.isothermal_mhd)
                    const var"γ" = FT($(raw_config.physics.gamma))
                    const Rg = FT($(raw_config.physics.gas_constant))
                    const isothermal_temperature = FT($(ref_req.isothermal_temperature))
                    const ct_primitive_recovery = Int32($(ref_req.point6_enabled ? 6 : 2))
                    include(joinpath($project_root, "src", "io", "structured_io.jl"))
                    include(joinpath($project_root, "src", "io", "structured_restart_validation.jl"))
                end)

                published_outputs = String[]
                try
                    mv(manifest_tmp, manifest_path; force=false)
                    push!(published_outputs, manifest_path)
                    Base.invokelatest(Base.invokelatest(getfield, verify_mod, :_validate_structured_manifest_files!), manifest, out_abs, step_i)
                    if inplace && (isfile(marker_path) || islink(marker_path))
                        marker_bak = joinpath(out_abs, ".migrate-$(step_i)-$(marker_name).bak")
                        mv(marker_path, marker_bak; force=true)
                        push!(inplace_backups, (marker_bak, marker_path))
                    else
                        push!(published_outputs, marker_path)
                    end
                    mv(marker_tmp, marker_path; force=false)
                    Base.invokelatest(Base.invokelatest(getfield, verify_mod, :checkpoint_completion_valid), out_abs, step_i) ||
                        error("Migrated checkpoint failed completion marker validation at step $step_i")
                catch
                    for p in published_outputs
                        (isfile(p) || islink(p)) && rm(p; force=true)
                    end
                    rethrow()
                end
                for (bak, _) in inplace_backups
                    isfile(bak) && rm(bak; force=true)
                end

                result = (;
                    step=step_i,
                    output_dir=out_abs,
                    block_ids,
                    member_count=length(all_members),
                    transferred_modes,
                    source_schema_version,
                )
            catch
                for p in created_outputs
                    (isfile(p) || islink(p)) && rm(p; force=true)
                end
                for (bak, dst) in reverse(inplace_backups)
                    isfile(bak) && mv(bak, dst; force=true)
                end
                for p in created_temps
                    (isfile(p) || islink(p)) && rm(p; force=true)
                end
                rethrow()
            end
        end
        nothing
    catch err
        failure_bt = catch_backtrace()
        err
    end
    has_err = MPI.Allreduce(failure === nothing ? 0 : 1, +, MPI.COMM_WORLD)
    if has_err != 0
        if failure !== nothing
            rank == 0 && failure_bt !== nothing && Base.showerror(stderr, failure, failure_bt)
            rank == 0 && println(stderr)
            throw(failure)
        else
            error("Checkpoint migration failed on root rank")
        end
    end
    result = MPI.bcast(result, 0, MPI.COMM_WORLD)
    if rank == 0
        println("MIGRATED_CHECKPOINT_V2 step=$(result.step) blocks=$(length(result.block_ids)) output_dir=$(result.output_dir)")
    end
    return result
end

_mig_binding_safe(dict::AbstractDict, key::AbstractString, default) = get(dict, key, default)

if abspath(PROGRAM_FILE) == @__FILE__
    atexit(() -> MPI.Initialized() && !MPI.Finalized() && MPI.Finalize())
    opts = _parse_migration_cli(ARGS)
    migrate_checkpoint_v1_to_v2(;
        input_dir=opts.input_dir,
        output_dir=opts.output_dir,
        step=opts.step,
        case_dir=opts.case_dir,
        link_mode=opts.link_mode,
        inplace=opts.inplace,
        target_device=opts.target_device,
        fallback_dt=opts.fallback_dt,
        project_root=opts.project_root,
    )
end
