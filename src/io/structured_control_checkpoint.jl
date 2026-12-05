function _checkpoint_controller_name()
    Bool(_structured_config_value(:flow_forcing,false)) || return nothing
    mode = Int(_structured_config_value(:forcing_mode,0))
    mode == 2 && return :cmf_state
    (mode == 3 || (mode != 1 && Bool(_structured_config_value(:cebl_forcing,false)))) &&
        return :deschamps_state
    return nothing
end

function _checkpoint_dynamic_outlet_faces(block_id, face_bc)
    face_bc === nothing && return Int[]
    Bool(_structured_config_value(:_outlet_sponge_active,false)) || return Int[]
    _structured_config_value(:p_back,0) > 0 && return Int[]
    outlet_types = (_structured_config_value(:BC_NSCBC_OUTFLOW,-101),
                    _structured_config_value(:BC_RIEMANN_OUTFLOW,-102))
    return [face for face in 1:6 if get(face_bc,(block_id,face),-1) in outlet_types]
end

function _checkpoint_control_payload(block_id, bc_params=nothing, face_bc=nothing)
    name = _checkpoint_controller_name()
    controller = if name === nothing
        NamedTuple()
    else
        state = getfield(@__MODULE__,name)
        names = fieldnames(typeof(state))
        values = Tuple(getfield(state,field) for field in names)
        all(isfinite,values) || error("Non-finite checkpoint controller $name")
        NamedTuple{names}(values)
    end
    faces = _checkpoint_dynamic_outlet_faces(block_id,face_bc)
    slot = Int(_structured_config_value(:BCP_OUTLET_PAVG,15))
    anchors = Float64[]
    for face in faces
        bc_params !== nothing && haskey(bc_params,(block_id,face)) ||
            error("Checkpoint requires dynamic outlet parameters for block $block_id face $face")
        anchor = Float64(bc_params[(block_id,face)][slot])
        isfinite(anchor) || error("Non-finite checkpoint outlet pressure")
        push!(anchors,anchor)
    end
    return (;name,controller,faces,anchors)
end

function _write_structured_control_checkpoint!(file, payload)
    group = create_group(file,"runtime_controls")
    try
        group["schema_version"] = Int32(1)
        group["controller_name"] = payload.name === nothing ? "none" : String(payload.name)
        for (field,value) in pairs(payload.controller)
            group[String(field)] = value isa Bool ? Int8(value) : Float64(value)
        end
        group["outlet_faces"] = Int32.(payload.faces)
        group["outlet_pressure"] = payload.anchors
    finally
        close(group)
    end
    return nothing
end

# Decode all values before publishing any controller or boundary parameter.
# The run-level reader owns agreement across blocks/ranks before calling apply.
function _read_structured_control_checkpoint(file, block_id, bc_params, face_bc)
    name = _checkpoint_controller_name()
    required_faces = _checkpoint_dynamic_outlet_faces(block_id,face_bc)
    if !haskey(file,"runtime_controls")
        name === nothing && isempty(required_faces) && return nothing
        error("Checkpoint lacks evolving runtime_controls; exact controller/outlet continuation is unavailable")
    end
    group = file["runtime_controls"]
    try
        schema = read(group["schema_version"])
        schema isa Integer && !(schema isa Bool) && schema == 1 ||
            error("Unsupported runtime_controls checkpoint schema")
        saved_name = read(group["controller_name"])
        saved_name isa AbstractString || error("Invalid checkpoint controller name")
        saved_name == (name === nothing ? "none" : String(name)) ||
            error("Checkpoint forcing controller does not match the current case")
        controller_values = if name === nothing
            NamedTuple()
        else
            state = getfield(@__MODULE__,name)
            names = fieldnames(typeof(state))
            values = map(names) do field
                value = read(group[String(field)])
                value isa Real && isfinite(value) ||
                    error("Invalid or non-finite checkpoint controller field $field")
                fieldtype(typeof(state),field) === Bool && !(value in (0,1)) &&
                    error("Invalid checkpoint controller flag $field")
                converted = convert(fieldtype(typeof(state),field),value)
                isfinite(converted) || error("Non-finite converted checkpoint controller field $field")
                converted
            end
            NamedTuple{names}(values)
        end
        saved_faces = read(group["outlet_faces"])
        saved_anchors = read(group["outlet_pressure"])
        saved_faces isa AbstractVector && saved_anchors isa AbstractVector &&
            all(face -> face isa Integer && !(face isa Bool),saved_faces) &&
            all(anchor -> anchor isa Real && isfinite(anchor),saved_anchors) ||
            error("Invalid checkpoint outlet control arrays")
        faces = Int.(saved_faces)
        anchors = Float64.(saved_anchors)
        length(faces) == length(anchors) && length(unique(faces)) == length(faces) &&
            all(face -> face in 1:6,faces) && all(isfinite,anchors) ||
            error("Invalid checkpoint outlet control arrays")
        all(face -> face in faces,required_faces) || error("Checkpoint is missing a dynamic outlet anchor")
        slot = Int(_structured_config_value(:BCP_OUTLET_PAVG,15))
        outlet_updates = Pair{Tuple{Int,Int},Any}[]
        for (face,anchor) in zip(faces,anchors)
            bc_params !== nothing && haskey(bc_params,(block_id,face)) ||
                error("Checkpoint outlet face is absent from the current case")
            converted_anchor = FT(anchor)
            isfinite(converted_anchor) || error("Non-finite converted checkpoint outlet pressure")
            parameters = Base.setindex(deepcopy(bc_params[(block_id,face)]),converted_anchor,slot)
            # Dict assignment must not discover a type conversion failure only
            # after another outlet has already been changed.
            convert(keytype(typeof(bc_params)),(block_id,face))
            parameters = convert(valtype(typeof(bc_params)),parameters)
            isfinite(parameters[slot]) || error("Non-finite stored checkpoint outlet pressure")
            push!(outlet_updates,(Int(block_id),face)=>deepcopy(parameters))
        end
        return (;name,controller_values,faces,anchors,outlet_updates)
    finally
        close(group)
    end
end

"""Apply a decoded payload after its run-level preflight has succeeded."""
function _apply_structured_control_checkpoint!(payload, bc_params)
    payload === nothing && return nothing
    for (key,parameters) in payload.outlet_updates
        bc_params[key] = parameters
    end
    if payload.name !== nothing
        state = getfield(@__MODULE__,payload.name)
        for (field,value) in pairs(payload.controller_values)
            setfield!(state,field,value)
        end
    end
    return payload.controller_values
end

function _restore_structured_control_checkpoint!(file, block_id, bc_params, face_bc)
    payload = _read_structured_control_checkpoint(file,block_id,bc_params,face_bc)
    return _apply_structured_control_checkpoint!(payload,bc_params)
end
