# Owned configuration metadata, independent from caller data and process ENV.
# This outer snapshot is immutable; its containers are read-only by contract.
# It never snapshots solver arrays, device buffers, MPI handles or file objects.
import StaticArrays

function _copy_case_config_data(value, active::IdDict=IdDict())
    if value === nothing || value isa Union{Bool,Symbol,String,SubString,Char}
        return value
    elseif value isa Union{BigInt,BigFloat}
        return deepcopy(value) # Explicit scalar metadata, never a runtime resource.
    elseif value isa Rational
        return typeof(value)(_copy_case_config_data(numerator(value),active),
                             _copy_case_config_data(denominator(value),active))
    elseif value isa Complex
        return typeof(value)(_copy_case_config_data(real(value),active),
                             _copy_case_config_data(imag(value),active))
    elseif value isa Number
        isbitstype(typeof(value)) || throw(ArgumentError(
            "configuration number $(typeof(value)) is not supported scalar metadata"))
        return value
    elseif value isa NamedTuple
        return NamedTuple{keys(value)}(map(item -> _copy_case_config_data(item,active),values(value)))
    elseif value isa Tuple
        return map(item -> _copy_case_config_data(item,active),value)
    elseif value isa CartesianIndex
        return value
    elseif value isa AbstractRange
        eltype(value) <: Number || throw(ArgumentError("configuration ranges must contain numeric data"))
        return deepcopy(value) # Explicit host range; preserves range representation.
    elseif value isa Base.Slice
        return Base.Slice(_copy_case_config_data(value.indices,active))
    elseif value isa Union{Dict,Array,BitArray,StaticArrays.StaticArray,SubArray}
        haskey(active,value) && throw(ArgumentError("cyclic configuration metadata is not supported"))
        active[value] = nothing
        try
            if value isa Dict
                result=empty(value)
                for (key,item) in value
                    result[_copy_case_config_data(key,active)]=_copy_case_config_data(item,active)
                end
                return result
            elseif value isa StaticArrays.StaticArray
                copied=ntuple(index -> _copy_case_config_data(value[index],active),length(value))
                return typeof(value)(copied)
            elseif value isa SubArray
                # Preserve a host view's layout/type while owning its parent and indices.
                return view(_copy_case_config_data(parent(value),active),
                            _copy_case_config_data(parentindices(value),active)...)
            else
                result=similar(value)
                for index in eachindex(value)
                    result[index]=_copy_case_config_data(value[index],active)
                end
                return result
            end
        finally
            delete!(active,value)
        end
    end
    throw(ArgumentError(
        "configuration metadata $(typeof(value)) is not supported host data; " *
        "solver state, device arrays, handles and opaque resources cannot be copied"))
end

"""Copy only CaseConfig metadata, preserving its existing fields and scalar types."""
function copy_case_config(config::CaseConfig)
    options=config.structured
    structured=StructuredCaseConfig(options.precision,options.ghost_width,options.periodic,
        _copy_case_config_data(options.rank_layout),_copy_case_config_data(options.parameters),
        _copy_case_config_data(options.extensions),options.block_grid)
    return CaseConfig(config.name,config.initializer,config.backend,config.mesh,config.physics,
        config.numerics,config.time,config.parallel,config.output_directory,config.write_output,
        _copy_case_config_data(config.environment),structured,config.checkpoint,
        copy(config.modules),config.explicit_modules)
end

"""
An owned prepare-time input snapshot. Metadata containers are read-only by
contract, not deeply immutable. No solver state or device/MPI resource is stored.
Raw config retains explicit parameter presence; parameters include captured defaults.
"""
struct PreparedCaseSnapshot{C}
    config::C
    project_root::String
    environment::Dict{String,String}
    parameters::Dict{Symbol,Any}
end

function prepare_case_snapshot(config::CaseConfig;
                               project_root::AbstractString=pwd(),environment=Base.ENV)
    owned=validate_case_config(copy_case_config(config))
    captured=Dict{String,String}(
        _case_typed_value(key,String,"environment key") =>
        _case_typed_value(value,String,"environment.$key") for (key,value) in environment)
    merge!(captured,owned.environment)
    if _diagnostics_env_requested(captured; parameters=owned.structured.parameters) &&
       !(:diagnostics_monitors in owned.modules)
        throw(ArgumentError(
            "active diagnostic environment overrides require module :diagnostics_monitors"))
    end
    if _em_env_requested(captured; parameters=owned.structured.parameters)
        :electromagnetics in owned.modules || throw(ArgumentError(
            "active EM/CT environment overrides require module :electromagnetics"))
        owned.physics.equations in (:MHD, :RMHD) || throw(ArgumentError(
            "active EM/CT environment overrides require equations=MHD or RMHD"))
    end
    parameters=owned.backend.mesh_type==:structured ? structured_parameter_values(owned) :
        Dict{Symbol,Any}()
    _validate_snapshot_carrier_compatibility(owned,parameters,captured)
    return PreparedCaseSnapshot(owned,abspath(project_root),captured,parameters)
end

# Environment-dependent selections can only be checked after the original
# ambient/config merge is frozen. This boundary precedes all native resources.
function _validate_snapshot_carrier_compatibility(config,parameters,environment)
    config.backend.mesh_type==:structured && config.physics.equations==:MHD && config.physics.ct || return nothing
    rules=ClassicAlgorithmValidation
    lowbeta=haskey(parameters,:ct_lowbeta_conditioning) ? parameters[:ct_lowbeta_conditioning] :
        lowercase(get(environment,"OPENCFD_CT_LOWBETA_CONDITIONING","false")) in ("1","true","yes","on")
    get(parameters, :isothermal_mhd, false) === true && lowbeta && throw(ArgumentError(
        "isothermal_mhd is incompatible with CT_LOWBETA_CONDITIONING; " *
        "isothermal EOS prescribes p = rho*Rg*T0 without low-beta E_pert thermal conditioning"))
    dual=haskey(parameters,:ct_dual_internal_energy) ? parameters[:ct_dual_internal_energy] :
        rules.dual_internal_energy_default(environment)
    dual || return nothing
    get(parameters, :isothermal_mhd, false) === true && throw(ArgumentError(
        "isothermal_mhd is incompatible with CT_DUAL_INTERNAL_ENERGY; " *
        "isothermal EOS prescribes p = rho*Rg*T0 without an auxiliary internal-energy carrier"))
    carrier=haskey(parameters,:ct_dual_energy_carrier) ?
        parameters[:ct_dual_energy_carrier] :
        rules.dual_energy_carrier_default(environment)
    entropy=rules.carrier_is_entropy(carrier)
    return rules.validate_entropy_carrier_combination(true,entropy;
        filtering=get(parameters,:filtering,false),
        interface_filter=get(parameters,:interface_filter_enabled,rules.interface_filter_default()),
        resistive=config.physics.resistive,fail=message->throw(ArgumentError(message)))
end

"""Return independently writable environment metadata for a specialization module."""
case_snapshot_environment(snapshot::PreparedCaseSnapshot) = copy(snapshot.environment)

"""Return independently writable captured defaults/explicit values for FT/path binding."""
case_snapshot_parameters(snapshot::PreparedCaseSnapshot) = _copy_case_config_data(snapshot.parameters)

"""Record allowed ambient keys plus explicit keys from the captured input only."""
function case_snapshot_recorded_environment(snapshot::PreparedCaseSnapshot;
                                            environment=snapshot.environment)
    keys_to_record=union(STRUCTURED_ENVIRONMENT_KEYS,keys(snapshot.config.environment))
    return Dict{String,String}(key=>environment[key] for key in keys_to_record if haskey(environment,key))
end

