@inline structured_plot_directory() = isdefined(@__MODULE__,:plot_directory) ? plot_directory : "PLT"
@inline structured_average_directory() = isdefined(@__MODULE__,:average_directory) ? average_directory : "AVG"

function structured_hdf5_chunk(dimensions::NTuple{N,Integer}, ::Type{T};
                                max_bytes::Integer=4*1024^2) where {N,T}
    all(>(0),dimensions) || throw(ArgumentError("HDF5 chunk dimensions must be positive"))
    max_bytes >= sizeof(T) || throw(ArgumentError("HDF5 chunk budget must fit one element"))
    chunk = collect(Int, dimensions)
    while prod(big.(chunk)) * sizeof(T) > max_bytes
        axis = argmax(chunk)
        chunk[axis] = cld(chunk[axis],2)
    end
    return Tuple(chunk)
end

# =============================================================================
# Multi-block I/O for butterfly grid (CUDA)
# Each block outputs to separate parallel HDF5 files
# XDMF uses GridType="Collection" to combine all blocks
# =============================================================================

include(joinpath(@__DIR__, "structured_control_checkpoint.jl"))
include(joinpath(@__DIR__, "checkpoint_manager.jl"))
import SHA

const CT_CHECKPOINT_STATE_SCHEMA_VERSION = Int32(6)
const CT_EPERT_REPRESENTATION = "conservative_perturbation_v1"
const CT_RHO_E_AUX_REPRESENTATION =
    (@isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY) && CT_DUAL_ENERGY_CARRIER_ENTROPY) ?
    "entropy_density_v1" : "internal_energy_density_v1"
const CT_POINT6_ANCHOR_REPRESENTATION =
    "rank_local_point_anchor_and_committed_halos_v3"

include(joinpath(@__DIR__, "structured_snapshot.jl"))

# Keep checkpoint placement configurable for regression workers and batch
# jobs.  The historical default remains ./CHK.
@inline function structured_checkpoint_dir()
    return isdefined((@__MODULE__), :checkpoint_dir) ?
        String(getfield((@__MODULE__), :checkpoint_dir)) : "./CHK"
end

function ct_checkpoint_face_restore_mode(
    restored_face_blocks::Integer, total_face_blocks::Integer,
)
    total_face_blocks >= 0 || throw(ArgumentError(
        "total CT face-block count must be nonnegative",
    ))
    0 <= restored_face_blocks <= total_face_blocks || throw(ArgumentError(
        "restored CT face-block count must lie in 0:total",
    ))
    total_face_blocks == 0 && return :not_applicable
    restored_face_blocks == 0 && return :bootstrap
    restored_face_blocks == total_face_blocks && return :complete
    error(
        "CT restart is incomplete: restored $restored_face_blocks of " *
        "$total_face_blocks distributed face-field blocks. Refusing to mix " *
        "checkpoint face-B with Q-based initialization.",
    )
end

@inline function _structured_config_value(name::Symbol, default)
    return isdefined(@__MODULE__, name) ? getfield(@__MODULE__, name) : default
end

@inline function structured_metric_checkpoint_signature(
    algorithm_version::Integer, mode::Symbol, local_chart_order::Integer,
)
    return "alg=$(Int(algorithm_version));mode=$(String(mode));" *
           "order=$(Int(local_chart_order))"
end

function _structured_metric_checkpoint_values()
    algorithm_version = Int(_structured_config_value(
        :STRUCTURED_METRIC_ALGORITHM_VERSION, -1,
    ))
    algorithm_version >= 0 || error(
        "structured metric algorithm version is unavailable while writing or " *
        "validating a CT checkpoint",
    )
    mode = if isdefined(@__MODULE__, :structured_metric_mode_setting)
        Symbol(getfield(@__MODULE__, :structured_metric_mode_setting)())
    else
        Symbol(_structured_config_value(
            :structured_metric_mode, :cmd6_topology_ghost,
        ))
    end
    local_chart_order = Int(_structured_config_value(
        :STRUCTURED_METRIC_LOCAL_CHART_POINTS, 6,
    ))
    return (
        algorithm_version=Int32(algorithm_version),
        mode=mode,
        local_chart_order=Int32(local_chart_order),
        signature=structured_metric_checkpoint_signature(
            algorithm_version, mode, local_chart_order,
        ),
    )
end

function _ct_checkpoint_metadata_values()
    metric = _structured_metric_checkpoint_values()
    background_split = Bool(_structured_config_value(
        :external_magnetic_background_splitting, false,
    ))
    lowbeta_conditioning = Bool(_structured_config_value(
        :CT_LOWBETA_CONDITIONING, false,
    ))
    dual_internal_energy = Bool(_structured_config_value(
        :CT_DUAL_INTERNAL_ENERGY, false,
    ))
    point6_temporal_anchor =
        Int(_structured_config_value(:ct_primitive_recovery, 0)) == 6
    metadata = (
        schema_version=CT_CHECKPOINT_STATE_SCHEMA_VERSION,
        isothermal=Int8(Bool(_structured_config_value(:isothermal_mhd, false))),
        gamma=Float64(_structured_config_value(Symbol("\u03b3"), NaN)),
        gas_constant=Float64(_structured_config_value(:Rg, NaN)),
        isothermal_temperature=Float64(
            _structured_config_value(:isothermal_temperature, NaN),
        ),
        background_split=Int8(background_split),
        lowbeta_conditioning=Int8(lowbeta_conditioning),
        dual_internal_energy=Int8(dual_internal_energy),
        epert_representation=
            lowbeta_conditioning && background_split ?
            CT_EPERT_REPRESENTATION : "none",
        rho_e_aux_representation=
            dual_internal_energy ?
            CT_RHO_E_AUX_REPRESENTATION : "none",
        point6_temporal_anchor=Int8(point6_temporal_anchor),
        point6_anchor_representation=point6_temporal_anchor ?
            CT_POINT6_ANCHOR_REPRESENTATION : "none",
        metric_algorithm_version=metric.algorithm_version,
        metric_mode=String(metric.mode),
        metric_local_chart_order=metric.local_chart_order,
        metric_signature=metric.signature,
    )
    work_version=Int(_structured_config_value(:CT_RKL2_LEDGER_WORK_VERSION,1))
    return work_version==2 ? merge(metadata,(
        resistive_ledger_time_work_version=Int32(work_version),
    )) : metadata
end

function _write_ct_checkpoint_metadata!(file, metadata=nothing)
    equation_type == :MHD && ct_mode || return nothing
    metadata === nothing && (metadata = _ct_checkpoint_metadata_values())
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
        "ct_point6_anchor_representation" =>
            metadata.point6_anchor_representation,
        "structured_metric_algorithm_version" =>
            metadata.metric_algorithm_version,
        "structured_metric_mode" => metadata.metric_mode,
        "structured_metric_local_chart_order" =>
            metadata.metric_local_chart_order,
        "structured_metric_signature" => metadata.metric_signature,
    )
    for (name, value) in entries
        haskey(file, name) || (file[name] = value)
    end
    if hasproperty(metadata,:resistive_ledger_time_work_version)
        name="ct_rkl2_ledger_time_work_version"
        haskey(file,name) || (file[name]=metadata.resistive_ledger_time_work_version)
    end
    return nothing
end

@inline function _read_h5_scalar(dataset)
    value = read(dataset)
    return value isa AbstractArray ? only(value) : value
end

function validate_structured_metric_checkpoint_metadata!(
    file, checkpoint_name::AbstractString,
)
    required = (
        "structured_metric_algorithm_version",
        "structured_metric_mode",
        "structured_metric_local_chart_order",
        "structured_metric_signature",
    )
    missing = filter(name -> !haskey(file, name), required)
    isempty(missing) || error(
        "CT checkpoint $checkpoint_name contains staggered face fluxes but " *
        "predates structured-metric compatibility metadata (missing " *
        "$(join(missing, ", "))). Refusing to reinterpret face fluxes under " *
        "the current geometry algorithm; restart from Q-only data or create " *
        "a new checkpoint with the matching code version.",
    )

    expected = _structured_metric_checkpoint_values()
    checkpoint_algorithm = Int(_read_h5_scalar(
        file["structured_metric_algorithm_version"],
    ))
    checkpoint_mode = Symbol(String(_read_h5_scalar(
        file["structured_metric_mode"],
    )))
    checkpoint_order = Int(_read_h5_scalar(
        file["structured_metric_local_chart_order"],
    ))
    checkpoint_signature = String(_read_h5_scalar(
        file["structured_metric_signature"],
    ))

    checkpoint_algorithm == Int(expected.algorithm_version) || error(
        "CT checkpoint $checkpoint_name structured metric algorithm mismatch: " *
        "checkpoint=$checkpoint_algorithm, current=$(expected.algorithm_version)",
    )
    checkpoint_mode == expected.mode || error(
        "CT checkpoint $checkpoint_name structured metric mode mismatch: " *
        "checkpoint=$checkpoint_mode, current=$(expected.mode)",
    )
    checkpoint_order == Int(expected.local_chart_order) || error(
        "CT checkpoint $checkpoint_name structured metric local-chart order " *
        "mismatch: checkpoint=$checkpoint_order, " *
        "current=$(expected.local_chart_order)",
    )
    checkpoint_signature == expected.signature || error(
        "CT checkpoint $checkpoint_name structured metric signature mismatch: " *
        "checkpoint=$(repr(checkpoint_signature)), " *
        "current=$(repr(expected.signature))",
    )
    return :compatible
end

function validate_ct_resistive_ledger_time_work_metadata!(file,checkpoint_name::AbstractString)
    expected=Int(_structured_config_value(:CT_RKL2_LEDGER_WORK_VERSION,1))
    key="ct_rkl2_ledger_time_work_version"
    stored=haskey(file,key) ? Int(_read_h5_scalar(file[key])) : 1
    stored==expected || error(
        "CT checkpoint $checkpoint_name resistive ledger time-work mismatch: " *
        "checkpoint=$stored, current=$expected; use the matching numerical version",
    )
    return :compatible
end

function validate_ct_checkpoint_metadata!(file, checkpoint_name::AbstractString)
    validate_structured_metric_checkpoint_metadata!(file, checkpoint_name)
    validate_ct_resistive_ledger_time_work_metadata!(file,checkpoint_name)
    bootstrap_dual = @isdefined(CT_DUAL_ENERGY_BOOTSTRAP_RESTART) &&
        CT_DUAL_ENERGY_BOOTSTRAP_RESTART
    current_lowbeta = Bool(_structured_config_value(
        :CT_LOWBETA_CONDITIONING, false,
    ))
    current_dual_internal_energy = Bool(_structured_config_value(
        :CT_DUAL_INTERNAL_ENERGY, false,
    ))
    current_point6_anchor =
        Int(_structured_config_value(:ct_primitive_recovery, 0)) == 6
    haskey(file, "ct_state_schema_version") || error(
        "CT checkpoint $checkpoint_name is missing ct_state_schema_version; " *
        "exact restart requires schema $(CT_CHECKPOINT_STATE_SCHEMA_VERSION). " *
        "Migrate legacy checkpoints offline with scripts/migrate_checkpoint_v1_to_v2.jl.",
    )

    schema = Int(_read_h5_scalar(file["ct_state_schema_version"]))
    schema == CT_CHECKPOINT_STATE_SCHEMA_VERSION || error(
        "CT checkpoint $checkpoint_name uses state schema $schema; expected " *
        "$(CT_CHECKPOINT_STATE_SCHEMA_VERSION)",
    )
    checkpoint_isothermal =
        Int(_read_h5_scalar(file["ct_isothermal_mhd"])) != 0
    current_isothermal = Bool(_structured_config_value(:isothermal_mhd, false))
    checkpoint_isothermal == current_isothermal || error(
        "CT checkpoint $checkpoint_name closure mismatch: checkpoint " *
        "isothermal=$checkpoint_isothermal, current isothermal=$current_isothermal",
    )
    checkpoint_background = haskey(file, "ct_background_split") ?
        Int(_read_h5_scalar(file["ct_background_split"])) != 0 : false
    current_background = Bool(_structured_config_value(
        :external_magnetic_background_splitting, false,
    ))
    checkpoint_background == current_background || error(
        "CT checkpoint $checkpoint_name background split mismatch: " *
        "checkpoint=$checkpoint_background, current=$current_background",
    )

    required_auxiliary_metadata = (
        "ct_lowbeta_conditioning",
        "ct_dual_internal_energy",
        "ct_epert_representation",
        "ct_rho_e_aux_representation",
    )
    missing_auxiliary_metadata = filter(
        name -> !haskey(file, name), required_auxiliary_metadata,
    )
    isempty(missing_auxiliary_metadata) || error(
        "CT checkpoint $checkpoint_name is missing low-beta state metadata: " *
        join(missing_auxiliary_metadata, ", "),
    )
    checkpoint_lowbeta =
        Int(_read_h5_scalar(file["ct_lowbeta_conditioning"])) != 0
    checkpoint_dual_internal_energy =
        Int(_read_h5_scalar(file["ct_dual_internal_energy"])) != 0
    checkpoint_lowbeta == current_lowbeta || error(
        "CT checkpoint $checkpoint_name low-beta conditioning mismatch: " *
        "checkpoint=$checkpoint_lowbeta, current=$current_lowbeta",
    )
    (checkpoint_dual_internal_energy == current_dual_internal_energy ||
     (bootstrap_dual && current_dual_internal_energy && !checkpoint_dual_internal_energy)) || error(
        "CT checkpoint $checkpoint_name dual-internal-energy mismatch: " *
        "checkpoint=$checkpoint_dual_internal_energy, " *
        "current=$current_dual_internal_energy",
    )

    expected_epert_representation =
        current_lowbeta && current_background ?
        CT_EPERT_REPRESENTATION : "none"
    checkpoint_epert_representation = String(_read_h5_scalar(
        file["ct_epert_representation"],
    ))
    checkpoint_epert_representation == expected_epert_representation || error(
        "CT checkpoint $checkpoint_name E_pert representation mismatch: " *
        "checkpoint=$checkpoint_epert_representation, " *
        "current=$expected_epert_representation",
    )
    if current_lowbeta && current_background
        haskey(file, "E_pert") || error(
            "CT checkpoint $checkpoint_name is missing the evolved E_pert " *
            "state required for an exact low-beta restart",
        )
    end

    expected_rho_e_aux_representation =
        current_dual_internal_energy ?
        CT_RHO_E_AUX_REPRESENTATION : "none"
    checkpoint_rho_e_aux_representation = String(_read_h5_scalar(
        file["ct_rho_e_aux_representation"],
    ))
    (checkpoint_rho_e_aux_representation == expected_rho_e_aux_representation ||
     (bootstrap_dual && current_dual_internal_energy &&
      checkpoint_rho_e_aux_representation == "none")) || error(
        "CT checkpoint $checkpoint_name rho_e_aux representation mismatch: " *
        "checkpoint=$checkpoint_rho_e_aux_representation, " *
        "current=$expected_rho_e_aux_representation",
    )
    if current_dual_internal_energy && !bootstrap_dual
        haskey(file, "rho_e_aux") || error(
            "CT checkpoint $checkpoint_name is missing the evolved rho_e_aux " *
            "state required for an exact dual-energy restart",
        )
    end

    haskey(file, "ct_point6_temporal_anchor") || error(
        "CT checkpoint $checkpoint_name is missing the POINT6 temporal-anchor " *
        "contract marker",
    )
    checkpoint_point6_anchor =
        Int(_read_h5_scalar(file["ct_point6_temporal_anchor"])) != 0
    checkpoint_point6_anchor == current_point6_anchor || error(
        "CT checkpoint $checkpoint_name POINT6 temporal-anchor mismatch: " *
        "checkpoint=$checkpoint_point6_anchor, current=$current_point6_anchor",
    )
    expected_point6_anchor_representation = current_point6_anchor ?
        CT_POINT6_ANCHOR_REPRESENTATION : "none"
    haskey(file, "ct_point6_anchor_representation") || error(
        "CT checkpoint $checkpoint_name is missing the POINT6 temporal-anchor " *
        "representation marker",
    )
    checkpoint_point6_anchor_representation = String(_read_h5_scalar(
        file["ct_point6_anchor_representation"],
    ))
    checkpoint_point6_anchor_representation ==
        expected_point6_anchor_representation || error(
        "CT checkpoint $checkpoint_name POINT6 anchor representation mismatch: " *
        "checkpoint=$checkpoint_point6_anchor_representation, " *
        "current=$expected_point6_anchor_representation",
    )
    if current_point6_anchor
        haskey(file, "current_dt") || error(
            "CT checkpoint $checkpoint_name is missing current_dt required to " *
            "reproduce the first post-restart boundary transaction",
        )
    end

    checkpoint_gamma = Float64(_read_h5_scalar(file["ct_gamma"]))
    current_gamma = Float64(_structured_config_value(Symbol("\u03b3"), NaN))
    isapprox(checkpoint_gamma, current_gamma; rtol=8eps(Float64), atol=0.0) ||
        error(
            "CT checkpoint $checkpoint_name gamma mismatch: checkpoint " *
            "gamma=$checkpoint_gamma, current gamma=$current_gamma",
        )
    if current_isothermal
        checkpoint_rg = Float64(_read_h5_scalar(file["ct_gas_constant"]))
        checkpoint_temperature = Float64(
            _read_h5_scalar(file["ct_isothermal_temperature"]),
        )
        current_rg = Float64(_structured_config_value(:Rg, NaN))
        current_temperature = Float64(
            _structured_config_value(:isothermal_temperature, NaN),
        )
        isapprox(checkpoint_rg, current_rg; rtol=8eps(Float64), atol=0.0) ||
            error(
                "CT checkpoint $checkpoint_name gas constant mismatch: " *
                "checkpoint Rg=$checkpoint_rg, current Rg=$current_rg",
            )
        isapprox(
            checkpoint_temperature, current_temperature;
            rtol=8eps(Float64), atol=0.0,
        ) || error(
            "CT checkpoint $checkpoint_name isothermal temperature mismatch: " *
            "checkpoint T=$checkpoint_temperature, current T=$current_temperature",
        )
    end
    return :compatible
end

# Compatibility adapters retain the historical helper names. All publication
# and retention actions are delegated to the same file-group manager.
_checkpoint_completion_path(directory,step)=checkpoint_completion_path(directory,step)
_checkpoint_completion_valid(directory,step)=checkpoint_completion_valid(directory,step)

include(joinpath(@__DIR__, "structured_io_checkpoint.jl"))
include(joinpath(@__DIR__, "structured_io_plot_avg.jl"))
