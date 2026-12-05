using TOML
include(joinpath(@__DIR__, "..", "..", "physics", "boundary_conditions", "boundary_types.jl"))

struct BackendCaseConfig
    mesh_type::Symbol
    device::Symbol
end

struct MeshCaseConfig
    kind::Symbol
    path::Union{Nothing,String}
    cells::NTuple{3,Int}
    lower::NTuple{3,Float64}
    upper::NTuple{3,Float64}
    boundaries::NTuple{6,Symbol}
end

struct PhysicsCaseConfig
    equations::Symbol
    gamma::Float64
    gas_constant::Float64
    prandtl::Float64
    wall_temperature::Float64
    viscous::Bool
    resistive::Bool
    resistivity::Float64
    ct::Bool
    sutherland_constant::Union{Nothing,Float64}
    sutherland_temperature::Union{Nothing,Float64}
end

# Existing callers keep their original physical data. Missing unstructured
# viscosity parameters remain missing until explicitly supplied and validated.
PhysicsCaseConfig(equations,gamma,gas_constant,prandtl,wall_temperature,
    viscous,resistive,resistivity,ct) = PhysicsCaseConfig(equations,gamma,
    gas_constant,prandtl,wall_temperature,viscous,resistive,resistivity,ct,nothing,nothing)

struct NumericsCaseConfig
    order::Int
    riemann::Symbol
    cfl::Float64
    density_floor::Float64
    pressure_floor::Float64
end

struct TimeCaseConfig
    final_time::Float64
    max_steps::Int
    output_interval::Int
end

struct ParallelCaseConfig
    enabled::Bool
    partitioner::Symbol
    compute_imbalance::Float64
    memory_imbalance::Float64
    max_ghost_ratio::Float64
    periodic_edge_multiplier::Int
    seed::Int
    gpu_aware::Bool
end

default_parallel_case_config() = ParallelCaseConfig(
    false, :metis, 1.05, 1.05, 0.5, 16, 17, false,
)

struct StructuredCaseConfig
    precision::Symbol
    ghost_width::Int
    periodic::NTuple{3,Bool}
    rank_layout::Vector{NTuple{3,Int}}
    parameters::Dict{Symbol,Any}
    extensions::Vector{String}
    block_grid::NTuple{3,Int}
end

StructuredCaseConfig(precision,ghost_width,periodic,rank_layout,parameters,extensions) =
    StructuredCaseConfig(precision,ghost_width,periodic,rank_layout,parameters,extensions,(1,1,1))

default_structured_case_config() = StructuredCaseConfig(
    :float64, 4, (false,false,false), NTuple{3,Int}[], Dict{Symbol,Any}(), String[],
)

"""Configured native unstructured/RMHD checkpoint policy; restart names a completion marker."""
struct CheckpointCaseConfig
    enabled::Bool
    directory::String
    interval::Int
    keep::Int
    restart::Union{Nothing,String}
end

default_checkpoint_case_config() = CheckpointCaseConfig(false,"CHK",1000,2,nothing)
_checkpoint_requested(options::CheckpointCaseConfig) = options.enabled || options.restart!==nothing
_checkpoint_defaults(options::CheckpointCaseConfig) =
    (options.enabled,options.directory,options.interval,options.keep,options.restart)==
    (false,"CHK",1000,2,nothing)

include(joinpath(@__DIR__, "..", "modules", "solver_module_types.jl"))
include(joinpath(@__DIR__, "..", "modules", "solver_module_registry.jl"))

struct CaseConfig
    name::String
    initializer::String
    backend::BackendCaseConfig
    mesh::MeshCaseConfig
    physics::PhysicsCaseConfig
    numerics::NumericsCaseConfig
    time::TimeCaseConfig
    parallel::ParallelCaseConfig
    output_directory::String
    write_output::Bool
    environment::Dict{String,String}
    structured::StructuredCaseConfig
    checkpoint::CheckpointCaseConfig
    modules::Vector{Symbol}
    explicit_modules::Bool
end

function CaseConfig(
    name::String, initializer::String, backend::BackendCaseConfig,
    mesh::MeshCaseConfig, physics::PhysicsCaseConfig, numerics::NumericsCaseConfig,
    time::TimeCaseConfig, parallel::ParallelCaseConfig, output_directory::String,
    write_output::Bool, environment::Dict{String,String},
    structured::StructuredCaseConfig, checkpoint::CheckpointCaseConfig,
)
    modules = infer_case_modules(backend, physics, numerics, structured; initializer, environment)
    return CaseConfig(
        name, initializer, backend, mesh, physics, numerics,
        time, parallel, output_directory, write_output, environment,
        structured, checkpoint, modules, false,
    )
end


# Every constructor carries the complete configuration; there are no historical
# positional constructors or script-entry modes.
function _check_case_keys(table, allowed, label)
    table isa AbstractDict || throw(ArgumentError("$label must be a table"))
    unknown=setdiff(Set(String.(keys(table))),Set(allowed))
    isempty(unknown) || throw(ArgumentError(
        "unknown $label keys: $(join(sort!(collect(unknown)), ", "))"))
end

function _validate_case_document_keys(document)
    _check_case_keys(document,("name","initializer","backend","mesh","physics",
        "numerics","time","parallel","output","environment","structured","checkpoint","modules"),"case")
    groups=(
        "backend"=>("mesh_type","device"),
        "mesh"=>("kind","path","cells","lower","upper","boundaries"),
        "physics"=>("equations","gamma","gas_constant","prandtl","wall_temperature","viscous","resistive","resistivity","ct","sutherland_constant","sutherland_temperature"),
        "numerics"=>("order","riemann","cfl","density_floor","pressure_floor"),
        "time"=>("final_time","max_steps","output_interval"),
        "parallel"=>("enabled","partitioner","compute_imbalance","memory_imbalance","max_ghost_ratio","periodic_edge_multiplier","seed","gpu_aware"),
        "output"=>("directory","write"),
        "structured"=>("precision","ghost_width","periodic","rank_layout","parameters","extensions","block_grid"),
        "checkpoint"=>("enabled","directory","interval","keep","restart"),
    )
    for (name,allowed) in groups
        _check_case_keys(get(document,name,Dict()),allowed,name)
    end
    _check_case_keys(get(get(document,"mesh",Dict()),"boundaries",Dict()),
        ("xlo","xhi","ylo","yhi","zlo","zhi"),"mesh.boundaries")
end

function _case_typed_value(value, ::Type{T}, label) where T
    valid = T===Bool ? value isa Bool :
        T<:Integer ? value isa Integer && !(value isa Bool) :
        T<:AbstractFloat ? value isa Real && !(value isa Bool) :
        T===String ? value isa AbstractString : value isa T
    valid || throw(ArgumentError("$label must be $T"))
    try
        return T(value)
    catch
        throw(ArgumentError("$label cannot be represented as $T"))
    end
end

_case_value(table,key,type,default) = _case_typed_value(get(table,key,default),type,key)
_case_symbol(table,key,default) = Symbol(lowercase(_case_value(table,key,String,default)))

function _tuple3(table,key,type,default)
    values=get(table,key,default)
    values isa AbstractVector && length(values)==3 || throw(ArgumentError(
        "$key must contain exactly three values"))
    return Tuple(_case_typed_value(value,type,key) for value in values)
end

function _boundary_tuple(table)
    names=("xlo","xhi","ylo","yhi","zlo","zhi")
    return ntuple(index -> _case_symbol(table,names[index],"zero_gradient"),6)
end

function load_case_config(path::AbstractString)
    isdir(path) || throw(ArgumentError(
        "load_case_config requires a case directory containing case.toml, got: $path"))
    return load_case_directory(path)
end

_mesh_periodic_axes(mesh::MeshCaseConfig) = ntuple(axis ->
    mesh.boundaries[2axis-1] == :periodic && mesh.boundaries[2axis] == :periodic,3)

function _reject_unstructured_options(fields)
    isempty(fields) && return nothing
    labels=join(("structured.$field" for field in fields),", ")
    throw(ArgumentError(
        "$labels " *
        "not supported by backend.mesh_type=unstructured; omit these structured selections. " *
        "The configured unstructured path uses Float64. Use mesh.boundaries for " *
        "physical boundaries and parallel for partitioning."))
end

function _validate_unstructured_document_options(options)
    # Preserve presence before defaults hide whether the user made a request.
    _reject_unstructured_options([field for field in
        ("precision","ghost_width","periodic","rank_layout","block_grid") if haskey(options,field)])
end

function _validate_unstructured_case_options(config::CaseConfig)
    # The shared programmatic type has no presence metadata. These values are
    # compatibility placeholders, not selectable unstructured solver controls.
    options=config.structured
    defaults=default_structured_case_config()
    fields=String[]
    options.precision==defaults.precision || push!(fields,"precision")
    options.ghost_width==defaults.ghost_width || push!(fields,"ghost_width")
    options.periodic in (defaults.periodic,_mesh_periodic_axes(config.mesh)) ||
        push!(fields,"periodic")
    isempty(options.rank_layout) || push!(fields,"rank_layout")
    options.block_grid==defaults.block_grid || push!(fields,"block_grid")
    isempty(options.parameters) || push!(fields,"parameters")
    isempty(options.extensions) || push!(fields,"extensions")
    return _reject_unstructured_options(fields)
end

function case_config_from_document(document::AbstractDict; default_name="case")
    _validate_case_document_keys(document)
    backend=get(document,"backend",Dict())
    mesh=get(document,"mesh",Dict())
    physics=get(document,"physics",Dict())
    numerics=get(document,"numerics",Dict())
    time=get(document,"time",Dict())
    parallel=get(document,"parallel",Dict())
    output=get(document,"output",Dict())
    boundaries=get(mesh,"boundaries",Dict())
    backend_config=BackendCaseConfig(
        _case_symbol(backend,"mesh_type","unstructured"),_case_symbol(backend,"device","auto"))
    haskey(document,"checkpoint") && backend_config.mesh_type!=:unstructured &&
        get(get(document,"physics",Dict()),"equations","compressible")!="RMHD" &&
        throw(ArgumentError("checkpoint table supports native unstructured or configured structured RMHD cases only"))
    checkpoint=get(document,"checkpoint",Dict())
    checkpoint_config=CheckpointCaseConfig(
        _case_value(checkpoint,"enabled",Bool,false),_case_value(checkpoint,"directory",String,"CHK"),
        _case_value(checkpoint,"interval",Int,1000),_case_value(checkpoint,"keep",Int,2),
        haskey(checkpoint,"restart") ? _case_value(checkpoint,"restart",String,"") : nothing)
    structured_backend=backend_config.mesh_type==:structured
    backend_config.mesh_type==:unstructured &&
        _validate_unstructured_document_options(get(document,"structured",Dict()))
    mesh_config=MeshCaseConfig(
        _case_symbol(mesh,"kind","cartesian"),
        haskey(mesh,"path") ? _case_value(mesh,"path",String,"") : nothing,
        _tuple3(mesh,"cells",Int,[1,1,1]),
        _tuple3(mesh,"lower",Float64,[0.0,0.0,0.0]),
        _tuple3(mesh,"upper",Float64,[1.0,1.0,1.0]),_boundary_tuple(boundaries))
    physics_config=PhysicsCaseConfig(
        Symbol(_case_value(physics,"equations",String,"compressible")),
        _case_value(physics,"gamma",Float64,1.4),_case_value(physics,"gas_constant",Float64,1.0),
        _case_value(physics,"prandtl",Float64,0.72),_case_value(physics,"wall_temperature",Float64,0.0),
        _case_value(physics,"viscous",Bool,false),_case_value(physics,"resistive",Bool,false),
        _case_value(physics,"resistivity",Float64,0.0),_case_value(physics,"ct",Bool,false),
        haskey(physics,"sutherland_constant") ? _case_value(physics,"sutherland_constant",Float64,0.0) : nothing,
        haskey(physics,"sutherland_temperature") ? _case_value(physics,"sutherland_temperature",Float64,0.0) : nothing)
    relativistic=physics_config.equations==:RMHD
    numerics_config=NumericsCaseConfig(
        _case_value(numerics,"order",Int,relativistic ? 1 : structured_backend ? 7 : 2),
        _case_symbol(numerics,"riemann",relativistic ? "hll" : structured_backend && physics_config.equations==:compressible ? "hllc" : "rusanov"),
        _case_value(numerics,"cfl",Float64,0.3),
        _case_value(numerics,"density_floor",Float64,0.0),
        _case_value(numerics,"pressure_floor",Float64,0.0))
    time_config=TimeCaseConfig(
        _case_value(time,"final_time",Float64,0.1),_case_value(time,"max_steps",Int,10000),
        _case_value(time,"output_interval",Int,100))
    parallel_config=ParallelCaseConfig(
        _case_value(parallel,"enabled",Bool,false),
        _case_symbol(parallel,"partitioner",structured_backend ? "auto" : "metis"),
        _case_value(parallel,"compute_imbalance",Float64,1.05),
        _case_value(parallel,"memory_imbalance",Float64,1.05),
        _case_value(parallel,"max_ghost_ratio",Float64,0.5),
        _case_value(parallel,"periodic_edge_multiplier",Int,16),
        _case_value(parallel,"seed",Int,17),_case_value(parallel,"gpu_aware",Bool,false))
    environment_document=get(document,"environment",Dict())
    environment_document isa AbstractDict || throw(ArgumentError("environment must be a table"))
    environment=Dict(_case_typed_value(key,String,"environment key")=>
        _case_typed_value(value,String,"environment.$key") for (key,value) in environment_document)
    structured=get(document,"structured",Dict())
    parameter_document=get(structured,"parameters",Dict())
    parameter_document isa AbstractDict || throw(ArgumentError("structured.parameters must be a table"))
    parameters=Dict{Symbol,Any}(Symbol(_case_typed_value(k,String,"parameter name"))=>_copy_case_config_data(v) for (k,v) in parameter_document)
    rank_document=get(structured,"rank_layout",[])
    rank_document isa AbstractVector || throw(ArgumentError("structured.rank_layout must be an array of triples"))
    rank_layout=NTuple{3,Int}[_tuple3(Dict("rank_layout"=>layout),"rank_layout",Int,[]) for layout in rank_document]
    extensions=get(structured,"extensions",String[])
    extensions isa AbstractVector || throw(ArgumentError("structured.extensions must be an array of paths"))
    periodic_default=collect(_mesh_periodic_axes(mesh_config))
    structured_config=StructuredCaseConfig(
        _case_symbol(structured,"precision","float64"),_case_value(structured,"ghost_width",Int,4),
        _tuple3(structured,"periodic",Bool,periodic_default),rank_layout,parameters,
        [_case_typed_value(path,String,"structured.extensions") for path in extensions],
        _tuple3(structured,"block_grid",Int,[1,1,1]))
    case_name=_case_value(document,"name",String,default_name)
    case_initializer=_case_value(document,"initializer",String,"Sod")
    modules_table=get(document,"modules",nothing)
    modules_table===nothing || modules_table isa AbstractDict || throw(ArgumentError("modules must be a table"))
    mesh_for_check=backend_config.mesh_type in (:structured,:unstructured) ? backend_config.mesh_type : nothing
    device_for_check=backend_config.device in (:auto,:cpu,:cuda,:rocm) ? backend_config.device : nothing
    inferred_modules=infer_case_modules(backend_config,physics_config,numerics_config,structured_config;initializer=case_initializer,environment=environment)
    if modules_table===nothing
        modules=validate_module_graph(inferred_modules;mesh_type=mesh_for_check,device=device_for_check)
        explicit_modules=false
    else
        parsed_modules=parse_modules_table(modules_table)
        modules=validate_module_graph(parsed_modules;mesh_type=mesh_for_check,device=device_for_check)
        explicit_modules=true
    end
    return CaseConfig(
        case_name,case_initializer,
        backend_config,mesh_config,physics_config,numerics_config,time_config,parallel_config,
        _case_value(output,"directory",String,"PLT"),_case_value(output,"write",Bool,true),
        environment,structured_config,checkpoint_config,modules,explicit_modules)
end

function _validate_generated_structured_boundaries(config::CaseConfig)
    if config.physics.equations == :RMHD
        for boundary in config.mesh.boundaries
            boundary in (:periodic, :outflow, :reflecting, :conducting_wall, :inflow) || throw(ArgumentError(
                "boundary $boundary requires explicit boundary parameters or connectivity; " *
                "use an HDF5 mesh directory with block_connectivity.h5",
            ))
        end
        return nothing
    end
    supported = (
        BC_ISOTHERMAL_WALL, BC_PERIODIC, BC_SUPERSONIC_OUTFLOW, BC_SYMMETRY,
        BC_ADIABATIC_WALL, BC_ZERO_GRADIENT, BC_SLIP_WALL, BC_MHD_WALL,
        BC_MHD_OUTFLOW, BC_MHD_INSULATING_WALL,
    )
    for boundary in config.mesh.boundaries
        boundary_id = boundary == :no_slip_wall ? BC_ISOTHERMAL_WALL :
            get(BC_NAME_MAP, String(boundary), Int32(-1))
        boundary_id in supported || throw(ArgumentError(
            "boundary $boundary requires explicit boundary parameters or connectivity; " *
            "use an HDF5 mesh directory with block_connectivity.h5",
        ))
    end
    return nothing
end

const _UNSTRUCTURED_ALLOWED_INITIALIZERS = ("Sod", "TGV", "BrioWu")

const _MHD_ONLY_INITIALIZERS = (
    "BrioWu", "OrszagTang", "OrszagTang3D", "MagneticDecay", "Hartmann",
    "MetricCTUniform", "MetricCTAlfven", "MHDdecay", "MHDHIT", "ResistiveCTDecay",
)

const _RMHD_1D_INITIALIZERS = (
    "RMHDUniform", "RMHDAlfven", "RMHDContact", "RMHDRiemann", "RMHDCustom",
)

const _RMHD_ALLOWED_INITIALIZERS = (
    _RMHD_1D_INITIALIZERS..., "RMHDPlanarAlfven", "RMHDVolumeAlfven",
    "RMHDBlast", "RMHDRotor", "RMHDOrszagTang",
)

const _STRUCTURED_ALLOWED_INITIALIZERS = (
    "Sod", "TGV", "BrioWu", "HIT", "ObliqueShock", "FlatPlate", "PipeFlow",
    "MagneticNozzle", "Mishra2025MagneticNozzle", "MagneticNozzleSheth",
    "MetricCTUniform", "MetricCTAlfven", "OrszagTang",
    "MagneticDecay", "Hartmann", "Custom", "MHDdecay", "MHDHIT",
    "UniformDimensional", "OrszagTang3D", "ResistiveCTDecay",
)

const _STRUCTURED_HYDRO_RIEMANN = (:hllc, :sw, :vl, :roe, :kep)
const _STRUCTURED_MHD_RIEMANN = (:rusanov, :hlld, :hlle, :kep)
const _UNSTRUCTURED_HYDRO_RIEMANN = (:rusanov, :hllc)
const _UNSTRUCTURED_MHD_RIEMANN = (:rusanov,)
const _RMHD_RIEMANN = (:hll, :hlld)

function validate_case_config(config::CaseConfig)
    config.backend.mesh_type in (:structured,:unstructured) ||
        throw(ArgumentError("mesh_type must be structured or unstructured"))
    config.backend.device in (:auto,:cpu,:cuda,:rocm) || throw(ArgumentError(
        "device must be auto, cpu, cuda, or rocm"))
    _validate_case_checkpoint(config)
    isempty(strip(config.name)) && throw(ArgumentError("case name must not be empty"))
    isempty(strip(config.initializer)) && throw(ArgumentError(
        "initializer must not be empty"))
    config.physics.equations==:GRMHD && throw(ArgumentError(
        "GRMHD is not implemented; RMHD currently supports flat spacetime only"))
    config.physics.equations in (:compressible,:MHD,:RMHD) ||
        throw(ArgumentError("equations must be compressible, MHD or RMHD"))
    relativistic=config.physics.equations==:RMHD
    structured=config.backend.mesh_type==:structured
    structured || _validate_unstructured_case_options(config)
    relativistic || config.structured.block_grid==(1,1,1) ||
        throw(ArgumentError("structured.block_grid is a configured Cartesian RMHD option"))
    mesh_kinds=structured ? (:cartesian,:hdf5) : (:cartesian,:openfoam)
    config.mesh.kind in mesh_kinds || throw(ArgumentError(
        "$(config.backend.mesh_type) mesh.kind must be one of $mesh_kinds"))
    if config.mesh.kind == :cartesian
        all(>(0),config.mesh.cells) || throw(ArgumentError(
            "cartesian mesh cell counts must be positive"))
        all(isfinite,config.mesh.lower) && all(isfinite,config.mesh.upper) ||
            throw(ArgumentError("cartesian mesh bounds must be finite"))
        all(config.mesh.upper[index] > config.mesh.lower[index] for index in 1:3) ||
            throw(ArgumentError(
                "cartesian mesh upper bounds must exceed lower bounds"))
        valid_boundaries=if structured
            (Tuple(Symbol.(keys(BC_NAME_MAP)))..., :no_slip_wall)
        elseif config.physics.equations == :MHD
            (:zero_gradient, :periodic, :supersonic_outflow)
        else
            (
                :zero_gradient,:periodic,:slip_wall,:no_slip_wall,
                :symmetry,:supersonic_outflow,
            )
        end
        all(boundary in valid_boundaries for boundary in config.mesh.boundaries) ||
            throw(ArgumentError(
                "unsupported cartesian boundary name; supported names are " *
                join(valid_boundaries, ", ")))
        structured && !relativistic && _validate_generated_structured_boundaries(config)
        for axis in 1:3
            low_periodic=config.mesh.boundaries[2axis-1] == :periodic
            high_periodic=config.mesh.boundaries[2axis] == :periodic
            low_periodic == high_periodic || throw(ArgumentError(
                "periodic boundaries must be paired on axis $axis"))
        end
    else
        config.mesh.path !== nothing && !isempty(strip(config.mesh.path)) ||
            throw(ArgumentError("file mesh requires a non-empty mesh.path"))
        if structured && !relativistic && config.mesh.kind == :hdf5 &&
           endswith(lowercase(strip(config.mesh.path)), ".h5")
            _validate_generated_structured_boundaries(config)
            for axis in 1:3
                low_periodic=config.mesh.boundaries[2axis-1] == :periodic
                high_periodic=config.mesh.boundaries[2axis] == :periodic
                low_periodic == high_periodic || throw(ArgumentError(
                    "periodic boundaries must be paired on axis $axis"))
            end
        end
    end
    isfinite(config.physics.gamma) && (config.physics.gamma > 1 ||
        (structured && config.physics.equations==:MHD && config.physics.gamma==1)) ||
        throw(ArgumentError("gamma must be finite and greater than 1"))
    isfinite(config.physics.gas_constant) && config.physics.gas_constant > 0 ||
        throw(ArgumentError("gas_constant must be finite and positive"))
    isfinite(config.physics.prandtl) && config.physics.prandtl > 0 ||
        throw(ArgumentError("prandtl must be finite and positive"))
    coefficient,temperature=config.physics.sutherland_constant,config.physics.sutherland_temperature
    (coefficient===nothing)==(temperature===nothing) || throw(ArgumentError(
        "physics.sutherland_constant and physics.sutherland_temperature must be supplied together"))
    if coefficient!==nothing
        !structured && !relativistic || throw(ArgumentError(
            "physics.sutherland_constant/temperature apply to classical unstructured cases; structured cases retain structured.parameters.C_s/T_s"))
        isfinite(coefficient) && coefficient>=0 || throw(ArgumentError(
            "physics.sutherland_constant must be finite and non-negative"))
        isfinite(temperature) && temperature>=0 || throw(ArgumentError(
            "physics.sutherland_temperature must be finite and non-negative"))
    end
    !structured && config.physics.viscous && coefficient===nothing && throw(ArgumentError(
        "unstructured viscous physics requires explicit physics.sutherland_constant and physics.sutherland_temperature; no viscosity model is selected implicitly"))
    isfinite(config.physics.wall_temperature) &&
        config.physics.wall_temperature >= 0 || throw(ArgumentError(
            "wall_temperature must be finite and non-negative"))
    :no_slip_wall in config.mesh.boundaries &&
        config.physics.wall_temperature <= 0 && throw(ArgumentError(
            "no_slip_wall boundaries require wall_temperature > 0"))
    config.physics.ct && !(config.physics.equations in (:MHD,:RMHD)) && throw(ArgumentError(
        "constrained transport requires a supported magnetofluid equation system"))
    config.physics.resistive && config.physics.equations != :MHD &&
        throw(ArgumentError("resistive physics requires equations=MHD"))
    config.numerics.order in (relativistic ? RMHD_SUPPORTED_ORDERS : structured ? (7,) : (1,2)) ||
        throw(ArgumentError("unsupported reconstruction order for $(config.backend.mesh_type)"))
    config.parallel.partitioner in (structured ? (:auto,:manual) : (:metis,)) ||
        throw(ArgumentError("unsupported partitioner for $(config.backend.mesh_type)"))
    isfinite(config.parallel.compute_imbalance) &&
        config.parallel.compute_imbalance >= 1 || throw(ArgumentError(
            "parallel.compute_imbalance must be finite and at least 1"))
    isfinite(config.parallel.memory_imbalance) &&
        config.parallel.memory_imbalance >= 1 || throw(ArgumentError(
            "parallel.memory_imbalance must be finite and at least 1"))
    isfinite(config.parallel.max_ghost_ratio) &&
        config.parallel.max_ghost_ratio > 0 || throw(ArgumentError(
            "parallel.max_ghost_ratio must be finite and positive"))
    config.parallel.periodic_edge_multiplier >= 1 || throw(ArgumentError(
        "parallel.periodic_edge_multiplier must be at least 1"))
    config.parallel.seed >= 0 || throw(ArgumentError(
        "parallel.seed must be non-negative"))
    allowed_initializers = relativistic ? _RMHD_ALLOWED_INITIALIZERS :
        structured ? _STRUCTURED_ALLOWED_INITIALIZERS : _UNSTRUCTURED_ALLOWED_INITIALIZERS
    config.initializer in allowed_initializers || throw(ArgumentError(
        "unsupported initializer $(config.initializer) for $(config.backend.mesh_type)"))
    mhd_initializers = _MHD_ONLY_INITIALIZERS
    config.initializer in mhd_initializers && config.physics.equations != :MHD &&
        throw(ArgumentError("$(config.initializer) initialization requires equations=MHD"))
    valid_riemann = relativistic ? _RMHD_RIEMANN : structured ?
        (config.physics.equations==:MHD ? _STRUCTURED_MHD_RIEMANN : _STRUCTURED_HYDRO_RIEMANN) :
        (config.physics.equations==:MHD ? _UNSTRUCTURED_MHD_RIEMANN : _UNSTRUCTURED_HYDRO_RIEMANN)
    config.numerics.riemann in valid_riemann || throw(ArgumentError(
        "$(config.physics.equations) on $(config.backend.mesh_type) supports " *
        "Riemann solvers $(join(valid_riemann, ", "))"))
    isfinite(config.numerics.density_floor) && config.numerics.density_floor>=0 ||
        throw(ArgumentError("density_floor must be finite and nonnegative"))
    isfinite(config.numerics.pressure_floor) && config.numerics.pressure_floor>=0 ||
        throw(ArgumentError("pressure_floor must be finite and nonnegative"))
    isfinite(config.time.final_time) && config.time.final_time >= 0 ||
        throw(ArgumentError("final_time must be finite and non-negative"))
    config.time.max_steps > 0 || throw(ArgumentError("max_steps must be positive"))
    config.time.output_interval > 0 || throw(ArgumentError(
        "output_interval must be positive"))
    isfinite(config.numerics.cfl) && config.numerics.cfl > 0 ||
        throw(ArgumentError("cfl must be finite and positive"))
    isfinite(config.physics.resistivity) && config.physics.resistivity >= 0 ||
        throw(ArgumentError("resistivity must be finite and non-negative"))
    config.physics.resistive && config.physics.resistivity <= 0 &&
        throw(ArgumentError("resistive cases require resistivity > 0"))
    config.write_output && isempty(strip(config.output_directory)) &&
        throw(ArgumentError("output.directory must not be empty when output is enabled"))
    if relativistic
        validate_rmhd_case_options(config)
    elseif structured
        validate_structured_case_options(config)
    end
    validate_case_modules(config)
    return config
end

function _validate_case_checkpoint(config::CaseConfig)
    options=config.checkpoint
    options.interval>0 || throw(ArgumentError("checkpoint.interval must be positive"))
    options.keep>=0 || throw(ArgumentError("checkpoint.keep must be nonnegative (0 keeps all groups)"))
    isempty(strip(options.directory)) && throw(ArgumentError("checkpoint.directory must not be empty"))
    if config.backend.mesh_type!=:unstructured && config.physics.equations!=:RMHD
        _checkpoint_defaults(options) || throw(ArgumentError(
            "checkpoint table supports native unstructured or configured structured RMHD cases only"))
    elseif _checkpoint_requested(options)
        if config.backend.mesh_type==:unstructured
            config.backend.device in (:cpu,:cuda,:rocm) || throw(ArgumentError(
                "unstructured checkpoint/restart requires explicit backend.device=cpu, cuda or rocm; parallel restore requires the same partition/rank space"))
        else
            config.backend.device in (:cpu,:cuda,:rocm) || throw(ArgumentError(
                "RMHD checkpoint/restart requires explicit backend.device=cpu, cuda or rocm"))
        end
        config.physics.equations==:RMHD &&
            (config.parallel.enabled || config.mesh.cells[2] > 1 || config.mesh.cells[3] > 1 || config.backend.device === :rocm) &&
            config.structured.precision!=:float64 &&
            throw(ArgumentError("multidimensional, ROCm or distributed RMHD checkpoint/restart currently requires structured.precision=float64"))
    end
    if options.restart!==nothing
        isempty(strip(options.restart)) && throw(ArgumentError("checkpoint.restart must name a completion marker"))
        occursin(r"^chk-\d+-complete\.h5$",basename(options.restart)) || throw(ArgumentError(
            "checkpoint.restart must name chk-<step>-complete.h5; unmarked legacy input is unsupported"))
    end
    return nothing
end

_case_document_value(value::Symbol)=String(value)
_case_document_value(value::Tuple)=[_case_document_value(v) for v in value]
_case_document_value(value::AbstractVector)=[_case_document_value(v) for v in value]
_case_document_value(value)=value

function case_config_document(config::CaseConfig)
    # Do not let serialization erase a rejected programmatic request before
    # validation. Keep this check narrow; unrelated validation remains explicit.
    config.backend.mesh_type==:unstructured && _validate_unstructured_case_options(config)
    _validate_case_checkpoint(config)
    backend=Dict{String,Any}(
        "mesh_type"=>String(config.backend.mesh_type),
        "device"=>String(config.backend.device),
    )
    document=Dict{String,Any}(
        "name"=>config.name,
        "initializer"=>config.initializer,
        "backend"=>backend,
        "environment"=>copy(config.environment),
    )
    mesh_document=Dict{String,Any}(
        "kind"=>String(config.mesh.kind),
        "cells"=>collect(config.mesh.cells),"lower"=>collect(config.mesh.lower),
        "upper"=>collect(config.mesh.upper),
        "boundaries"=>Dict{String,Any}(zip(
            ("xlo","xhi","ylo","yhi","zlo","zhi"),
            String.(config.mesh.boundaries))),
    )
    config.mesh.path === nothing || (mesh_document["path"]=config.mesh.path)
    document["mesh"]=mesh_document
    document["physics"]=Dict{String,Any}(
        "equations"=>String(config.physics.equations),"gamma"=>config.physics.gamma,
        "gas_constant"=>config.physics.gas_constant,"prandtl"=>config.physics.prandtl,
        "wall_temperature"=>config.physics.wall_temperature,
        "viscous"=>config.physics.viscous,"resistive"=>config.physics.resistive,
        "resistivity"=>config.physics.resistivity,"ct"=>config.physics.ct,
    )
    config.physics.sutherland_constant===nothing ||
        (document["physics"]["sutherland_constant"]=config.physics.sutherland_constant)
    config.physics.sutherland_temperature===nothing ||
        (document["physics"]["sutherland_temperature"]=config.physics.sutherland_temperature)
    document["numerics"]=Dict{String,Any}(
        "order"=>config.numerics.order,"riemann"=>String(config.numerics.riemann),
        "cfl"=>config.numerics.cfl,
        "density_floor"=>config.numerics.density_floor,
        "pressure_floor"=>config.numerics.pressure_floor,
    )
    document["time"]=Dict{String,Any}(
        "final_time"=>config.time.final_time,"max_steps"=>config.time.max_steps,
        "output_interval"=>config.time.output_interval,
    )
    document["parallel"]=Dict{String,Any}(
        "enabled"=>config.parallel.enabled,
        "partitioner"=>String(config.parallel.partitioner),
        "compute_imbalance"=>config.parallel.compute_imbalance,
        "memory_imbalance"=>config.parallel.memory_imbalance,
        "max_ghost_ratio"=>config.parallel.max_ghost_ratio,
        "periodic_edge_multiplier"=>config.parallel.periodic_edge_multiplier,
        "seed"=>config.parallel.seed,
        "gpu_aware"=>config.parallel.gpu_aware,
    )
    document["output"]=Dict{String,Any}(
        "directory"=>config.output_directory,"write"=>config.write_output,
    )
    if !_checkpoint_defaults(config.checkpoint)
        options=config.checkpoint
        document["checkpoint"]=Dict{String,Any}("enabled"=>options.enabled,
            "directory"=>options.directory,"interval"=>options.interval,"keep"=>options.keep)
        options.restart===nothing || (document["checkpoint"]["restart"]=options.restart)
    end
    if config.backend.mesh_type==:structured
        options=config.structured
        document["structured"]=Dict{String,Any}(
            "precision"=>String(options.precision),"ghost_width"=>options.ghost_width,
            "periodic"=>collect(options.periodic),
            "rank_layout"=>[collect(v) for v in options.rank_layout],
            "parameters"=>Dict{String,Any}(String(k)=>_case_document_value(v) for (k,v) in options.parameters),
            "extensions"=>copy(options.extensions),
        )
        options.block_grid==(1,1,1) || (document["structured"]["block_grid"]=collect(options.block_grid))
    end
    if config.explicit_modules
        document["modules"]=Dict{String,Any}("enabled"=>String.(config.modules))
    end
    return document
end

function write_effective_case_config(path::AbstractString,config::CaseConfig;
        parameters=nothing,device=config.backend.device,environment=config.environment)
    document=case_config_document(config)
    document["backend"]["device"]=String(device)
    document["environment"]=copy(environment)
    if config.backend.mesh_type==:structured
        values=parameters===nothing ? structured_parameter_values(config) : parameters
        document["structured"]["parameters"]=Dict(String(k)=>_case_document_value(v) for (k,v) in values)
    end
    mkpath(dirname(path))
    open(path,"w") do output
        TOML.print(output,document;sorted=true)
    end
    return path
end

include(joinpath(@__DIR__, "classic_algorithm_validation.jl"))
include(joinpath(@__DIR__, "structured_case_options.jl"))
include(joinpath(@__DIR__, "rmhd_case_options.jl"))
include(joinpath(@__DIR__, "case_config_snapshot.jl"))
include(joinpath(@__DIR__, "..", "modules", "module_control_files.jl"))
include(joinpath(@__DIR__, "..", "modules", "desktop_contract.jl"))
