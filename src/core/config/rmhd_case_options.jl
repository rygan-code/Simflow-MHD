"""A named RMHD method selection, separate from classical AlgorithmPlan/units.
This metadata describes consumers; it does not confer numerical qualification.
"""
struct RMHDAlgorithmPlan
    name::Symbol
    spatial_order::Int
    reconstruction::Symbol
    riemann::Symbol
    time_integrator::Symbol
    supports_extensions::Bool
    supports_field_output::Bool
    checkpoint_id::String
    initial_projection::Symbol
end

const RMHD_1D_CPU_METHODS=(
    RMHDAlgorithmPlan(:rmhd_first_hll_ssprk3_ct,1,:first_order,:hll,:ssprk3,false,false,
        "configured_rmhd_periodic_hll_ssprk3_ct",:legacy_point),
    RMHDAlgorithmPlan(:rmhd_muscl_mc_hll_ssprk3_ct,2,:muscl_mc,:hll,:ssprk3,true,true,
        "configured_rmhd_muscl_mc_hll_ssprk3_ct",:cell_face_average),
)

const RMHD_2D_CPU_METHOD = RMHDAlgorithmPlan(:rmhd_planar_muscl_mc_hll_uct_ssprk3,
    2,:muscl_mc,:hll,:ssprk3,true,true,"configured_rmhd_planar_muscl_mc_hll_uct_ssprk3",
    :cell_face_average)

const RMHD_3D_CPU_METHOD = RMHDAlgorithmPlan(:rmhd_volume_muscl_mc_hll_uct_ssprk3,
    2,:muscl_mc,:hll,:ssprk3,true,true,"configured_rmhd_volume_muscl_mc_hll_uct_ssprk3",
    :cell_face_average)

const RMHD_1D_WENO5Z_METHOD = RMHDAlgorithmPlan(:rmhd_weno5z_hll_ssprk3_ct,
    5,:weno5z,:hll,:ssprk3,true,true,"configured_rmhd_weno5z_hll_ssprk3_ct",
    :cell_face_average)

const RMHD_2D_WENO5Z_METHOD = RMHDAlgorithmPlan(:rmhd_planar_weno5z_hll_uct_ssprk3,
    5,:weno5z,:hll,:ssprk3,true,true,"configured_rmhd_planar_weno5z_hll_uct_ssprk3",
    :cell_face_average)

const RMHD_3D_WENO5Z_METHOD = RMHDAlgorithmPlan(:rmhd_volume_weno5z_hll_uct_ssprk3,
    5,:weno5z,:hll,:ssprk3,true,true,"configured_rmhd_volume_weno5z_hll_uct_ssprk3",
    :cell_face_average)

const RMHD_CURV_MUSCL2_METHOD = RMHDAlgorithmPlan(:rmhd_curvilinear_muscl_mc_hll_sg07_ssprk3,
    2,:muscl_mc,:hll,:ssprk3,true,false,"configured_rmhd_curvilinear_muscl_mc_hll_sg07_ssprk3",
    :cell_face_average)

const RMHD_CURV_WENO5Z_METHOD = RMHDAlgorithmPlan(:rmhd_curvilinear_weno5z_hll_sg07_ssprk3,
    5,:weno5z,:hll,:ssprk3,true,false,"configured_rmhd_curvilinear_weno5z_hll_sg07_ssprk3",
    :cell_face_average)

const RMHD_SUPPORTED_ORDERS = (1, 2, 5)

_rmhd_dimension(cells::NTuple{3,Int}) = cells[3]>1 ? 3 : cells[2]>1 ? 2 : 1
_rmhd_dimension(config) = _rmhd_dimension(config.mesh.cells)
_rmhd_is_planar(config) = _rmhd_dimension(config)==2

"""Require the selected native MPI query; host staging never calls this gate."""
function require_rmhd_native_device_transport!(backend::Symbol,mpi;environment=ENV)
    backend in (:cuda,:rocm) || throw(ArgumentError("RMHD device transport requires CUDA or ROCm"))
    query=backend===:cuda ? :has_cuda : :has_rocm
    override=backend===:cuda ? "JULIA_MPI_HAS_CUDA" : "JULIA_MPI_HAS_ROCM"
    !haskey(ENV,override) && !haskey(environment,override) && isdefined(mpi,query) ||
        throw(ArgumentError("RMHD device transport requires an unoverridden native MPI $backend capability query"))
    _runtime_binding(mpi,query)() === true ||
        throw(ArgumentError("RMHD device transport requires native MPI $backend capability"))
    return nothing
end

function _rmhd_block_cells(cells,blocks,coordinate)
    return ntuple(3) do d
        lo,hi=_nonuniform_extent(coordinate[d]-1,blocks[d],cells[d])
        hi-lo+1
    end
end

function _rmhd_plan_with_riemann(plan::RMHDAlgorithmPlan,riemann::Symbol)
    riemann===:hll && return plan
    name=Symbol(replace(String(plan.name),"_hll_" => "_hlld_"))
    checkpoint_id=replace(plan.checkpoint_id,"_hll_" => "_hlld_")
    return RMHDAlgorithmPlan(name,plan.spatial_order,plan.reconstruction,riemann,
        plan.time_integrator,plan.supports_extensions,plan.supports_field_output,
        checkpoint_id,plan.initial_projection)
end

function rmhd_algorithm_plan(config::CaseConfig)
    config.physics.equations===:RMHD || throw(ArgumentError("RMHD method selection requires equations=RMHD"))
    riemann=config.numerics.riemann
    if config.mesh.kind===:hdf5
        config.numerics.order==2 && return _rmhd_plan_with_riemann(RMHD_CURV_MUSCL2_METHOD,riemann)
        config.numerics.order==5 && return _rmhd_plan_with_riemann(RMHD_CURV_WENO5Z_METHOD,riemann)
        throw(ArgumentError("curvilinear/multi-block HDF5 RMHD requires explicit numerics.order=2 or 5"))
    end
    if _rmhd_dimension(config)==3
        config.numerics.order==2 && return _rmhd_plan_with_riemann(RMHD_3D_CPU_METHOD,riemann)
        config.numerics.order==5 && return _rmhd_plan_with_riemann(RMHD_3D_WENO5Z_METHOD,riemann)
        throw(ArgumentError("volume RMHD requires explicit numerics.order=2 or 5"))
    end
    if _rmhd_is_planar(config)
        config.numerics.order==2 && return _rmhd_plan_with_riemann(RMHD_2D_CPU_METHOD,riemann)
        config.numerics.order==5 && return _rmhd_plan_with_riemann(RMHD_2D_WENO5Z_METHOD,riemann)
        throw(ArgumentError("planar RMHD requires explicit numerics.order=2 or 5"))
    end
    for method in (RMHD_1D_CPU_METHODS..., RMHD_1D_WENO5Z_METHOD)
        config.numerics.order==method.spatial_order && return _rmhd_plan_with_riemann(method,riemann)
    end
    throw(ArgumentError("RMHD supports only named first-order, MUSCL-MC second-order, or WENO5-Z fifth-order HLL/HLLD SSP-RK3 methods"))
end

function rmhd_algorithm_plan_document(config::CaseConfig)
    method=rmhd_algorithm_plan(config)
    if config.mesh.kind===:hdf5
        return Dict{String,Any}("schema_version"=>1,"name"=>String(method.name),
            "checkpoint_id"=>method.checkpoint_id,"spatial_order"=>method.spatial_order,
            "reconstruction"=>String(method.reconstruction),"riemann"=>String(method.riemann),
            "time_integrator"=>String(method.time_integrator),"light_speed"=>1,
            "equations"=>"ideal_gamma_law_RMHD","spacetime"=>"MinkowskiCurvilinear",
            "cell_authority"=>["D","Sx","Sy","Sz","tau"],"magnetic_authority"=>"area_integrated_CT_Phi",
            "initial_projection"=>String(method.initial_projection),
            "case_initializer"=>config.initializer,
            "boundary"=>config.parallel.enabled ? "curvilinear_multiblock_$(config.backend.device)_mpi" :
                "curvilinear_multiblock_$(config.backend.device)_WORLD1",
            "qualification"=>"selection_only; read named actual evidence separately")
    end
    bprefix=all(==(:periodic),config.mesh.boundaries) ? "periodic" : "physical"
    return Dict{String,Any}("schema_version"=>1,"name"=>String(method.name),
        "checkpoint_id"=>method.checkpoint_id,"spatial_order"=>method.spatial_order,
        "reconstruction"=>String(method.reconstruction),"riemann"=>String(method.riemann),
        "time_integrator"=>String(method.time_integrator),"light_speed"=>1,
        "equations"=>"ideal_gamma_law_RMHD","spacetime"=>"MinkowskiCartesian",
        "cell_authority"=>["D","Sx","Sy","Sz","tau"],"magnetic_authority"=>"area_integrated_CT_Phi",
        "initial_projection"=>config.initializer=="RMHDCustom" ? "registered_primitive_point" : String(method.initial_projection),
        "case_initializer"=>config.initializer,
        "boundary"=>config.parallel.enabled ? "$(bprefix)_$(_rmhd_dimension(config))d_$(config.backend.device)_cartesian_mpi" :
            "$(bprefix)_$(_rmhd_dimension(config))d_$(config.backend.device)_WORLD1",
        "qualification"=>"selection_only; read named actual evidence separately")
end

const _RMHD_ALLOWED_BOUNDARIES = (:periodic,:outflow,:reflecting,:conducting_wall,:inflow)
const _RMHD_BOUNDARY_FACE_NAMES = (:xlo,:xhi,:ylo,:yhi,:zlo,:zhi)
const _RMHD_INFLOW_KEYS = (
    :rmhd_inflow_state,
    :rmhd_inflow_xlo,
    :rmhd_inflow_xhi,
    :rmhd_inflow_ylo,
    :rmhd_inflow_yhi,
    :rmhd_inflow_zlo,
    :rmhd_inflow_zhi,
)

function rmhd_case_parameter_values(config::CaseConfig)
    dimension=_rmhd_dimension(config)
    init=config.initializer
    rho_default = init=="RMHDOrszagTang" ? 25/(36pi) : 1.0
    p_default = init=="RMHDOrszagTang" ? 5/(12pi) : init=="RMHDBlast" ? 0.1 : 1.0
    bx_default = init=="RMHDOrszagTang" ? inv(sqrt(4pi)) : 1.0
    defaults=Dict{Symbol,Any}(:rmhd_density=>rho_default,:rmhd_pressure=>p_default,
        :rmhd_bx=>bx_default,:rmhd_wave_amplitude=>init in ("RMHDAlfven","RMHDPlanarAlfven","RMHDVolumeAlfven") ? 0.5 : 0.0)
    if init=="RMHDPlanarAlfven"
        defaults[:rmhd_planar_modes]=[1,1]
    elseif init=="RMHDVolumeAlfven"
        defaults[:rmhd_volume_modes]=[1,1,1]
    elseif init=="RMHDBlast"
        spans=[config.mesh.upper[d]-config.mesh.lower[d] for d in 1:dimension]
        defaults[:rmhd_blast_radius]=0.15*minimum(spans)
        defaults[:rmhd_blast_pressure]=10.0
        defaults[:rmhd_blast_density]=1.0
    elseif init=="RMHDRotor"
        spans=[config.mesh.upper[d]-config.mesh.lower[d] for d in 1:min(dimension,2)]
        defaults[:rmhd_rotor_radius]=0.15*minimum(spans)
        defaults[:rmhd_rotor_v0]=0.85
        defaults[:rmhd_rotor_density]=10.0
    elseif init=="RMHDOrszagTang"
        defaults[:rmhd_orszag_v0]=0.5
    end
    return merge(defaults,config.structured.parameters)
end

const _RMHD_SCALAR_PARAMETER_KEYS = (
    :rmhd_density,
    :rmhd_pressure,
    :rmhd_bx,
    :rmhd_wave_amplitude,
    :rmhd_contact_speed,
    :rmhd_contact_amplitude,
    :rmhd_blast_radius,
    :rmhd_blast_pressure,
    :rmhd_blast_density,
    :rmhd_rotor_v0,
    :rmhd_rotor_radius,
    :rmhd_rotor_density,
    :rmhd_orszag_v0,
)

const _RMHD_PARAMETER_KEYS = (
    :rmhd_density,
    :rmhd_pressure,
    :rmhd_bx,
    :rmhd_wave_amplitude,
    :rmhd_planar_modes,
    :rmhd_volume_modes,
    :rmhd_contact_speed,
    :rmhd_contact_amplitude,
    :rmhd_riemann_left,
    :rmhd_riemann_right,
    :rmhd_blast_radius,
    :rmhd_blast_pressure,
    :rmhd_blast_density,
    :rmhd_rotor_v0,
    :rmhd_rotor_radius,
    :rmhd_rotor_density,
    :rmhd_orszag_v0,
    :rmhd_cfl_mode,
    :rmhd_velocity_reconstruction,
    _RMHD_INFLOW_KEYS...,
)

function _validate_rmhd_primitive_vector(value,label,expected_bx=nothing)
    value isa AbstractVector && length(value)==8 &&
        all(x -> x isa Real && !(x isa Bool) && isfinite(x),value) &&
        value[1]>0 && value[5]>0 && sum(abs2,value[2:4])<1 ||
        throw(ArgumentError("$label must contain eight finite strict c1 RMHD primitives (rho>0, p>0, |v|<1)"))
    expected_bx===nothing || value[6]==expected_bx ||
        throw(ArgumentError("$label in 1D RMHD must match the declared constant rmhd_bx"))
    return nothing
end

function _validate_rmhd_hdf5_case_options(config::CaseConfig)
    config.mesh.path !== nothing && !isempty(strip(config.mesh.path)) ||
        throw(ArgumentError("HDF5 RMHD requires a non-empty mesh.path"))
    config.structured.precision === :float64 ||
        throw(ArgumentError("curvilinear/multi-block HDF5 RMHD requires structured.precision=float64"))
    config.physics.ct || throw(ArgumentError("RMHD cases currently require physics.ct=true"))
    !config.physics.viscous && !config.physics.resistive && iszero(config.physics.resistivity) ||
        throw(ArgumentError("only ideal, inviscid RMHD is implemented"))
    1 < config.physics.gamma <= 2 || throw(ArgumentError("RMHD gamma must be in (1,2]"))
    method = rmhd_algorithm_plan(config)
    min_ghost = method.spatial_order == 5 ? 3 : 2
    config.structured.ghost_width >= min_ghost ||
        throw(ArgumentError("curvilinear/multi-block RMHD order=$(method.spatial_order) requires ghost_width >= $min_ghost"))
    config.numerics.riemann in (:hll, :hlld) ||
        throw(ArgumentError("RMHD named methods support only hll or hlld face fluxes"))
    iszero(config.numerics.density_floor) && iszero(config.numerics.pressure_floor) ||
        throw(ArgumentError("RMHD requires strict recovery with zero floors; positive floors are not implemented"))
    0 < config.numerics.cfl <= 0.5 || throw(ArgumentError("RMHD CFL must be in (0,0.5]"))
    allowed_inits = ("RMHDUniform","RMHDPlanarAlfven","RMHDVolumeAlfven","RMHDBlast","RMHDRotor","RMHDOrszagTang","RMHDVortex","RMHDCustom")
    config.initializer in allowed_inits ||
        throw(ArgumentError("$(config.initializer) is not a valid curvilinear/multi-block HDF5 RMHD initializer"))
    !isempty(strip(config.output_directory)) || throw(ArgumentError("RMHD requires a directory for effective_case.toml"))
    values = rmhd_case_parameter_values(config)
    values[:rmhd_density] > 0 && values[:rmhd_pressure] > 0 ||
        throw(ArgumentError("RMHD density and pressure must be positive"))
    if haskey(values, :rmhd_velocity)
        v = values[:rmhd_velocity]
        v isa AbstractVector && length(v) == 3 && all(x -> x isa Real && isfinite(x), v) && sum(abs2, v) < 1 ||
            throw(ArgumentError("rmhd_velocity must be a 3-vector with |v| < 1"))
    end
    if haskey(values, :rmhd_magnetic)
        b = values[:rmhd_magnetic]
        b isa AbstractVector && length(b) == 3 && all(x -> x isa Real && isfinite(x), b) ||
            throw(ArgumentError("rmhd_magnetic must be a finite 3-vector"))
    end
    return config
end

function validate_rmhd_case_options(config::CaseConfig)
    config.backend.mesh_type==:structured && config.backend.device in (:cpu,:cuda,:rocm) ||
        throw(ArgumentError("RMHD requires the structured backend and explicit device=cpu, cuda or rocm"))
    config.mesh.kind===:hdf5 && return _validate_rmhd_hdf5_case_options(config)
    dimension = _rmhd_dimension(config)
    planar = dimension==2
    config.mesh.kind==:cartesian || throw(ArgumentError("configured RMHD requires Cartesian geometry"))
    expected_inits = dimension==1 ? ("RMHDUniform","RMHDAlfven","RMHDContact","RMHDRiemann","RMHDCustom") :
        dimension==2 ? ("RMHDPlanarAlfven","RMHDBlast","RMHDRotor","RMHDOrszagTang","RMHDCustom") :
        ("RMHDVolumeAlfven","RMHDBlast","RMHDRotor","RMHDOrszagTang","RMHDCustom")
    config.initializer in expected_inits ||
        throw(ArgumentError("$(config.initializer) is not a valid $(dimension)D RMHD initializer (allowed: $(join(expected_inits, ", ")))"))
    dimension==1 || (all(>=(2),config.mesh.cells[1:dimension]) && config.structured.precision===:float64) ||
        throw(ArgumentError("multidimensional RMHD requires all active axes nondegenerate and Float64"))
    config.mesh.path===nothing || throw(ArgumentError("Cartesian RMHD cases do not load mesh.path"))
    all(b -> b in _RMHD_ALLOWED_BOUNDARIES,config.mesh.boundaries) ||
        throw(ArgumentError("RMHD supports only periodic, outflow, reflecting, conducting_wall and inflow boundaries"))
    config.structured.periodic == _mesh_periodic_axes(config.mesh) ||
        throw(ArgumentError("RMHD structured.periodic must match mesh.boundaries periodic pairs"))
    config.physics.ct || throw(ArgumentError("RMHD cases currently require physics.ct=true"))
    !config.physics.viscous && !config.physics.resistive && iszero(config.physics.resistivity) ||
        throw(ArgumentError("only ideal, inviscid RMHD is implemented"))
    1 < config.physics.gamma <= 2 || throw(ArgumentError("RMHD gamma must be in (1,2]"))
    method=rmhd_algorithm_plan(config)
    method.spatial_order != 2 || all(>=(2), config.mesh.cells[1:dimension]) ||
        throw(ArgumentError("second-order RMHD requires at least two cells along every active axis"))
    if method.spatial_order == 5
        config.structured.precision === :float64 ||
            throw(ArgumentError("fifth-order WENO5-Z RMHD requires structured.precision=float64"))
        config.structured.ghost_width >= 3 ||
            throw(ArgumentError("fifth-order WENO5-Z RMHD requires structured.ghost_width >= 3"))
        all(>=(4), config.mesh.cells[1:dimension]) ||
            throw(ArgumentError("fifth-order WENO5-Z RMHD requires at least four cells along every active axis"))
    end
    if !all(==(:periodic),config.mesh.boundaries) && method.spatial_order==2 && config.structured.ghost_width<2
        throw(ArgumentError("second-order non-periodic RMHD requires structured.ghost_width >= 2"))
    end
    if config.backend.device in (:cuda,:rocm)
        backend_label=config.backend.device===:cuda ? "CUDA" : "ROCm"
        min_ghost = method.spatial_order == 5 ? 3 : 2
        isempty(config.structured.extensions) && config.structured.ghost_width>=min_ghost &&
            method.spatial_order in (2,5) && config.initializer!="RMHDCustom" || throw(ArgumentError(
                "configured $backend_label RMHD requires a built-in second-order or fifth-order initializer, at least $min_ghost ghosts and no host extensions"))
        all(>=(2),config.mesh.cells[1:dimension]) || throw(ArgumentError("degenerate active $backend_label RMHD axis"))
    end
    if config.backend.device===:rocm
        config.structured.precision===:float64 || throw(ArgumentError(
                "configured ROCm RMHD currently requires Float64"))
    end
    config.numerics.riemann in (:hll,:hlld) && config.numerics.riemann==method.riemann ||
        throw(ArgumentError("RMHD named methods support only hll or hlld face fluxes"))
    iszero(config.numerics.density_floor) &&
        iszero(config.numerics.pressure_floor) || throw(ArgumentError(
            "RMHD requires strict recovery with zero floors; positive floors are not implemented"))
    0 < config.numerics.cfl <= 0.5 || throw(ArgumentError("RMHD CFL must be in (0,0.5]"))
    (!config.parallel.gpu_aware || config.backend.device in (:cuda,:rocm) && config.parallel.enabled) &&
        config.parallel.partitioner==:auto ||
        throw(ArgumentError("configured RMHD requires the Cartesian partitioner; gpu_aware device transport requires parallel CUDA or ROCm"))
    layouts=config.structured.rank_layout
    blocks=config.structured.block_grid
    cells=config.mesh.cells
    all(d -> 1<=blocks[d]<=cells[d],1:3) || throw(ArgumentError("invalid RMHD Cartesian block_grid"))
    if config.parallel.enabled
        min_mpi_ghost = method.spatial_order == 5 ? 3 : 2
        length(layouts)==prod(blocks) && config.structured.ghost_width>=min_mpi_ghost && config.structured.precision===:float64 ||
            throw(ArgumentError("configured MPI RMHD requires one rank_layout per block, Float64 and at least $min_mpi_ghost ghosts"))
        dimension>1 || method.spatial_order in (2,5) ||
            throw(ArgumentError("one-dimensional MPI RMHD requires a second-order or fifth-order initializer"))
        config.backend.device in (:cuda,:rocm) && config.initializer=="RMHDCustom" &&
            throw(ArgumentError("device MPI RMHD does not support host extensions"))
        for (coordinate,ranks) in zip(CartesianIndices(blocks),layouts)
            dims=_rmhd_block_cells(cells,blocks,coordinate)
            all(a -> 1<=ranks[a]<=dims[a],1:3) ||
                throw(ArgumentError("RMHD rank_layout must give nonempty subdivisions within each block"))
        end
        sum(prod,layouts)>1 || throw(ArgumentError("parallel RMHD requires multiple ranks"))
    else
        isempty(layouts) && blocks==(1,1,1) || throw(ArgumentError("single-rank RMHD uses a single block without rank_layout"))
    end
    !config.write_output || method.supports_field_output || throw(ArgumentError("RMHD first-order compatibility profile retains output.write=false (checkpoint uses its independent table)"))
    !isempty(strip(config.output_directory)) || throw(ArgumentError("RMHD requires a directory for effective_case.toml"))
    isempty(config.environment) || throw(ArgumentError("RMHD case environment overrides are not implemented"))
    isempty(config.structured.extensions) || method.supports_extensions || throw(ArgumentError("RMHD extensions require the explicitly selected second-order profile"))
    config.structured.precision in (:float32,:float64) ||
        throw(ArgumentError("structured.precision must be float32 or float64"))
    config.structured.ghost_width>=1 || throw(ArgumentError("structured.ghost_width must be positive"))
    values=rmhd_case_parameter_values(config)
    for (name,value) in values
        if (config.initializer=="RMHDPlanarAlfven" && name===:rmhd_planar_modes) ||
                (config.initializer=="RMHDVolumeAlfven" && name===:rmhd_volume_modes)
            value isa AbstractVector && length(value)==dimension &&
                all(i -> value[i] isa Integer && !(value[i] isa Bool) &&
                    -cld(config.mesh.cells[i],2)<value[i]<cld(config.mesh.cells[i],2),1:dimension) && any(!iszero,value) ||
                throw(ArgumentError("$name needs $dimension integer modes below Nyquist, with at least one nonzero"))
            continue
        end
        if name in (:rmhd_riemann_left,:rmhd_riemann_right)
            config.initializer=="RMHDRiemann" && method.spatial_order in (2,5) ||
                throw(ArgumentError("$name applies only to the second-order or fifth-order RMHDRiemann initializer"))
            _validate_rmhd_primitive_vector(value,name,values[:rmhd_bx])
            continue
        end
        if name in _RMHD_INFLOW_KEYS
            _validate_rmhd_primitive_vector(value,name,dimension==1 ? values[:rmhd_bx] : nothing)
            continue
        end
        if name===:rmhd_cfl_mode
            value isa AbstractString && value in ("wave_speed","light_speed") ||
                throw(ArgumentError("rmhd_cfl_mode must be \"wave_speed\" or \"light_speed\""))
            continue
        end
        if name===:rmhd_velocity_reconstruction
            value isa AbstractString && value in ("velocity","four_velocity") ||
                throw(ArgumentError("rmhd_velocity_reconstruction must be \"velocity\" or \"four_velocity\""))
            continue
        end
        name in _RMHD_SCALAR_PARAMETER_KEYS ||
            throw(ArgumentError("unsupported RMHD parameter $name; classical numerical switches are not applied"))
        name in (:rmhd_contact_speed,:rmhd_contact_amplitude) &&
            !(config.initializer=="RMHDContact" && method.spatial_order in (2,5)) &&
            throw(ArgumentError("$name applies only to the second-order or fifth-order RMHDContact initializer"))
        name in (:rmhd_blast_radius,:rmhd_blast_pressure,:rmhd_blast_density) &&
            config.initializer!="RMHDBlast" &&
            throw(ArgumentError("$name applies only to the RMHDBlast initializer"))
        name in (:rmhd_rotor_v0,:rmhd_rotor_radius,:rmhd_rotor_density) &&
            config.initializer!="RMHDRotor" &&
            throw(ArgumentError("$name applies only to the RMHDRotor initializer"))
        name===:rmhd_orszag_v0 && config.initializer!="RMHDOrszagTang" &&
            throw(ArgumentError("$name applies only to the RMHDOrszagTang initializer"))
        value isa Real && !(value isa Bool) && isfinite(value) ||
            throw(ArgumentError("RMHD parameter $name must be a finite real number"))
    end
    for face in 1:(2dimension)
        config.mesh.boundaries[face]===:inflow || continue
        face_key=Symbol(:rmhd_inflow_,_RMHD_BOUNDARY_FACE_NAMES[face])
        (haskey(values,face_key) || haskey(values,:rmhd_inflow_state)) ||
            throw(ArgumentError("inflow boundary on $(_RMHD_BOUNDARY_FACE_NAMES[face]) requires $face_key or rmhd_inflow_state"))
    end
    values[:rmhd_density]>0 && values[:rmhd_pressure]>0 ||
        throw(ArgumentError("RMHD density and pressure must be positive"))
    if config.initializer in ("RMHDAlfven","RMHDPlanarAlfven","RMHDVolumeAlfven")
        values[:rmhd_bx]>0 ||
            throw(ArgumentError("RMHD Alfven initializers require a positive longitudinal field rmhd_bx"))
    end
    0 <= values[:rmhd_wave_amplitude] <= 1 ||
        throw(ArgumentError("RMHD wave amplitude must be between zero and one"))
    config.initializer in ("RMHDAlfven","RMHDPlanarAlfven","RMHDVolumeAlfven") || iszero(values[:rmhd_wave_amplitude]) ||
        throw(ArgumentError("non-Alfven RMHD initialization requires zero Alfven-wave amplitude"))
    config.initializer!="RMHDAlfven" || config.mesh.cells[1]>=4 ||
        throw(ArgumentError("RMHDAlfven requires at least four x cells"))
    if config.initializer in ("RMHDContact","RMHDRiemann","RMHDCustom","RMHDBlast","RMHDRotor","RMHDOrszagTang")
        method.spatial_order in (2,5) && all(>=(4),config.mesh.cells[1:dimension]) ||
            throw(ArgumentError("this RMHD initializer requires the second-order or fifth-order profile and at least four cells per active axis"))
    end
    if config.initializer=="RMHDContact"
        all(haskey(values,k) for k in (:rmhd_contact_speed,:rmhd_contact_amplitude)) ||
            throw(ArgumentError("RMHDContact requires explicit speed and density amplitude"))
        abs(values[:rmhd_contact_speed])<1 && 0<=values[:rmhd_contact_amplitude]<1 ||
            throw(ArgumentError("RMHDContact requires |speed|<1 and amplitude in [0,1)"))
    elseif config.initializer=="RMHDRiemann"
        all(haskey(values,k) for k in (:rmhd_riemann_left,:rmhd_riemann_right)) ||
            throw(ArgumentError("RMHDRiemann requires explicit left and right primitive states"))
    elseif config.initializer=="RMHDBlast"
        values[:rmhd_blast_radius]>0 && values[:rmhd_blast_pressure]>0 && values[:rmhd_blast_density]>0 ||
            throw(ArgumentError("RMHDBlast requires positive radius, blast pressure and blast density"))
    elseif config.initializer=="RMHDRotor"
        values[:rmhd_rotor_radius]>0 && values[:rmhd_rotor_density]>0 && 0<=values[:rmhd_rotor_v0]<1 ||
            throw(ArgumentError("RMHDRotor requires positive radius, positive density and 0 <= v0 < 1"))
    elseif config.initializer=="RMHDOrszagTang"
        0<=values[:rmhd_orszag_v0]<inv(sqrt(2)) ||
            throw(ArgumentError("RMHDOrszagTang requires 0 <= rmhd_orszag_v0 < 1/sqrt(2)"))
    elseif config.initializer=="RMHDCustom"
        isempty(config.structured.extensions) && throw(ArgumentError("RMHDCustom requires a registered RMHD initializer extension"))
    end
    return config
end
