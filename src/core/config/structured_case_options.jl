# Structured options are validated before a specialization module is created.
# Common physics/time/output fields belong to CaseConfig; parameters below are
# the explicitly named structured algorithms and model options.

const STRUCTURED_DEFAULT_PARAMETERS = Dict{Symbol,Any}(
    :diagnostic_file=>"", :snapshot_times=>Float64[], :snapshot_checkpoints=>false,
    :hartmann_max_u_l2=>0.08, :hartmann_max_b_l2=>0.15, :hartmann_max_divb=>1.0e-11,
    :debug_nan=>false, :debug_sync=>false,
    :flow_forcing=>false, :forcing_mode=>0, :trip_forcing=>false,
    :wall_perturbation=>false, :wall_perturbation_type=>0, :cache_metrics=>false,
    :Re_target=>1000.0, :Ma_target=>0.1,
    :Lx=>1.0, :R0=>0.5, :Omega_x=>0.0, :rotating_frame_enabled=>false, :hit_forcing_A=>0.0,
    :C_s=>0.0, :T_s=>1.0, :cr_glm=>0.18, :weno_z=>true,
    :adaptive_dt=>true, :LTS=>false, :dt=>1.0e-4,
    :structured_comm_overlap=>false, :implicit=>false, :implicit_solver=>:lusgs,
    :gmres_m=>10, :gmres_max_restarts=>2, :gmres_tol=>1.0e-3,
    :dual_time_dt_growth_limit=>1.5, :implicit_CFL=>10.0,
    :implicit_lusgs_sweeps=>1, :dual_time=>false, :dual_time_sub_iters=>5,
    :dual_time_tol=>1.0e-3, :plt_xdmf=>true,
    :chk_out=>false, :step_chk=>1000, :keep_chk_num=>2, :restart=>"none",
    :checkpoint_dir=>"CHK", :average_directory=>"AVG", :average=>false, :avg_step=>10,
    :avg_total=>1000, :avg_density_weighted=>false,
    :filtering=>false, :filtering_nonlinear=>false, :filtering_interval=>100,
    :filtering_rth=>1.0e-5, :filtering_s0=>0.02,
    :viscous_order=>2, :gg_blend=>0.0,
    :hybrid_ϕ1=>0.05, :hybrid_ϕ2=>1.0, :hybrid_ϕ3=>10.0,
    :Linear_ϕ=>1.0,
    :nthreads=>[8,4,8], :nthreads2=>[16,8,8], :gpu_vram_gb=>8.0,
)

# Explicit schema for optional features whose defaults are derived by the
# equation and physical-model loaders. It is maintained with those loaders.
include(joinpath(@__DIR__, "structured_parameter_schema.jl"))
include(joinpath(@__DIR__, "structured_environment_keys.jl"))

function _structured_option_kind(name)
    haskey(STRUCTURED_OPTION_KINDS,name) && return STRUCTURED_OPTION_KINDS[name]
    default=STRUCTURED_DEFAULT_PARAMETERS[name]
    return default isa Bool ? :boolean : default isa Integer ? :integer :
        default isa AbstractFloat ? :real : default isa Symbol ? :symbol :
        default isa AbstractString ? :string : :real_vector
end

function _valid_structured_option_type(name,value)
    kind=_structured_option_kind(name)
    real_number(x)=x isa Real && !(x isa Bool) && isfinite(x)
    if kind==:real
        return real_number(value) || (name==:adaptive_dt_max && value===Inf)
    elseif kind==:integer
        return value isa Integer && !(value isa Bool)
    elseif kind==:boolean
        return value isa Bool
    elseif kind==:symbol
        return value isa Union{Symbol,AbstractString}
    elseif kind==:string
        return value isa AbstractString
    end
    value isa Union{Tuple,AbstractVector} || return false
    kind==:integer_vector && return all(x -> x isa Integer && !(x isa Bool),value)
    kind==:boolean_triple && return length(value)==3 && all(x->x isa Bool,value)
    kind==:threshold_pair && return length(value)==2 && all(real_number,value)
    kind==:state_vector && return length(value)==10 && all(real_number,value)
    return all(real_number,value)
end

# Validate an explicit request before resources are acquired. The report is
# consumed by the classical explicit RK transport, including non-CT paths.
# Its effective capture prerequisites belong to ct_flux_capture_config.jl.
function _validate_structured_final_write_report_request(config::CaseConfig, requested::Bool)
    requested || return nothing
    config.physics.equations==:RMHD && throw(ArgumentError(
        "ct_em_final_write_report is not consumed by the RMHD runtime"))
    get(config.structured.parameters,:implicit,STRUCTURED_DEFAULT_PARAMETERS[:implicit]) &&
        throw(ArgumentError("ct_em_final_write_report requires explicit RK advancement; implicit does not consume it"))
    return nothing
end

function _validate_structured_ct_capture_dependencies(config::CaseConfig)
    config.physics.equations == :MHD || return nothing
    em_mod_active = :electromagnetics in config.modules
    diag_mod_active = :diagnostics_monitors in config.modules
    params = config.structured.parameters
    env = config.environment
    env_flag(k) = haskey(env, k) && lowercase(strip(string(env[k]))) in ("1", "true", "yes", "on")
    split_closure = em_mod_active && (
        haskey(params, :ct_split_energy_closure) ? (params[:ct_split_energy_closure] === true) :
        env_flag("OPENCFD_CT_SPLIT_ENERGY_CLOSURE")
    )
    prod_cap_req = em_mod_active && diag_mod_active && (
        haskey(params, :ct_em_production_capture) ? (params[:ct_em_production_capture] === true) :
        env_flag("OPENCFD_CT_EM_PRODUCTION_CAPTURE")
    )
    em_cap = em_mod_active && diag_mod_active && (
        haskey(params, :ct_em_flux_capture) ? (params[:ct_em_flux_capture] === true) :
        (env_flag("OPENCFD_CT_EM_FLUX_CAPTURE") || prod_cap_req)
    )
    em_effective = (em_cap || split_closure) && em_mod_active
    local_rusanov_req = haskey(params, :ct_local_energy_audit_rusanov) ?
        (params[:ct_local_energy_audit_rusanov] === true) :
        env_flag("OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV")
    prod_flux = em_mod_active && diag_mod_active && (
        haskey(params, :ct_producer_flux_capture) ? (params[:ct_producer_flux_capture] === true) :
        (local_rusanov_req || prod_cap_req)
    )
    prod_flux_effective = prod_flux || split_closure
    if prod_cap_req && !(em_effective && prod_flux_effective)
        throw(ArgumentError(
            "ct_em_production_capture requires effective ct_em_flux_capture and ct_producer_flux_capture " *
            "(set both to true or omit their explicit false entries)"))
    end
    final_rep_req = em_mod_active && diag_mod_active && (
        haskey(params, :ct_em_final_write_report) ? (params[:ct_em_final_write_report] === true) :
        env_flag("OPENCFD_CT_EM_FINAL_WRITE_REPORT")
    )
    if final_rep_req && !(em_effective && prod_flux_effective)
        throw(ArgumentError(
            "ct_em_final_write_report requires effective ct_em_flux_capture and ct_producer_flux_capture " *
            "(set both to true or omit their explicit false entries)"))
    end
    return nothing
end

function validate_structured_case_options(config::CaseConfig)
    config.physics.equations==:RMHD && return validate_rmhd_case_options(config)
    options=config.structured
    options.precision in (:float32,:float64) || throw(ArgumentError(
        "structured.precision must be float32 or float64"))
    options.ghost_width>=1 || throw(ArgumentError("structured.ghost_width must be positive"))
    if config.mesh.kind == :cartesian && config.structured.periodic != _mesh_periodic_axes(config.mesh)
        throw(ArgumentError("structured.periodic must match periodic Cartesian mesh.boundaries"))
    end
    all(layout -> length(layout)==3 && all(>(0),layout),options.rank_layout) ||
        throw(ArgumentError("structured.rank_layout must contain positive triples"))
    for (name,value) in options.parameters
        name in STRUCTURED_PARAMETER_KEYS || throw(ArgumentError(
            "unknown structured.parameters key $name"))
        _valid_structured_option_type(name,value) || throw(ArgumentError(
            "invalid type for structured.parameters.$name"))
    end
    value(name)=get(options.parameters,name,get(STRUCTURED_DEFAULT_PARAMETERS,name,nothing))
    env_flag(k)=haskey(config.environment,k) && lowercase(strip(string(config.environment[k]))) in ("1","true","yes","on")
    final_write_report_requested=haskey(options.parameters,:ct_em_final_write_report) ?
        (options.parameters[:ct_em_final_write_report]===true) :
        env_flag("OPENCFD_CT_EM_FINAL_WRITE_REPORT")
    _validate_structured_final_write_report_request(config, final_write_report_requested)
    _validate_structured_ct_capture_dependencies(config)
    dt=value(:dt)
    dt isa Real && isfinite(dt) && dt>0 || throw(ArgumentError("structured dt must be positive"))
    ClassicAlgorithmValidation.validate_requested_time(config.physics.ct,
        value(:implicit),value(:dual_time),value(:LTS))
    for name in (:nthreads,:nthreads2)
        threads=value(name)
        length(threads)==3 && all(x -> x isa Integer && x>0,threads) ||
            throw(ArgumentError("$name must be a positive integer triple"))
    end
    for name in (:ct_cell_b_recovery,:ct_face_geometry,:ct_primitive_recovery,:structured_face_quadrature)
        choice=value(name)
        choice===nothing || choice in (2,6) || throw(ArgumentError("$name must be 2 or 6"))
    end
    for name in (:ct_characteristic_reconstruction,:ct_emf_scheme)
        choice=value(name)
        choice===nothing || choice in (2,7) || throw(ArgumentError("$name must be 2 or 7"))
    end
    choice=value(:ct_face_bn_recovery)
    choice===nothing || choice in (2,6,7) || throw(ArgumentError("ct_face_bn_recovery must be 2, 6 or 7"))
    value(:viscous_order) in (2,4,6) || throw(ArgumentError("viscous_order must be 2, 4 or 6"))
    for name in (:C_s,:T_s)
        coefficient=value(name)
        coefficient isa Real && !(coefficient isa Bool) && isfinite(coefficient) && coefficient>=0 ||
            throw(ArgumentError("$name must be finite and non-negative"))
    end
    carrier=value(:ct_dual_energy_carrier)
    if carrier!==nothing
        normalized_carrier=lowercase(strip(String(carrier)))
        normalized_carrier in ("internal_energy","entropy","entropy_density","q") ||
            throw(ArgumentError("unsupported ct_dual_energy_carrier=$carrier"))
    end
    for (name,choices) in (
        :ct_resistive_integrator=>(:explicit,:rkl2_strang),
        :ct_split_primitive_magnetic_reconstruction=>(:plm,:weno,:plm_xy_weno_z),
        :initial_state_mode=>(:legacy_point,:quadrature6,:direct_cell_average),
        :implicit_solver=>(:lusgs,:gmres),
    )
        choice=value(name)
        choice===nothing || Symbol(choice) in choices || throw(ArgumentError("unsupported $name=$choice"))
    end
    integrator=value(:ct_resistive_integrator)
    ClassicAlgorithmValidation.validate_requested_integrator(config.physics.equations,
        config.physics.ct,config.physics.resistive,value(:implicit),value(:dual_time),
        Symbol(value(:implicit_solver)),integrator===nothing ? nothing : Symbol(integrator),
        get(options.parameters,:ct_resistive_internal_energy_ledger,false)===true)
    for name in (:gmres_m,:gmres_max_restarts,:implicit_lusgs_sweeps,:dual_time_sub_iters,
            :implicit_CFL,:implicit_CFL_max,:implicit_CFL_ramp_steps,
            :step_chk,:avg_step,:avg_total,:filtering_interval,
            :sponge_anchor_period,:sponge_target_period,:cr_glm,
            :ct_fofc_max_iterations,:ct_point6_limiter_iterations,:ct_characteristic_limiter_iterations,
            :ct_rkl2_max_stages,:intf_filter_interval,
            :magnetic_nozzle_coil_turns,:diagnostic_interval,:dsrfg_N_modes,
            :magnetic_nozzle_coil_radius,:magnetic_nozzle_coil_length)
        number=value(name)
        number===nothing || number>0 || throw(ArgumentError("$name must be positive"))
    end
    for name in (:keep_chk_num,:spectrum_interval,:snapshot_times)
        numbers=value(name)
        numbers===nothing && continue
        all(>=(0),numbers isa Number ? (numbers,) : numbers) || throw(ArgumentError("$name must be non-negative"))
    end
    config.initializer=="Custom" && isempty(options.extensions) && throw(ArgumentError(
        "Custom initialization requires a structured extension"))
    if isempty(options.extensions) && (config.initializer == "PipeFlow" ||
            (value(:flow_forcing) === true && value(:forcing_mode) in (1, 2, 3)))
        (config.physics.wall_temperature > 0 && value(:C_s) > 0) || throw(ArgumentError(
            "Reynolds-scaled PipeFlow and flow_forcing modes 1-3 require physics.wall_temperature > 0 and structured.parameters.C_s > 0"))
    end
    if isempty(options.extensions) && config.initializer == "FlatPlate"
        value(:C_s) > 0 || throw(ArgumentError(
            "FlatPlate initialization requires structured.parameters.C_s > 0"))
    end
    if value(:rotating_frame_enabled) === true && value(:diffrot_enabled) === true
        throw(ArgumentError("rotating_frame_enabled and diffrot_enabled are mutually exclusive"))
    end
    if value(:rotating_frame_enabled) === true
        omega = value(:Omega_x)
        (omega isa Real && !(omega isa Bool) && isfinite(omega)) ||
            throw(ArgumentError("rotating_frame_enabled requires a finite Omega_x"))
    end
    _validate_requested_classic_algorithms(config)
    return config
end

function structured_parameter_values(config::CaseConfig)
    config.physics.equations==:RMHD && return _copy_case_config_data(rmhd_case_parameter_values(config))
    values=_copy_case_config_data(STRUCTURED_DEFAULT_PARAMETERS)
    for (name,value) in config.structured.parameters
        values[name]=_copy_case_config_data(value)
    end
    for name in STRUCTURED_SYMBOL_PARAMETERS
        haskey(values,name) && (values[name]=Symbol(values[name]))
    end
    return values
end

# Requested choices use the same CT default functions as equation_config.jl.
# Environment-dependent model/energy choices still resolve in their original loaders.
function _validate_requested_classic_algorithms(config::CaseConfig)
    parameters=config.structured.parameters
    value(name)=get(parameters,name,get(STRUCTURED_DEFAULT_PARAMETERS,name,nothing))
    equations=config.physics.equations; ct=config.physics.ct
    choices=ClassicAlgorithmValidation.ct_choices(equations,ct,parameters)
    reconstruction=Symbol(get(parameters,:reconstruction,:conservative))
    fail(message)=throw(ArgumentError(message))
    ClassicAlgorithmValidation.validate_reconstruction_branch(equations,ct,reconstruction;fail)
    ClassicAlgorithmValidation.validate_face_average(equations,ct,choices.characteristic,choices.face_average;fail)
    ClassicAlgorithmValidation.validate_face_geometry(equations,ct,choices.characteristic,choices.geometry;fail)
    ClassicAlgorithmValidation.validate_face_bn(equations,ct,choices.geometry,choices.face_bn;fail)
    ClassicAlgorithmValidation.validate_fofc(equations,ct,get(parameters,:ct_first_order_flux_correction,false);fail)
    mask=get(parameters,:ct_troubled_mask_enabled,
        ClassicAlgorithmValidation.troubled_mask_default(equations,ct,choices.characteristic))
    for name in (:ct_troubled_state_enabled,:ct_troubled_face_reconstruction_enabled,
                 :ct_troubled_face_p2a_enabled,:ct_troubled_edge_emf_enabled)
        ClassicAlgorithmValidation.validate_mask_dependency(name,get(parameters,name,mask),mask;fail)
    end
    ids=equations==:MHD ? (:rusanov=>1,:hlld=>4,:kep=>5,:hlle=>6) :
        (:hllc=>1,:sw=>2,:vl=>3,:roe=>4,:kep=>5)
    split=last(only(filter(row->first(row)==config.numerics.riemann,ids)))
    wide=!(equations==:MHD && ct && reconstruction==:eigen &&
        choices.characteristic==2 && choices.emf!=7)
    ClassicAlgorithmValidation.validate_structured_run(equations,split;
        implicit=value(:implicit),dual_time=value(:dual_time),
        ghost_width=config.structured.ghost_width,wide_reconstruction=wide,
        post_filtering=value(:filtering),
        ct_viscous=equations==:MHD && ct && config.physics.viscous)
    selection=(equation_type=equations,ct_mode=ct,resistive=config.physics.resistive,
        NG=config.structured.ghost_width,structured_face_quadrature=choices.face_average,
        ct_emf_scheme=choices.emf,reconstruction=reconstruction,
        ct_characteristic_reconstruction=choices.characteristic,LTS=value(:LTS),
        implicit=value(:implicit),dual_time=value(:dual_time),
        dual_time_tol=(config.structured.precision==:float32 ? Float32 : Float64)(value(:dual_time_tol)),
        splitMethodID=split,ct_resistive_integrator=Symbol(get(parameters,:ct_resistive_integrator,:explicit)))
    ClassicAlgorithmValidation.validate_runtime_combinations(selection;fail)
    return nothing
end
