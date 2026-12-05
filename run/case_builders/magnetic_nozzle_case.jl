# Pure configuration builders for the nozzle convenience commands. They read
# mesh metadata and produce CaseConfig values; solver resources belong to Simflow.
using Simflow, TOML, HDF5

function _nozzle_cli(arguments,flags,values)
    options=Dict{String,Any}()
    index=1
    while index<=length(arguments)
        argument=arguments[index]
        if argument in flags || argument=="--validate-only"
            options[argument]=true
        elseif argument in values
            index+=1
            index<=length(arguments) || throw(ArgumentError("$argument needs a value"))
            options[argument]=arguments[index]
        elseif tryparse(Int,argument)!==nothing && !haskey(options,"steps")
            options["steps"]=parse(Int,argument)
        else
            throw(ArgumentError("unknown nozzle argument: $argument"))
        end
        index+=1
    end
    return options
end

_nozzle_flag(environment,key,default=false) = lowercase(get(environment,key,string(default))) in
    ("1","true","yes","on")

function _nozzle_mesh_options!(document,project_root)
    mesh_directory=abspath(joinpath(project_root,document["mesh"]["path"]))
    metadata=joinpath(mesh_directory,"block_connectivity.h5")
    isfile(metadata) || throw(ArgumentError("missing nozzle connectivity: $metadata; generate the mesh first"))
    min_ghosts=get(document["structured"]["parameters"],"ct_emf_scheme",2)==7 ? 6 : 4
    document["structured"]["ghost_width"]=max(min_ghosts,Int(h5read(joinpath(mesh_directory,"mesh_b0.h5"),"NG")))
    return metadata
end

function build_mishra_nozzle_case(arguments=String[];
        project_root=abspath(joinpath(@__DIR__,"..","..")),environment=ENV)
    document=Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root,"config","cases","mishra2025_magnetic_nozzle")))
    delete!(document,"modules")
    options=_nozzle_cli(arguments,
        ("--paper","--tiny","--resistive","--high-order","--no-plot","--hlld-plm","--no-fofc"),
        ("--b0","--time","--dt","--cfl"))
    parameters=document["structured"]["parameters"]
    high_order=get(options,"--high-order",false)
    tiny=get(options,"--tiny",false)
    resistive=get(options,"--resistive",false)
    hlld_plm=get(options,"--hlld-plm",false) || _nozzle_flag(environment,"OPENCFD_MISHRA_HLLD_PLM")
    use_hlld=hlld_plm || high_order
    document["backend"]["device"]=get(environment,"OPENCFD_DEVICE","cpu")
    document["mesh"]["path"]=get(environment,"MISHRA2025_MESH_DIR",document["mesh"]["path"])
    document["physics"]["resistive"]=resistive
    resistive && get(document["physics"],"resistivity",0.0)<=0.0 && (document["physics"]["resistivity"]=7.9577471545947684)
    document["output"]["write"]=!get(options,"--no-plot",false)
    document["numerics"]["riemann"]=use_hlld ? "hlld" : "rusanov"
    use_hlld && (document["numerics"]["density_floor"]=document["numerics"]["pressure_floor"]=0.0)
    document["numerics"]["cfl"]=parse(Float64,get(options,"--cfl","0.25"))
    document["time"]["final_time"]=parse(Float64,get(options,"--time",tiny ? "1e-7" : "1e-6"))
    document["time"]["max_steps"]=get(options,"steps",tiny ? 200 : 2000)
    document["time"]["output_interval"]=tiny ? 25 : 100
    parameters["dt"]=parse(Float64,get(options,"--dt","1e-7"))
    parameters["magnetic_nozzle_B0"]=parse(Float64,get(options,"--b0","0.0125"))
    parameters["ct_em_flux_capture"]=false
    parameters["reconstruction"]=high_order ? "eigen" : (use_hlld ? "primitive" : "conservative")
    parameters["ct_positivity_diagnostics"]=use_hlld
    parameters["ct_emf_scheme"]=high_order ? 7 : 2
    parameters["viscous_order"]=(get(document["physics"],"viscous",false) && high_order) ? 6 : 2
    parameters["hybrid_ϕ1"]=hlld_plm ? 0.0 : 0.01
    parameters["external_magnetic_background_splitting"]=true
    parameters["ct_axis_inlet_dielectric_zero_tangential_emf"]=_nozzle_flag(environment,"OPENCFD_MISHRA_CONDUCTING_WALL_EMF",false)
    parameters["axis_inlet_dielectric_zero_gradient_velocity"]=_nozzle_flag(environment,"OPENCFD_MISHRA_DIELECTRIC_ZERO_GRADIENT_VELOCITY",true)
    parameters["ct_split_energy_closure"]=_nozzle_flag(environment,"OPENCFD_CT_SPLIT_ENERGY_CLOSURE",true)
    parameters["ct_split_primitive_magnetic_reconstruction"]=get(environment,
        "OPENCFD_CT_SPLIT_PRIMITIVE_MAGNETIC_RECONSTRUCTION",use_hlld ? "weno" : "plm")
    parameters["ct_lowbeta_conditioning"]=_nozzle_flag(environment,"OPENCFD_CT_LOWBETA_CONDITIONING",high_order)
    high_order && (parameters["ct_point6_adaptive_recovery"]=true)
    if hlld_plm || high_order
        parameters["ct_first_order_flux_correction"]=!hlld_plm &&
            !get(options,"--no-fofc",false) && _nozzle_flag(environment,"OPENCFD_MISHRA_FOFC",true)
    end
    parameters["ct_resistive_integrator"]=resistive ? get(environment,"OPENCFD_CT_RESISTIVE_INTEGRATOR","rkl2_strang") : "explicit"
    parameters["ct_resistive_hodge_compatible"]=resistive && _nozzle_flag(environment,"OPENCFD_CT_RESISTIVE_HODGE_COMPATIBLE",!high_order)
    parameters["ct_resistive_internal_energy_ledger"]=resistive && _nozzle_flag(environment,"OPENCFD_CT_RESISTIVE_INTERNAL_ENERGY_LEDGER",!high_order)
    for (key,environment_key) in (
        "magnetic_nozzle_initial_velocity"=>"OPENCFD_MISHRA_INITIAL_VELOCITY",
        "magnetic_nozzle_coil_center"=>"OPENCFD_MISHRA_COIL_CENTER",
        "magnetic_nozzle_coil_radius"=>"OPENCFD_MISHRA_COIL_RADIUS",
        "magnetic_nozzle_coil_length"=>"OPENCFD_MISHRA_COIL_LENGTH")
        parameters[key]=parse(Float64,get(environment,environment_key,string(parameters[key])))
    end
    parameters["debug_nan"]=_nozzle_flag(environment,"OPENCFD_MISHRA_DEBUG_NAN",true)
    parameters["chk_out"]=_nozzle_flag(environment,"OPENCFD_MISHRA_CHECKPOINT")
    parameters["step_chk"]=parse(Int,get(environment,"OPENCFD_MISHRA_CHECKPOINT_INTERVAL","1000"))
    parameters["restart"]=get(environment,"OPENCFD_MISHRA_RESTART","none")
    parameters["checkpoint_dir"]=abspath(get(environment,"OPENCFD_MISHRA_CHECKPOINT_DIR","CHK"))
    metadata=_nozzle_mesh_options!(document,project_root)
    extent=high_order ? h5open(metadata,"r") do file
        maximum(maximum(Int.(read(file[name]))) for name in ("Nx_b","Ny_b","Nz_b"))
    end : 0
    parameters["ct_fofc_max_iterations"]=parse(Int,get(environment,"OPENCFD_MISHRA_FOFC_MAX_ITERATIONS",string(high_order ? extent+64 : 12)))
    return Simflow.validate_case_config(Simflow.case_config_from_document(document))
end

function build_magnetic_nozzle_case(arguments=String[];
        project_root=abspath(joinpath(@__DIR__,"..","..")),environment=ENV)
    document=Simflow.case_config_document(Simflow.load_case_config(joinpath(project_root,"config","cases","magnetic_nozzle")))
    delete!(document,"modules")
    options=_nozzle_cli(arguments,
        ("--sheth","--sheth-figure-initial-density","--isothermal","--paper","--steady","--every-step"),())
    sheth=get(options,"--sheth",false)
    paper=get(options,"--paper",false)
    steady=get(options,"--steady",false)
    isothermal=sheth || get(options,"--isothermal",false)
    parameters=document["structured"]["parameters"]
    document["initializer"]=sheth ? "MagneticNozzleSheth" : "MagneticNozzle"
    document["backend"]["device"]=get(environment,"OPENCFD_DEVICE","cpu")
    mesh_name=sheth ? "MESH_MAGNETIC_NOZZLE_SHETH_BUTTERFLY" : "MESH_MAGNETIC_NOZZLE_BUTTERFLY"
    document["mesh"]["path"]=get(environment,"MAGNETIC_NOZZLE_MESH_DIR",mesh_name*(paper ? "" : "_SMALL"))
    gamma=isothermal ? 1.0 : 5.0/3.0
    if sheth
        rho=0.2*1.6735575e-27*1e18
        temperature=300*11604.51812
        gas_constant=1.380649e-23/1.6735575e-27
        pressure=rho*gas_constant*temperature
        document["physics"]["gas_constant"]=gas_constant
        document["physics"]["wall_temperature"]=temperature
        document["physics"]["resistive"]=false
        document["numerics"]["riemann"]="hlle"
        document["numerics"]["density_floor"]=rho*1e-12
        document["numerics"]["pressure_floor"]=pressure*1e-12
        merge!(parameters,Dict("magnetic_nozzle_rho0"=>rho,
            "magnetic_nozzle_initial_density"=>(get(options,"--sheth-figure-initial-density",false) ? 21rho : rho),
            "entropy_reference_density"=>rho,"magnetic_nozzle_T0"=>temperature,
            "isothermal_temperature"=>temperature,"magnetic_nozzle_B0"=>0.5))
    end
    document["physics"]["gamma"]=gamma
    parameters["isothermal_mhd"]=isothermal
    parameters["external_magnetic_background_splitting"]=sheth
    document["numerics"]["cfl"]=sheth ? 0.5 : (paper ? 0.25 : 0.15)
    document["time"]["final_time"]=paper ? 1e-4 : (steady ? 2.5e-5 : 1e-6)
    document["time"]["max_steps"]=get(options,"steps",paper ? 10000 : 50)
    document["time"]["output_interval"]=get(options,"--every-step",false) ? 1 : (steady ? 1000 : 20)
    _nozzle_mesh_options!(document,project_root)
    return Simflow.validate_case_config(Simflow.case_config_from_document(document))
end
