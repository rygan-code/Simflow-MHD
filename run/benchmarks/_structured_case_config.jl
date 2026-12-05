using HDF5
using Simflow

"""Build native config from explicit benchmark options and wrapper CLI settings."""
function build_benchmark_case(options; project_root, arguments=ARGS, environment=ENV)
    mesh = abspath(joinpath(project_root, options.mesh))
    meta_file = if isdir(mesh)
        isfile(joinpath(mesh, "block_connectivity.h5")) ||
            throw(ArgumentError("benchmark mesh directory missing block_connectivity.h5: $mesh"))
        joinpath(mesh, "mesh_b0.h5")
    else
        mesh
    end
    isfile(meta_file) || throw(ArgumentError("benchmark mesh does not exist: $mesh"))
    cells = [Int(h5read(meta_file, key)) for key in ("Nx", "Ny", "Nz")]
    mesh_ng = Int(h5read(meta_file, "NG"))
    step_argument = findfirst(argument -> tryparse(Int, argument) !== nothing, arguments)
    max_steps = step_argument === nothing ? Int(get(options, :max_steps, 1000)) :
        parse(Int, arguments[step_argument])
    equations = get(options, :equations, :compressible)
    riemann_id = Int(get(options, :riemann_id, 1))
    riemann_names = equations == :MHD ?
        Dict(1=>"rusanov", 4=>"hlld", 5=>"kep", 6=>"hlle") :
        Dict(1=>"hllc", 2=>"sw", 3=>"vl", 4=>"roe", 5=>"kep")
    haskey(riemann_names, riemann_id) || throw(ArgumentError(
        "unsupported benchmark Riemann ID $riemann_id for $equations"))
    boundary_names = Dict(
        1=>"isothermal_wall", 2=>"periodic", 3=>"supersonic_inflow",
        4=>"supersonic_outflow", 5=>"symmetry", 6=>"adiabatic_wall",
        7=>"subsonic_inflow", 8=>"subsonic_outflow", 9=>"nscbc_outflow",
        10=>"farfield", 11=>"zero_gradient", 12=>"slip_wall", 13=>"riemann_outflow",
        30=>"mhd_wall", 31=>"mhd_inflow", 32=>"mhd_outflow", 33=>"mhd_insulating_wall",
    )
    faces = get(options, :boundary_types, (11,11,11,11,11,11))
    length(faces) == 6 || throw(ArgumentError("boundary_types must have six entries"))
    all(face -> haskey(boundary_names, face), faces) ||
        throw(ArgumentError("unsupported benchmark boundary type"))
    parameter_names = (
        :debug_nan=>:debug_nan, :flow_forcing=>:flow_forcing, :forcing_mode=>:forcing_mode,
        :reynolds=>:Re_target, :mach=>:Ma_target, :length_scale=>:Lx,
        :reference_radius=>:R0, :sutherland_constant=>:C_s, :sutherland_temperature=>:T_s,
        :adaptive_dt=>:adaptive_dt, :lts=>:LTS, :dt=>:dt,
        :structured_comm_overlap=>:structured_comm_overlap, :implicit=>:implicit,
        :implicit_solver=>:implicit_solver, :gmres_m=>:gmres_m,
        :gmres_max_restarts=>:gmres_max_restarts, :gmres_tol=>:gmres_tol,
        :dual_time_dt_growth_limit=>:dual_time_dt_growth_limit, :implicit_cfl=>:implicit_CFL,
        :implicit_lusgs_sweeps=>:implicit_lusgs_sweeps, :dual_time=>:dual_time,
        :dual_time_sub_iters=>:dual_time_sub_iters, :dual_time_tol=>:dual_time_tol,
        :checkpoint=>:chk_out, :checkpoint_interval=>:step_chk, :restart=>:restart,
        :checkpoint_dir=>:checkpoint_dir, :viscous_order=>:viscous_order, :gg_blend=>:gg_blend,
        :hybrid_phi1=>:hybrid_ϕ1,
        :hybrid_phi2=>:hybrid_ϕ2, :hybrid_phi3=>:hybrid_ϕ3, :linear_phi=>:Linear_ϕ,
        :initial_state_mode=>:initial_state_mode, :face_quadrature=>:structured_face_quadrature,
    )
    parameters = Dict{String,Any}("step_chk"=>max_steps, "initial_state_mode"=>"legacy_point")
    for (option, parameter) in parameter_names
        haskey(options, option) && (parameters[String(parameter)] = getproperty(options, option))
    end
    haskey(options, :characteristic) && (parameters["reconstruction"] =
        getproperty(options, :characteristic) ? "eigen" : "conservative")
    for (name, value) in pairs(get(options, :parameters, NamedTuple()))
        parameters[String(name)] = value
    end
    min_ghosts = get(parameters, "ct_emf_scheme", 2) == 7 ? 6 : 4
    ghosts = max(min_ghosts, mesh_ng)
    precision = get(options, :precision, Float64)
    precision in (Float32, Float64) || throw(ArgumentError("benchmark precision must be Float32 or Float64"))
    layout = collect(get(options, :rank_layout, (1,1,1)))
    recorded_environment = Dict{String,Any}(
        String(key)=>String(value) for (key,value) in environment
        if key in Simflow.STRUCTURED_ENVIRONMENT_KEYS && key != "OPENCFD_DEVICE" && value !== nothing
    )
    document = Dict{String,Any}(
        "name"=>String(options.name), "initializer"=>String(get(options, :initializer, options.name)),
        "backend"=>Dict("mesh_type"=>"structured", "device"=>lowercase(get(environment, "OPENCFD_DEVICE", "cpu"))),
        "mesh"=>Dict("kind"=>"hdf5", "path"=>mesh, "cells"=>cells,
            "boundaries"=>Dict(zip(("xlo","xhi","ylo","yhi","zlo","zhi"),
                [boundary_names[face] for face in faces]))),
        "physics"=>Dict("equations"=>String(equations), "gamma"=>get(options,:gamma,1.4),
            "gas_constant"=>get(options,:gas_constant,1.0), "prandtl"=>get(options,:prandtl,0.72),
            "wall_temperature"=>get(options,:wall_temperature,1.0), "viscous"=>get(options,:viscous,false),
            "resistive"=>get(options,:resistive,false), "resistivity"=>get(options,:resistivity,0.0),
            "ct"=>get(options,:ct,false)),
        "numerics"=>Dict("order"=>7, "riemann"=>riemann_names[riemann_id],
            "cfl"=>get(options,:cfl,0.3)),
        "time"=>Dict("final_time"=>get(options,:final_time,0.1), "max_steps"=>max_steps,
            "output_interval"=>get(options,:output_interval,100)),
        "parallel"=>Dict("enabled"=>prod(layout)>1, "partitioner"=>"manual"),
        "output"=>Dict("directory"=>abspath(String(get(options,:output_directory,"PLT"))),
            "write"=>lowercase(get(environment,"OPENCFD_WRITE_OUTPUT",string(get(options,:write_output,true))))=="true"),
        "structured"=>Dict("precision"=>precision==Float32 ? "float32" : "float64",
            "ghost_width"=>ghosts, "periodic"=>collect(get(options,:periodic,(false,false,false))),
            "rank_layout"=>[layout], "parameters"=>parameters,
            "extensions"=>[abspath(joinpath(project_root,path)) for path in get(options,:extensions,String[])]),
    )
    isempty(recorded_environment) || (document["environment"] = recorded_environment)
    return Simflow.case_config_from_document(document)
end
