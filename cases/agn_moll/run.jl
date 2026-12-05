using Simflow, TOML, Dates
const ROOT=abspath(joinpath(@__DIR__,"..",".."))
function main(args=ARGS)
    rotating=!("--control" in args)
    stop="--smoke" in args ? 0.004 : 0.2
    out=joinpath(@__DIR__,"outputs","$(rotating ? "rotation" : "control")-"*Dates.format(now(),"yyyymmdd-HHMMSS-sss"))
    mkpath(out)
    cp(joinpath(@__DIR__,"extension.jl"),joinpath(out,"extension.jl"))
    open(joinpath(out,"options.toml"),"w") do io
        TOML.print(io,Dict("rotating"=>rotating,"target_time"=>stop))
    end
    doc=Dict{String,Any}(
        "name"=>"agn_moll_open_pilot","initializer"=>"Custom",
        "backend"=>Dict("mesh_type"=>"structured","device"=>"cpu"),
        "mesh"=>Dict("kind"=>"cartesian","cells"=>[16,16,32],"lower"=>[-1.,-1.,5.],"upper"=>[1.,1.,9.],
            "boundaries"=>Dict(face=>"zero_gradient" for face in ("xlo","xhi","ylo","yhi","zlo","zhi"))),
        "physics"=>Dict("equations"=>"MHD","gamma"=>5/3,"gas_constant"=>1.,"viscous"=>false,"resistive"=>false,"ct"=>true),
        "numerics"=>Dict("order"=>7,"riemann"=>"hlld","cfl"=>0.2,"density_floor"=>1e-10,"pressure_floor"=>1e-10),
        "time"=>Dict("final_time"=>stop,"max_steps"=>1000,"output_interval"=>20),
        "parallel"=>Dict("enabled"=>false,"partitioner"=>"manual"),
        "output"=>Dict("directory"=>joinpath(out,"PLT"),"write"=>true),
        "structured"=>Dict("precision"=>"float64","ghost_width"=>4,"periodic"=>[false,false,false],"rank_layout"=>[[1,1,1]],
            "extensions"=>[joinpath(out,"extension.jl")],
            "parameters"=>Dict("initial_state_mode"=>"legacy_point","ct_characteristic_reconstruction"=>2,
                "ct_emf_scheme"=>2,"ct_first_order_flux_correction"=>true,"structured_face_quadrature"=>2,"adaptive_dt"=>false,"dt"=>0.001,
                "debug_nan"=>true,"flow_forcing"=>false,"filtering"=>false,"diagnostic_file"=>joinpath(out,"diagnostics.csv"))))
    open(joinpath(out,"requested_case.toml"),"w") do io; TOML.print(io,doc); end
    result=Simflow.run_case!(Simflow.case_config_from_document(doc);project_root=ROOT)
    result.time>=stop*(1-1e-10) || error("Incomplete integration: $out")
    write(joinpath(out,"completed.txt"),"time=$(result.time) steps=$(result.steps)\n")
    println("AGN_OUTPUT=$out")
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
