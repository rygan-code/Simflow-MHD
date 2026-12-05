# Bind each node-local MPI rank before the solver creates any ROCArray.
using MPI
MPI.Init()
try
    case_dir=only(ARGS)
    isdir(case_dir) || error("expected two-level case directory: $case_dir")
    using Simflow
    cfg=Simflow.case_config_document(Simflow.load_case_directory(case_dir))
    environment=Dict{String,String}(ENV)
    merge!(environment,get(cfg,"environment",Dict{String,String}()))
    activation=try
        (backend=Simflow.activate_requested_device!(Symbol(cfg["backend"]["device"]);environment=environment),error="")
    catch exception
        (backend=:cpu,error=sprint(showerror,exception))
    end
    failed=MPI.Allreduce(!isempty(activation.error),MPI.LOR,MPI.COMM_WORLD)
    failed && error(isempty(activation.error) ? "backend activation failed on another rank" : activation.error)
    backend=activation.backend
    backend_codes=Dict(:cpu=>0,:cuda=>1,:rocm=>2)
    codes=MPI.Allgather(backend_codes[backend],MPI.COMM_WORLD)
    all(==(first(codes)),codes) || error("MPI ranks selected different backends")
    physical_device=Simflow.bind_mpi_device!(backend,Main;environment=environment)
    println("DEVICE_BIND rank=$(MPI.Comm_rank(MPI.COMM_WORLD)) backend=$backend physical_device=$physical_device")
    Simflow.run_case_cli(ARGS;project_root=abspath(joinpath(@__DIR__,"..","..")))
finally
    MPI.Finalized() || MPI.Finalize()
end
