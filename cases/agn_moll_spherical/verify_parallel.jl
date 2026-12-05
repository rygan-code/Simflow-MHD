# Launcher preserves MPI.jl's library environment on Windows and Linux.
using MPI
root=abspath(joinpath(@__DIR__,"..",".."))
length(ARGS)==1 || error("supply prepared parallel_case directory")
cmd=`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$root $(joinpath(@__DIR__,"run_parallel.jl")) $(ARGS[1])`
process = run(ignorestatus(cmd))
success(process) || error("MPI verification exited with code $(process.exitcode); see solver log")
