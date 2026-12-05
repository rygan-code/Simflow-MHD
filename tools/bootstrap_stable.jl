using Pkg

# Instantiate the committed versioned lock. Updating dependencies is an explicit
# catalog/lock change followed by validation, never part of normal startup.
Pkg.instantiate(; allow_autoprecomp=false)
Pkg.precompile(["Simflow", "MPI", "HDF5", "CUDA"]; strict=true)
println("SIMFLOW_STABLE_BOOTSTRAP_COMPLETE")
