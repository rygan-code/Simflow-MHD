using TOML
p="LocalPreferences.toml";d=TOML.parsefile(p);d["CUDA_Runtime_jll"]["version"]="12.4"
open(p,"w") do io;TOML.print(io,d);end
using Pkg
Pkg.offline(true)
Pkg.instantiate(;update_registry=false)
using Simflow,CUDA,HDF5
println("Packages loaded; CUDA runtime selected: 12.4 (cached). Device validation remains in Slurm job.")
write("dependencies_ready.txt","ready with cached CUDA 12.4\n")
