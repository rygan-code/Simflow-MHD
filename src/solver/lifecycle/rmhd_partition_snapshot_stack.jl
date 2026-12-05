import HDF5: h5open

for (binding,file) in ((:CheckpointManager,"checkpoint_manager.jl"),(:RMHDCheckpointState,"rmhd_snapshot.jl"))
    if !isdefined(@__MODULE__,binding)
        Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","io",file))
    end
end
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","io","rmhd_partition_snapshot.jl"))
