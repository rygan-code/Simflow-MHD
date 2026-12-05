for (symbol,path) in (
    (:CT_CELL_LSQ_GEOMETRY_LOADED,("numerics","ct","magnetic","ct_cell_lsq_geometry.jl")),
    (:ct_stokes_update_i,("numerics","ct","magnetic","ct_stokes_update.jl")),
    (:ct_update_face_b_from_emf_kernel!,("numerics","ct","magnetic","ct_face_evolution.jl")),
    (:_structured_face_flux_difference,("numerics","operators","structured_face_difference.jl")),
    (:structured_rk_weight,("time","explicit","structured_rk_state.jl")),
    (:StructuredTaskRuntime,("solver","taskgraph","structured_task_graph.jl")),
    (:build_structured_explicit_rk3_task_graph,("solver","taskgraph","structured_task_catalog.jl")),
    (:StructuredTaskContext,("solver","taskgraph","structured_task_context.jl")),
)
    if !isdefined(@__MODULE__,symbol)
        Base.include(@__MODULE__,joinpath(@__DIR__,"..","..",path...))
    end
end

Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","core","relativistic","structured_stage_state.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","time","explicit","relativistic_stage_kernels.jl"))
if !isdefined(@__MODULE__,:_rmhd_stage_cell_magnetic)
    Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","numerics","ct","magnetic","rmhd_cell_magnetic.jl"))
end
Base.include(@__MODULE__,joinpath(@__DIR__,"..","runtime","relativistic_stage_recovery.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","runtime","relativistic_rk_callbacks.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","mesh","geometry","rmhd_cartesian_geometry.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","physics","boundary_conditions","rmhd_periodic_boundary.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","physics","initialization","rmhd_planar_state.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","physics","initialization","rmhd_volume_state.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_planar_transport.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_volume_transport.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_weno5_transport.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","parallel","halo","rmhd_halo_runtime.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_partition_transport.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","runtime","rmhd_partition_step.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","mesh","geometry","rmhd_curvilinear_geometry.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","core","relativistic","rmhd_multiblock_topology.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","numerics","fluxes","rmhd_curvilinear_transport.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","parallel","halo","rmhd_multiblock_sync.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","runtime","rmhd_multiblock_runtime.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","io","rmhd_multiblock_snapshot.jl"))
