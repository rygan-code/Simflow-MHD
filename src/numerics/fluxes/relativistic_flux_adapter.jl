using StaticArrays, LinearAlgebra

if !@isdefined(MHDFluxResult)
    Base.include(@__MODULE__,joinpath(@__DIR__,"mhd_flux_contract.jl"))
end
if !@isdefined(CT_FACE_FLUX_GEOMETRY_LOADED)
    Base.include(@__MODULE__,joinpath(@__DIR__,"..","ct","magnetic","ct_face_flux_geometry.jl"))
end

Base.include(@__MODULE__,joinpath(@__DIR__,"relativistic_hll_contract.jl"))
Base.include(@__MODULE__,joinpath(@__DIR__,"relativistic_structured_face.jl"))
