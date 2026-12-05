include(joinpath(@__DIR__, "solver", "relativistic", "spatial_operator_1d.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "reference_stage_validation.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "reference_1d.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "rmhd_stage_validation.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "rmhd_spatial_operator_1d.jl"))
include(joinpath(@__DIR__, "solver", "relativistic", "rmhd_reference_1d.jl"))
function _rmhd_ct_spatial_operator(model::GammaLawRMHD{T}, state::MagneticCTState2D{T}, stage, order=1;
    riemann::Symbol=:hll, velocity_reconstruction::Symbol=:velocity) where {T}
    primitive = _recover_magnetic_stage(model, _ct_conservative(state), stage)
    cells_x, cells_y = size(primitive)
    (; faces_x, faces_y, edges) = _rmhd_planar_face_edges(
        model, primitive, state.x_flux, state.y_flux,
        (state.dy, state.dx), (state.dx, state.dy), order;
        riemann, velocity_reconstruction, cell_conservative=state.cell,
    )
    electric = map(edge -> edge.value,edges)
    curl = ct_curl_2d(electric)
    cell = similar(state.cell)
    for horizontal in 1:cells_x,vertical in 1:cells_y
        derivative = (faces_x[horizontal,vertical].flux-faces_x[mod1(horizontal+1,cells_x),vertical].flux)/state.dx+
            (faces_y[horizontal,vertical].flux-faces_y[horizontal,mod1(vertical+1,cells_y)].flux)/state.dy
        cell[horizontal,vertical] = SVector{6,T}(derivative[1:5]...,derivative[8])
    end
    derivative = MagneticCTState2D(cell,curl.x_flux,curl.y_flux,state.dx,state.dy)
    max_rate = maximum(edge -> edge.rate,edges)
    return (; derivative,boundary_rate=zero(SVector{6,T}),max_rate,electric)
end
include(joinpath(@__DIR__, "solver", "relativistic", "rmhd_reference_2d.jl"))
export evolve_reference_2d
export evolve_reference_1d
