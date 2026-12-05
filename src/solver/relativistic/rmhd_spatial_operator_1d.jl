function _reference_spatial_operator(model::GammaLawRMHD{T}, primitive::Vector{SVector{8,T}},
    dx::T, boundary::Symbol, spatial_order::Int;
    riemann::Symbol=:hll, velocity_reconstruction::Symbol=:velocity,
    conservative::Union{Nothing,Vector{SVector{8,T}}}=nothing) where {T}
    (riemann === :hll || riemann === :hlld) || throw(ArgumentError("unsupported RMHD Riemann solver: $riemann"))
    _rmhd_validate_velocity_reconstruction(velocity_reconstruction)
    normal = SVector{3,T}(1, 0, 0)
    if spatial_order == 5
        faces = reconstruct_weno5(model, primitive; conservative, boundary, velocity_reconstruction)
        lower, upper = faces.lower_faces, faces.upper_faces
    elseif spatial_order == 2
        faces = reconstruct_muscl(model, primitive; boundary, velocity_reconstruction)
        lower, upper = faces.lower_faces, faces.upper_faces
    else
        lower = upper = primitive
    end
    max_speed = zero(T)
    for states in (lower, upper), state in states
        speeds = signal_speed_bounds(model, state, normal)
        max_speed = max(max_speed, abs(speeds[1]), abs(speeds[2]))
    end
    flux_fn = riemann === :hlld ? hlld_flux : hll_flux
    fluxes = Vector{SVector{8,T}}(undef, length(primitive) + 1)
    for face in 2:length(primitive)
        fluxes[face] = flux_fn(model, upper[face - 1], lower[face], normal)
    end
    if boundary == :periodic
        fluxes[1] = flux_fn(model, upper[end], lower[1], normal)
        fluxes[end] = fluxes[1]
    else
        fluxes[1], fluxes[end] = physical_flux(model, lower[1], normal), physical_flux(model, upper[end], normal)
    end
    derivative = [(fluxes[cell] - fluxes[cell + 1]) / dx for cell in eachindex(primitive)]
    return (; derivative, boundary_rate=fluxes[1] - fluxes[end], max_speed)
end
