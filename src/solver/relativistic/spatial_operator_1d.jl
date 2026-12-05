function _reference_spatial_operator(model::GammaLawSRHD{T}, primitive::Vector{SVector{5,T}},
    dx::T, boundary::Symbol, spatial_order::Int) where {T}
    normal = SVector{3,T}(one(T), zero(T), zero(T))
    if spatial_order == 2
        reconstructed = reconstruct_muscl(model, primitive; boundary=boundary)
        lower, upper = reconstructed.lower_faces, reconstructed.upper_faces
    else
        lower = upper = primitive
    end
    max_speed = zero(T)
    for states in (lower,upper), state in states
        speeds = characteristic_speeds(model,state,normal)
        max_speed = max(max_speed,abs(speeds[1]),abs(speeds[3]))
    end
    fluxes = Vector{SVector{5,T}}(undef, length(primitive)+1)
    for face in 2:length(primitive)
        fluxes[face] = hll_flux(model,upper[face-1],lower[face],normal)
    end
    if boundary == :periodic
        fluxes[1] = hll_flux(model,upper[end],lower[1],normal)
        fluxes[end] = fluxes[1]
    else
        fluxes[1] = physical_flux(model,lower[1],normal)
        fluxes[end] = physical_flux(model,upper[end],normal)
    end
    derivative = [(fluxes[cell]-fluxes[cell+1])/dx for cell in eachindex(primitive)]
    return (; derivative, boundary_rate=fluxes[1]-fluxes[end], max_speed)
end
