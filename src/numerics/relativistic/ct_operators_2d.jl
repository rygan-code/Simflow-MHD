function ct_divergence(state::MagneticCTState2D)
    cells_x,cells_y = size(state.cell)
    return [(state.x_flux[mod1(horizontal+1,cells_x),vertical]-state.x_flux[horizontal,vertical]+
        state.y_flux[horizontal,mod1(vertical+1,cells_y)]-state.y_flux[horizontal,vertical])/(state.dx*state.dy)
        for horizontal in 1:cells_x, vertical in 1:cells_y]
end

function _check_ct_divergence(state::MagneticCTState2D{T}) where {T}
    flux_scale = max(maximum(abs,state.x_flux),maximum(abs,state.y_flux))
    maximum(abs,ct_divergence(state)) <= T(512)*eps(T)*flux_scale/(state.dx*state.dy) ||
        throw(ArgumentError("initial face fluxes violate the discrete magnetic divergence constraint"))
end

function ct_curl_2d(electric::Matrix{T}) where {T}
    cells_x,cells_y = size(electric)
    x_flux = [ct_stokes_update_i(zero(T),zero(T),zero(T),
        electric[horizontal,vertical],electric[horizontal,mod1(vertical+1,cells_y)],one(T))
        for horizontal in 1:cells_x, vertical in 1:cells_y]
    y_flux = [ct_stokes_update_j(zero(T),zero(T),zero(T),
        electric[horizontal,vertical],electric[mod1(horizontal+1,cells_x),vertical],one(T))
        for horizontal in 1:cells_x, vertical in 1:cells_y]
    return (; x_flux,y_flux)
end

function ct_fluxes_from_potential(potential::Matrix{T};dx::T,dy::T,
    mean_field::SVector{2,T}=zero(SVector{2,T})) where {T}
    isfinite(dx) && dx > 0 && isfinite(dy) && dy > 0 || throw(ArgumentError("invalid CT spacing"))
    all(isfinite,potential) && all(isfinite,mean_field) || throw(ArgumentError("nonfinite CT initial data"))
    curl = ct_curl_2d(potential)
    return (x_flux=mean_field[1]*dy .- curl.x_flux,y_flux=mean_field[2]*dx .- curl.y_flux)
end
