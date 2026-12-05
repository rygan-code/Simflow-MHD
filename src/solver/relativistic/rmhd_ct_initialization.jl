function magnetic_ct_state(model::GammaLawRMHD{T}, primitive::Matrix{SVector{8,T}};
    dx::T,dy::T,x_flux::Matrix{T},y_flux::Matrix{T}) where {T}
    conservative = primitive_to_conservative.(Ref(model),primitive)
    cell = map(state -> SVector{6,T}(state[1:5]...,state[8]),conservative)
    state = MagneticCTState2D(cell,copy(x_flux),copy(y_flux),dx,dy)
    _check_ct_layout(state)
    for horizontal in axes(cell,1), vertical in axes(cell,2)
        supplied = _magnetic_part(primitive[horizontal,vertical])
        face_field = _ct_cell_field(state,horizontal,vertical)
        all(abs(supplied[component]-face_field[component]) <= T(64)*eps(T)*
            max(abs(supplied[component]),abs(face_field[component])) for component in 1:2) ||
            throw(ArgumentError("initial cell B must match the prescribed face-flux averages"))
    end
    _check_ct_divergence(state)
    return state
end
