function _ct_combination(base::MagneticCTState2D, base_weight, stage,
    stage_weight, derivative, derivative_weight)
    return MagneticCTState2D(
        _rk_combination(base.cell,base_weight,stage.cell,stage_weight,derivative.cell,derivative_weight),
        _rk_combination(base.x_flux,base_weight,stage.x_flux,stage_weight,derivative.x_flux,derivative_weight),
        _rk_combination(base.y_flux,base_weight,stage.y_flux,stage_weight,derivative.y_flux,derivative_weight),
        base.dx,base.dy)
end
