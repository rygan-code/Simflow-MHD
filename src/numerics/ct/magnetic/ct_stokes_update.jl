@inline ct_stokes_update_i(phi, ej_lo, ej_hi, ek_lo, ek_hi, dt) =
    phi - dt * ((ek_hi - ek_lo) - (ej_hi - ej_lo))

@inline ct_stokes_update_j(phi, ei_lo, ei_hi, ek_lo, ek_hi, dt) =
    phi - dt * ((ei_hi - ei_lo) - (ek_hi - ek_lo))

@inline ct_stokes_update_k(phi, ei_lo, ei_hi, ej_lo, ej_hi, dt) =
    phi - dt * ((ej_hi - ej_lo) - (ei_hi - ei_lo))
