# Benchmark-local low-beta variant of the 2-D Orszag-Tang initial state.
#
# The vortex geometry, density, and velocity are unchanged. Only the pressure
# and magnetic-field amplitudes are scaled:
#
#     p -> p_factor * p
#     B -> B_factor * B
#
# This preserves the periodic OTv geometry while moving strong-field cells into
# the carrier-branch criterion
#
#     primary_internal < CT_DUAL_E_CONDITION_ENTER * (K + M).
#
# The hook is read-only with respect to solver source; it rewrites the already
# initialized state and the matching RK base/carrier buffers before the first
# observation. It is a no-op unless at least one factor differs from 1.

function _ot_lowbeta_factor(name)
    raw = lowercase(strip(get(ENV, name, "1.0")))
    value = tryparse(Float64, raw)
    (value === nothing || !isfinite(value) || !(value > 0.0)) && return 1.0
    return value
end

function apply_ot_lowbeta_initial_state!(blocks)
    b_factor = _ot_lowbeta_factor("OT2D_LOWBETA_B_FACTOR")
    p_factor = _ot_lowbeta_factor("OT2D_LOWBETA_P_FACTOR")
    (b_factor == 1.0 && p_factor == 1.0) && return nothing
    gamma_local = Float64(γ)
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        q_h = Array(b.Q)
        u_h = Array(b.U)
        un_h = Array(b.Un)
        for k in axes(q_h, 3), j in axes(q_h, 2), i in axes(q_h, 1)
            rho = Float64(q_h[i,j,k,1])
            u = Float64(q_h[i,j,k,2])
            v = Float64(q_h[i,j,k,3])
            w = Float64(q_h[i,j,k,4])
            pressure = Float64(q_h[i,j,k,5]) * p_factor
            bx = Float64(q_h[i,j,k,7]) * b_factor
            by = Float64(q_h[i,j,k,8]) * b_factor
            bz = Float64(q_h[i,j,k,9]) * b_factor
            q_h[i,j,k,5] = pressure
            q_h[i,j,k,6] = pressure / (rho * Rg)
            q_h[i,j,k,7] = bx
            q_h[i,j,k,8] = by
            q_h[i,j,k,9] = bz
            energy = mhd_energy_density_from_primitive(
                rho, u, v, w, pressure, bx, by, bz,
            )
            u_h[i,j,k,5] = energy
            un_h[i,j,k,5] = energy
        end
        copyto!(b.Q, q_h)
        copyto!(b.U, u_h)
        copyto!(b.Un, un_h)
        b.Bx_face === nothing || (b.Bx_face .*= FT(b_factor))
        b.By_face === nothing || (b.By_face .*= FT(b_factor))
        b.Bz_face === nothing || (b.Bz_face .*= FT(b_factor))
        b.Bx_face_n === nothing || (b.Bx_face_n .*= FT(b_factor))
        b.By_face_n === nothing || (b.By_face_n .*= FT(b_factor))
        b.Bz_face_n === nothing || (b.Bz_face_n .*= FT(b_factor))
        b.rho_e_aux === nothing || (b.rho_e_aux .*= FT(p_factor))
        b.rho_e_aux_n === nothing || (b.rho_e_aux_n .*= FT(p_factor))
        b.rho_e_aux_stage === nothing || (b.rho_e_aux_stage .*= FT(p_factor))
    end
    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        println(
            "OT2D_LOWBETA_INIT b_factor=", b_factor,
            " p_factor=", p_factor,
            " branch_criterion=", Float64(CT_DUAL_E_CONDITION_ENTER),
        )
        flush(stdout)
    end
    return nothing
end
