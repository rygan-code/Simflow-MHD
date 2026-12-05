# Runge-Kutta state combinations and fused primitive refresh.

# Range: 1+NG -> N+NG
# Uses contravariant velocities (spectral radius) for correct CFL on curvilinear grids.
# λ_ξ = (|U_contra| + c) * Area / Vol  for each direction

function linComb_clip_prim(
    U, Un, Q, repair_count,
    NV, a::FT, b::FT, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+NG || j > nyp+NG || k > nzp+NG || i < NG+1 || j < NG+1 || k < NG+1
        return
    end

    # Step 1: RK linear combination  U = Un + a*(U - Un)
    # Equivalent to U = a*U + (1-a)*Un, but guaranteed exact when U==Un
    # (avoids systematic drift from FT(2/3)+FT(1/3) ≠ 1.0)
    for n = 1:NV
        @inbounds U[i, j, k, n] = Un[i, j, k, n] + a * (U[i, j, k, n] - Un[i, j, k, n])
    end

    @static if !(equation_type == :MHD && ct_mode)
        _finalize_structured_thermodynamics!(
            U,Q,repair_count,i,j,k)
    end
    return
end

# ── Ghost-only c2Prim: only operates on ghost cells, skipping interior ──
# Interior cells already have correct Q from c2Prim / linComb_clip_prim.
# In CT mode, physical ghosts are already populated by the boundary kernel. Their
# conservative energy is closed only after synchronized face-B recovery, so
# deriving pressure from U before that point would subtract magnetic energy from
# a hydro-only boundary carrier and manufacture a negative pressure.
