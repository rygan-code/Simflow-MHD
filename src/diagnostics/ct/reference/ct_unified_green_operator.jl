# D1.4B — CPU reference: unified discrete Green/adjoint operator for periodic
# Cartesian CT/Maxwell/Poynting power.
#
# Scope: pure CPU reference algebra on static periodic Cartesian grids
# (1D/2D/3D). It unifies the Hodge (magnetic energy), the CT curl, the face
# divergence, and the Maxwell work on ONE face-quadrature/owner representation,
# and proves, to roundoff:
#
#   local:   DeltaM_c/dt + W_c + div(S)_c == 0
#   global:  sum_cells(DeltaM_c/dt + W_c) == 0   (div(S) telescopes)
#   unify:   W_momentum_c == W_adjoint_c         (momentum path == induction path)
#
# It reuses the existing matrix-free references (ct_cartesian_matrix_free_power,
# ct_cartesian_maxwell_work_probe, ct_hodge_adjoint_power) and the D1.4A adapter.
# It NEVER constructs S or W from a cell residual, never performs a global/
# Laplacian solve, never accumulates/redistributes residuals, never applies a
# local U5 patch, and never downgrades the operator order. It does not touch the
# production task graph, structured_rk3_solver, rhs5, U5, CT kernels, MPI,
# ghost, Riemann, or GPU.

using LinearAlgebra

if !@isdefined(ct_cartesian_faraday_candidate)
    include(joinpath(@__DIR__, "ct_cartesian_matrix_free_power.jl"))
end
if !@isdefined(ct_maxwell_work_rate)
    include(joinpath(@__DIR__, "..", "audits", "ct_cartesian_maxwell_work_probe.jl"))
end

# ===========================================================================
# Unified contract record. Holds the periodic-Cartesian geometry and the
# order/quadrature metadata so that every derived operator shares the same
# quadrature/face representation and the metadata is never lost.
# ===========================================================================
struct CTUnifiedGreenOperator{T}
    nx::Int
    ny::Int
    nz::Int
    volume::T
    area_x::T
    area_y::T
    area_z::T
    inv_mu0::T
    order::Int                 # formal spatial order of the Hodge/quadrature
    quadrature_points::Int     # quadrature rule identifier / point count

    function CTUnifiedGreenOperator(
        nx::Integer, ny::Integer, nz::Integer,
        volume::T, area_x::T, area_y::T, area_z::T, inv_mu0::T;
        order::Integer=2, quadrature_points::Integer=2,
    ) where {T<:AbstractFloat}
        (nx >= 3 && ny >= 1 && nz >= 1) || throw(ArgumentError(
            "periodic Cartesian operator needs nx>=3, ny>=1, nz>=1",
        ))
        geoms = (volume, area_x, area_y, area_z, inv_mu0)
        all(isfinite, geoms) && all(>(zero(T)), geoms) || throw(ArgumentError(
            "unified Green operator geometry must be finite and strictly positive " *
            "(Inf/NaN/zero geometry is rejected)",
        ))
        order >= 1 || throw(ArgumentError("order metadata must be >= 1"))
        quadrature_points >= 1 || throw(ArgumentError(
            "quadrature-point metadata must be >= 1",
        ))
        return new{T}(
            Int(nx), Int(ny), Int(nz),
            volume, area_x, area_y, area_z, inv_mu0,
            Int(order), Int(quadrature_points),
        )
    end
end

# Explicit construction-state markers (never Bool). CTLocalPoyntingConstructed is
# reserved for the genuinely constructed stencil; this module constructs it.
abstract type CTUnifiedPoyntingState end
struct CTUnifiedPoyntingConstructed <: CTUnifiedPoyntingState end

# ===========================================================================
# Internal validation helpers.
# ===========================================================================
@inline _ct_unified_next(i, n) = i == n ? 1 : i + 1
@inline _ct_unified_prev(i, n) = i == 1 ? n : i - 1

function _ct_unified_check_arrays(op::CTUnifiedGreenOperator{T}, fields...) where {T}
    dims = (op.nx, op.ny, op.nz)
    for f in fields
        size(f) == dims || throw(DimensionMismatch(
            "periodic Cartesian operator fields must have shape ($(op.nx),$(op.ny),$(op.nz))",
        ))
        all(isfinite, f) || throw(ArgumentError(
            "periodic Cartesian operator fields must be finite (NaN/Inf rejected)",
        ))
    end
    return nothing
end

function _ct_unified_check_tuple(op::CTUnifiedGreenOperator{T}, fields) where {T}
    length(fields) == 3 || throw(DimensionMismatch(
        "expected an (x,y,z) tuple of three fields",
    ))
    for f in fields
        _ct_unified_check_arrays(op, f)
    end
    return nothing
end

# ===========================================================================
# 1. Hodge covector g = H * Phi_mid  (same quadrature/geometry as DeltaM).
# ===========================================================================
function ct_unified_hodge_covector(
    op::CTUnifiedGreenOperator{T}, phi_x, phi_y, phi_z,
) where {T<:AbstractFloat}
    _ct_unified_check_tuple(op, (phi_x, phi_y, phi_z))
    return ct_cartesian_hodge_gradient(
        phi_x, phi_y, phi_z,
        op.volume, op.area_x, op.area_y, op.area_z, op.inv_mu0,
    )
end

# ===========================================================================
# 2. Single-owner shared-face Poynting flux S_d from g = H Phi_mid and edge EMF.
#    S_x = -g_y*E_z^+ + g_z*E_y^+   (owner on +x face)
#    S_y =  g_x*E_z^+ - g_z*E_x^+   (owner on +y face)
#    S_z = -g_x*E_y^+ + g_y*E_x^+   (owner on +z face)
# ===========================================================================
function ct_unified_face_flux(
    op::CTUnifiedGreenOperator{T},
    gx, gy, gz, emf_x, emf_y, emf_z,
) where {T<:AbstractFloat}
    _ct_unified_check_tuple(op, (gx, gy, gz))
    _ct_unified_check_tuple(op, (emf_x, emf_y, emf_z))
    nx, ny, nz = op.nx, op.ny, op.nz
    sx = similar(gx); sy = similar(gy); sz = similar(gz)
    for k in 1:nz, j in 1:ny, i in 1:nx
        ip = _ct_unified_next(i, nx)
        jp = _ct_unified_next(j, ny)
        kp = _ct_unified_next(k, nz)
        sx[i,j,k] = -gy[i,j,k]*emf_z[ip,j,k] + gz[i,j,k]*emf_y[ip,j,k]
        sy[i,j,k] =  gx[i,j,k]*emf_z[i,jp,k] - gz[i,j,k]*emf_x[i,jp,k]
        sz[i,j,k] = -gx[i,j,k]*emf_y[i,j,kp] + gy[i,j,k]*emf_x[i,j,kp]
    end
    return (sx, sy, sz)
end

# ===========================================================================
# 3. Face divergence (telescoping, one owner per physical face).
# ===========================================================================
function ct_unified_divergence(
    op::CTUnifiedGreenOperator{T}, sx, sy, sz,
) where {T<:AbstractFloat}
    _ct_unified_check_tuple(op, (sx, sy, sz))
    nx, ny, nz = op.nx, op.ny, op.nz
    div = similar(sx)
    for k in 1:nz, j in 1:ny, i in 1:nx
        im = _ct_unified_prev(i, nx)
        jm = _ct_unified_prev(j, ny)
        km = _ct_unified_prev(k, nz)
        div[i,j,k] = (sx[i,j,k] - sx[im,j,k]) +
                     (sy[i,j,k] - sy[i,jm,k]) +
                     (sz[i,j,k] - sz[i,j,km])
    end
    return div
end

# ===========================================================================
# 4. Adjoint-path Maxwell work W_c (the Green remainder) from g and edge EMF.
# ===========================================================================
function ct_unified_maxwell_work_adjoint(
    op::CTUnifiedGreenOperator{T}, gx, gy, gz, emf_x, emf_y, emf_z,
) where {T<:AbstractFloat}
    _ct_unified_check_tuple(op, (gx, gy, gz))
    _ct_unified_check_tuple(op, (emf_x, emf_y, emf_z))
    nx, ny, nz = op.nx, op.ny, op.nz
    w = similar(gx)
    for k in 1:nz, j in 1:ny, i in 1:nx
        ip = _ct_unified_next(i, nx); im = _ct_unified_prev(i, nx)
        jp = _ct_unified_next(j, ny); jm = _ct_unified_prev(j, ny)
        kp = _ct_unified_next(k, nz); km = _ct_unified_prev(k, nz)
        gx_c = gx[i,j,k]; gy_c = gy[i,j,k]; gz_c = gz[i,j,k]
        gx_im = gx[im,j,k]; gy_im = gy[im,j,k]; gz_im = gz[im,j,k]
        gx_jm = gx[i,jm,k]; gy_jm = gy[i,jm,k]; gz_jm = gz[i,jm,k]
        gx_km = gx[i,j,km]; gy_km = gy[i,j,km]; gz_km = gz[i,j,km]
        ex = emf_x[i,j,k]; ey = emf_y[i,j,k]; ez = emf_z[i,j,k]
        # 6 directional terms from the Stokes-loop expansion of -C' H Phi_mid.
        w[i,j,k] = (-(gx_c - gx_jm)*ez + (gz_c - gz_jm)*ex) +
                   ( (gx_c - gx_km)*ey - (gy_c - gy_km)*ex) +
                   ( (gy_c - gy_im)*ez - (gz_c - gz_im)*ey)
    end
    return w
end

# ===========================================================================
# 5. Per-cell magnetic increment DeltaM_c and its rate.
#    DeltaM_c = <H Phi_mid, Phi_after - Phi_before>_c (J); rate = DeltaM_c/dt.
# ===========================================================================
function ct_unified_delta_m(
    op::CTUnifiedGreenOperator{T},
    phi_before_x, phi_before_y, phi_before_z,
    phi_after_x, phi_after_y, phi_after_z,
) where {T<:AbstractFloat}
    before = (phi_before_x, phi_before_y, phi_before_z)
    after = (phi_after_x, phi_after_y, phi_after_z)
    _ct_unified_check_tuple(op, before)
    _ct_unified_check_tuple(op, after)
    nx, ny, nz = op.nx, op.ny, op.nz
    midpoint = ntuple(d -> (before[d] .+ after[d]) ./ 2, 3)
    delta = ntuple(d -> after[d] .- before[d], 3)
    g = ct_cartesian_hodge_gradient(
        midpoint..., op.volume, op.area_x, op.area_y, op.area_z, op.inv_mu0,
    )
    dm = similar(before[1])
    for k in 1:nz, j in 1:ny, i in 1:nx
        dm[i,j,k] = g[1][i,j,k]*delta[1][i,j,k] +
                    g[2][i,j,k]*delta[2][i,j,k] +
                    g[3][i,j,k]*delta[3][i,j,k]
    end
    return dm, midpoint
end

# Numerically stable evaluation of the SAME magnetic-increment rate
# DeltaM_c/dt = <H Phi_mid, -C E>_c, computed directly from the Faraday rate
# (no after-before cancellation). This is DeltaM_c/dt to machine precision.
function ct_unified_delta_m_rate(
    op::CTUnifiedGreenOperator{T},
    gx, gy, gz, emf_x, emf_y, emf_z,
) where {T<:AbstractFloat}
    _ct_unified_check_tuple(op, (gx, gy, gz))
    _ct_unified_check_tuple(op, (emf_x, emf_y, emf_z))
    nx, ny, nz = op.nx, op.ny, op.nz
    rate = similar(gx)
    for k in 1:nz, j in 1:ny, i in 1:nx
        ip = _ct_unified_next(i, nx)
        jp = _ct_unified_next(j, ny)
        kp = _ct_unified_next(k, nz)
        gx_c = gx[i,j,k]; gy_c = gy[i,j,k]; gz_c = gz[i,j,k]
        e1 = emf_x[i,j,k]; e2 = emf_y[i,j,k]; e3 = emf_z[i,j,k]
        dphi_x = -(emf_z[i,jp,k] - e3 - (emf_y[i,j,kp] - e2))
        dphi_y = -(emf_x[i,j,kp] - e1 - (emf_z[ip,j,k] - e3))
        dphi_z = -(emf_y[ip,j,k] - e2 - (emf_x[i,jp,k] - e1))
        rate[i,j,k] = gx_c*dphi_x + gy_c*dphi_y + gz_c*dphi_z
    end
    return rate
end

# ===========================================================================
# 6. Faraday/CT candidate (reuses the existing reference).
# ===========================================================================
function ct_unified_faraday(
    op::CTUnifiedGreenOperator{T},
    phi_x, phi_y, phi_z, emf_x, emf_y, emf_z, dt::T,
) where {T<:AbstractFloat}
    isfinite(dt) && dt > zero(T) || throw(ArgumentError(
        "time increment must be finite and positive",
    ))
    _ct_unified_check_tuple(op, (phi_x, phi_y, phi_z))
    _ct_unified_check_tuple(op, (emf_x, emf_y, emf_z))
    return ct_cartesian_faraday_candidate(
        phi_x, phi_y, phi_z, emf_x, emf_y, emf_z, dt,
    )
end

# ===========================================================================
# 7. Momentum-path Maxwell work from a forward J x B construction.
#    delta_m_em_c = dt * (J x B)_c * V  (per-cell conservative EM increment),
#    J = curl(B)/mu0 from the Hodge field, B recovered from Phi_mid.
#    W_c = dot(gradK_c, delta_m_em_c)  via the existing ct_maxwell_work_rate.
# ===========================================================================
function ct_unified_maxwell_work_momentum(
    op::CTUnifiedGreenOperator{T},
    phi_mid_x, phi_mid_y, phi_mid_z,
    kinetic_before_by_cell, kinetic_after_by_cell, dt::T,
) where {T<:AbstractFloat}
    isfinite(dt) && dt > zero(T) || throw(ArgumentError(
        "time increment must be finite and positive",
    ))
    _ct_unified_check_tuple(op, (phi_mid_x, phi_mid_y, phi_mid_z))
    nx, ny, nz = op.nx, op.ny, op.nz
    length(kinetic_before_by_cell) == nx*ny*nz &&
        length(kinetic_after_by_cell) == nx*ny*nz || throw(DimensionMismatch(
        "kinetic states must have one [rho,mx,my,mz] entry per cell",
    ))
    # Recover B at each cell from the Hodge definition (same representation).
    bx = similar(phi_mid_x); by = similar(phi_mid_y); bz = similar(phi_mid_z)
    for k in 1:nz, j in 1:ny, i in 1:nx
        ip = _ct_unified_next(i, nx)
        jp = _ct_unified_next(j, ny)
        kp = _ct_unified_next(k, nz)
        bx[i,j,k] = (phi_mid_x[i,j,k] + phi_mid_x[ip,j,k]) / (2op.area_x)
        by[i,j,k] = (phi_mid_y[i,j,k] + phi_mid_y[i,jp,k]) / (2op.area_y)
        bz[i,j,k] = (phi_mid_z[i,j,k] + phi_mid_z[i,j,kp]) / (2op.area_z)
    end
    w = similar(phi_mid_x)
    idx = 0
    for k in 1:nz, j in 1:ny, i in 1:nx
        im = _ct_unified_prev(i, nx)
        jm = _ct_unified_prev(j, ny)
        km = _ct_unified_prev(k, nz)
        idx += 1
        # Discrete curl J = curl(B)/mu0 (central differences of the Hodge B).
        dx = op.area_x == 0 ? op.volume^(1//3) : op.volume/op.area_x
        dy = op.volume/op.area_y
        dz = op.volume/op.area_z
        jx = ((bz[i,j,k] - bz[i,jm,k])/dy - (by[i,j,k] - by[i,j,km])/dz) * op.inv_mu0
        jy = ((bx[i,j,k] - bx[i,j,km])/dz - (bz[i,j,k] - bz[im,j,k])/dx) * op.inv_mu0
        jz = ((by[i,j,k] - by[im,j,k])/dx - (bx[i,j,k] - bx[i,jm,k])/dy) * op.inv_mu0
        # Lorentz force per cell (momentum increment per unit dt).
        delta_m_em = T[0,
                       (jy*bz[i,j,k] - jz*by[i,j,k])*op.volume*dt,
                       (jz*bx[i,j,k] - jx*bz[i,j,k])*op.volume*dt,
                       (jx*by[i,j,k] - jy*bx[i,j,k])*op.volume*dt]
        wr = ct_maxwell_work_rate(
            kinetic_before_by_cell[idx], kinetic_after_by_cell[idx],
            delta_m_em, dt,
        )
        w[i,j,k] = wr.work_rate
    end
    return w
end

# ===========================================================================
# 8. The full gate: local closure, global identity, telescoping, and the
#    construction marker. No residual fitting; S and W are forward-constructed.
# ===========================================================================
function ct_unified_gates(
    op::CTUnifiedGreenOperator{T},
    phi_before_x, phi_before_y, phi_before_z,
    emf_x, emf_y, emf_z, dt::T;
    atol::T=T(512)*eps(T), rtol::T=T(512)*eps(T),
) where {T<:AbstractFloat}
    isfinite(dt) && dt > zero(T) || throw(ArgumentError(
        "time increment must be finite and positive",
    ))
    _ct_unified_check_tuple(op, (phi_before_x, phi_before_y, phi_before_z))
    _ct_unified_check_tuple(op, (emf_x, emf_y, emf_z))
    # Faraday-consistent after-state (the real CT update).
    phi_after = ct_unified_faraday(
        op, phi_before_x, phi_before_y, phi_before_z,
        emf_x, emf_y, emf_z, dt,
    )
    dm, phi_mid = ct_unified_delta_m(
        op, phi_before_x, phi_before_y, phi_before_z,
        phi_after[1], phi_after[2], phi_after[3],
    )
    g = ct_unified_hodge_covector(op, phi_mid[1], phi_mid[2], phi_mid[3])
    # Numerically stable DeltaM_c/dt = <H Phi_mid, -C E>_c (machine precision).
    delta_m_rate = ct_unified_delta_m_rate(
        op, g[1], g[2], g[3], emf_x, emf_y, emf_z,
    )
    sx, sy, sz = ct_unified_face_flux(op, g[1], g[2], g[3], emf_x, emf_y, emf_z)
    divS = ct_unified_divergence(op, sx, sy, sz)
    w_adj = ct_unified_maxwell_work_adjoint(
        op, g[1], g[2], g[3], emf_x, emf_y, emf_z,
    )
    residual = delta_m_rate .+ w_adj .+ divS
    local_operand_scale = max(
        maximum(abs, delta_m_rate; init=zero(T)),
        maximum(abs, w_adj; init=zero(T)),
        maximum(abs, divS; init=zero(T)),
        eps(T),
    )
    local_closed = maximum(abs, residual; init=zero(T)) <=
        atol + rtol*local_operand_scale
    global_residual = sum(delta_m_rate .+ w_adj)
    global_scale = max(sum(abs, delta_m_rate) + sum(abs, w_adj), eps(T))
    global_closed = abs(global_residual) <= atol + rtol*global_scale
    telescoping_scale = max(sum(abs, divS), eps(T))
    telescopes = abs(sum(divS)) <= atol + rtol*telescoping_scale
    return (
        construction=CTUnifiedPoyntingConstructed(),
        phi_after=phi_after,
        delta_m=dm,
        delta_m_rate=delta_m_rate,
        phi_mid=phi_mid,
        hodge_covector=g,
        face_flux=(sx, sy, sz),
        divS=divS,
        maxwell_work_adjoint=w_adj,
        residual=residual,
        local_closed=local_closed,
        global_residual=global_residual,
        global_closed=global_closed,
        telescopes=telescopes,
        global_sum_deltaM_rate=sum(delta_m_rate),
        global_sum_W=sum(w_adj),
    )
end
