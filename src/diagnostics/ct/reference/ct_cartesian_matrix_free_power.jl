# Matrix-free Cartesian reference for the CT/Hodge adjoint identity.
#
# Face arrays contain one unique periodic face flux per cell and direction;
# edge arrays contain the corresponding oriented line-integrated EMFs.  This
# proves the local O(N) stencil that replaces dense H and C matrices.  It does
# not yet factor edge power into shared-face Poynting flux and Maxwell work.

using LinearAlgebra

@inline _ct_periodic_next(index, count) = index == count ? 1 : index + 1
@inline _ct_periodic_prev(index, count) = index == 1 ? count : index - 1

function ct_cartesian_faraday_candidate(
    phi_x, phi_y, phi_z, emf_x, emf_y, emf_z, dt,
)
    size(phi_x) == size(phi_y) == size(phi_z) == size(emf_x) ==
        size(emf_y) == size(emf_z) || throw(DimensionMismatch(
            "periodic Cartesian CT arrays must have identical dimensions",
        ))
    nx, ny, nz = size(phi_x)
    next_x = similar(phi_x); next_y = similar(phi_y); next_z = similar(phi_z)
    for k in 1:nz, j in 1:ny, i in 1:nx
        ip = _ct_periodic_next(i, nx)
        jp = _ct_periodic_next(j, ny)
        kp = _ct_periodic_next(k, nz)
        next_x[i,j,k] = phi_x[i,j,k] - dt*(
            emf_z[i,jp,k] - emf_z[i,j,k] -
            emf_y[i,j,kp] + emf_y[i,j,k]
        )
        next_y[i,j,k] = phi_y[i,j,k] - dt*(
            emf_x[i,j,kp] - emf_x[i,j,k] -
            emf_z[ip,j,k] + emf_z[i,j,k]
        )
        next_z[i,j,k] = phi_z[i,j,k] - dt*(
            emf_y[ip,j,k] - emf_y[i,j,k] -
            emf_x[i,jp,k] + emf_x[i,j,k]
        )
    end
    return next_x, next_y, next_z
end

function ct_cartesian_hodge_gradient(
    phi_x, phi_y, phi_z, volume, area_x, area_y, area_z, inv_mu0,
)
    size(phi_x) == size(phi_y) == size(phi_z) || throw(DimensionMismatch(
        "periodic Cartesian face-flux arrays must have identical dimensions",
    ))
    all(isfinite, (volume, area_x, area_y, area_z, inv_mu0)) ||
        throw(ArgumentError("Cartesian Hodge geometry must be finite"))
    volume > zero(volume) && area_x > zero(area_x) &&
        area_y > zero(area_y) && area_z > zero(area_z) &&
        inv_mu0 > zero(inv_mu0) || throw(ArgumentError(
            "Cartesian Hodge geometry must be positive",
        ))
    nx, ny, nz = size(phi_x)
    gx = similar(phi_x); gy = similar(phi_y); gz = similar(phi_z)
    cx = volume*inv_mu0/(4area_x^2)
    cy = volume*inv_mu0/(4area_y^2)
    cz = volume*inv_mu0/(4area_z^2)
    for k in 1:nz, j in 1:ny, i in 1:nx
        im = _ct_periodic_prev(i, nx)
        jm = _ct_periodic_prev(j, ny)
        km = _ct_periodic_prev(k, nz)
        gx[i,j,k] = cx*(
            phi_x[i,j,k] + phi_x[_ct_periodic_next(i,nx),j,k] +
            phi_x[im,j,k] + phi_x[i,j,k]
        )
        gy[i,j,k] = cy*(
            phi_y[i,j,k] + phi_y[i,_ct_periodic_next(j,ny),k] +
            phi_y[i,jm,k] + phi_y[i,j,k]
        )
        gz[i,j,k] = cz*(
            phi_z[i,j,k] + phi_z[i,j,_ct_periodic_next(k,nz)] +
            phi_z[i,j,km] + phi_z[i,j,k]
        )
    end
    return gx, gy, gz
end

function ct_cartesian_magnetic_energy(
    phi_x, phi_y, phi_z, volume, area_x, area_y, area_z, inv_mu0,
)
    size(phi_x) == size(phi_y) == size(phi_z) || throw(DimensionMismatch(
        "periodic Cartesian face-flux arrays must have identical dimensions",
    ))
    nx, ny, nz = size(phi_x)
    energy = zero(promote_type(
        eltype(phi_x), typeof(volume), typeof(inv_mu0),
    ))
    for k in 1:nz, j in 1:ny, i in 1:nx
        bx = (phi_x[i,j,k] +
              phi_x[_ct_periodic_next(i,nx),j,k])/(2area_x)
        by = (phi_y[i,j,k] +
              phi_y[i,_ct_periodic_next(j,ny),k])/(2area_y)
        bz = (phi_z[i,j,k] +
              phi_z[i,j,_ct_periodic_next(k,nz)])/(2area_z)
        energy += volume*inv_mu0*(bx*bx + by*by + bz*bz)/2
    end
    return energy
end

function ct_cartesian_edge_effort(gx, gy, gz)
    size(gx) == size(gy) == size(gz) || throw(DimensionMismatch(
        "Cartesian Hodge gradients must have identical dimensions",
    ))
    nx, ny, nz = size(gx)
    ex = similar(gx); ey = similar(gy); ez = similar(gz)
    for k in 1:nz, j in 1:ny, i in 1:nx
        im = _ct_periodic_prev(i, nx)
        jm = _ct_periodic_prev(j, ny)
        km = _ct_periodic_prev(k, nz)
        ex[i,j,k] = gy[i,j,km] - gy[i,j,k] +
                    gz[i,j,k] - gz[i,jm,k]
        ey[i,j,k] = gx[i,j,k] - gx[i,j,km] +
                    gz[im,j,k] - gz[i,j,k]
        ez[i,j,k] = gx[i,jm,k] - gx[i,j,k] +
                    gy[i,j,k] - gy[im,j,k]
    end
    return ex, ey, ez
end

function ct_cartesian_matrix_free_power_budget(
    before, after, edge_emf, dt,
    volume, area_x, area_y, area_z, inv_mu0,
)
    midpoint = ntuple(d -> (before[d] + after[d])/2, 3)
    delta = ntuple(d -> after[d] - before[d], 3)
    gradient = ct_cartesian_hodge_gradient(
        midpoint..., volume, area_x, area_y, area_z, inv_mu0,
    )
    effort = ct_cartesian_edge_effort(gradient...)
    energy_increment = sum(dot(gradient[d], delta[d]) for d in 1:3)
    adjoint_increment = -dt*sum(dot(edge_emf[d], effort[d]) for d in 1:3)
    direct_increment = ct_cartesian_magnetic_energy(
        after..., volume, area_x, area_y, area_z, inv_mu0,
    ) - ct_cartesian_magnetic_energy(
        before..., volume, area_x, area_y, area_z, inv_mu0,
    )
    return (;
        energy_increment, adjoint_increment, direct_increment,
        compatibility_residual=energy_increment-adjoint_increment,
        quadratic_residual=energy_increment-direct_increment,
        edge_effort=effort,
    )
end
