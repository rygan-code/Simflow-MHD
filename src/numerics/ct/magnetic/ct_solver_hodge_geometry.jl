# Metric-aware face-power construction shared by production and capture.
if !@isdefined(CTLocalFaceHodgeEnergy)
    include(joinpath(@__DIR__, "ct_local_face_hodge.jl"))
end

# ===========================================================================
# Real-data extraction (host / CPU readback path).
# ===========================================================================
"""Six oriented owner-cell face fluxes at the RK-stage midpoint."""
@inline function ct_solver_hodge_phi_mid(
    bx, bx_n, by, by_n, bz, bz_n, ng,
    i::Integer, j::Integer, k::Integer,
)
    ii = i + ng; jj = j + ng; kk = k + ng
    phi_px = FT(0.5) * (bx[ii+1, jj, kk]   + bx_n[ii+1, jj, kk])
    # Face arrays carry globally +axis oriented fluxes.  The Hodge rows are
    # owner-cell outward faces, so the lower (-axis) faces must be negated
    # together with their area vectors.
    phi_nx = -FT(0.5) * (bx[ii,   jj, kk]   + bx_n[ii,   jj, kk])
    phi_py = FT(0.5) * (by[ii,   jj+1, kk] + by_n[ii,   jj+1, kk])
    phi_ny = -FT(0.5) * (by[ii,   jj, kk]   + by_n[ii,   jj, kk])
    phi_pz = FT(0.5) * (bz[ii,   jj, kk+1] + bz_n[ii,   jj, kk+1])
    phi_nz = -FT(0.5) * (bz[ii,   jj, kk]   + bz_n[ii, jj, kk])
    return (phi_px, phi_nx, phi_py, phi_ny, phi_pz, phi_nz)
end

"""Six oriented owner-cell face-area vectors (outward normal x area)."""
@inline function ct_solver_hodge_area_vectors(
    Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk, ng,
    i::Integer, j::Integer, k::Integer,
)
    ii = i + ng; jj = j + ng; kk = k + ng
    ax = Areai[ii+1, jj, kk];   avx   = (nxi[ii+1,jj,kk], nyi[ii+1,jj,kk], nzi[ii+1,jj,kk])
    axm = Areai[ii,   jj, kk];  avxm  = (nxi[ii,jj,kk],   nyi[ii,jj,kk],   nzi[ii,jj,kk])
    ay = Areaj[ii, jj+1, kk];   avy   = (nxj[ii,jj+1,kk], nyj[ii,jj+1,kk], nzj[ii,jj+1,kk])
    aym = Areaj[ii, jj,   kk];  avym  = (nxj[ii,jj,kk],   nyj[ii,jj,kk],   nzj[ii,jj,kk])
    az = Areak[ii, jj, kk+1];   avz   = (nxk[ii,jj,kk+1], nyk[ii,jj,kk+1], nzk[ii,jj,kk+1])
    azm = Areak[ii, jj, kk];    avzm  = (nxk[ii,jj,kk],   nyk[ii,jj,kk],   nzk[ii,jj,kk])
    v = Matrix{FT}(undef, 6, 3)
    v[1, :] .= (ax*avx[1], ax*avx[2], ax*avx[3])
    v[2, :] .= (-axm*avxm[1], -axm*avxm[2], -axm*avxm[3])
    v[3, :] .= (ay*avy[1], ay*avy[2], ay*avy[3])
    v[4, :] .= (-aym*avym[1], -aym*avym[2], -aym*avym[3])
    v[5, :] .= (az*avz[1], az*avz[2], az*avz[3])
    v[6, :] .= (-azm*avzm[1], -azm*avzm[2], -azm*avzm[3])
    return v
end

"""Return the magnetic-energy covector used by the face-power contraction.

`ct_local_face_recover` returns the recovered magnetic induction ``B``.  The
shared-face power, however, is the Poynting power
``(E x B) / mu0``; therefore this solver-facing covector is explicitly
``inv_mu0 * B``.  Keeping the factor here makes the local reference operator
and the production Riemann electromagnetic energy flux use the same SI
normalization without changing the generic magnetic-field recovery API.
"""
function ct_solver_hodge_covector(
    phi_mid::NTuple{6,FT}, area_vectors::AbstractMatrix{FT}, volume::FT,
    inv_mu0::FT,
)
    op = CTLocalFaceHodgeEnergy(area_vectors, volume, inv_mu0)
    b = ct_local_face_recover(op, collect(phi_mid))
    return ntuple(d -> inv_mu0 * b[d], 3)
end

# ===========================================================================
# Solver-block field normalization.  The focused fixture uses (nx,ny,nz) while
# the REAL production Block (structured_solver.jl) stores (Nx,Ny,Nz).  The
# capture reads dimensions through these accessors so both layouts work.
# ===========================================================================
_ct_solver_hodge_nx(b) = hasproperty(b, :nx) ? Int(b.nx) : Int(b.Nx)
_ct_solver_hodge_ny(b) = hasproperty(b, :ny) ? Int(b.ny) : Int(b.Ny)
_ct_solver_hodge_nz(b) = hasproperty(b, :nz) ? Int(b.nz) : Int(b.Nz)

# ===========================================================================
# Single-owner shared-face S_Hodge on the +d face of an owner cell, from the
# REAL Hodge covector g and REAL same-stage synced edge-EMF.
#
# Unified-Green single-owner form (D1.4B) mapped to the solver's COMPACT edge
# arrays (no NG):
#   Ex_edge (Nx,Ny+1,Nz+1) ; Ey_edge (Nx+1,Ny,Nz+1) ; Ez_edge (Nx+1,Ny+1,Nz)
#   Ex/Ey/Ez are CT line integrals (E_t * edge_length), so each term is
#   divided by its corresponding edge length before forming E x (B/mu0).
#   S_x = -g_y*(Ez^+/lz) + g_z*(Ey^+/ly)
#   S_y =  g_x*(Ez^+/lz) - g_z*(Ex^+/lx)
#   S_z = -g_x*(Ey^+/ly) + g_y*(Ex^+/lx)
# ===========================================================================
@inline function ct_solver_hodge_face_flux(
    gx, gy, gz, ex, ey, ez,
    i::Integer, j::Integer, k::Integer, ::Val{:x},
)
    return ct_solver_hodge_face_flux(
        gx, gy, gz, ex, ey, ez, i, j, k, Val(:x), one(gx), one(gx),
    )
end

@inline function ct_solver_hodge_face_flux(
    gx, gy, gz, ex, ey, ez,
    i::Integer, j::Integer, k::Integer, ::Val{:y},
)
    return ct_solver_hodge_face_flux(
        gx, gy, gz, ex, ey, ez, i, j, k, Val(:y), one(gx), one(gx),
    )
end

@inline function ct_solver_hodge_face_flux(
    gx, gy, gz, ex, ey, ez,
    i::Integer, j::Integer, k::Integer, ::Val{:z},
)
    return ct_solver_hodge_face_flux(
        gx, gy, gz, ex, ey, ez, i, j, k, Val(:z), one(gx), one(gx),
    )
end

# The two length arguments are the lengths of the first and second edge
# components appearing in the cross product for the selected face direction:
# x -> (ly, lz), y -> (lz, lx), z -> (ly, lx).
@inline function ct_solver_hodge_face_flux(
    gx, gy, gz, ex, ey, ez,
    i::Integer, j::Integer, k::Integer, ::Val{:x}, ly, lz,
)
    return -gy * (ez[i+1, j, k] / lz) + gz * (ey[i+1, j, k] / ly)
end

@inline function ct_solver_hodge_face_flux(
    gx, gy, gz, ex, ey, ez,
    i::Integer, j::Integer, k::Integer, ::Val{:y}, lz, lx,
)
    return gx * (ez[i, j+1, k] / lz) - gz * (ex[i, j+1, k] / lx)
end

@inline function ct_solver_hodge_face_flux(
    gx, gy, gz, ex, ey, ez,
    i::Integer, j::Integer, k::Integer, ::Val{:z}, ly, lx,
)
    return -gx * (ey[i, j, k+1] / ly) + gy * (ex[i, j, k+1] / lx)
end

@inline function _ct_solver_hodge_edge_length(
    x, y, z, ng::Integer, i::Integer, j::Integer, k::Integer, ::Val{:x},
)
    ii, jj, kk = i + ng, j + ng, k + ng
    dx = x[ii+1,jj,kk] - x[ii,jj,kk]
    dy = y[ii+1,jj,kk] - y[ii,jj,kk]
    dz = z[ii+1,jj,kk] - z[ii,jj,kk]
    return sqrt(dx*dx + dy*dy + dz*dz)
end

@inline function _ct_solver_hodge_edge_length(
    x, y, z, ng::Integer, i::Integer, j::Integer, k::Integer, ::Val{:y},
)
    ii, jj, kk = i + ng, j + ng, k + ng
    dx = x[ii,jj+1,kk] - x[ii,jj,kk]
    dy = y[ii,jj+1,kk] - y[ii,jj,kk]
    dz = z[ii,jj+1,kk] - z[ii,jj,kk]
    return sqrt(dx*dx + dy*dy + dz*dz)
end

@inline function _ct_solver_hodge_edge_length(
    x, y, z, ng::Integer, i::Integer, j::Integer, k::Integer, ::Val{:z},
)
    ii, jj, kk = i + ng, j + ng, k + ng
    dx = x[ii,jj,kk+1] - x[ii,jj,kk]
    dy = y[ii,jj,kk+1] - y[ii,jj,kk]
    dz = z[ii,jj,kk+1] - z[ii,jj,kk]
    return sqrt(dx*dx + dy*dy + dz*dz)
end

@inline function _ct_solver_hodge_block_edge_length(
    b, ng::Integer, i::Integer, j::Integer, k::Integer, dir::Val,
)
    if hasproperty(b, :x) && hasproperty(b, :y) && hasproperty(b, :z) &&
       b.x isa Array && b.y isa Array && b.z isa Array
        return _ct_solver_hodge_edge_length(b.x, b.y, b.z, ng, i, j, k, dir)
    end
    # Unit lengths preserve the standalone fixture contract, whose compact
    # edge arrays intentionally have no coordinate fields.
    return one(FT)
end

# Production-compatible face Poynting contraction.  CT edge arrays contain
# line integrals, so this uses the same two-edge face averages and Gram
# projection as ct_resistive_edge_poynting_flux, rather than treating one
# edge value as a point electric field.
@inline function _ct_solver_hodge_edge_poynting(
    line_a, line_b,
    tax, tay, taz, tbx, tby, tbz,
    ax, ay, az, bx, by, bz, inv_mu0,
)
    gaa = tax*tax + tay*tay + taz*taz
    gab = tax*tbx + tay*tby + taz*tbz
    gbb = tbx*tbx + tby*tby + tbz*tbz
    det = gaa*gbb - gab*gab
    det > eps(typeof(det))*gaa*gbb || return typeof(det)(NaN)
    wx = ay*bz - az*by
    wy = az*bx - ax*bz
    wz = ax*by - ay*bx
    ra = tax*wx + tay*wy + taz*wz
    rb = tbx*wx + tby*wy + tbz*wz
    ca = (ra*gbb - rb*gab) / det
    cb = (rb*gaa - ra*gab) / det
    # ct_resistive_edge_poynting_flux uses the inward-positive contraction
    # E·(A×B)/mu0.  B4.2 pairs against the outward-positive Riemann flux, so
    # negate once at this boundary and keep all captured powers consistent.
    return -inv_mu0 * (ca*line_a + cb*line_b)
end

@inline function _ct_solver_hodge_production_face_power(
    b, bx, by, bz, inv_mu0::FT,
    i::Integer, j::Integer, k::Integer, ::Val{:x},
    ng::Integer=NG,
)
    fi = i + 1; ni, nj, nk = fi + ng, j + ng, k + ng
    h = FT(0.5)
    tax = h*((b.x[ni,nj+1,nk]-b.x[ni,nj,nk]) +
             (b.x[ni,nj+1,nk+1]-b.x[ni,nj,nk+1]))
    tay = h*((b.y[ni,nj+1,nk]-b.y[ni,nj,nk]) +
             (b.y[ni,nj+1,nk+1]-b.y[ni,nj,nk+1]))
    taz = h*((b.z[ni,nj+1,nk]-b.z[ni,nj,nk]) +
             (b.z[ni,nj+1,nk+1]-b.z[ni,nj,nk+1]))
    tbx = h*((b.x[ni,nj,nk+1]-b.x[ni,nj,nk]) +
             (b.x[ni,nj+1,nk+1]-b.x[ni,nj+1,nk]))
    tby = h*((b.y[ni,nj,nk+1]-b.y[ni,nj,nk]) +
             (b.y[ni,nj+1,nk+1]-b.y[ni,nj+1,nk]))
    tbz = h*((b.z[ni,nj,nk+1]-b.z[ni,nj,nk]) +
             (b.z[ni,nj+1,nk+1]-b.z[ni,nj+1,nk]))
    line_a = h*(b.Ey_edge[fi,j,k] + b.Ey_edge[fi,j,k+1])
    line_b = h*(b.Ez_edge[fi,j,k] + b.Ez_edge[fi,j+1,k])
    area = b.Areai[ni,nj,nk]
    ax = area*b.nxi[ni,nj,nk]; ay = area*b.nyi[ni,nj,nk]; az = area*b.nzi[ni,nj,nk]
    return _ct_solver_hodge_edge_poynting(line_a,line_b,tax,tay,taz,tbx,tby,tbz,
        ax,ay,az,bx,by,bz,inv_mu0)
end

@inline function ct_solver_production_ct_face_power(
    b, i::Integer, j::Integer, k::Integer, dir::Symbol;
    inv_mu0::FT=INV_MU0_SI,
)
    hasproperty(b, :Q) && b.Q isa Array || return nothing
    hasproperty(b, :x) && hasproperty(b, :y) && hasproperty(b, :z) || return nothing
    b.x isa Array && b.y isa Array && b.z isa Array || return nothing
    bx, by, bz = _ct_solver_hodge_q_bface(b, i, j, k, Val(dir))
    return _ct_solver_hodge_production_face_power(
        b, bx, by, bz, inv_mu0, i, j, k, Val(dir),
    )
end

@inline _ct_solver_hodge_qbx() = (@static if @isdefined(QBX); QBX; else; 7; end)
@inline _ct_solver_hodge_qby() = (@static if @isdefined(QBY); QBY; else; 8; end)
@inline _ct_solver_hodge_qbz() = (@static if @isdefined(QBZ); QBZ; else; 9; end)

@inline function _ct_solver_hodge_q_bface(b, i, j, k, ::Val{:x})
    gi, gj, gk = i + NG + 1, j + NG, k + NG
    h = FT(0.5); q = b.Q
    bx = h*(q[gi-1,gj,gk,_ct_solver_hodge_qbx()] + q[gi,gj,gk,_ct_solver_hodge_qbx()])
    by = h*(q[gi-1,gj,gk,_ct_solver_hodge_qby()] + q[gi,gj,gk,_ct_solver_hodge_qby()])
    bz = h*(q[gi-1,gj,gk,_ct_solver_hodge_qbz()] + q[gi,gj,gk,_ct_solver_hodge_qbz()])
    area = b.Areai[gi,gj,gk]
    nx, ny, nz = b.nxi[gi,gj,gk], b.nyi[gi,gj,gk], b.nzi[gi,gj,gk]
    phi = b.Bx_face[gi,gj,gk] +
          (hasproperty(b,:B0x_face) && b.B0x_face !== nothing ? b.B0x_face[gi,gj,gk] : zero(FT))
    corr = phi/area - (bx*nx + by*ny + bz*nz)
    return (bx + corr*nx, by + corr*ny, bz + corr*nz)
end

@inline function _ct_solver_hodge_q_bface(b, i, j, k, ::Val{:y})
    gi, gj, gk = i + NG, j + NG + 1, k + NG
    h = FT(0.5); q = b.Q
    bx = h*(q[gi,gj-1,gk,_ct_solver_hodge_qbx()] + q[gi,gj,gk,_ct_solver_hodge_qbx()])
    by = h*(q[gi,gj-1,gk,_ct_solver_hodge_qby()] + q[gi,gj,gk,_ct_solver_hodge_qby()])
    bz = h*(q[gi,gj-1,gk,_ct_solver_hodge_qbz()] + q[gi,gj,gk,_ct_solver_hodge_qbz()])
    area = b.Areaj[gi,gj,gk]
    nx, ny, nz = b.nxj[gi,gj,gk], b.nyj[gi,gj,gk], b.nzj[gi,gj,gk]
    phi = b.By_face[gi,gj,gk] +
          (hasproperty(b,:B0y_face) && b.B0y_face !== nothing ? b.B0y_face[gi,gj,gk] : zero(FT))
    corr = phi/area - (bx*nx + by*ny + bz*nz)
    return (bx + corr*nx, by + corr*ny, bz + corr*nz)
end

@inline function _ct_solver_hodge_q_bface(b, i, j, k, ::Val{:z})
    gi, gj, gk = i + NG, j + NG, k + NG + 1
    h = FT(0.5); q = b.Q
    bx = h*(q[gi,gj,gk-1,_ct_solver_hodge_qbx()] + q[gi,gj,gk,_ct_solver_hodge_qbx()])
    by = h*(q[gi,gj,gk-1,_ct_solver_hodge_qby()] + q[gi,gj,gk,_ct_solver_hodge_qby()])
    bz = h*(q[gi,gj,gk-1,_ct_solver_hodge_qbz()] + q[gi,gj,gk,_ct_solver_hodge_qbz()])
    area = b.Areak[gi,gj,gk]
    nx, ny, nz = b.nxk[gi,gj,gk], b.nyk[gi,gj,gk], b.nzk[gi,gj,gk]
    phi = b.Bz_face[gi,gj,gk] +
          (hasproperty(b,:B0z_face) && b.B0z_face !== nothing ? b.B0z_face[gi,gj,gk] : zero(FT))
    corr = phi/area - (bx*nx + by*ny + bz*nz)
    return (bx + corr*nx, by + corr*ny, bz + corr*nz)
end

@inline function _ct_solver_hodge_production_face_power(
    b, bx, by, bz, inv_mu0::FT,
    i::Integer, j::Integer, k::Integer, ::Val{:y},
    ng::Integer=NG,
)
    fj = j + 1; ni, nj, nk = i + ng, fj + ng, k + ng
    h = FT(0.5)
    tax = h*((b.x[ni+1,nj,nk]-b.x[ni,nj,nk]) + (b.x[ni+1,nj,nk+1]-b.x[ni,nj,nk+1]))
    tay = h*((b.y[ni+1,nj,nk]-b.y[ni,nj,nk]) + (b.y[ni+1,nj,nk+1]-b.y[ni,nj,nk+1]))
    taz = h*((b.z[ni+1,nj,nk]-b.z[ni,nj,nk]) + (b.z[ni+1,nj,nk+1]-b.z[ni,nj,nk+1]))
    tbx = h*((b.x[ni,nj,nk+1]-b.x[ni,nj,nk]) + (b.x[ni+1,nj,nk+1]-b.x[ni+1,nj,nk]))
    tby = h*((b.y[ni,nj,nk+1]-b.y[ni,nj,nk]) + (b.y[ni+1,nj,nk+1]-b.y[ni+1,nj,nk]))
    tbz = h*((b.z[ni,nj,nk+1]-b.z[ni,nj,nk]) + (b.z[ni+1,nj,nk+1]-b.z[ni+1,nj,nk]))
    line_a = h*(b.Ex_edge[i,fj,k] + b.Ex_edge[i,fj,k+1])
    line_b = h*(b.Ez_edge[i,fj,k] + b.Ez_edge[i+1,fj,k])
    area = b.Areaj[ni,nj,nk]
    ax = area*b.nxj[ni,nj,nk]; ay = area*b.nyj[ni,nj,nk]; az = area*b.nzj[ni,nj,nk]
    return _ct_solver_hodge_edge_poynting(line_a,line_b,tax,tay,taz,tbx,tby,tbz,
        ax,ay,az,bx,by,bz,inv_mu0)
end

@inline function _ct_solver_hodge_production_face_power(
    b, bx, by, bz, inv_mu0::FT,
    i::Integer, j::Integer, k::Integer, ::Val{:z},
    ng::Integer=NG,
)
    fk = k + 1; ni, nj, nk = i + ng, j + ng, fk + ng
    h = FT(0.5)
    tax = h*((b.x[ni+1,nj,nk]-b.x[ni,nj,nk]) + (b.x[ni+1,nj+1,nk]-b.x[ni,nj+1,nk]))
    tay = h*((b.y[ni+1,nj,nk]-b.y[ni,nj,nk]) + (b.y[ni+1,nj+1,nk]-b.y[ni,nj+1,nk]))
    taz = h*((b.z[ni+1,nj,nk]-b.z[ni,nj,nk]) + (b.z[ni+1,nj+1,nk]-b.z[ni,nj+1,nk]))
    tbx = h*((b.x[ni,nj+1,nk]-b.x[ni,nj,nk]) + (b.x[ni+1,nj+1,nk]-b.x[ni+1,nj,nk]))
    tby = h*((b.y[ni,nj+1,nk]-b.y[ni,nj,nk]) + (b.y[ni+1,nj+1,nk]-b.y[ni+1,nj,nk]))
    tbz = h*((b.z[ni,nj+1,nk]-b.z[ni,nj,nk]) + (b.z[ni+1,nj+1,nk]-b.z[ni+1,nj,nk]))
    line_a = h*(b.Ex_edge[i,j,fk] + b.Ex_edge[i,j+1,fk])
    line_b = h*(b.Ey_edge[i,j,fk] + b.Ey_edge[i+1,j,fk])
    area = b.Areak[ni,nj,nk]
    ax = area*b.nxk[ni,nj,nk]; ay = area*b.nyk[ni,nj,nk]; az = area*b.nzk[ni,nj,nk]
    return _ct_solver_hodge_edge_poynting(line_a,line_b,tax,tay,taz,tbx,tby,tbz,
        ax,ay,az,bx,by,bz,inv_mu0)
end

