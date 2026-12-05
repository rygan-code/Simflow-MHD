# Discrete Stokes updates, RK combinations and face-state snapshots.

# ─── CT: Discrete Stokes face-flux update + RK combination ───
function ct_update_face_b_from_emf_kernel!(Bx_face, By_face, Bz_face,
                                            Bx_face_n, By_face_n, Bz_face_n,
                                            Ex_edge, Ey_edge, Ez_edge,
                                            dt, rk_a,
                                            nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    # Edge arrays are oriented line-integrated EMFs. Discrete Stokes updates
    # oriented face magnetic flux without any metric division.

    # ── Bx_face update ──
    # Athena++ ct.cpp: b1 -= (e3(k,j+1,i) - e3(k,j,i))/dy ; b1 += (e2(k+1,j,i) - e2(k,j,i))/dz
    # Forward difference: corner j and j+1 straddle cell-center j.
    if i <= nxp + Int32(1) && j <= nyp && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        jp = min(j + Int32(1), nyp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        Bx_new = ct_stokes_update_i(
            Bx_face[ii, jj, kk],
            Ey_edge[i, j, k], Ey_edge[i, j, kp],
            Ez_edge[i, j, k], Ez_edge[i, jp, k], dt,
        )
        @inbounds Bx_face[ii, jj, kk] = Bx_face_n[ii, jj, kk] +
            rk_a * (Bx_new - Bx_face_n[ii, jj, kk])
    end

    # ── By_face update ──
    # Athena++ ct.cpp: b2 += (e3(k,j,i+1) - e3(k,j,i))/dx ; b2 -= (e1(k+1,j,i) - e1(k,j,i))/dz
    if i <= nxp && j <= nyp + Int32(1) && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        By_new = ct_stokes_update_j(
            By_face[ii, jj, kk],
            Ex_edge[i, j, k], Ex_edge[i, j, kp],
            Ez_edge[i, j, k], Ez_edge[ip, j, k], dt,
        )
        @inbounds By_face[ii, jj, kk] = By_face_n[ii, jj, kk] +
            rk_a * (By_new - By_face_n[ii, jj, kk])
    end

    # ── Bz_face update ──
    # Athena++ ct.cpp: b3 -= (e2(k,j,i+1) - e2(k,j,i))/dx ; b3 += (e1(k,j+1,i) - e1(k,j,i))/dy
    if i <= nxp && j <= nyp && k <= nzp + Int32(1)
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        jp = min(j + Int32(1), nyp + Int32(1))
        Bz_new = ct_stokes_update_k(
            Bz_face[ii, jj, kk],
            Ex_edge[i, j, k], Ex_edge[i, jp, k],
            Ey_edge[i, j, k], Ey_edge[ip, j, k], dt,
        )
        @inbounds Bz_face[ii, jj, kk] = Bz_face_n[ii, jj, kk] +
            rk_a * (Bz_new - Bz_face_n[ii, jj, kk])
    end
    return
end


function ct_rkl2_face_first_stage_kernel!(
    Bx_face, By_face, Bz_face,
    Bx_base, By_base, Bz_base,
    Bx_previous2, By_previous2, Bz_previous2,
    Bx_first, By_first, Bz_first,
    Ex_edge, Ey_edge, Ez_edge, dt_coefficient,
    nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i <= nxp + Int32(1) && j <= nyp && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        jp = min(j + Int32(1), nyp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        @inbounds begin
            base = Bx_face[ii,jj,kk]
            Bx_base[ii,jj,kk] = base
            Bx_previous2[ii,jj,kk] = base
            value = ct_stokes_update_i(
                base,
                Ey_edge[i,j,k], Ey_edge[i,j,kp],
                Ez_edge[i,j,k], Ez_edge[i,jp,k], dt_coefficient,
            )
            Bx_face[ii,jj,kk] = value
            Bx_first[ii,jj,kk] = value
        end
    end

    if i <= nxp && j <= nyp + Int32(1) && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        @inbounds begin
            base = By_face[ii,jj,kk]
            By_base[ii,jj,kk] = base
            By_previous2[ii,jj,kk] = base
            value = ct_stokes_update_j(
                base,
                Ex_edge[i,j,k], Ex_edge[i,j,kp],
                Ez_edge[i,j,k], Ez_edge[ip,j,k], dt_coefficient,
            )
            By_face[ii,jj,kk] = value
            By_first[ii,jj,kk] = value
        end
    end

    if i <= nxp && j <= nyp && k <= nzp + Int32(1)
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        jp = min(j + Int32(1), nyp + Int32(1))
        @inbounds begin
            base = Bz_face[ii,jj,kk]
            Bz_base[ii,jj,kk] = base
            Bz_previous2[ii,jj,kk] = base
            value = ct_stokes_update_k(
                base,
                Ex_edge[i,j,k], Ex_edge[i,jp,k],
                Ey_edge[i,j,k], Ey_edge[ip,j,k], dt_coefficient,
            )
            Bz_face[ii,jj,kk] = value
            Bz_first[ii,jj,kk] = value
        end
    end
    return
end


function ct_rkl2_face_stage_kernel!(
    Bx_face, By_face, Bz_face,
    Bx_base, By_base, Bz_base,
    Bx_previous2, By_previous2, Bz_previous2,
    Bx_first, By_first, Bz_first,
    Ex_edge, Ey_edge, Ez_edge, rhs_dt_coefficient,
    mu, nu, base_weight, gamma_ratio,
    nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i <= nxp + Int32(1) && j <= nyp && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        jp = min(j + Int32(1), nyp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        @inbounds begin
            current = Bx_face[ii,jj,kk]
            euler = ct_stokes_update_i(
                current,
                Ey_edge[i,j,k], Ey_edge[i,j,kp],
                Ez_edge[i,j,k], Ez_edge[i,jp,k], rhs_dt_coefficient,
            )
            value = ct_rkl2_combine(
                current, Bx_previous2[ii,jj,kk], Bx_base[ii,jj,kk],
                Bx_first[ii,jj,kk], euler-current,
                mu, nu, base_weight, gamma_ratio,
            )
            Bx_previous2[ii,jj,kk] = current
            Bx_face[ii,jj,kk] = value
        end
    end

    if i <= nxp && j <= nyp + Int32(1) && k <= nzp
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        kp = min(k + Int32(1), nzp + Int32(1))
        @inbounds begin
            current = By_face[ii,jj,kk]
            euler = ct_stokes_update_j(
                current,
                Ex_edge[i,j,k], Ex_edge[i,j,kp],
                Ez_edge[i,j,k], Ez_edge[ip,j,k], rhs_dt_coefficient,
            )
            value = ct_rkl2_combine(
                current, By_previous2[ii,jj,kk], By_base[ii,jj,kk],
                By_first[ii,jj,kk], euler-current,
                mu, nu, base_weight, gamma_ratio,
            )
            By_previous2[ii,jj,kk] = current
            By_face[ii,jj,kk] = value
        end
    end

    if i <= nxp && j <= nyp && k <= nzp + Int32(1)
        ii = i + NG; jj = j + NG; kk = k + NG
        ip = min(i + Int32(1), nxp + Int32(1))
        jp = min(j + Int32(1), nyp + Int32(1))
        @inbounds begin
            current = Bz_face[ii,jj,kk]
            euler = ct_stokes_update_k(
                current,
                Ex_edge[i,j,k], Ex_edge[i,jp,k],
                Ey_edge[i,j,k], Ey_edge[ip,j,k], rhs_dt_coefficient,
            )
            value = ct_rkl2_combine(
                current, Bz_previous2[ii,jj,kk], Bz_base[ii,jj,kk],
                Bz_first[ii,jj,kk], euler-current,
                mu, nu, base_weight, gamma_ratio,
            )
            Bz_previous2[ii,jj,kk] = current
            Bz_face[ii,jj,kk] = value
        end
    end
    return
end


function ct_backup_face_b_kernel!(Bn, B, n1, n2, n3)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > n1 || j > n2 || k > n3; return; end
    @inbounds Bn[i, j, k] = B[i, j, k]
    return
end

function ct_backup_face_b!(b, nxp, nyp, nzp)
    # Each face-B array has different dimensions; launch separately.
    n1x = nxp + 1 + 2*NG; n2x = nyp + 2*NG + 1; n3x = nzp + 2*NG + 1
    nb_x = (cld(n1x, nthreads[1]), cld(n2x, nthreads[2]), cld(n3x, nthreads[3]))
    @gpu_launch threads=nthreads blocks=nb_x ct_backup_face_b_kernel!(
        b.Bx_face_n, b.Bx_face, Int32(n1x), Int32(n2x), Int32(n3x))
    n1y = nxp + 2*NG + 1; n2y = nyp + 1 + 2*NG; n3y = nzp + 2*NG + 1
    nb_y = (cld(n1y, nthreads[1]), cld(n2y, nthreads[2]), cld(n3y, nthreads[3]))
    @gpu_launch threads=nthreads blocks=nb_y ct_backup_face_b_kernel!(
        b.By_face_n, b.By_face, Int32(n1y), Int32(n2y), Int32(n3y))
    n1z = nxp + 2*NG + 1; n2z = nyp + 2*NG + 1; n3z = nzp + 1 + 2*NG
    nb_z = (cld(n1z, nthreads[1]), cld(n2z, nthreads[2]), cld(n3z, nthreads[3]))
    @gpu_launch threads=nthreads blocks=nb_z ct_backup_face_b_kernel!(
        b.Bz_face_n, b.Bz_face, Int32(n1z), Int32(n2z), Int32(n3z))
end

# ─── CT: Recover the point primitive state from stage-consistent hydro and B ───
# The stage finalizer has already paired U[1:5] with the newly synchronized
# cell-centered magnetic field. This kernel applies the selected point-state
# recovery and writes the complete primitive state used by reconstruction.
