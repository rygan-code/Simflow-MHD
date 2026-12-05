# Physical periodic direction(s) for cell-centered conservative/primitive state.
# This is the local, authoritative periodic-ghost rule: the structured CT state
# (U/Q) periodic direction is filled directly from the physical cells on the
# opposite side of the block, mirroring ct_fill_periodic_face_b! for the
# staggered face field. It guarantees the periodic(thickness) ghost layer —
# including the cells at the inlet∩axis∩periodic corner — carries a valid,
# physically-consistent state regardless of MPI self-wrap exchange.
function ct_periodic_cell_state_source_index(index, ncell, ng, periodic)
    if periodic
        if index <= ng || index > ncell + ng
            # Always copy from a physical owner.  Repeated single-period
            # shifts leave the outer ghost layers mapped to other ghosts when
            # ncell < ng, which is order-dependent in this in-place GPU fill.
            physical_low = ng + one(index)
            return physical_low + mod(index - physical_low, ncell)
        end
    end
    return index
end

function ct_periodic_cell_state_kernel!(
    S, NV, periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    n1 = nxp + Int32(2)*Int32(NG)
    n2 = nyp + Int32(2)*Int32(NG)
    n3 = nzp + Int32(2)*Int32(NG)
    if i > n1 || j > n2 || k > n3; return; end
    ng = Int32(NG)
    si = ct_periodic_cell_state_source_index(i, Int32(nxp), ng, periodic_x)
    sj = ct_periodic_cell_state_source_index(j, Int32(nyp), ng, periodic_y)
    sk = ct_periodic_cell_state_source_index(k, Int32(nzp), ng, periodic_z)
    if si != i || sj != j || sk != k
        for n in Int32(1):Int32(NV)
            @inbounds S[i,j,k,n] = S[si,sj,sk,n]
        end
    end
    return
end

function ct_fill_periodic_cell_state!(S, NV, nxp, nyp, nzp, Iperiodic)
    any(Iperiodic) || return nothing
    n1 = nxp + Int32(2)*Int32(NG)
    n2 = nyp + Int32(2)*Int32(NG)
    n3 = nzp + Int32(2)*Int32(NG)
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1, n2, n3) : nthreads
    nb = (cld(n1, th[1]), cld(n2, th[2]), cld(n3, th[3]))
    @gpu_launch threads=th blocks=nb ct_periodic_cell_state_kernel!(
        S, Int32(NV), Iperiodic[1], Iperiodic[2], Iperiodic[3],
        Int32(nxp), Int32(nyp), Int32(nzp))
    return nothing
end

# Scalar companion of `ct_fill_periodic_cell_state!`.  The low-beta energy
# carriers are stored as three-dimensional arrays, so they cannot be passed to
# the four-dimensional conserved/primitive-state kernel above.  They must use
# exactly the same direct-to-physical-owner map: in a thin periodic direction
# (for example Mishra Nz=2 with NG=4), copying through another ghost is both
# order-dependent and wrong on a concurrently executed GPU kernel.
function ct_periodic_cell_scalar_kernel!(
    S, periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    n1 = nxp + Int32(2)*Int32(NG)
    n2 = nyp + Int32(2)*Int32(NG)
    n3 = nzp + Int32(2)*Int32(NG)
    if i > n1 || j > n2 || k > n3; return; end
    ng = Int32(NG)
    si = ct_periodic_cell_state_source_index(i, Int32(nxp), ng, periodic_x)
    sj = ct_periodic_cell_state_source_index(j, Int32(nyp), ng, periodic_y)
    sk = ct_periodic_cell_state_source_index(k, Int32(nzp), ng, periodic_z)
    if si != i || sj != j || sk != k
        @inbounds S[i,j,k] = S[si,sj,sk]
    end
    return
end

function ct_fill_periodic_cell_scalar!(S, nxp, nyp, nzp, Iperiodic)
    (S === nothing || !any(Iperiodic)) && return nothing
    n1 = nxp + Int32(2)*Int32(NG)
    n2 = nyp + Int32(2)*Int32(NG)
    n3 = nzp + Int32(2)*Int32(NG)
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1, n2, n3) : nthreads
    nb = (cld(n1, th[1]), cld(n2, th[2]), cld(n3, th[3]))
    @gpu_launch threads=th blocks=nb ct_periodic_cell_scalar_kernel!(
        S, Iperiodic[1], Iperiodic[2], Iperiodic[3],
        Int32(nxp), Int32(nyp), Int32(nzp))
    return nothing
end


