# Local periodic ownership copies for staggered CT face fields and edge EMFs.
# These operations synchronize equivalent logical locations; physical boundary
# constitutive rules remain in physics/ct_face_boundary and ct_edge_boundary.

# ─── CT: Periodic ghost fill for face B ───
# Each face-B array has its normal direction in a different position:
#   Bx_face(i,j,k): normal=i (1st dim), tangential=j,k
#   By_face(i,j,k): normal=j (2nd dim), tangential=i,k
#   Bz_face(i,j,k): normal=k (3rd dim), tangential=i,j
# We use a single kernel with a direction flag (1=x-normal, 2=y-normal, 3=z-normal).
function ct_periodic_face_b_kernel!(
    Bface, dir, periodic_x, periodic_y, periodic_z, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    # Array dimensions (with +1 tangential ghost):
    # Bx: (nxp+1+2NG, nyp+2NG+1, nzp+2NG+1)
    # By: (nxp+2NG+1, nyp+1+2NG, nzp+2NG+1)
    # Bz: (nxp+2NG+1, nyp+2NG+1, nzp+1+2NG)
    n1 = nxp + Int32(1) + Int32(2)*NG  # dim 1 for Bx (normal), else nxp+2NG+1
    n2 = nyp + Int32(1) + Int32(2)*NG
    n3 = nzp + Int32(1) + Int32(2)*NG
    if i > n1 || j > n2 || k > n3; return; end
    ng = Int32(NG)
    source_i = periodic_x ? ct_periodic_face_source_index(
        i, nxp, ng, dir == Int32(1),
    ) : i
    source_j = periodic_y ? ct_periodic_face_source_index(
        j, nyp, ng, dir == Int32(2),
    ) : j
    source_k = periodic_z ? ct_periodic_face_source_index(
        k, nzp, ng, dir == Int32(3),
    ) : k
    if source_i != i || source_j != j || source_k != k
        # All three source coordinates are mapped directly into the physical
        # range. This avoids in-place corner races through partially filled
        # ghost values.
        @inbounds Bface[i, j, k] = Bface[source_i, source_j, source_k]
    end
    return
end

if !@isdefined(ct_fill_periodic_cell_state!)
    include(joinpath(@__DIR__, "structured_periodic_state.jl"))
end

function ct_fill_periodic_face_b!(b, nxp, nyp, nzp, Iperiodic)
    if !any(Iperiodic); return; end
    n1 = nxp + 1 + 2*NG; n2 = nyp + 2*NG + 1; n3 = nzp + 2*NG + 1
    th = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1, n2, n3) : nthreads
    nb = (cld(n1, th[1]), cld(n2, th[2]), cld(n3, th[3]))
    @gpu_launch threads=th blocks=nb ct_periodic_face_b_kernel!(
        b.Bx_face, Int32(1), Iperiodic[1], Iperiodic[2], Iperiodic[3],
        Int32(nxp), Int32(nyp), Int32(nzp))
    n1b = nxp + 2*NG + 1; n2b = nyp + 1 + 2*NG; n3b = nzp + 2*NG + 1
    th_b = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1b, n2b, n3b) : nthreads
    nb_b = (cld(n1b, th_b[1]), cld(n2b, th_b[2]), cld(n3b, th_b[3]))
    @gpu_launch threads=th_b blocks=nb_b ct_periodic_face_b_kernel!(
        b.By_face, Int32(2), Iperiodic[1], Iperiodic[2], Iperiodic[3],
        Int32(nxp), Int32(nyp), Int32(nzp))
    n1c = nxp + 2*NG + 1; n2c = nyp + 2*NG + 1; n3c = nzp + 1 + 2*NG
    th_c = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1c, n2c, n3c) : nthreads
    nb_c = (cld(n1c, th_c[1]), cld(n2c, th_c[2]), cld(n3c, th_c[3]))
    @gpu_launch threads=th_c blocks=nb_c ct_periodic_face_b_kernel!(
        b.Bz_face, Int32(3), Iperiodic[1], Iperiodic[2], Iperiodic[3],
        Int32(nxp), Int32(nyp), Int32(nzp))
end

# Periodic boundary nodes represent the same physical edge with two logical
# indices. Use the low-side edge as the canonical line integral so neighboring
# periodic faces take the curl of exactly the same edge value.
function ct_sync_periodic_edge_emf_kernel!(
    Ex_edge, Ey_edge, Ez_edge,
    periodic_x, periodic_y, periodic_z,
    nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i <= nxp && j <= nyp + Int32(1) && k <= nzp + Int32(1)
        source_j = ct_periodic_edge_source_index(
            j, nyp, periodic_y, true,
        )
        source_k = ct_periodic_edge_source_index(
            k, nzp, periodic_z, true,
        )
        if source_j != j || source_k != k
            @inbounds Ex_edge[i,j,k] = Ex_edge[i,source_j,source_k]
        end
    end

    if i <= nxp + Int32(1) && j <= nyp && k <= nzp + Int32(1)
        source_i = ct_periodic_edge_source_index(
            i, nxp, periodic_x, true,
        )
        source_k = ct_periodic_edge_source_index(
            k, nzp, periodic_z, true,
        )
        if source_i != i || source_k != k
            @inbounds Ey_edge[i,j,k] = Ey_edge[source_i,j,source_k]
        end
    end

    if i <= nxp + Int32(1) && j <= nyp + Int32(1) && k <= nzp
        source_i = ct_periodic_edge_source_index(
            i, nxp, periodic_x, true,
        )
        source_j = ct_periodic_edge_source_index(
            j, nyp, periodic_y, true,
        )
        if source_i != i || source_j != j
            @inbounds Ez_edge[i,j,k] = Ez_edge[source_i,source_j,k]
        end
    end
    return
end
