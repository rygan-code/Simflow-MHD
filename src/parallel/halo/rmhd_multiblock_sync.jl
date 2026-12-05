# Multi-block curvilinear RMHD ghost halo exchange, physical boundary conditions,
# canonical shared-face flux synchronization, and valence-agnostic multi-block CT
# edge & junction EMF synchronization (unified single-rank AND multi-rank MPI).

import MPI

@inline function _rmhd_mb_face_cell_index(
    fid::Int, dims::NTuple{3,Int}, layer::Int, iu::Int, iv::Int;
    ghost_side::Bool=false,
)
    f = structured_face_frame(fid)
    n_ax = Int(f.normal_axis)
    n_idx = if ghost_side
        f.side_sign < 0 ? (NG + 1 - layer) : (NG + dims[n_ax] + layer)
    else
        f.side_sign < 0 ? (NG + layer) : (NG + dims[n_ax] + 1 - layer)
    end
    return CartesianIndex(structured_face_array_index(fid, n_idx, NG + iu, NG + iv))
end

@inline function _rmhd_mb_map_cell_uv(
    t12::StructuredFaceTransform,
    f1::StructuredFaceFrame,
    f2::StructuredFaceFrame,
    d1::NTuple{3,Int},
    iu::Int,
    iv::Int,
)
    u1_ax, v1_ax = Int(f1.u_axis), Int(f1.v_axis)
    u2_ax, v2_ax = Int(f2.u_axis), Int(f2.v_axis)
    su = Int(t12.source_for_destination[u2_ax])
    sv = Int(t12.source_for_destination[v2_ax])
    sau, sav = abs(su), abs(sv)
    vu = sau == u1_ax ? iu : iv
    vv = sav == u1_ax ? iu : iv
    du = su < 0 ? (d1[sau] + 1 - vu) : vu
    dv = sv < 0 ? (d1[sav] + 1 - vv) : vv
    return du, dv
end

@inline function _rmhd_mb_face_loc(fid::Int, dims::NTuple{3,Int}, iu::Int, iv::Int)
    f = structured_face_frame(fid)
    n_face = f.side_sign < 0 ? 1 : (dims[Int(f.normal_axis)] + 1)
    return CartesianIndex(structured_face_array_index(fid, n_face, iu, iv))
end

"""Apply curvilinear physical & periodic boundary ghosts on all non-interblock faces of one block."""
function rmhd_curvilinear_apply_block_boundaries!(
    state::RMHDStructuredStageState{T},
    geom::RMHDCurvilinearGeometry{T},
    model::RelativisticHydro.GammaLawRMHD{T},
    face_bcs::NTuple{6,Int32};
    inflow_states::NTuple{6,SVector{8,T}}=ntuple(_ -> zero(SVector{8,T}), 6),
    apply_faces::Bool=true,
) where {T<:AbstractFloat}
    dims = geom.stage.dimensions
    m = geom.stage.metrics
    U = state.U
    prim = state.primitive
    faces = state.faces

    # Sweep axis by axis (1, 2, 3) so periodic / physical corners are populated cleanly.
    for axis in 1:3
        bc_lo = face_bcs[2 * axis - 1]
        bc_hi = face_bcs[2 * axis]
        n = dims[axis]
        # Transverse ranges: already-filled axes span full padded range; future axes span owned range.
        r1 = axis > 1 ? (1:(dims[1] + 2 * NG)) : (1:(dims[1] + 2 * NG))
        r2 = axis > 2 ? (1:(dims[2] + 2 * NG)) : ((NG + 1):(NG + dims[2]))
        r3 = (NG + 1):(NG + dims[3])
        if axis == 1
            r1 = (NG + 1):(NG + dims[1])
        end

        if bc_lo == RMHD_BC_PERIODIC && bc_hi == RMHD_BC_PERIODIC
            # Wrap U and primitive along axis.
            tr_ranges = ntuple(d -> d == axis ? (1:1) : (d < axis ? (1:(dims[d] + 2 * NG)) : ((NG + 1):(NG + dims[d]))), 3)
            @inbounds for base_idx in CartesianIndices(tr_ranges)
                for g in 1:NG
                    lo_dst = CartesianIndex(Base.setindex(Tuple(base_idx), NG + 1 - g, axis))
                    lo_src = CartesianIndex(Base.setindex(Tuple(base_idx), NG + n + 1 - g, axis))
                    hi_dst = CartesianIndex(Base.setindex(Tuple(base_idx), NG + n + g, axis))
                    hi_src = CartesianIndex(Base.setindex(Tuple(base_idx), NG + g, axis))
                    for c in 1:5
                        U[lo_dst, c] = U[lo_src, c]
                        U[hi_dst, c] = U[hi_src, c]
                    end
                    for c in 1:8
                        prim[lo_dst, c] = prim[lo_src, c]
                        prim[hi_dst, c] = prim[hi_src, c]
                    end
                end
            end
            if apply_faces
                for fa in 1:3
                    fr = ntuple(d -> d == axis ? (1:1) :
                        (d < axis ? (1:(dims[d] + 2 * NG + 1)) : ((NG + 1):(NG + dims[d] + Int(d == fa)))), 3)
                    @inbounds for base_idx in CartesianIndices(fr)
                        for g in 1:NG
                            lo_dst = CartesianIndex(Base.setindex(Tuple(base_idx), NG + 1 - g, axis))
                            lo_src = CartesianIndex(Base.setindex(Tuple(base_idx), NG + n + 1 - g, axis))
                            faces[fa][lo_dst] = faces[fa][lo_src]
                            hi_pos = NG + n + g + Int(fa == axis)
                            hi_pos <= dims[axis] + 2 * NG + 1 || continue
                            hi_dst = CartesianIndex(Base.setindex(Tuple(base_idx), hi_pos, axis))
                            hi_src = CartesianIndex(Base.setindex(Tuple(base_idx), NG + mod1(hi_pos - NG, n), axis))
                            faces[fa][hi_dst] = faces[fa][hi_src]
                        end
                    end
                end
            end
            continue
        end

        # Non-periodic physical faces (skip RMHD_BC_INTERBLOCK — filled by interblock halo exchange).
        tr_ranges = ntuple(d -> d == axis ? (1:1) : (d < axis ? (1:(dims[d] + 2 * NG)) : ((NG + 1):(NG + dims[d]))), 3)
        off_m = 4 * (axis - 1)
        for (side, bc) in ((1, bc_lo), (2, bc_hi))
            bc == RMHD_BC_INTERBLOCK && continue
            fid = 2 * axis - (side == 1 ? 1 : 0)
            wall_face = side == 1 ? (NG + 1) : (NG + n + 1)
            @inbounds for base_idx in CartesianIndices(tr_ranges)
                wall_p = CartesianIndex(Base.setindex(Tuple(base_idx), wall_face, axis))
                # Clamp transverse index for metric lookup in case corner ghost is outside owned face range.
                w_m = CartesianIndex(
                    clamp(wall_p[1], NG + 1, NG + dims[1] + Int(axis == 1)),
                    clamp(wall_p[2], NG + 1, NG + dims[2] + Int(axis == 2)),
                    clamp(wall_p[3], NG + 1, NG + dims[3] + Int(axis == 3)),
                )
                n_hat = SVector{3,T}(m[off_m + 2][w_m], m[off_m + 3][w_m], m[off_m + 4][w_m])
                for g in 1:NG
                    dst_i = side == 1 ? (NG + 1 - g) : (NG + n + g)
                    dst = CartesianIndex(Base.setindex(Tuple(base_idx), dst_i, axis))
                    q_g = if bc == RMHD_BC_INFLOW
                        inflow_states[fid]
                    elseif bc == RMHD_BC_OUTFLOW
                        src_i = side == 1 ? (NG + 1) : (NG + n)
                        src = CartesianIndex(Base.setindex(Tuple(base_idx), src_i, axis))
                        _rmhd_curv_read_prim(prim, src)
                    elseif bc == RMHD_BC_REFLECTING
                        src_i = side == 1 ? (NG + g) : (NG + n + 1 - g)
                        src = CartesianIndex(Base.setindex(Tuple(base_idx), clamp(src_i, NG + 1, NG + n), axis))
                        raw = _rmhd_curv_read_prim(prim, src)
                        v = SVector{3,T}(raw[2], raw[3], raw[4])
                        v_ref = v - T(2) * dot(v, n_hat) * n_hat
                        b = SVector{3,T}(raw[6], raw[7], raw[8])
                        b_ref = b - T(2) * dot(b, n_hat) * n_hat
                        SVector{8,T}(raw[1], v_ref[1], v_ref[2], v_ref[3], raw[5], b_ref[1], b_ref[2], b_ref[3])
                    elseif bc == RMHD_BC_CONDUCTING_WALL
                        src_i = side == 1 ? (NG + g) : (NG + n + 1 - g)
                        src = CartesianIndex(Base.setindex(Tuple(base_idx), clamp(src_i, NG + 1, NG + n), axis))
                        raw = _rmhd_curv_read_prim(prim, src)
                        # No-slip velocity inversion + normal-B reflection (keeps wall B.n = 0).
                        b = SVector{3,T}(raw[6], raw[7], raw[8])
                        b_ref = b - T(2) * dot(b, n_hat) * n_hat
                        SVector{8,T}(raw[1], -raw[2], -raw[3], -raw[4], raw[5], b_ref[1], b_ref[2], b_ref[3])
                    else
                        throw(ArgumentError("unsupported curvilinear RMHD boundary code $bc"))
                    end
                    u_g = RelativisticHydro._rmhd_primitive_to_conservative_nothrow(model, q_g)
                    for c in 1:8; prim[dst, c] = q_g[c]; end
                    for c in 1:5; U[dst, c] = u_g[c]; end
                end
            end
        end
    end
    return nothing
end

"""
    rmhd_multiblock_exchange_ghosts!(states, geometries, topology, model; comm=nothing, inflow_by_block=nothing)

Exchange cell-centered `U[1:5]` and `primitive[1:8]` across all interblock interfaces
(arbitrary 3D axis permutations/reversals, both local same-rank copies and remote MPI
`Isend`/`Irecv!`), and apply physical/periodic boundary ghosts on all external faces.
"""
function rmhd_multiblock_exchange_ghosts!(
    states::Dict{Int,RMHDStructuredStageState{T}},
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}},
    topology::RMHDMultiblockTopology,
    model::RelativisticHydro.GammaLawRMHD{T};
    comm=nothing,
    inflow_by_block::Union{Nothing,Dict{Int,NTuple{6,SVector{8,T}}}}=nothing,
    tag_base::Int=14000,
) where {T<:AbstractFloat}
    nvars = 13 # 5 U + 8 primitive
    # 1. Interblock face ghost exchange (local copies + remote MPI transfers).
    use_mpi = comm !== nothing && MPI.Comm_size(comm) > 1
    reqs = use_mpi ? MPI.Request[] : nothing
    recv_jobs = Tuple{Int,Int,RMHDInterfacePair,Bool,Vector{T}}[]
    send_bufs = Vector{T}[]

    for iface in topology.interfaces
        r1 = topology.rank_of_block[iface.b1 + 1]
        r2 = topology.rank_of_block[iface.b2 + 1]
        has1 = haskey(states, iface.b1)
        has2 = haskey(states, iface.b2)
        d1 = topology.block_dims[iface.b1 + 1]
        d2 = topology.block_dims[iface.b2 + 1]
        f1 = structured_face_frame(Int(iface.f1))
        f2 = structured_face_frame(Int(iface.f2))
        nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
        nu2, nv2 = d2[Int(f2.u_axis)], d2[Int(f2.v_axis)]

        if has1 && has2
            # Same-rank direct copy in both directions.
            st1, st2 = states[iface.b1], states[iface.b2]
            @inbounds for g in 1:NG, iv in 1:nv1, iu in 1:nu1
                du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                dst1 = _rmhd_mb_face_cell_index(Int(iface.f1), d1, g, iu, iv; ghost_side=true)
                src2 = _rmhd_mb_face_cell_index(Int(iface.f2), d2, g, du, dv; ghost_side=false)
                for c in 1:5; st1.U[dst1, c] = st2.U[src2, c]; end
                for c in 1:8; st1.primitive[dst1, c] = st2.primitive[src2, c]; end
                dst2 = _rmhd_mb_face_cell_index(Int(iface.f2), d2, g, du, dv; ghost_side=true)
                src1 = _rmhd_mb_face_cell_index(Int(iface.f1), d1, g, iu, iv; ghost_side=false)
                for c in 1:5; st2.U[dst2, c] = st1.U[src1, c]; end
                for c in 1:8; st2.primitive[dst2, c] = st1.primitive[src1, c]; end
            end
        elseif use_mpi && (has1 || has2)
            # Remote MPI exchange: pack in canonical (b1-face) (iu, iv, g) ordering!
            ncount = nu1 * nv1 * NG * nvars
            tag_1to2 = tag_base + 2 * iface.id
            tag_2to1 = tag_base + 2 * iface.id + 1
            if has1
                st1 = states[iface.b1]
                sbuf = Vector{T}(undef, ncount)
                rbuf = Vector{T}(undef, ncount)
                pos = 0
                @inbounds for g in 1:NG, iv in 1:nv1, iu in 1:nu1
                    src1 = _rmhd_mb_face_cell_index(Int(iface.f1), d1, g, iu, iv; ghost_side=false)
                    for c in 1:5; pos += 1; sbuf[pos] = st1.U[src1, c]; end
                    for c in 1:8; pos += 1; sbuf[pos] = st1.primitive[src1, c]; end
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r2, tag=tag_2to1))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r2, tag=tag_1to2))
                push!(recv_jobs, (iface.b1, Int(iface.f1), iface, true, rbuf))
            else
                st2 = states[iface.b2]
                sbuf = Vector{T}(undef, ncount)
                rbuf = Vector{T}(undef, ncount)
                pos = 0
                @inbounds for g in 1:NG, iv in 1:nv1, iu in 1:nu1
                    du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                    src2 = _rmhd_mb_face_cell_index(Int(iface.f2), d2, g, du, dv; ghost_side=false)
                    for c in 1:5; pos += 1; sbuf[pos] = st2.U[src2, c]; end
                    for c in 1:8; pos += 1; sbuf[pos] = st2.primitive[src2, c]; end
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r1, tag=tag_1to2))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r1, tag=tag_2to1))
                push!(recv_jobs, (iface.b2, Int(iface.f2), iface, false, rbuf))
            end
        end
    end

    if use_mpi && !isempty(reqs)
        MPI.Waitall(reqs)
        for (bid, fid, iface, is_side1, rbuf) in recv_jobs
            st = states[bid]
            d1 = topology.block_dims[iface.b1 + 1]
            d2 = topology.block_dims[iface.b2 + 1]
            f1 = structured_face_frame(Int(iface.f1))
            f2 = structured_face_frame(Int(iface.f2))
            nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
            pos = 0
            @inbounds for g in 1:NG, iv in 1:nv1, iu in 1:nu1
                dst = if is_side1
                    _rmhd_mb_face_cell_index(Int(iface.f1), d1, g, iu, iv; ghost_side=true)
                else
                    du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                    _rmhd_mb_face_cell_index(Int(iface.f2), d2, g, du, dv; ghost_side=true)
                end
                for c in 1:5; pos += 1; st.U[dst, c] = rbuf[pos]; end
                for c in 1:8; pos += 1; st.primitive[dst, c] = rbuf[pos]; end
            end
        end
    end

    # 2. Apply physical and periodic boundaries on every local block.
    for bid in topology.local_blocks
        fbcs = ntuple(f -> topology.face_bc[(bid, f)], 6)
        infl = inflow_by_block === nothing ? ntuple(_ -> zero(SVector{8,T}), 6) :
            get(inflow_by_block, bid, ntuple(_ -> zero(SVector{8,T}), 6))
        rmhd_curvilinear_apply_block_boundaries!(states[bid], geometries[bid], model, fbcs; inflow_states=infl)
    end
    return nothing
end

"""Canonicalize shared interblock face fluxes `F_canon = 0.5 * (F1 + sigma_n * F2)` for exact conservation."""
function rmhd_multiblock_sync_face_fluxes!(
    transports::Dict{Int,RMHDStageTransport{T}},
    topology::RMHDMultiblockTopology;
    comm=nothing,
    tag_base::Int=16000,
) where {T<:AbstractFloat}
    use_mpi = comm !== nothing && MPI.Comm_size(comm) > 1
    reqs = use_mpi ? MPI.Request[] : nothing
    recv_jobs = Tuple{RMHDInterfacePair,Bool,Vector{T}}[]
    send_bufs = Vector{T}[]

    for iface in topology.interfaces
        r1 = topology.rank_of_block[iface.b1 + 1]
        r2 = topology.rank_of_block[iface.b2 + 1]
        has1 = haskey(transports, iface.b1)
        has2 = haskey(transports, iface.b2)
        d1 = topology.block_dims[iface.b1 + 1]
        d2 = topology.block_dims[iface.b2 + 1]
        f1 = structured_face_frame(Int(iface.f1))
        f2 = structured_face_frame(Int(iface.f2))
        ax1, ax2 = Int(f1.normal_axis), Int(f2.normal_axis)
        sh1, sh2 = _rmhd_curv_flux_shift(ax1), _rmhd_curv_flux_shift(ax2)
        nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
        sgn = T(iface.normal_sign)

        if has1 && has2
            F1 = transports[iface.b1].fluxes[ax1]
            F2 = transports[iface.b2].fluxes[ax2]
            @inbounds for iv in 1:nv1, iu in 1:nu1
                du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                i1 = _rmhd_mb_face_loc(Int(iface.f1), d1, iu, iv) + sh1
                i2 = _rmhd_mb_face_loc(Int(iface.f2), d2, du, dv) + sh2
                for c in 1:8
                    fc = T(0.5) * (F1[i1, c] + sgn * F2[i2, c])
                    F1[i1, c] = fc
                    F2[i2, c] = sgn * fc
                end
            end
        elseif use_mpi && (has1 || has2)
            ncount = nu1 * nv1 * 8
            tag_1to2 = tag_base + 2 * iface.id
            tag_2to1 = tag_base + 2 * iface.id + 1
            if has1
                F1 = transports[iface.b1].fluxes[ax1]
                sbuf = Vector{T}(undef, ncount)
                rbuf = Vector{T}(undef, ncount)
                pos = 0
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    i1 = _rmhd_mb_face_loc(Int(iface.f1), d1, iu, iv) + sh1
                    for c in 1:8; pos += 1; sbuf[pos] = F1[i1, c]; end
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r2, tag=tag_2to1))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r2, tag=tag_1to2))
                push!(recv_jobs, (iface, true, rbuf))
            else
                F2 = transports[iface.b2].fluxes[ax2]
                sbuf = Vector{T}(undef, ncount)
                rbuf = Vector{T}(undef, ncount)
                pos = 0
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                    i2 = _rmhd_mb_face_loc(Int(iface.f2), d2, du, dv) + sh2
                    for c in 1:8; pos += 1; sbuf[pos] = F2[i2, c]; end
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r1, tag=tag_1to2))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r1, tag=tag_2to1))
                push!(recv_jobs, (iface, false, rbuf))
            end
        end
    end

    if use_mpi && !isempty(reqs)
        MPI.Waitall(reqs)
        for (iface, is_side1, rbuf) in recv_jobs
            d1 = topology.block_dims[iface.b1 + 1]
            d2 = topology.block_dims[iface.b2 + 1]
            f1 = structured_face_frame(Int(iface.f1))
            f2 = structured_face_frame(Int(iface.f2))
            ax1, ax2 = Int(f1.normal_axis), Int(f2.normal_axis)
            sh1, sh2 = _rmhd_curv_flux_shift(ax1), _rmhd_curv_flux_shift(ax2)
            nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
            sgn = T(iface.normal_sign)
            pos = 0
            if is_side1
                F1 = transports[iface.b1].fluxes[ax1]
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    i1 = _rmhd_mb_face_loc(Int(iface.f1), d1, iu, iv) + sh1
                    for c in 1:8
                        pos += 1
                        F1[i1, c] = T(0.5) * (F1[i1, c] + sgn * rbuf[pos])
                    end
                end
            else
                F2 = transports[iface.b2].fluxes[ax2]
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                    i2 = _rmhd_mb_face_loc(Int(iface.f2), d2, du, dv) + sh2
                    for c in 1:8
                        pos += 1
                        fc = T(0.5) * (rbuf[pos] + sgn * F2[i2, c])
                        F2[i2, c] = sgn * fc
                    end
                end
            end
        end
    end
    return nothing
end

"""Canonicalize shared-face initial magnetic fluxes `Phi_b2 = sigma_n * Phi_b1` and verify agreement."""
function rmhd_multiblock_sync_initial_phi!(
    states::Dict{Int,RMHDStructuredStageState{T}},
    topology::RMHDMultiblockTopology;
    comm=nothing,
    tol::T=T(1e-11),
    tag_base::Int=18000,
) where {T<:AbstractFloat}
    use_mpi = comm !== nothing && MPI.Comm_size(comm) > 1
    reqs = use_mpi ? MPI.Request[] : nothing
    recv_jobs = Tuple{RMHDInterfacePair,Bool,Vector{T}}[]
    send_bufs = Vector{T}[]
    offset = CartesianIndex(NG, NG, NG)

    for iface in topology.interfaces
        r1 = topology.rank_of_block[iface.b1 + 1]
        r2 = topology.rank_of_block[iface.b2 + 1]
        has1 = haskey(states, iface.b1)
        has2 = haskey(states, iface.b2)
        d1 = topology.block_dims[iface.b1 + 1]
        d2 = topology.block_dims[iface.b2 + 1]
        f1 = structured_face_frame(Int(iface.f1))
        f2 = structured_face_frame(Int(iface.f2))
        ax1, ax2 = Int(f1.normal_axis), Int(f2.normal_axis)
        nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
        sgn = T(iface.normal_sign)

        if has1 && has2
            P1 = states[iface.b1].faces[ax1]
            P2 = states[iface.b2].faces[ax2]
            @inbounds for iv in 1:nv1, iu in 1:nu1
                du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                i1 = _rmhd_mb_face_loc(Int(iface.f1), d1, iu, iv) + offset
                i2 = _rmhd_mb_face_loc(Int(iface.f2), d2, du, dv) + offset
                p1, p2 = P1[i1], P2[i2]
                scale = max(one(T), abs(p1), abs(p2))
                abs(p1 - sgn * p2) <= tol * scale || throw(ArgumentError(
                    "initial shared-face Phi mismatch on interface ($(iface.b1),$(iface.f1))<->($(iface.b2),$(iface.f2)): $p1 vs $(sgn*p2)"))
                pc = T(0.5) * (p1 + sgn * p2)
                P1[i1] = pc
                P2[i2] = sgn * pc
            end
        elseif use_mpi && (has1 || has2)
            ncount = nu1 * nv1
            tag_1to2 = tag_base + 2 * iface.id
            tag_2to1 = tag_base + 2 * iface.id + 1
            if has1
                P1 = states[iface.b1].faces[ax1]
                sbuf = Vector{T}(undef, ncount); rbuf = Vector{T}(undef, ncount)
                pos = 0
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    pos += 1; sbuf[pos] = P1[_rmhd_mb_face_loc(Int(iface.f1), d1, iu, iv) + offset]
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r2, tag=tag_2to1))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r2, tag=tag_1to2))
                push!(recv_jobs, (iface, true, rbuf))
            else
                P2 = states[iface.b2].faces[ax2]
                sbuf = Vector{T}(undef, ncount); rbuf = Vector{T}(undef, ncount)
                pos = 0
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                    pos += 1; sbuf[pos] = P2[_rmhd_mb_face_loc(Int(iface.f2), d2, du, dv) + offset]
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r1, tag=tag_1to2))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r1, tag=tag_2to1))
                push!(recv_jobs, (iface, false, rbuf))
            end
        end
    end

    if use_mpi && !isempty(reqs)
        MPI.Waitall(reqs)
        for (iface, is_side1, rbuf) in recv_jobs
            d1 = topology.block_dims[iface.b1 + 1]; d2 = topology.block_dims[iface.b2 + 1]
            f1 = structured_face_frame(Int(iface.f1)); f2 = structured_face_frame(Int(iface.f2))
            ax1, ax2 = Int(f1.normal_axis), Int(f2.normal_axis)
            nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
            sgn = T(iface.normal_sign)
            pos = 0
            if is_side1
                P1 = states[iface.b1].faces[ax1]
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    pos += 1
                    i1 = _rmhd_mb_face_loc(Int(iface.f1), d1, iu, iv) + offset
                    p1, p2 = P1[i1], rbuf[pos]
                    scale = max(one(T), abs(p1), abs(p2))
                    abs(p1 - sgn * p2) <= tol * scale || throw(ArgumentError(
                        "initial MPI shared-face Phi mismatch on ($(iface.b1),$(iface.f1)): $p1 vs $(sgn*p2)"))
                    P1[i1] = T(0.5) * (p1 + sgn * p2)
                end
            else
                P2 = states[iface.b2].faces[ax2]
                @inbounds for iv in 1:nv1, iu in 1:nu1
                    pos += 1
                    du, dv = _rmhd_mb_map_cell_uv(iface.transform_1to2, f1, f2, d1, iu, iv)
                    i2 = _rmhd_mb_face_loc(Int(iface.f2), d2, du, dv) + offset
                    p1, p2 = rbuf[pos], P2[i2]
                    scale = max(one(T), abs(p1), abs(p2))
                    abs(p1 - sgn * p2) <= tol * scale || throw(ArgumentError(
                        "initial MPI shared-face Phi mismatch on ($(iface.b2),$(iface.f2)): $p1 vs $(sgn*p2)"))
                    P2[i2] = sgn * T(0.5) * (p1 + sgn * p2)
                end
            end
        end
    end
    return nothing
end

# ── Step 4a: Exact 4-sector SG07 for all interior edges lying on interblock interface faces ──

@inline function _rmhd_sg07_directed_4cycle(
    ec1::T, ec2::T, ec3::T, ec4::T,
    ef12::T, ef23::T, ef34::T, ef41::T,
    w12::T, w23::T, w34::T, w41::T,
) where {T<:AbstractFloat}
    t1 = ef12 + w12 * (ef41 - ec1) + (one(T) - w12) * (ef23 - ec2)
    t2 = ef23 + w23 * (ef12 - ec2) + (one(T) - w23) * (ef34 - ec3)
    t3 = ef34 + w34 * (ef23 - ec3) + (one(T) - w34) * (ef41 - ec4)
    t4 = ef41 + w41 * (ef34 - ec4) + (one(T) - w41) * (ef12 - ec1)
    return T(0.25) * (t1 + t2 + t3 + t4)
end

@inline function _rmhd_pack_iface_edge_side(
    state::RMHDStructuredStageState{T},
    transport::RMHDStageTransport{T},
    geom::RMHDCurvilinearGeometry{T},
    fid::Int,
    dims::NTuple{3,Int},
    e_is_u::Bool,
    i_edge::Int,
    i_trans::Int,
) where {T<:AbstractFloat}
    # Pack (ec_minus, ec_plus, ef_perp, w_perp, ef_iface_minus, w_iface_minus, ef_iface_plus, w_iface_plus, dl)
    # for one side of an interior edge lying on face `fid`.
    f = structured_face_frame(fid)
    n_ax = Int(f.normal_axis)
    u_ax, v_ax = Int(f.u_axis), Int(f.v_axis)
    e_ax = e_is_u ? u_ax : v_ax
    t_ax = e_is_u ? v_ax : u_ax
    n_face = f.side_sign < 0 ? 1 : (dims[n_ax] + 1)
    n_cell = f.side_sign < 0 ? 1 : dims[n_ax]

    iu_e = e_is_u ? i_edge : i_trans
    iv_e = e_is_u ? i_trans : i_edge
    eloc = CartesianIndex(structured_face_array_index(fid, n_face, iu_e, iv_e))
    evx, evy, evz = geom.edge_vectors[e_ax]
    dl = geom.edge_lengths[e_ax][eloc]
    t_hat = SVector{3,T}(evx[eloc] / dl, evy[eloc] / dl, evz[eloc] / dl)

    # Minus and plus cells in `b` along `t_ax`.
    iu_m = e_is_u ? i_edge : (i_trans - 1)
    iv_m = e_is_u ? (i_trans - 1) : i_edge
    iu_p = e_is_u ? i_edge : i_trans
    iv_p = e_is_u ? i_trans : i_edge

    c_m = CartesianIndex(structured_face_array_index(fid, NG + n_cell, NG + iu_m, NG + iv_m))
    c_p = CartesianIndex(structured_face_array_index(fid, NG + n_cell, NG + iu_p, NG + iv_p))
    c_m_gh = _rmhd_mb_face_cell_index(fid, dims, 1, iu_m, iv_m; ghost_side=true)
    c_p_gh = _rmhd_mb_face_cell_index(fid, dims, 1, iu_p, iv_p; ghost_side=true)

    ec_m = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(state.primitive, c_m)), t_hat)
    ec_p = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(state.primitive, c_p)), t_hat)

    # Interior perpendicular face (axis `t_ax`) separating `c_m` -> `c_p`.
    f_perp_loc = CartesianIndex(structured_face_array_index(fid, n_cell, iu_e, iv_e))
    ef_perp, w_perp = _rmhd_curv_face_edge_sample(
        transport.fluxes[t_ax], state.U, state.primitive, geom.stage.metrics,
        f_perp_loc, c_m, c_p, t_ax, t_hat,
    )

    # Two shared interface faces on `fid` (axis `n_ax`).
    f_im_loc = CartesianIndex(structured_face_array_index(fid, n_face, iu_m, iv_m))
    f_ip_loc = CartesianIndex(structured_face_array_index(fid, n_face, iu_p, iv_p))
    im_lo, im_hi = f.side_sign < 0 ? (c_m_gh, c_m) : (c_m, c_m_gh)
    ip_lo, ip_hi = f.side_sign < 0 ? (c_p_gh, c_p) : (c_p, c_p_gh)
    ef_im, w_im = _rmhd_curv_face_edge_sample(
        transport.fluxes[n_ax], state.U, state.primitive, geom.stage.metrics,
        f_im_loc, im_lo, im_hi, n_ax, t_hat,
    )
    ef_ip, w_ip = _rmhd_curv_face_edge_sample(
        transport.fluxes[n_ax], state.U, state.primitive, geom.stage.metrics,
        f_ip_loc, ip_lo, ip_hi, n_ax, t_hat,
    )
    return (ec_m, ec_p, ef_perp, w_perp, ef_im, w_im, ef_ip, w_ip, dl, eloc, e_ax)
end

@inline function _rmhd_iface_edge_map_to_b2(
    iface::RMHDInterfacePair,
    d1::NTuple{3,Int},
    e_is_u1::Bool,
    i_edge1::Int,
    i_trans1::Int,
)
    f1 = structured_face_frame(Int(iface.f1))
    f2 = structured_face_frame(Int(iface.f2))
    u1_ax, v1_ax = Int(f1.u_axis), Int(f1.v_axis)
    u2_ax, v2_ax = Int(f2.u_axis), Int(f2.v_axis)
    e_ax1 = e_is_u1 ? u1_ax : v1_ax
    t_ax1 = e_is_u1 ? v1_ax : u1_ax
    pm = iface.phys_map_1to2
    e_is_u2 = abs(Int(pm[u2_ax])) == e_ax1
    e_ax2 = e_is_u2 ? u2_ax : v2_ax
    t_ax2 = e_is_u2 ? v2_ax : u2_ax
    edge_ori = Int8(pm[e_ax2] < 0 ? -1 : 1)
    t_ori = Int8(pm[t_ax2] < 0 ? -1 : 1)
    i_edge2 = edge_ori < 0 ? (d1[e_ax1] + 1 - i_edge1) : i_edge1
    i_trans2 = t_ori < 0 ? (d1[t_ax1] + 2 - i_trans1) : i_trans1
    return e_is_u2, i_edge2, i_trans2, edge_ori, t_ori
end

function _rmhd_sync_interface_interior_edges!(
    states::Dict{Int,RMHDStructuredStageState{T}},
    transports::Dict{Int,RMHDStageTransport{T}},
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}},
    topology::RMHDMultiblockTopology;
    comm=nothing,
    tag_base::Int=20000,
) where {T<:AbstractFloat}
    use_mpi = comm !== nothing && MPI.Comm_size(comm) > 1
    reqs = use_mpi ? MPI.Request[] : nothing
    recv_jobs = Tuple{RMHDInterfacePair,Bool,Vector{T}}[]
    send_bufs = Vector{T}[]

    # Payload per edge from b2 -> b1: 4 floats (ec_m2, ec_p2, ef_perp2, w_perp2)
    # Result per edge from b1 -> b2: 1 float (emf_b2).
    # For MPI, pack all interior edges of both families (u-edges and v-edges) of iface into one message!
    for iface in topology.interfaces
        r1 = topology.rank_of_block[iface.b1 + 1]
        r2 = topology.rank_of_block[iface.b2 + 1]
        has1 = haskey(states, iface.b1)
        has2 = haskey(states, iface.b2)
        d1 = topology.block_dims[iface.b1 + 1]
        d2 = topology.block_dims[iface.b2 + 1]
        f1 = structured_face_frame(Int(iface.f1))
        nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
        n_edges = nu1 * max(nv1 - 1, 0) + nv1 * max(nu1 - 1, 0)
        n_edges == 0 && continue
        s1 = f1.side_sign

        if has1 && has2
            st1, tr1, g1 = states[iface.b1], transports[iface.b1], geometries[iface.b1]
            st2, tr2, g2 = states[iface.b2], transports[iface.b2], geometries[iface.b2]
            for (e_is_u1, n_e, n_t) in ((true, nu1, nv1), (false, nv1, nu1))
                for it in 2:n_t, ie in 1:n_e
                    ec1_m, ec1_p, ef1_p, w1_p, ef_im, w_im, ef_ip, w_ip, dl, eloc1, e_ax1 =
                        _rmhd_pack_iface_edge_side(st1, tr1, g1, Int(iface.f1), d1, e_is_u1, ie, it)
                    e_is_u2, ie2, it2, edge_ori, t_ori = _rmhd_iface_edge_map_to_b2(iface, d1, e_is_u1, ie, it)
                    ec2_m, ec2_p, ef2_p, w2_p, _, _, _, _, _, eloc2, e_ax2 =
                        _rmhd_pack_iface_edge_side(st2, tr2, g2, Int(iface.f2), d2, e_is_u2, ie2, it2)
                    eo = T(edge_ori)
                    # Orient b2 values to b1's edge tangent and match sector ordering A(1)=b1_m, B(2)=b1_p, C(3)=b2_p, D(4)=b2_m.
                    ec3 = eo * (t_ori > 0 ? ec2_p : ec2_m)
                    ec4 = eo * (t_ori > 0 ? ec2_m : ec2_p)
                    ef34 = eo * ef2_p
                    w12 = w1_p
                    w23 = s1 > 0 ? w_ip : (one(T) - w_ip)
                    w34 = t_ori > 0 ? (one(T) - w2_p) : w2_p
                    w41 = s1 > 0 ? (one(T) - w_im) : w_im
                    e_t = _rmhd_sg07_directed_4cycle(ec1_m, ec1_p, ec3, ec4, ef1_p, ef_ip, ef34, ef_im, w12, w23, w34, w41)
                    emf1 = e_t * dl
                    @inbounds begin
                        tr1.edges[e_ax1][eloc1] = emf1
                        tr2.edges[e_ax2][eloc2] = eo * emf1
                    end
                end
            end
        elseif use_mpi && (has1 || has2)
            # Symmetric two-way exchange: each side sends its 4 local scalars so BOTH ranks compute identical bit-exact EMF!
            ncount = n_edges * 4
            tag_1to2 = tag_base + 2 * iface.id
            tag_2to1 = tag_base + 2 * iface.id + 1
            if has1
                st1, tr1, g1 = states[iface.b1], transports[iface.b1], geometries[iface.b1]
                sbuf = Vector{T}(undef, ncount); rbuf = Vector{T}(undef, ncount)
                pos = 0
                for (e_is_u1, n_e, n_t) in ((true, nu1, nv1), (false, nv1, nu1))
                    for it in 2:n_t, ie in 1:n_e
                        ec1_m, ec1_p, ef1_p, w1_p, _, _, _, _, _, _, _ =
                            _rmhd_pack_iface_edge_side(st1, tr1, g1, Int(iface.f1), d1, e_is_u1, ie, it)
                        @inbounds begin
                            sbuf[pos + 1] = ec1_m; sbuf[pos + 2] = ec1_p
                            sbuf[pos + 3] = ef1_p; sbuf[pos + 4] = w1_p
                        end
                        pos += 4
                    end
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r2, tag=tag_2to1))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r2, tag=tag_1to2))
                push!(recv_jobs, (iface, true, rbuf))
            else
                st2, tr2, g2 = states[iface.b2], transports[iface.b2], geometries[iface.b2]
                sbuf = Vector{T}(undef, ncount); rbuf = Vector{T}(undef, ncount)
                pos = 0
                for (e_is_u1, n_e, n_t) in ((true, nu1, nv1), (false, nv1, nu1))
                    for it in 2:n_t, ie in 1:n_e
                        e_is_u2, ie2, it2, _, _ = _rmhd_iface_edge_map_to_b2(iface, d1, e_is_u1, ie, it)
                        ec2_m, ec2_p, ef2_p, w2_p, _, _, _, _, _, _, _ =
                            _rmhd_pack_iface_edge_side(st2, tr2, g2, Int(iface.f2), d2, e_is_u2, ie2, it2)
                        @inbounds begin
                            sbuf[pos + 1] = ec2_m; sbuf[pos + 2] = ec2_p
                            sbuf[pos + 3] = ef2_p; sbuf[pos + 4] = w2_p
                        end
                        pos += 4
                    end
                end
                push!(send_bufs, sbuf)
                push!(reqs, MPI.Irecv!(rbuf, comm; source=r1, tag=tag_1to2))
                push!(reqs, MPI.Isend(sbuf, comm; dest=r1, tag=tag_2to1))
                push!(recv_jobs, (iface, false, rbuf))
            end
        end
    end

    if use_mpi && !isempty(reqs)
        MPI.Waitall(reqs)
        for (iface, is_side1, rbuf) in recv_jobs
            d1 = topology.block_dims[iface.b1 + 1]
            d2 = topology.block_dims[iface.b2 + 1]
            f1 = structured_face_frame(Int(iface.f1))
            nu1, nv1 = d1[Int(f1.u_axis)], d1[Int(f1.v_axis)]
            s1 = f1.side_sign
            pos = 0
            if is_side1
                st1, tr1, g1 = states[iface.b1], transports[iface.b1], geometries[iface.b1]
                for (e_is_u1, n_e, n_t) in ((true, nu1, nv1), (false, nv1, nu1))
                    for it in 2:n_t, ie in 1:n_e
                        ec1_m, ec1_p, ef1_p, w1_p, ef_im, w_im, ef_ip, w_ip, dl, eloc1, e_ax1 =
                            _rmhd_pack_iface_edge_side(st1, tr1, g1, Int(iface.f1), d1, e_is_u1, ie, it)
                        _, _, _, edge_ori, t_ori = _rmhd_iface_edge_map_to_b2(iface, d1, e_is_u1, ie, it)
                        ec2_m, ec2_p, ef2_p, w2_p = rbuf[pos + 1], rbuf[pos + 2], rbuf[pos + 3], rbuf[pos + 4]
                        pos += 4
                        eo = T(edge_ori)
                        ec3 = eo * (t_ori > 0 ? ec2_p : ec2_m)
                        ec4 = eo * (t_ori > 0 ? ec2_m : ec2_p)
                        ef34 = eo * ef2_p
                        w12 = w1_p
                        w23 = s1 > 0 ? w_ip : (one(T) - w_ip)
                        w34 = t_ori > 0 ? (one(T) - w2_p) : w2_p
                        w41 = s1 > 0 ? (one(T) - w_im) : w_im
                        e_t = _rmhd_sg07_directed_4cycle(ec1_m, ec1_p, ec3, ec4, ef1_p, ef_ip, ef34, ef_im, w12, w23, w34, w41)
                        @inbounds tr1.edges[e_ax1][eloc1] = e_t * dl
                    end
                end
            else
                st2, tr2, g2 = states[iface.b2], transports[iface.b2], geometries[iface.b2]
                f2 = structured_face_frame(Int(iface.f2))
                s2 = f2.side_sign
                for (e_is_u1, n_e, n_t) in ((true, nu1, nv1), (false, nv1, nu1))
                    for it in 2:n_t, ie in 1:n_e
                        e_is_u2, ie2, it2, edge_ori, t_ori = _rmhd_iface_edge_map_to_b2(iface, d1, e_is_u1, ie, it)
                        ec2_m, ec2_p, ef2_p, w2_p, ef2_im, w2_im, ef2_ip, w2_ip, dl, eloc2, e_ax2 =
                            _rmhd_pack_iface_edge_side(st2, tr2, g2, Int(iface.f2), d2, e_is_u2, ie2, it2)
                        ec1_m, ec1_p, ef1_p, w1_p = rbuf[pos + 1], rbuf[pos + 2], rbuf[pos + 3], rbuf[pos + 4]
                        pos += 4
                        eo = T(edge_ori)
                        # Map b2's shared interface faces back to b1's minus/plus ordering for exact parity!
                        ef_ip_1 = eo * (t_ori > 0 ? ef2_ip : ef2_im)
                        ef_im_1 = eo * (t_ori > 0 ? ef2_im : ef2_ip)
                        # Interface flux weight on b2 uses +n2 = nsign * (+n1); map to B(2)->C(3) and D(4)->A(1).
                        w2_for_ip = t_ori > 0 ? w2_ip : w2_im
                        w2_for_im = t_ori > 0 ? w2_im : w2_ip
                        # Going from b1 -> b2 means entering b2: inward normal of b2 is -s2*(+n2).
                        # In b2, w2_face is weight along +n2. Entering b2 is along -s2*(+n2), so weight for b1->b2 is:
                        w23 = s2 < 0 ? w2_for_ip : (one(T) - w2_for_ip)
                        w41 = s2 < 0 ? (one(T) - w2_for_im) : w2_for_im
                        ec3 = eo * (t_ori > 0 ? ec2_p : ec2_m)
                        ec4 = eo * (t_ori > 0 ? ec2_m : ec2_p)
                        ef34 = eo * ef2_p
                        w12 = w1_p
                        w34 = t_ori > 0 ? (one(T) - w2_p) : w2_p
                        e_t = _rmhd_sg07_directed_4cycle(ec1_m, ec1_p, ec3, ec4, ef1_p, ef_ip_1, ef34, ef_im_1, w12, w23, w34, w41)
                        @inbounds tr2.edges[e_ax2][eloc2] = eo * e_t * dl
                    end
                end
            end
        end
    end
    return nothing
end

# ── Step 4b: Valence-agnostic multi-block block-edge & junction EMF solver (3-way butterfly, 4-way, M-way) ──

@inline function _rmhd_junction_sector_angle(
    n1::SVector{3,T},
    n2::SVector{3,T},
    t_hat::SVector{3,T},
) where {T<:AbstractFloat}
    p1 = n1 - dot(n1, t_hat) * t_hat
    p2 = n2 - dot(n2, t_hat) * t_hat
    np = sqrt(sum(abs2, p1) * sum(abs2, p2))
    np > eps(T) || return T(pi) / T(2)
    c = clamp(dot(p1, p2) / np, -one(T), one(T))
    return T(pi) - acos(c)
end

@inline function _rmhd_block_edge_local_coords(edge::RMHDBlockEdge, dims::NTuple{3,Int}, seg::Int)
    e_ax = rmhd_block_edge_axis(edge)
    fa, fb = Int(edge.fa), Int(edge.fb)
    ax_a, ax_b = (fa + 1) ÷ 2, (fb + 1) ÷ 2
    # Local 1-based edge index on (Nx+1, Ny+1, Nz+1)
    eloc = ntuple(3) do d
        if d == e_ax
            seg
        elseif d == ax_a
            isodd(fa) ? 1 : dims[d] + 1
        else
            isodd(fb) ? 1 : dims[d] + 1
        end
    end
    # Adjacent owned interior corner cell index (1-based)
    cloc = ntuple(3) do d
        if d == e_ax
            seg
        elseif d == ax_a
            isodd(fa) ? 1 : dims[d]
        else
            isodd(fb) ? 1 : dims[d]
        end
    end
    return e_ax, CartesianIndex(eloc), CartesianIndex(cloc)
end

@inline function _rmhd_junction_face_sample_for_edge(
    state::RMHDStructuredStageState{T},
    transport::RMHDStageTransport{T},
    geom::RMHDCurvilinearGeometry{T},
    fid::Int,
    dims::NTuple{3,Int},
    cloc::CartesianIndex{3},
    t_hat_canon::SVector{3,T},
) where {T<:AbstractFloat}
    f = structured_face_frame(fid)
    n_ax = Int(f.normal_axis)
    n_face = f.side_sign < 0 ? 1 : (dims[n_ax] + 1)
    floc = CartesianIndex(Base.setindex(Tuple(cloc), n_face, n_ax))
    c_in = cloc + CartesianIndex(NG, NG, NG)
    step = _rmhd_curv_step(n_ax)
    c_gh = f.side_sign < 0 ? (c_in - step) : (c_in + step)
    c_lo, c_hi = f.side_sign < 0 ? (c_gh, c_in) : (c_in, c_gh)
    ef, w = _rmhd_curv_face_edge_sample(
        transport.fluxes[n_ax], state.U, state.primitive, geom.stage.metrics,
        floc, c_lo, c_hi, n_ax, t_hat_canon,
    )
    # Inward normal vector of face `fid` into this sector cell.
    off_m = 4 * (n_ax - 1)
    pf = floc + CartesianIndex(NG, NG, NG)
    m = geom.stage.metrics
    inward = T(f.side_sign < 0 ? 1 : -1)
    @inbounds n_in = inward * SVector{3,T}(m[off_m + 2][pf], m[off_m + 3][pf], m[off_m + 4][pf])
    return ef, w, n_in
end

function _rmhd_pack_edge_group_sector(
    state::RMHDStructuredStageState{T},
    transport::RMHDStageTransport{T},
    geom::RMHDCurvilinearGeometry{T},
    edge::RMHDBlockEdge,
    ori::Int8,
    dims::NTuple{3,Int},
    len::Int,
    face_bcs::NTuple{6,Int32},
) where {T<:AbstractFloat}
    # Pack 8 scalars per segment k in 1:len:
    # (cell_emf, ef_a, w_a, ef_b, w_b, angle, dl, is_conducting_wall)
    payload = Matrix{T}(undef, 8, len)
    fa, fb = Int(edge.fa), Int(edge.fb)
    is_cw = (face_bcs[fa] == RMHD_BC_CONDUCTING_WALL || face_bcs[fb] == RMHD_BC_CONDUCTING_WALL) ? one(T) : zero(T)
    eo = T(ori)
    for k in 1:len
        seg = ori > 0 ? k : (len + 1 - k)
        e_ax, eloc, cloc = _rmhd_block_edge_local_coords(edge, dims, seg)
        evx, evy, evz = geom.edge_vectors[e_ax]
        dl = geom.edge_lengths[e_ax][eloc]
        t_canon = eo * SVector{3,T}(evx[eloc] / dl, evy[eloc] / dl, evz[eloc] / dl)
        c_pad = cloc + CartesianIndex(NG, NG, NG)
        ec = dot(_rmhd_curv_cell_electric(_rmhd_curv_read_prim(state.primitive, c_pad)), t_canon)
        efa, wa, na_in = _rmhd_junction_face_sample_for_edge(state, transport, geom, fa, dims, cloc, t_canon)
        efb, wb, nb_in = _rmhd_junction_face_sample_for_edge(state, transport, geom, fb, dims, cloc, t_canon)
        ang = _rmhd_junction_sector_angle(na_in, nb_in, t_canon)
        @inbounds begin
            payload[1, k] = ec
            payload[2, k] = efa; payload[3, k] = wa
            payload[4, k] = efb; payload[5, k] = wb
            payload[6, k] = ang
            payload[7, k] = dl
            payload[8, k] = is_cw
        end
    end
    return payload
end

function _rmhd_solve_generalized_junction_emf(
    group::RMHDEdgeGroup,
    sector_payloads::Vector{Matrix{T}},
) where {T<:AbstractFloat}
    nsect = length(group.edges)
    len = group.length
    emf_canon = Vector{T}(undef, len)

    if !group.is_closed
        # Open boundary fan touching physical boundaries: conducting wall zeros identically,
        # otherwise average real-face EMFs across all incident sectors (exact for free-stream).
        for k in 1:len
            any_cw = any(s -> sector_payloads[s][8, k] > zero(T), 1:nsect)
            if any_cw
                emf_canon[k] = zero(T)
            else
                acc = zero(T)
                for s in 1:nsect
                    acc += T(0.5) * (sector_payloads[s][2, k] + sector_payloads[s][4, k]) * sector_payloads[s][7, k]
                end
                emf_canon[k] = acc / T(nsect)
            end
        end
        return emf_canon
    end

    # Closed M-sector junction (M = 3 butterfly, M = 4 regular, M >= 3 arbitrary valence).
    nfaces = length(group.faces)
    cell_emf = Vector{T}(undef, nsect)
    sector_angle = Vector{T}(undef, nsect)
    face_emf = Vector{T}(undef, nfaces)
    face_weight = Vector{T}(undef, nfaces)
    neg_sec = [gf.negative_sector for gf in group.faces]
    pos_sec = [gf.positive_sector for gf in group.faces]

    for k in 1:len
        dl = sector_payloads[1][7, k]
        for s in 1:nsect
            cell_emf[s] = sector_payloads[s][1, k]
            sector_angle[s] = sector_payloads[s][6, k]
        end
        for (fi, gf) in enumerate(group.faces)
            s1, f1 = gf.first_sector, gf.first_face
            s2, f2 = gf.second_sector, gf.second_face
            e1 = group.edges[s1]
            e2 = group.edges[s2]
            ef1, w1 = f1 == e1.fa ? (sector_payloads[s1][2, k], sector_payloads[s1][3, k]) :
                                    (sector_payloads[s1][4, k], sector_payloads[s1][5, k])
            ef2, w2_raw = f2 == e2.fa ? (sector_payloads[s2][2, k], sector_payloads[s2][3, k]) :
                                        (sector_payloads[s2][4, k], sector_payloads[s2][5, k])
            # Convert s2's face weight to s1's canonical normal direction (`+axis(f1)`).
            w2 = gf.normal_sign > 0 ? w2_raw : (one(T) - w2_raw)
            face_emf[fi] = T(0.5) * (ef1 + ef2)
            face_weight[fi] = T(0.5) * (w1 + w2)
        end
        ang_sum = sum(sector_angle)
        total = zero(T)
        for fi in 1:nfaces
            ns = neg_sec[fi]
            ps = pos_sec[fi]
            q_f = (sector_angle[ns] + sector_angle[ps]) / (T(2) * ang_sum)
            ns_other = group.sector_faces[ns][1] == fi ? group.sector_faces[ns][2] : group.sector_faces[ns][1]
            ps_other = group.sector_faces[ps][1] == fi ? group.sector_faces[ps][2] : group.sector_faces[ps][1]
            w = face_weight[fi]
            corr = w * (face_emf[ns_other] - cell_emf[ns]) +
                   (one(T) - w) * (face_emf[ps_other] - cell_emf[ps])
            total += q_f * (face_emf[fi] + corr)
        end
        emf_canon[k] = total * dl
    end
    return emf_canon
end

function _rmhd_write_edge_group_solution!(
    transports::Dict{Int,RMHDStageTransport{T}},
    topology::RMHDMultiblockTopology,
    group::RMHDEdgeGroup,
    emf_canon::Vector{T},
) where {T}
    len = group.length
    for (s, edge) in enumerate(group.edges)
        haskey(transports, edge.bid) || continue
        ori = group.orientations[s]
        eo = T(ori)
        dims = topology.block_dims[edge.bid + 1]
        tr = transports[edge.bid]
        for k in 1:len
            seg = ori > 0 ? k : (len + 1 - k)
            e_ax, eloc, _ = _rmhd_block_edge_local_coords(edge, dims, seg)
            @inbounds tr.edges[e_ax][eloc] = eo * emf_canon[k]
        end
    end
    return nothing
end

function _rmhd_sync_edge_groups!(
    states::Dict{Int,RMHDStructuredStageState{T}},
    transports::Dict{Int,RMHDStageTransport{T}},
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}},
    topology::RMHDMultiblockTopology;
    comm=nothing,
    tag_base::Int=24000,
) where {T<:AbstractFloat}
    use_mpi = comm !== nothing && MPI.Comm_size(comm) > 1
    my_rank = use_mpi ? MPI.Comm_rank(comm) : 0

    for group in topology.edge_groups
        nsect = length(group.edges)
        len = group.length
        owner = group.owner_rank
        all_local = all(e -> haskey(states, e.bid), group.edges)

        if all_local
            payloads = Vector{Matrix{T}}(undef, nsect)
            for (s, edge) in enumerate(group.edges)
                bid = edge.bid
                dims = topology.block_dims[bid + 1]
                fbcs = ntuple(f -> topology.face_bc[(bid, f)], 6)
                payloads[s] = _rmhd_pack_edge_group_sector(
                    states[bid], transports[bid], geometries[bid],
                    edge, group.orientations[s], dims, len, fbcs,
                )
            end
            emf_canon = _rmhd_solve_generalized_junction_emf(group, payloads)
            _rmhd_write_edge_group_solution!(transports, topology, group, emf_canon)
        elseif use_mpi
            # Check whether this rank participates in this edge group at all.
            local_sectors = [s for (s, e) in enumerate(group.edges) if haskey(states, e.bid)]
            (isempty(local_sectors) && my_rank != owner) && continue

            if my_rank == owner
                payloads = Vector{Matrix{T}}(undef, nsect)
                reqs = MPI.Request[]
                for (s, edge) in enumerate(group.edges)
                    bid = edge.bid
                    src_r = topology.rank_of_block[bid + 1]
                    if src_r == my_rank
                        dims = topology.block_dims[bid + 1]
                        fbcs = ntuple(f -> topology.face_bc[(bid, f)], 6)
                        payloads[s] = _rmhd_pack_edge_group_sector(
                            states[bid], transports[bid], geometries[bid],
                            edge, group.orientations[s], dims, len, fbcs,
                        )
                    else
                        buf = Matrix{T}(undef, 8, len)
                        payloads[s] = buf
                        push!(reqs, MPI.Irecv!(buf, comm; source=src_r, tag=tag_base + 16 * group.id + s))
                    end
                end
                isempty(reqs) || MPI.Waitall(reqs)
                emf_canon = _rmhd_solve_generalized_junction_emf(group, payloads)
                _rmhd_write_edge_group_solution!(transports, topology, group, emf_canon)
                # Send canonical solution once to each remote participating rank.
                remote_ranks = sort!(unique([topology.rank_of_block[e.bid + 1] for e in group.edges if topology.rank_of_block[e.bid + 1] != my_rank]))
                sreqs = MPI.Request[]
                for rr in remote_ranks
                    push!(sreqs, MPI.Isend(emf_canon, comm; dest=rr, tag=tag_base + 16 * group.id + 15))
                end
                isempty(sreqs) || MPI.Waitall(sreqs)
            else
                sreqs = MPI.Request[]
                sbufs = Matrix{T}[]
                for s in local_sectors
                    edge = group.edges[s]
                    bid = edge.bid
                    dims = topology.block_dims[bid + 1]
                    fbcs = ntuple(f -> topology.face_bc[(bid, f)], 6)
                    p = _rmhd_pack_edge_group_sector(
                        states[bid], transports[bid], geometries[bid],
                        edge, group.orientations[s], dims, len, fbcs,
                    )
                    push!(sbufs, p)
                    push!(sreqs, MPI.Isend(p, comm; dest=owner, tag=tag_base + 16 * group.id + s))
                end
                emf_canon = Vector{T}(undef, len)
                rreq = MPI.Irecv!(emf_canon, comm; source=owner, tag=tag_base + 16 * group.id + 15)
                MPI.Waitall([sreqs; rreq])
                _rmhd_write_edge_group_solution!(transports, topology, group, emf_canon)
            end
        end
    end
    return nothing
end

"""Full multi-block CT edge & junction synchronization (interior interface edges + arbitrary-valence junctions + walls)."""
function rmhd_multiblock_sync_edges!(
    states::Dict{Int,RMHDStructuredStageState{T}},
    transports::Dict{Int,RMHDStageTransport{T}},
    geometries::Dict{Int,RMHDCurvilinearGeometry{T}},
    topology::RMHDMultiblockTopology;
    comm=nothing,
) where {T<:AbstractFloat}
    # 1. Local interior & non-interblock boundary edges on each local block.
    for bid in topology.local_blocks
        fbcs = ntuple(f -> topology.face_bc[(bid, f)], 6)
        _rmhd_curv_compute_local_edges!(transports[bid], states[bid], geometries[bid], fbcs)
    end
    # 2. Interblock face interior edges (exact 4-sector SG07 across both incident blocks).
    _rmhd_sync_interface_interior_edges!(states, transports, geometries, topology; comm)
    # 3. Valence-agnostic multi-block block-edge & junction groups (3-way butterfly, 4-way, M-way, open walls).
    _rmhd_sync_edge_groups!(states, transports, geometries, topology; comm)
    # 4. Enforce conducting-wall zeroing and fill redundant axis-endpoint slices cleanly.
    for bid in topology.local_blocks
        dims = topology.block_dims[bid + 1]
        fbcs = ntuple(f -> topology.face_bc[(bid, f)], 6)
        tr = transports[bid]
        rmhd_curvilinear_zero_conducting_edges!(tr, dims, fbcs)
        per = ntuple(d -> fbcs[2 * d - 1] == RMHD_BC_PERIODIC && fbcs[2 * d] == RMHD_BC_PERIODIC, 3)
        for a in 1:3
            edge_out = tr.edges[a]
            @inbounds for idx in CartesianIndices(edge_out)
                idx[a] <= dims[a] && continue
                src = CartesianIndex(Base.setindex(Tuple(idx), per[a] ? 1 : dims[a], a))
                edge_out[idx] = edge_out[src]
            end
        end
    end
    return nothing
end
