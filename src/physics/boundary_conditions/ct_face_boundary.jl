# Magnetic physical face boundary conditions and wall reconstruction.

# ─── CT: Zero-gradient ghost fill for face B ───
# Recover the boundary-adjacent Cartesian field directly from staggered face
# fluxes. Q[B] is a derived cache and must never be an input to a face-B BC.
@inline function ct_recover_cell_b_lsq2_at(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    i, j, k,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    @inbounds begin
        area_i_lo = SVector(
            Areai[i,j,k]*nxi[i,j,k],
            Areai[i,j,k]*nyi[i,j,k],
            Areai[i,j,k]*nzi[i,j,k],
        )
        area_i_hi = SVector(
            Areai[i+Int32(1),j,k]*nxi[i+Int32(1),j,k],
            Areai[i+Int32(1),j,k]*nyi[i+Int32(1),j,k],
            Areai[i+Int32(1),j,k]*nzi[i+Int32(1),j,k],
        )
        area_j_lo = SVector(
            Areaj[i,j,k]*nxj[i,j,k],
            Areaj[i,j,k]*nyj[i,j,k],
            Areaj[i,j,k]*nzj[i,j,k],
        )
        area_j_hi = SVector(
            Areaj[i,j+Int32(1),k]*nxj[i,j+Int32(1),k],
            Areaj[i,j+Int32(1),k]*nyj[i,j+Int32(1),k],
            Areaj[i,j+Int32(1),k]*nzj[i,j+Int32(1),k],
        )
        area_k_lo = SVector(
            Areak[i,j,k]*nxk[i,j,k],
            Areak[i,j,k]*nyk[i,j,k],
            Areak[i,j,k]*nzk[i,j,k],
        )
        area_k_hi = SVector(
            Areak[i,j,k+Int32(1)]*nxk[i,j,k+Int32(1)],
            Areak[i,j,k+Int32(1)]*nyk[i,j,k+Int32(1)],
            Areak[i,j,k+Int32(1)]*nzk[i,j,k+Int32(1)],
        )
        return ct_recover_cell_b(
            area_i_lo, area_i_hi, area_j_lo, area_j_hi,
            area_k_lo, area_k_hi,
            _ct_total_face_flux(Bx_face, B0x_face, i, j, k),
            _ct_total_face_flux(Bx_face, B0x_face, i+Int32(1), j, k),
            _ct_total_face_flux(By_face, B0y_face, i, j, k),
            _ct_total_face_flux(By_face, B0y_face, i, j+Int32(1), k),
            _ct_total_face_flux(Bz_face, B0z_face, i, j, k),
            _ct_total_face_flux(Bz_face, B0z_face, i, j, k+Int32(1)),
        )
    end
end

# Same direction-aware structure as periodic fill.
function ct_zerograd_face_b_kernel!(
    Bface, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Area, normal_x, normal_y, normal_z,
    dir, nxp, nyp, nzp,
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    n1 = nxp + Int32(1) + Int32(2)*NG
    n2 = nyp + Int32(1) + Int32(2)*NG
    n3 = nzp + Int32(1) + Int32(2)*NG
    if i > n1 || j > n2 || k > n3; return; end
    ng = Int32(NG)
    source_i = ct_zerograd_face_source_index(
        i, nxp, ng, dir == Int32(1),
    )
    source_j = ct_zerograd_face_source_index(
        j, nyp, ng, dir == Int32(2),
    )
    source_k = ct_zerograd_face_source_index(
        k, nzp, ng, dir == Int32(3),
    )
    if source_i != i || source_j != j || source_k != k
        metric_n1 = nxp + Int32(2)*ng + (dir == Int32(1) ? Int32(1) : Int32(0))
        metric_n2 = nyp + Int32(2)*ng + (dir == Int32(2) ? Int32(1) : Int32(0))
        metric_n3 = nzp + Int32(2)*ng + (dir == Int32(3) ? Int32(1) : Int32(0))
        if i <= metric_n1 && j <= metric_n2 && k <= metric_n3
            if dir == Int32(1)
                left_i = max(source_i - Int32(1), ng + Int32(1))
                right_i = min(source_i, ng + nxp)
                @inbounds begin
                    left_b = ct_recover_cell_b_lsq2_at(
                        Bx_face, By_face, Bz_face,
                        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                        Areak, nxk, nyk, nzk,
                        left_i, source_j, source_k,
                    )
                    right_b = ct_recover_cell_b_lsq2_at(
                        Bx_face, By_face, Bz_face,
                        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                        Areak, nxk, nyk, nzk,
                        right_i, source_j, source_k,
                    )
                    bx, by, bz = FT(0.5) * (left_b + right_b)
                    bx, by, bz = ct_constrain_face_flux(
                        bx, by, bz,
                        Area[source_i, source_j, source_k],
                        normal_x[source_i, source_j, source_k],
                        normal_y[source_i, source_j, source_k],
                        normal_z[source_i, source_j, source_k],
                        Bface[source_i, source_j, source_k],
                    )
                    Bface[i, j, k] = Area[i, j, k] * (
                        bx*normal_x[i, j, k] + by*normal_y[i, j, k] +
                        bz*normal_z[i, j, k]
                    )
                end
            elseif dir == Int32(2)
                left_j = max(source_j - Int32(1), ng + Int32(1))
                right_j = min(source_j, ng + nyp)
                @inbounds begin
                    left_b = ct_recover_cell_b_lsq2_at(
                        Bx_face, By_face, Bz_face,
                        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                        Areak, nxk, nyk, nzk,
                        source_i, left_j, source_k,
                    )
                    right_b = ct_recover_cell_b_lsq2_at(
                        Bx_face, By_face, Bz_face,
                        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                        Areak, nxk, nyk, nzk,
                        source_i, right_j, source_k,
                    )
                    bx, by, bz = FT(0.5) * (left_b + right_b)
                    bx, by, bz = ct_constrain_face_flux(
                        bx, by, bz,
                        Area[source_i, source_j, source_k],
                        normal_x[source_i, source_j, source_k],
                        normal_y[source_i, source_j, source_k],
                        normal_z[source_i, source_j, source_k],
                        Bface[source_i, source_j, source_k],
                    )
                    Bface[i, j, k] = Area[i, j, k] * (
                        bx*normal_x[i, j, k] + by*normal_y[i, j, k] +
                        bz*normal_z[i, j, k]
                    )
                end
            else
                left_k = max(source_k - Int32(1), ng + Int32(1))
                right_k = min(source_k, ng + nzp)
                @inbounds begin
                    left_b = ct_recover_cell_b_lsq2_at(
                        Bx_face, By_face, Bz_face,
                        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                        Areak, nxk, nyk, nzk,
                        source_i, source_j, left_k,
                    )
                    right_b = ct_recover_cell_b_lsq2_at(
                        Bx_face, By_face, Bz_face,
                        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
                        Areak, nxk, nyk, nzk,
                        source_i, source_j, right_k,
                    )
                    bx, by, bz = FT(0.5) * (left_b + right_b)
                    bx, by, bz = ct_constrain_face_flux(
                        bx, by, bz,
                        Area[source_i, source_j, source_k],
                        normal_x[source_i, source_j, source_k],
                        normal_y[source_i, source_j, source_k],
                        normal_z[source_i, source_j, source_k],
                        Bface[source_i, source_j, source_k],
                    )
                    Bface[i, j, k] = Area[i, j, k] * (
                        bx*normal_x[i, j, k] + by*normal_y[i, j, k] +
                        bz*normal_z[i, j, k]
                    )
                end
            end
        else
            # The extra tangential reconstruction slot has no face metric.
            @inbounds Bface[i, j, k] = Bface[source_i, source_j, source_k]
        end
    end
    return
end

function ct_fill_zerograd_face_b!(b, nxp, nyp, nzp)
    n1x = nxp + 1 + 2*NG; n2x = nyp + 2*NG + 1; n3x = nzp + 2*NG + 1
    th_x = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1x, n2x, n3x) : nthreads
    nb_x = (cld(n1x, th_x[1]), cld(n2x, th_x[2]), cld(n3x, th_x[3]))
    @gpu_launch threads=th_x blocks=nb_x ct_zerograd_face_b_kernel!(
        b.Bx_face, b.Bx_face, b.By_face, b.Bz_face,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Areai, b.nxi, b.nyi, b.nzi,
        Int32(1), Int32(nxp), Int32(nyp), Int32(nzp))
    n1y = nxp + 2*NG + 1; n2y = nyp + 1 + 2*NG; n3y = nzp + 2*NG + 1
    th_y = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1y, n2y, n3y) : nthreads
    nb_y = (cld(n1y, th_y[1]), cld(n2y, th_y[2]), cld(n3y, th_y[3]))
    @gpu_launch threads=th_y blocks=nb_y ct_zerograd_face_b_kernel!(
        b.By_face, b.Bx_face, b.By_face, b.Bz_face,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        Int32(2), Int32(nxp), Int32(nyp), Int32(nzp))
    n1z = nxp + 2*NG + 1; n2z = nyp + 2*NG + 1; n3z = nzp + 1 + 2*NG
    th_z = isdefined(@__MODULE__, :_ct_coalesced_3d_threads) ?
        _ct_coalesced_3d_threads(n1z, n2z, n3z) : nthreads
    nb_z = (cld(n1z, th_z[1]), cld(n2z, th_z[2]), cld(n3z, th_z[3]))
    @gpu_launch threads=th_z blocks=nb_z ct_zerograd_face_b_kernel!(
        b.Bz_face, b.Bx_face, b.By_face, b.Bz_face,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Areak, b.nxk, b.nyk, b.nzk,
        Int32(3), Int32(nxp), Int32(nyp), Int32(nzp))
end

# Wall magnetic parity must be imposed on the authoritative oriented face
# fluxes, not on the derived cell-centered Q[B] cache. Insulating walls keep
# normal B even; reflecting/conducting walls use Athena++ parity (normal B odd).
@inline function ct_insulating_wall_face_active(
    index, ncell, ng, boundary_axis, side, face_kind, include_normal_face,
)
    lower = side == Int32(0)
    if boundary_axis == face_kind
        wall_face = lower ? ng + Int32(1) : ng + ncell + Int32(1)
        if include_normal_face
            return lower ? index <= wall_face : index >= wall_face
        end
        return lower ? index < wall_face : index > wall_face
    end
    return lower ? index <= ng : index > ng + ncell
end

@inline function ct_insulating_wall_source_index(
    index, ncell, ng, boundary_axis, side, face_kind,
)
    lower = side == Int32(0)
    if boundary_axis == face_kind
        wall_face = lower ? ng + Int32(1) : ng + ncell + Int32(1)
        if index == wall_face
            return lower ? wall_face + Int32(1) : wall_face - Int32(1)
        end
        return Int32(2)*wall_face - index
    end
    mirror_sum = lower ? Int32(2)*ng + Int32(1) :
                         Int32(2)*(ng + ncell) + Int32(1)
    return mirror_sum - index
end

@inline function ct_recover_face_b_lsq2_at(
    Bface, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Area, normal_x, normal_y, normal_z,
    face_kind, i, j, k, nxp, nyp, nzp,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
)
    ng = Int32(NG)
    cell_n1 = nxp + Int32(2)*ng
    cell_n2 = nyp + Int32(2)*ng
    cell_n3 = nzp + Int32(2)*ng
    if face_kind == Int32(1)
        left_b = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            max(i - Int32(1), Int32(1)), j, k,
            B0x_face, B0y_face, B0z_face,
        )
        right_b = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            min(i, cell_n1), j, k,
            B0x_face, B0y_face, B0z_face,
        )
    elseif face_kind == Int32(2)
        left_b = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, max(j - Int32(1), Int32(1)), k,
            B0x_face, B0y_face, B0z_face,
        )
        right_b = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, min(j, cell_n2), k,
            B0x_face, B0y_face, B0z_face,
        )
    else
        left_b = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, j, max(k - Int32(1), Int32(1)),
            B0x_face, B0y_face, B0z_face,
        )
        right_b = ct_recover_cell_b_lsq2_at(
            Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            i, j, min(k, cell_n3),
            B0x_face, B0y_face, B0z_face,
        )
    end
    magnetic = FT(0.5) * (left_b + right_b)
    return ct_constrain_face_flux(
        magnetic[1], magnetic[2], magnetic[3],
        Area[i,j,k], normal_x[i,j,k], normal_y[i,j,k], normal_z[i,j,k],
        _ct_total_face_flux(
            Bface,
            face_kind == Int32(1) ? B0x_face :
            (face_kind == Int32(2) ? B0y_face : B0z_face),
            i, j, k,
        ),
    )
end

@inline function ct_recover_reflected_wall_cell_b_at(
    Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
    indices, counts, wall_parities, B0x_face, B0y_face, B0z_face,
)
    source, reflection_counts, last_sides = _ct_wall_reflection_map(
        indices, counts, wall_parities, Int32(0),
    )
    magnetic = ct_recover_cell_b_lsq2_at(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
        source..., B0x_face, B0y_face, B0z_face,
    )
    return SVector(_ct_reflect_mapped_wall_field(
        magnetic[1], magnetic[2], magnetic[3],
        source, reflection_counts, last_sides, counts, wall_parities,
        nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
    ))
end

@inline function ct_recover_reflected_wall_face_b_at(
    Bface, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
    Area, normal_x, normal_y, normal_z, indices, counts,
    boundary_axis, side, face_kind, include_normal_face, wall_parities,
    B0x_face, B0y_face, B0z_face,
)
    wall_index = side == Int32(0) ? Int32(NG)+Int32(1) :
        Int32(NG)+counts[boundary_axis]+Int32(1)
    mapping_indices = if include_normal_face && boundary_axis == face_kind &&
                         indices[boundary_axis] == wall_index
        ntuple(axis -> axis == boundary_axis ?
            wall_index + (side == Int32(0) ? -Int32(1) : Int32(1)) : indices[axis], Val(3))
    else
        indices
    end
    source, reflection_counts, last_sides = _ct_wall_reflection_map(
        mapping_indices, counts, wall_parities, face_kind,
    )
    left_cell = ntuple(axis -> axis == face_kind ?
        max(source[axis]-Int32(1),Int32(1)) : source[axis], Val(3))
    right_cell = ntuple(axis -> axis == face_kind ?
        min(source[axis],counts[axis]+Int32(2)*Int32(NG)) : source[axis], Val(3))
    left_magnetic = ct_recover_reflected_wall_cell_b_at(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
        left_cell, counts, wall_parities, B0x_face, B0y_face, B0z_face,
    )
    right_magnetic = ct_recover_reflected_wall_cell_b_at(
        Bx_face, By_face, Bz_face,
        Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
        right_cell, counts, wall_parities, B0x_face, B0y_face, B0z_face,
    )
    magnetic = FT(0.5)*(left_magnetic+right_magnetic)
    background = face_kind == Int32(1) ? B0x_face :
        (face_kind == Int32(2) ? B0y_face : B0z_face)
    @inbounds magnetic = ct_constrain_face_flux(
        magnetic[1], magnetic[2], magnetic[3],
        Area[source...], normal_x[source...], normal_y[source...], normal_z[source...],
        _ct_total_face_flux(Bface,background,source...),
    )
    return _ct_reflect_mapped_wall_field(
        magnetic[1], magnetic[2], magnetic[3],
        source, reflection_counts, last_sides, counts, wall_parities,
        nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
    )
end

function ct_fill_insulating_wall_face_b_kernel!(
    Bface, Bx_face, By_face, Bz_face,
    Areai, nxi, nyi, nzi,
    Areaj, nxj, nyj, nzj,
    Areak, nxk, nyk, nzk,
    Area, normal_x, normal_y, normal_z,
    wall_normal_x, wall_normal_y, wall_normal_z,
    boundary_axis, side, face_kind, nxp, nyp, nzp, include_normal_face,
    preserve_normal,
    B0x_face=nothing, B0y_face=nothing, B0z_face=nothing,
    wall_parities=nothing,
    normal_phase::Int32=Int32(0),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    ng = Int32(NG)
    metric_n1 = nxp + Int32(2)*ng +
                (face_kind == Int32(1) ? Int32(1) : Int32(0))
    metric_n2 = nyp + Int32(2)*ng +
                (face_kind == Int32(2) ? Int32(1) : Int32(0))
    metric_n3 = nzp + Int32(2)*ng +
                (face_kind == Int32(3) ? Int32(1) : Int32(0))
    if i > metric_n1 || j > metric_n2 || k > metric_n3
        return
    end

    boundary_index = boundary_axis == Int32(1) ? i :
                     (boundary_axis == Int32(2) ? j : k)
    boundary_cells = boundary_axis == Int32(1) ? nxp :
                     (boundary_axis == Int32(2) ? nyp : nzp)
    ct_insulating_wall_face_active(
        boundary_index, boundary_cells, ng,
        boundary_axis, side, face_kind, include_normal_face,
    ) || return
    if normal_phase != Int32(0)
        wall_face_phase = side == Int32(0) ? ng + Int32(1) :
            ng + boundary_cells + Int32(1)
        is_wall_phase = (boundary_axis == face_kind) &&
            (boundary_index == wall_face_phase)
        tan_in_bounds = if boundary_axis == Int32(1)
            (ng < j) && (j <= nyp + ng) && (ng < k) && (k <= nzp + ng)
        elseif boundary_axis == Int32(2)
            (ng < i) && (i <= nxp + ng) && (ng < k) && (k <= nzp + ng)
        else
            (ng < i) && (i <= nxp + ng) && (ng < j) && (j <= nyp + ng)
        end
        if normal_phase == Int32(1)
            (is_wall_phase && tan_in_bounds) || return
        elseif normal_phase == Int32(2)
            (is_wall_phase && !tan_in_bounds) || return
        else
            !is_wall_phase || return
        end
    end

    wall_face_idx = side == Int32(0) ? ng + Int32(1) :
        ng + boundary_cells + Int32(1)
    is_conducting_wall_face = include_normal_face &&
        (boundary_axis == face_kind) &&
        (boundary_index == wall_face_idx) &&
        (wall_parities === nothing ? !preserve_normal :
            wall_parities[2boundary_axis - Int32(1) + side] == Int32(1))
    if is_conducting_wall_face
        @inbounds begin
            target_background = face_kind == Int32(1) ? B0x_face :
                (face_kind == Int32(2) ? B0y_face : B0z_face)
            Bface[i,j,k] = zero(FT) - _ct_background_face_flux(
                target_background, i, j, k,
            )
        end
        return
    end

    if wall_parities === nothing
        source_boundary_index = ct_insulating_wall_source_index(
            boundary_index, boundary_cells, ng,
            boundary_axis, side, face_kind,
        )
        source_i = boundary_axis == Int32(1) ? source_boundary_index : i
        source_j = boundary_axis == Int32(2) ? source_boundary_index : j
        source_k = boundary_axis == Int32(3) ? source_boundary_index : k
        magnetic = ct_recover_face_b_lsq2_at(
            Bface, Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj,
            Areak, nxk, nyk, nzk,
            Area, normal_x, normal_y, normal_z,
            face_kind, source_i, source_j, source_k, nxp, nyp, nzp,
            B0x_face, B0y_face, B0z_face,
        )
        wall_face = side == Int32(0) ? ng + Int32(1) :
            ng + boundary_cells + Int32(1)
        wall_n1 = nxp + Int32(2)*ng +
            (boundary_axis == Int32(1) ? Int32(1) : Int32(0))
        wall_n2 = nyp + Int32(2)*ng +
            (boundary_axis == Int32(2) ? Int32(1) : Int32(0))
        wall_n3 = nzp + Int32(2)*ng +
            (boundary_axis == Int32(3) ? Int32(1) : Int32(0))
        wall_i = boundary_axis == Int32(1) ? wall_face :
            min(max(source_i, Int32(1)), wall_n1)
        wall_j = boundary_axis == Int32(2) ? wall_face :
            min(max(source_j, Int32(1)), wall_n2)
        wall_k = boundary_axis == Int32(3) ? wall_face :
            min(max(source_k, Int32(1)), wall_n3)
        @inbounds begin
            nx_wall = wall_normal_x[wall_i,wall_j,wall_k]
            ny_wall = wall_normal_y[wall_i,wall_j,wall_k]
            nz_wall = wall_normal_z[wall_i,wall_j,wall_k]
            normal_magnetic = magnetic[1]*nx_wall + magnetic[2]*ny_wall +
                magnetic[3]*nz_wall
            if preserve_normal
                reflected_x = FT(2)*normal_magnetic*nx_wall - magnetic[1]
                reflected_y = FT(2)*normal_magnetic*ny_wall - magnetic[2]
                reflected_z = FT(2)*normal_magnetic*nz_wall - magnetic[3]
            else
                reflected_x = magnetic[1] - FT(2)*normal_magnetic*nx_wall
                reflected_y = magnetic[2] - FT(2)*normal_magnetic*ny_wall
                reflected_z = magnetic[3] - FT(2)*normal_magnetic*nz_wall
            end
        end
    else
        reflected_x, reflected_y, reflected_z = ct_recover_reflected_wall_face_b_at(
            Bface, Bx_face, By_face, Bz_face,
            Areai, nxi, nyi, nzi, Areaj, nxj, nyj, nzj, Areak, nxk, nyk, nzk,
            Area, normal_x, normal_y, normal_z, (i,j,k), (nxp,nyp,nzp),
            boundary_axis, side, face_kind, include_normal_face, wall_parities,
            B0x_face, B0y_face, B0z_face,
        )
    end
    @inbounds begin
        reflected_flux = Area[i,j,k] * (
            reflected_x*normal_x[i,j,k] +
            reflected_y*normal_y[i,j,k] +
            reflected_z*normal_z[i,j,k]
        )
        target_background = face_kind == Int32(1) ? B0x_face :
            (face_kind == Int32(2) ? B0y_face : B0z_face)
        Bface[i,j,k] = reflected_flux - _ct_background_face_flux(
            target_background, i, j, k,
        )
    end
    return
end

function ct_fill_wall_face_b!(
    b, nxp, nyp, nzp, boundary_axis::Integer, side::Integer;
    include_normal_face::Bool=false,
    preserve_normal::Bool,
    boundary_types=nothing,
    physical_faces::NTuple{6,Bool}=ntuple(face -> true, Val(6)),
)
    axis = Int32(boundary_axis)
    side_value = Int32(side)
    boundary_types !== nothing && !physical_faces[2axis-Int32(1)+side_value] &&
        return nothing
    nx = Int32(nxp); ny = Int32(nyp); nz = Int32(nzp)
    wall_normals = axis == Int32(1) ? (b.nxi, b.nyi, b.nzi) :
                   (axis == Int32(2) ? (b.nxj, b.nyj, b.nzj) :
                    (b.nxk, b.nyk, b.nzk))
    background_faces = hasproperty(b, :B0x_face) ?
        (b.B0x_face, b.B0y_face, b.B0z_face) :
        (nothing, nothing, nothing)
    B0x_face, B0y_face, B0z_face = background_faces
    wall_parities = boundary_types === nothing ? nothing :
        ntuple(face -> physical_faces[face] ?
            _ct_wall_magnetic_parity(boundary_types[face]) : Int32(0), Val(6))

    function _launch_wall_face_kernel!(
        target_face, face_Area, face_nx, face_ny, face_nz,
        face_kind::Int32, n1::Integer, n2::Integer, n3::Integer,
        normal_phase::Int32,
    )
        @gpu_launch threads=nthreads blocks=(
            cld(n1, nthreads[1]), cld(n2, nthreads[2]), cld(n3, nthreads[3]),
        ) ct_fill_insulating_wall_face_b_kernel!(
            target_face, b.Bx_face, b.By_face, b.Bz_face,
            b.Areai, b.nxi, b.nyi, b.nzi,
            b.Areaj, b.nxj, b.nyj, b.nzj,
            b.Areak, b.nxk, b.nyk, b.nzk,
            face_Area, face_nx, face_ny, face_nz,
            wall_normals[1], wall_normals[2], wall_normals[3],
            axis, side_value, face_kind, nx, ny, nz, include_normal_face,
            preserve_normal,
            B0x_face, B0y_face, B0z_face,
            wall_parities,
            normal_phase,
        )
        return nothing
    end

    function _launch_wall_face!(
        target_face, face_Area, face_nx, face_ny, face_nz,
        face_kind::Int32, n1::Integer, n2::Integer, n3::Integer,
    )
        if include_normal_face && face_kind == axis
            _launch_wall_face_kernel!(
                target_face, face_Area, face_nx, face_ny, face_nz,
                face_kind, n1, n2, n3, Int32(1),
            )
            gpu_sync()
            _launch_wall_face_kernel!(
                target_face, face_Area, face_nx, face_ny, face_nz,
                face_kind, n1, n2, n3, Int32(2),
            )
            gpu_sync()
            _launch_wall_face_kernel!(
                target_face, face_Area, face_nx, face_ny, face_nz,
                face_kind, n1, n2, n3, Int32(3),
            )
        else
            _launch_wall_face_kernel!(
                target_face, face_Area, face_nx, face_ny, face_nz,
                face_kind, n1, n2, n3, Int32(0),
            )
        end
        return nothing
    end

    n1x = nx + Int32(2)*NG + Int32(1)
    n2x = ny + Int32(2)*NG
    n3x = nz + Int32(2)*NG
    n1y = nx + Int32(2)*NG
    n2y = ny + Int32(2)*NG + Int32(1)
    n3y = nz + Int32(2)*NG
    n1z = nx + Int32(2)*NG
    n2z = ny + Int32(2)*NG
    n3z = nz + Int32(2)*NG + Int32(1)

    _launch_x!() = _launch_wall_face!(
        b.Bx_face, b.Areai, b.nxi, b.nyi, b.nzi,
        Int32(1), n1x, n2x, n3x,
    )
    _launch_y!() = _launch_wall_face!(
        b.By_face, b.Areaj, b.nxj, b.nyj, b.nzj,
        Int32(2), n1y, n2y, n3y,
    )
    _launch_z!() = _launch_wall_face!(
        b.Bz_face, b.Areak, b.nxk, b.nyk, b.nzk,
        Int32(3), n1z, n2z, n3z,
    )

    if axis == Int32(1)
        _launch_x!()
        include_normal_face && gpu_sync()
        _launch_y!()
        _launch_z!()
    elseif axis == Int32(2)
        _launch_y!()
        include_normal_face && gpu_sync()
        _launch_x!()
        _launch_z!()
    else
        _launch_z!()
        include_normal_face && gpu_sync()
        _launch_x!()
        _launch_y!()
    end
    return nothing
end

function ct_fill_insulating_wall_face_b!(
    b, nxp, nyp, nzp, boundary_axis::Integer, side::Integer;
    include_normal_face::Bool=false,
    boundary_types=nothing,
    physical_faces::NTuple{6,Bool}=ntuple(face -> true, Val(6)),
)
    return ct_fill_wall_face_b!(
        b, nxp, nyp, nzp, boundary_axis, side;
        include_normal_face=include_normal_face,
        preserve_normal=true,
        boundary_types=boundary_types,
        physical_faces=physical_faces,
    )
end

function ct_fill_reflecting_wall_face_b!(
    b, nxp, nyp, nzp, boundary_axis::Integer, side::Integer;
    include_normal_face::Bool=false,
    boundary_types=nothing,
    physical_faces::NTuple{6,Bool}=ntuple(face -> true, Val(6)),
)
    return ct_fill_wall_face_b!(
        b, nxp, nyp, nzp, boundary_axis, side;
        include_normal_face=include_normal_face,
        preserve_normal=false,
        boundary_types=boundary_types,
        physical_faces=physical_faces,
    )
end

# Fill the physical boundary sheet for a prescribed analytic external field.
# The external-field kernel writes oriented face fluxes and deliberately runs
# after rank/interface synchronization so a physical BC cannot be overwritten
# by a halo route from a neighboring block.
function ct_fill_external_field_face_b!(
    b, nxp, nyp, nzp, boundary_axis::Integer, side::Integer, bcp,
    ; include_normal_face::Bool=true,
      background_splitting::Bool=false,
      preserve_perturbation::Bool=false,
)
    axis = Int32(boundary_axis)
    side_value = Int32(side)
    nx = Int32(nxp); ny = Int32(nyp); nz = Int32(nzp)
    background_faces = hasproperty(b, :B0x_face) ?
        (b.B0x_face, b.B0y_face, b.B0z_face) :
        (nothing, nothing, nothing)
    B0x_face, B0y_face, B0z_face = background_faces

    n1x = nx + Int32(2)*NG + Int32(1)
    n2x = ny + Int32(2)*NG
    n3x = nz + Int32(2)*NG
    @gpu_launch threads=nthreads blocks=(
        cld(n1x, nthreads[1]), cld(n2x, nthreads[2]), cld(n3x, nthreads[3]),
    ) ct_fill_external_field_face_b_kernel!(
        b.Bx_face, b.Areai, b.nxi, b.nyi, b.nzi, b.x, b.y, b.z,
        axis, side_value, Int32(1), nx, ny, nz, bcp,
        include_normal_face, background_splitting, preserve_perturbation,
        B0x_face,
    )

    n1y = nx + Int32(2)*NG
    n2y = ny + Int32(2)*NG + Int32(1)
    n3y = nz + Int32(2)*NG
    @gpu_launch threads=nthreads blocks=(
        cld(n1y, nthreads[1]), cld(n2y, nthreads[2]), cld(n3y, nthreads[3]),
    ) ct_fill_external_field_face_b_kernel!(
        b.By_face, b.Areaj, b.nxj, b.nyj, b.nzj, b.x, b.y, b.z,
        axis, side_value, Int32(2), nx, ny, nz, bcp,
        include_normal_face, background_splitting, preserve_perturbation,
        B0y_face,
    )

    n1z = nx + Int32(2)*NG
    n2z = ny + Int32(2)*NG
    n3z = nz + Int32(2)*NG + Int32(1)
    @gpu_launch threads=nthreads blocks=(
        cld(n1z, nthreads[1]), cld(n2z, nthreads[2]), cld(n3z, nthreads[3]),
    ) ct_fill_external_field_face_b_kernel!(
        b.Bz_face, b.Areak, b.nxk, b.nyk, b.nzk, b.x, b.y, b.z,
        axis, side_value, Int32(3), nx, ny, nz, bcp,
        include_normal_face, background_splitting, preserve_perturbation,
        B0z_face,
    )
    return nothing
end
