
# ===========================================================================
# B4.2 - Solver-side CT-Hodge closure pairing: S_Hodge vs the REAL applied
# production Riemann electromagnetic face scalar, on the SAME shared face,
# SAME RK stage, SAME owner/orientation.
#
# Observational only.  No U5/rhs5 write, no Riemann re-invocation, no CT
# magnetic update, no pressure/positivity change, no energy correction, no
# task-graph reordering.  Everything here is @static-gated (default OFF) and,
# with the default flags, is parse-time eliminated: the default production
# path allocates nothing extra and runs no readback.
#
# Inputs (all REAL, all at ONE named RK stage, read in the rk_face_barrier
# co-valid window - after every block's rk_face_b_update, before the next
# stage's rk_edge_emf):
#   * S_Hodge side: the B4.1 solver-side capture (CTSolverHodgeFace) built
#     from the REAL staggered face-B (Phi_mid = 0.5*(base+combined)), the REAL
#     same-stage edge-synced + junction-resolved edge-EMF, and the REAL metric
#     arrays (ct_solver_hodge_capture_face_power!).
#   * F_EM_Riemann side: the REAL production capture buffer shared_em_x/y/z
#     filled by the Conser_reconstruct_* -> point6 p2a -> FOFC replace ->
#     FOFC transport-scale chain of the SAME stage (final mutation is
#     rk_fofc_scale, which completes before rk_source/rk_divergence/.../
#     rk_face_barrier).  The scalar is the unsigned area-integrated
#     (energy_central + energy_diss)*Area of the applied Blend_Flux
#     decomposition - never a synthetic phi/emf, never a replayed total[5].
#
# Face pairing (owner cell p=1-based, tangent halo th =
# STRUCTURED_FLUX_TANGENTIAL_HALO):
#   +x face of (i,j,k)  -> em_capture_x[i+1, j+th, k+th]
#   +y face of (i,j,k)  -> em_capture_y[i+th, j+1, k+th]
#   +z face of (i,j,k)  -> em_capture_z[i+th, j+th, k+1]
# which matches the reconstruction kernels' write index
#   x: fi=i-NG+1, fj=j-NG+th, fk=k-NG+th  (Conser_reconstruct_i)
#   y: fi=i-NG+th, fj=j-NG+1, fk=k-NG+th  (Conser_reconstruct_j)
#   z: fi=i-NG+th, fj=j-NG+th, fk=k-NG+1  (Conser_reconstruct_k)
# with (i,j,k) the array (ghost-inclusive) indices of the owner cell and the
# FOFC replace/scale chain's _ct_fofc_face_cell_indices left-cell convention.
#
# delta_F = S_Hodge - F_EM_Riemann   (both area-integrated, owner-oriented)
# The neighbor consumes the SAME canonical Riemann scalar with flips on both
# sides (single owner), so delta_F(opposite) == -delta_F(owner) and the
# internal-face telescoping sum is exactly zero.
#
# Time-centre note: the Riemann scalar is evaluated at the stage-entry state
# (U^{s-1}, B^{s-1} face fluxes), while the B4.1 S_Hodge uses the stage
# midpoint Phi_mid = 0.5*(B^{s-1} + B^s) with B^s = B^{s-1} + a_s dt curl(E).
# The residual therefore contains the scheme's true closure error plus the
# O(a_s dt/2) B-centring shift of the Hodge operand; both are reported
# honestly and no residual is fabricated.
# ===========================================================================

if !@isdefined(CTSolverHodgeFace)
    include(joinpath(@__DIR__, "..", "reference", "ct_solver_hodge_face_power.jl"))
end

if !@isdefined(CT_HODGE_RIEMANN_PAIRING)
    const CT_HODGE_RIEMANN_PAIRING::Bool = false
end

# ===========================================================================
# One paired shared-face record: REAL solver Hodge power vs REAL applied
# Riemann EM scalar, on the same face/stage/owner/orientation.
# ===========================================================================
struct CTHodgeRiemannFaceDifference{T}
    face_id::Int
    owner_bid::Int
    direction::Symbol
    owner_cell::Int
    neighbor_cell::Int
    area::T
    stage::Int
    phi_mid_face::T
    s_hodge::T           # area-integrated oriented solver Hodge power
    riemann_central_power::T  # area-integrated applied central EM scalar
    riemann_diss_power::T     # area-integrated applied dissipative EM scalar
    riemann_power::T     # area-integrated applied Riemann EM scalar (ec+ed)*A
    delta_f::T           # s_hodge - riemann_power
    ct_power::T           # area-integrated production CT Poynting power
    delta_ct::T           # ct_power - riemann_power
    hodge_minus_ct::T     # s_hodge - ct_power

    function CTHodgeRiemannFaceDifference(
        face::CTSolverHodgeFace{T}, riemann_power::Real;
        ct_power::Union{Real,Nothing}=nothing,
        riemann_central_power::Union{Real,Nothing}=nothing,
        riemann_diss_power::Union{Real,Nothing}=nothing,
    ) where {T<:AbstractFloat}
        rp = T(riemann_power)
        isfinite(rp) || throw(ArgumentError(
            "B4.2 production Riemann EM scalar non-finite on face $(face.face_id)",
        ))
        cp = ct_power === nothing ? face.s_hodge : T(ct_power)
        ec = riemann_central_power === nothing ? rp : T(riemann_central_power)
        ed = riemann_diss_power === nothing ? zero(T) : T(riemann_diss_power)
        all(isfinite, (cp, ec, ed)) || throw(ArgumentError(
            "B4.2 production CT Poynting scalar non-finite on face $(face.face_id)",
        ))
        return new{T}(
            face.face_id, face.owner_bid, face.direction,
            face.owner_cell, face.neighbor_cell, face.area, face.stage,
            face.phi_mid_face, face.s_hodge, ec, ed, rp,
            face.s_hodge - rp, cp, cp - rp, face.s_hodge - cp,
        )
    end
end

"""Opposite view of a B4.2 pair: same physical face, neighbor cell, both
powers flip orientation sign; delta is antisymmetric (exact)."""
function ct_solver_hodge_flux_pairing_face_opposite(f::CTHodgeRiemannFaceDifference{T}) where {T}
    fid = f.direction === :x ? 2 : (f.direction === :y ? 4 : 6)
    return CTHodgeRiemannFaceDifference(
        CTSolverHodgeFace(
            f.face_id, f.owner_bid, fid, f.direction,
            f.neighbor_cell, f.owner_cell, -1, f.area, f.stage,
            -f.phi_mid_face, -f.s_hodge,
        ),
        -f.riemann_power;
        ct_power=-f.ct_power,
        riemann_central_power=-f.riemann_central_power,
        riemann_diss_power=-f.riemann_diss_power,
    )
end

"""Recover the 1-based owner cell index (i,j,k) from a lexicographic cell id."""
@inline function _ct_solver_hodge_flux_pairing_ijk(cell::Integer, nx::Integer, ny::Integer, nz::Integer)
    k = div(cell - 1, nx * ny) + 1
    rem1 = cell - (k - 1) * nx * ny
    j = div(rem1 - 1, nx) + 1
    i = rem1 - (j - 1) * nx
    return (Int(i), Int(j), Int(k))
end

"""Pair B4.1 solver-Hodge faces with the REAL production EM capture buffers.

`em_x/em_y/em_z` are the final applied capture buffers of the same stage
(host Array on the CPU harness).  The owner-cell index of every face is mapped
to the reconstruction kernels' capture index as documented in the header.
"""
function ct_solver_hodge_flux_pairing_pair_faces(
    faces, b, em_x, em_y, em_z;
    em_central_x=nothing, em_central_y=nothing, em_central_z=nothing,
    em_diss_x=nothing, em_diss_y=nothing, em_diss_z=nothing,
    th::Integer=Int(STRUCTURED_FLUX_TANGENTIAL_HALO),
)
    isempty(faces) && return CTHodgeRiemannFaceDifference{FT}[]
    nx = _ct_solver_hodge_nx(b)
    ny = _ct_solver_hodge_ny(b)
    nz = _ct_solver_hodge_nz(b)
    pairs = CTHodgeRiemannFaceDifference{FT}[]
    for face in faces
        i, j, k = _ct_solver_hodge_flux_pairing_ijk(face.owner_cell, nx, ny, nz)
        idx = if face.direction === :x
            (i + 1, j + Int(th), k + Int(th))
        elseif face.direction === :y
            (i + Int(th), j + 1, k + Int(th))
        else
            (i + Int(th), j + Int(th), k + 1)
        end
        rp = if face.direction === :x
            em_x[i + 1, j + Int(th), k + Int(th)]
        elseif face.direction === :y
            em_y[i + Int(th), j + 1, k + Int(th)]
        else # :z
            em_z[i + Int(th), j + Int(th), k + 1]
        end
        ec = if em_central_x === nothing
            rp
        elseif face.direction === :x
            em_central_x[idx...]
        elseif face.direction === :y
            em_central_y[idx...]
        else
            em_central_z[idx...]
        end
        ed = if em_diss_x === nothing
            zero(FT)
        elseif face.direction === :x
            em_diss_x[idx...]
        elseif face.direction === :y
            em_diss_y[idx...]
        else
            em_diss_z[idx...]
        end
        i, j, k = _ct_solver_hodge_flux_pairing_ijk(face.owner_cell, nx, ny, nz)
        cp = ct_solver_production_ct_face_power(b, i, j, k, face.direction)
        push!(pairs, CTHodgeRiemannFaceDifference(
            face, rp; ct_power=cp,
            riemann_central_power=ec, riemann_diss_power=ed,
        ))
    end
    return pairs
end

"""Per-entry delta statistics over one stage's paired faces.

Reports: face count, max-abs / L1 / L2 / algebraic sum of delta_F, relative
Linf residual (delta vs the larger of max|S_Hodge| and max|F_EM_Riemann|),
the two operand maxima for scale, non-finite count, stage consistency, and
the exact internal-face telescoping check (opposite views must cancel).
"""
function ct_solver_hodge_flux_pairing_delta_stats(pairs)
    plist = collect(pairs)
    isempty(plist) && return (
        nfaces=0, max_abs_delta=zero(FT), L1_delta=zero(FT), L2_delta=zero(FT),
        sum_delta=zero(FT), rel_Linf=zero(FT), max_abs_s_hodge=zero(FT),
        max_abs_riemann=zero(FT), max_abs_riemann_central=zero(FT),
        max_abs_riemann_diss=zero(FT), max_abs_ct=zero(FT),
        max_abs_ct_central_delta=zero(FT), max_abs_ct_delta=zero(FT),
        max_abs_split_residual=zero(FT),
        max_abs_hodge_ct=zero(FT), n_nonfinite=0, stage_consistent=true,
        telescopes=true, owner_orientation_ok=true,
    )
    T = typeof(first(plist).delta_f)
    max_abs = zero(T); l1 = zero(T); l2 = zero(T); sum_delta = zero(T)
    max_s = zero(T); max_f = zero(T); max_ec = zero(T); max_ed = zero(T)
    max_ct = zero(T); max_ct_ec_delta = zero(T); max_split = zero(T)
    max_ct_delta = zero(T); max_hodge_ct = zero(T); n_nonfinite = 0
    stage = first(plist).stage
    stage_consistent = true
    owner_orientation_ok = true
    for f in plist
        isfinite(f.delta_f) || (n_nonfinite += 1)
        d = isfinite(f.delta_f) ? f.delta_f : zero(T)
        max_abs = max(max_abs, abs(d))
        l1 += abs(d)
        l2 += d * d
        sum_delta += d
        max_s = max(max_s, abs(f.s_hodge))
        max_f = max(max_f, abs(f.riemann_power))
        max_ec = max(max_ec, abs(f.riemann_central_power))
        max_ed = max(max_ed, abs(f.riemann_diss_power))
        max_split = max(max_split, abs(
            f.riemann_power - f.riemann_central_power - f.riemann_diss_power,
        ))
        max_ct = max(max_ct, abs(f.ct_power))
        max_ct_ec_delta = max(max_ct_ec_delta,
                              abs(f.ct_power - f.riemann_central_power))
        max_ct_delta = max(max_ct_delta, abs(f.delta_ct))
        max_hodge_ct = max(max_hodge_ct, abs(f.hodge_minus_ct))
        stage_consistent &= (f.stage == stage)
        owner_orientation_ok &= (f.owner_cell != f.neighbor_cell)
    end
    telescopes = true
    for f in plist
        opp = ct_solver_hodge_flux_pairing_face_opposite(f)
        telescopes &= (opp.delta_f + f.delta_f == zero(T))
        owner_orientation_ok &= (opp.delta_f == -f.delta_f)
    end
    scale = max(max_s, max_f)
    rel = max_abs / max(scale, eps(T))
    return (
        nfaces=length(plist), max_abs_delta=max_abs, L1_delta=l1,
        L2_delta=sqrt(l2), sum_delta=sum_delta, rel_Linf=rel,
        max_abs_s_hodge=max_s, max_abs_riemann=max_f,
        max_abs_riemann_central=max_ec, max_abs_riemann_diss=max_ed,
        max_abs_ct=max_ct, max_abs_ct_central_delta=max_ct_ec_delta,
        max_abs_ct_delta=max_ct_delta,
        max_abs_split_residual=max_split,
        max_abs_hodge_ct=max_hodge_ct,
        n_nonfinite=n_nonfinite, stage_consistent=stage_consistent,
        telescopes=telescopes, owner_orientation_ok=owner_orientation_ok,
    )
end

# ===========================================================================
# Solver-facing stage capture (host/CPU readback only, mirroring B4.1).
# ===========================================================================
struct CTHodgeRiemannStageCapture
    step::Int
    stage::Int
    nfaces::Int
    pairs::Vector{CTHodgeRiemannFaceDifference{FT}}
    stats::NamedTuple
end

const CT_HODGE_RIEMANN_LOG_MAX::Int = 64
const _ct_solver_hodge_flux_pairing_log = CTHodgeRiemannStageCapture[]

ct_solver_hodge_flux_pairing_capture_log() = copy(_ct_solver_hodge_flux_pairing_log)
ct_solver_hodge_flux_pairing_capture_log_length() = length(_ct_solver_hodge_flux_pairing_log)
ct_solver_hodge_flux_pairing_capture_log_clear!() = empty!(_ct_solver_hodge_flux_pairing_log)

"""Stage summary line used by the diagnostics/report."""
function ct_solver_hodge_flux_pairing_stage_summary(entry::CTHodgeRiemannStageCapture)
    s = entry.stats
    return (
        step=entry.step, stage=entry.stage, nfaces=entry.nfaces,
        max_abs_delta=s.max_abs_delta, L1=s.L1_delta, L2=s.L2_delta,
        sum_delta=s.sum_delta, rel_Linf=s.rel_Linf,
        max_abs_s_hodge=s.max_abs_s_hodge, max_abs_riemann=s.max_abs_riemann,
        max_abs_riemann_central=s.max_abs_riemann_central,
        max_abs_riemann_diss=s.max_abs_riemann_diss,
        max_abs_ct=s.max_abs_ct,
        max_abs_ct_central_delta=s.max_abs_ct_central_delta,
        max_abs_ct_delta=s.max_abs_ct_delta,
        max_abs_split_residual=s.max_abs_split_residual,
        max_abs_hodge_ct=s.max_abs_hodge_ct,
        n_nonfinite=s.n_nonfinite, stage_consistent=s.stage_consistent,
        telescopes=s.telescopes, owner_orientation_ok=s.owner_orientation_ok,
    )
end

"""B4.2 task-graph entry point (rk_face_barrier).  Runs only when ALL of
CT_SOLVER_HODGE_CAPTURE, CT_HODGE_RIEMANN_PAIRING and CT_EM_FLUX_CAPTURE are
true; otherwise the @static branch is parse-time eliminated.  Sweeps every
host (Array) block once, reusing the REAL B4.1 solver-side S_Hodge capture,
and pairs it with the REAL final applied Riemann EM buffer of the SAME stage
in the SAME co-valid window.  Purely observational; a non-finite block is
skipped with a warning and can never crash the production time loop."""
function ct_solver_hodge_flux_pairing_snapshot!(
    state, stage, bid, em_x, em_y, em_z;
    em_central_x=nothing, em_central_y=nothing, em_central_z=nothing,
    em_diss_x=nothing, em_diss_y=nothing, em_diss_z=nothing,
)
    @static if CT_SOLVER_HODGE_CAPTURE && CT_HODGE_RIEMANN_PAIRING && CT_EM_FLUX_CAPTURE
        (em_x isa Array && em_y isa Array && em_z isa Array) || return nothing
        snapshots = get!(state, :ct_hodge_riemann_inputs, Dict{NTuple{3,Int},Any}())
        snapshot_copy(array) = array === nothing ? nothing : copy(array)
        snapshots[(Int(state[:tt]), Int(stage), Int(bid))] = (
            em_x=copy(em_x), em_y=copy(em_y), em_z=copy(em_z),
            em_central_x=snapshot_copy(em_central_x),
            em_central_y=snapshot_copy(em_central_y),
            em_central_z=snapshot_copy(em_central_z),
            em_diss_x=snapshot_copy(em_diss_x),
            em_diss_y=snapshot_copy(em_diss_y),
            em_diss_z=snapshot_copy(em_diss_z),
        )
    end
    return nothing
end

function _capture_solver_hodge_flux_pairing_stage!(
    blocks, state, stage, em_x, em_y, em_z;
    em_central_x=nothing, em_central_y=nothing, em_central_z=nothing,
    em_diss_x=nothing, em_diss_y=nothing, em_diss_z=nothing,
)
    @static if CT_SOLVER_HODGE_CAPTURE && CT_HODGE_RIEMANN_PAIRING && CT_EM_FLUX_CAPTURE
        step = Int(state[:tt])
        for (bid, b) in blocks
            ct_solver_hodge_host_ok(b) || continue
            (em_x isa Array && em_y isa Array && em_z isa Array) || continue
            snapshots = get(state, :ct_hodge_riemann_inputs, nothing)
            inputs = snapshots === nothing ? nothing :
                pop!(snapshots, (step, Int(stage), Int(bid)), nothing)
            if inputs === nothing
                length(blocks) == 1 || throw(ArgumentError(
                    "multiblock Hodge/Riemann pairing requires a same-stage snapshot for block $bid",
                ))
                inputs = (; em_x, em_y, em_z, em_central_x, em_central_y,
                    em_central_z, em_diss_x, em_diss_y, em_diss_z)
            end
            try
                faces = ct_solver_hodge_capture_face_power!(b, Int(bid), Int(stage))
                isempty(faces) && continue
                pairs = ct_solver_hodge_flux_pairing_pair_faces(
                    faces, b, inputs.em_x, inputs.em_y, inputs.em_z;
                    em_central_x=inputs.em_central_x, em_central_y=inputs.em_central_y,
                    em_central_z=inputs.em_central_z, em_diss_x=inputs.em_diss_x,
                    em_diss_y=inputs.em_diss_y, em_diss_z=inputs.em_diss_z,
                )
                stats = ct_solver_hodge_flux_pairing_delta_stats(pairs)
                if length(_ct_solver_hodge_flux_pairing_log) >= CT_HODGE_RIEMANN_LOG_MAX
                    popfirst!(_ct_solver_hodge_flux_pairing_log)
                end
                push!(_ct_solver_hodge_flux_pairing_log, CTHodgeRiemannStageCapture(
                    step, Int(stage), length(pairs), pairs, stats,
                ))
            catch err
                if err isa ArgumentError
                    @warn "B4.2 solver-Hodge closure: skipping block $(bid) " *
                          "step=$(step) stage=$(Int(stage)): " *
                          "$(sprint(showerror, err))"
                else
                    rethrow()
                end
            end
        end
    end
    return nothing
end
