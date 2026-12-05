if !@isdefined(AbstractCTCapture)
    include(joinpath(@__DIR__, "..", "..", "..", "solver", "resources", "ct_capture_types.jl"))
end

# EM readback + face-pairing + per-face delta statistics (diagnostic only).
#
# NEW, non-invasive tools layered on top of the existing capture ledger
# (ct_em_flux_capture.jl).  They do NOT alter the Riemann flux formula, the U5
# residual, CT update, pressure/positivity correction, or the default task
# graph.  They consume the scalar EM buffers produced by the capture-on path
# (shared_em_x/y/z), copy them to host, pair each face with the CT-Hodge
# reference power (S_Hodge), and report per-face
#
#     delta_f5 = S_Hodge - F_EM_Riemann     (owner-oriented, area-integrated)
#
# with max / L1 / L2, owner and orientation consistency, and an internal-face
# telescoping residual.  Observational: no correction is applied anywhere.

if !@isdefined(CTEMFaceCapture)
    include(joinpath(@__DIR__, "ct_em_flux_capture.jl"))
end

# The .dat emitter uses Printf; idempotent in any including module.
using Printf

# Portable host copy (no-op for plain Array; CuArray/ROCArray -> Array).  If the
# backend layer has not been loaded, provide a local fallback so the pure CPU
# reference stays loadable on its own.
if !@isdefined(to_host)
    to_host(x::AbstractArray) = Array(x)
    to_host(x) = x
end

"""Host readback of one captured scalar EM buffer.

Returns a plain `Array` copy and validates that every entry is finite.  Callers
should `gpu_sync()` before this on a GPU backend so the copy is deterministic.
"""
function ct_em_readback(em_capture)
    host = to_host(em_capture isa AbstractCTCapture ? ct_capture_total(em_capture) : em_capture)
    all(isfinite, host) || throw(ArgumentError(
        "EM capture readback contains non-finite values",
    ))
    return host
end

# =============================================================================
# EM three-snapshot capture readback (CTFullCapture).
#
#   [1..3] final   (live applied: total/central/diss, after p2a/FOFC/scale)
#   [4..6] before  (correction-before: high-order at the producer)
#   [7..9] after   (correction-after: low-order replaced, pre-transport-scale)
#
# The readback carries the RK stage and the buffer direction so every face
# record is self-describing (stage/cell metadata), per the EM contract.
# =============================================================================

"""Host snapshot of one direction's EM three-snapshot capture."""
struct CTEMCaptureSnapshot{T}
    stage::Int
    direction::Symbol
    before_total::Array{T,3}
    before_central::Array{T,3}
    before_diss::Array{T,3}
    after_total::Array{T,3}
    after_central::Array{T,3}
    after_diss::Array{T,3}
    final_total::Array{T,3}
    final_central::Array{T,3}
    final_diss::Array{T,3}
end

@inline _ct_em_snapshot_before(s::CTEMCaptureSnapshot) =
    (s.before_total, s.before_central, s.before_diss)
@inline _ct_em_snapshot_after(s::CTEMCaptureSnapshot) =
    (s.after_total, s.after_central, s.after_diss)
@inline _ct_em_snapshot_final(s::CTEMCaptureSnapshot) =
    (s.final_total, s.final_central, s.final_diss)

"""Read the full three-snapshot capture for one direction.

`em_capture` must be a CTFullCapture. Basic capture has no historical snapshots.
The arrays are copied to host and each of the nine slabs is validated finite.
"""
function ct_em_read_capture(em_capture::CTFullCapture; stage::Int=0, direction::Symbol=:x)
    read_parts(p) = map(a -> to_host(a), ct_capture_arrays(p))
    before = read_parts(ct_capture_before(em_capture))
    after = read_parts(ct_capture_after(em_capture))
    final = read_parts(ct_capture_final(em_capture))
    all(a -> all(isfinite, a), (before..., after..., final...)) ||
        throw(ArgumentError("EM three-snapshot readback contains non-finite values"))
    return CTEMCaptureSnapshot(Int(stage), direction, before..., after..., final...)
end

# =============================================================================
# One captured physical face with full stage/cell metadata + the three
# snapshots.  `cell` is the owner-side physical cell (i,j,k); `face_index` is
# the raw buffer index (fi,fj,fk) with the tangential halo offset applied.
# =============================================================================
struct CTEMFaceRecord{T}
    stage::Int
    direction::Symbol
    face_id::Int
    owner::Int
    neighbor::Int
    cell::NTuple{3,Int}
    face_index::NTuple{3,Int}
    area::T
    orientation::Int8
    before::NTuple{3,T}
    after::NTuple{3,T}
    final::NTuple{3,T}
end

"""Raw buffer index (halo applied) for a Cartesian face descriptor."""
function _ct_em_raw_face_index(f, h::Int)
    i, j, k = f.em_index
    if f.dir == :x
        return (i + 1, j + h, k + h)
    elseif f.dir == :y
        return (i + h, j + 1, k + h)
    else
        return (i + h, j + h, k + 1)
    end
end

"""Build per-face records (with metadata) from one direction's snapshot.

`faceset` comes from `ct_em_cartesian_face_set`; only faces matching the
snapshot direction are used.  The raw snapshot buffer index is derived from the
periodic face index plus the tangential halo, mirroring the production
divergence indexing (`Fx[i, j+h, k+h]`).
"""
function ct_em_face_records(snapshot::CTEMCaptureSnapshot{T}, faceset;
                             halo::Int=Int(STRUCTURED_FLUX_TANGENTIAL_HALO),
                            ) where {T}
    records = CTEMFaceRecord{T}[]
    for f in faceset
        f.dir == snapshot.direction || continue
        fi, fj, fk = _ct_em_raw_face_index(f, halo)
        rec = CTEMFaceRecord(
            snapshot.stage, snapshot.direction, f.face_id, f.owner, f.neighbor,
            (Int(f.em_index[1]), Int(f.em_index[2]), Int(f.em_index[3])),
            (fi, fj, fk), T(f.area), f.orientation,
            (snapshot.before_total[fi,fj,fk], snapshot.before_central[fi,fj,fk],
             snapshot.before_diss[fi,fj,fk]),
            (snapshot.after_total[fi,fj,fk], snapshot.after_central[fi,fj,fk],
             snapshot.after_diss[fi,fj,fk]),
            (snapshot.final_total[fi,fj,fk], snapshot.final_central[fi,fj,fk],
             snapshot.final_diss[fi,fj,fk]),
        )
        push!(records, rec)
    end
    return records
end

"""Write a EM three-snapshot capture `.dat` for one cell's six faces.

`records` must be the six face records of the target cell (all three
directions).  The header carries the case label, target cell, stage, and the
invariants the record satisfies (before/after/final three-snapshot contract).
"""
function ct_em_write_capture_dat(io, records;
                                  case_label::AbstractString="",
                                  cell_label::AbstractString="",
                                  step::Int=0,
                                  invariants::AbstractString="",
                                 )
    isempty(records) && throw(ArgumentError("EM capture needs face records"))
    T = eltype(first(records).before)
    println(io, "# CT_EM_CAPTURE $case_label cell=$cell_label step=$step")
    println(io, "# EM three-snapshot production EM-energy face capture " *
                "(scalar U5 electromagnetic (ec+ed)*area).")
    println(io, "# before = correction-before (high-order at the producer, " *
                "face-averaged);")
    println(io, "# after  = correction-after  (low-order FOFC-replaced, " *
                "pre-transport-scale);")
    println(io, "# final  = final applied decomposition (post p2a/FOFC " *
                "replace/scale).")
    println(io, "# invariants: $invariants")
    println(io, "# stage  dir  face_id  owner  neighbor  cell(i,j,k)  " *
                "face_index(fi,fj,fk)  area  orient  " *
                "before_t  before_c  before_d  after_t  after_c  after_d  " *
                "final_t  final_c  final_d")
    for r in records
        @printf(
            io, "%6d  %1s  %7d  %6d  %6d  %s  %s  %.9e  %+d  ",
            r.stage, string(r.direction), r.face_id, r.owner, r.neighbor,
            "($(r.cell[1]),$(r.cell[2]),$(r.cell[3]))",
            "($(r.face_index[1]),$(r.face_index[2]),$(r.face_index[3]))",
            r.area, r.orientation,
        )
        @printf(
            io, "%.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e\n",
            r.before[1], r.before[2], r.before[3],
            r.after[1], r.after[2], r.after[3],
            r.final[1], r.final[2], r.final[3],
        )
    end
    return nothing
end

# =============================================================================
# Single-block periodic-Cartesian face enumeration.
#
# Each descriptor carries the physical face id, the owner cell, the face area,
# the owner orientation (outward normal of the owner), and the array index into
# both the capture buffer and the CT-Hodge face-flux buffer.  Periodic wrap:
# x-face i connects cells i and i+1 (i=nx wraps to 1), y at ny, z at nz.
# =============================================================================
@inline function _ct_em_periodic_next(i, n)
    return i == n ? 1 : i + 1
end

"""1-based linear cell id for a periodic Cartesian mesh."""
@inline _ct_em_linear(i, j, k, nx, ny, nz) =
    (k - 1) * (ny * nx) + (j - 1) * nx + i

"""Enumerate the internal faces of a periodic single-block Cartesian mesh.

Returns a vector of NamedTuple descriptors for all three directions:
    (dir, face_id, owner, neighbor, area, orientation, em_index, ct_index,
     periodic_self_neighbor)
where `em_index` indexes the corresponding read-back capture buffer and
`ct_index` indexes the CT-Hodge face-flux buffer (both 1-based periodic).
Every face is recorded with its owner side; the opposite side re-uses the SAME
captured scalar under a flipped orientation.
Singleton periodic directions retain their faces: `periodic_self_neighbor`
marks the two opposite incidences on the same cell.
"""
function ct_em_cartesian_face_set(
    nx::Int, ny::Int, nz::Int;
    area_x::Real, area_y::Real, area_z::Real, base_id::Int=1,
)
    (nx >= 1 && ny >= 1 && nz >= 1) || throw(ArgumentError(
        "EM Cartesian face set needs nx,ny,nz >= 1",
    ))
    all(isfinite, (area_x, area_y, area_z)) &&
        all(>(zero(area_x)), (area_x, area_y, area_z)) || throw(ArgumentError(
        "EM Cartesian face areas must be finite and positive",
    ))
    faces = NamedTuple[]
    fid = base_id
    for k in 1:nz, j in 1:ny, i in 1:nx
        owner = _ct_em_linear(i, j, k, nx, ny, nz)
        nb = _ct_em_linear(_ct_em_periodic_next(i, nx), j, k, nx, ny, nz)
        push!(faces, (dir=:x, face_id=fid, owner=owner, neighbor=nb, area=area_x,
            orientation=Int8(1), em_index=(i, j, k), ct_index=(i, j, k),
            periodic_self_neighbor=nx == 1))
        fid += 1
    end
    for k in 1:nz, j in 1:ny, i in 1:nx
        owner = _ct_em_linear(i, j, k, nx, ny, nz)
        nb = _ct_em_linear(i, _ct_em_periodic_next(j, ny), k, nx, ny, nz)
        push!(faces, (dir=:y, face_id=fid, owner=owner, neighbor=nb, area=area_y,
            orientation=Int8(1), em_index=(i, j, k), ct_index=(i, j, k),
            periodic_self_neighbor=ny == 1))
        fid += 1
    end
    for k in 1:nz, j in 1:ny, i in 1:nx
        owner = _ct_em_linear(i, j, k, nx, ny, nz)
        nb = _ct_em_linear(i, j, _ct_em_periodic_next(k, nz), nx, ny, nz)
        push!(faces, (dir=:z, face_id=fid, owner=owner, neighbor=nb, area=area_z,
            orientation=Int8(1), em_index=(i, j, k), ct_index=(i, j, k),
            periodic_self_neighbor=nz == 1))
        fid += 1
    end
    return faces
end

"""Result of pairing one captured face against the CT-Hodge power."""
struct CTEMFacePair{T}
    face_id::Int
    owner::Int
    neighbor::Int
    direction::Symbol
    area::T
    orientation::Int8
    captured_power::T          # orientation*area*(ec+ed) from the capture buffer
    ct_hodge_power::T          # S_Hodge on this side (owner-oriented)
    delta_f5::T                # ct_hodge_power - captured_power
end

function CTEMFacePair(
    face_id::Integer, owner::Integer, neighbor::Integer, direction::Symbol,
    area::T, orientation::Integer, captured_power::T, ct_hodge_power::T;
    periodic_self_neighbor::Bool=false,
) where {T<:AbstractFloat}
    owner != neighbor || periodic_self_neighbor || throw(ArgumentError(
        "EM face pair needs distinct cells or an explicitly periodic self-neighbor",
    ))
    direction in (:x, :y, :z) || throw(ArgumentError(
        "EM face-pair direction must be :x/:y/:z",
    ))
    isfinite(area) && area > zero(T) || throw(ArgumentError(
        "EM face-pair area must be finite and positive",
    ))
    orientation in (-1, 1) || throw(ArgumentError(
        "EM face-pair orientation must be -1 or +1",
    ))
    all(isfinite, (captured_power, ct_hodge_power)) || throw(ArgumentError(
        "EM face-pair powers must be finite",
    ))
    return CTEMFacePair(
        Int(face_id), Int(owner), Int(neighbor), direction, area,
        Int8(orientation), captured_power, ct_hodge_power,
        ct_hodge_power - captured_power,
    )
end

"""Pair the entire read-back capture with CT-Hodge powers into face records.

`em` and `ct` are NamedTuples keyed by direction (`:x`, `:y`, `:z`) whose
values are the read-back capture buffer and the CT-Hodge `face_flux` buffer
respectively.  The captured buffer holds the unsigned area-integrated scalar
`(ec+ed)*area` (exactly as the capture kernels write it); the orientation is
applied here by the descriptor, so `captured_power = orientation * (ec+ed)*area`.
"""
function ct_em_pair_faces(faceset, em, ct)
    faces = collect(faceset)
    isempty(faces) && throw(ArgumentError("EM face-pairing needs faces"))
    T = _ct_em_pair_floattype(em, ct)
    pairs = CTEMFacePair{T}[]
    for f in faces
        cap = T(em[f.dir][f.em_index...])
        ch = T(ct[f.dir][f.ct_index...])
        push!(pairs, CTEMFacePair(
            f.face_id, f.owner, f.neighbor, f.dir,
            T(f.area), f.orientation, T(f.orientation) * cap, ch;
            periodic_self_neighbor=get(f, :periodic_self_neighbor, false),
        ))
    end
    return pairs
end

@inline _ct_em_pair_floattype(em, ct) =
    typeof(float(zero(eltype(em[:x])) * zero(eltype(ct[:x]))))

"""The opposite side of a face pair (same physical face, from the neighbor).

Only the orientation flips; the SAME captured scalar is consumed (never
recomputed from the neighboring cell), so both `captured_power` and
`ct_hodge_power` reverse sign and `delta_f5` is antisymmetric.
"""
function ct_em_face_pair_opposite(p::CTEMFacePair{T}) where {T}
    return CTEMFacePair(
        p.face_id, p.neighbor, p.owner, p.direction,
        p.area, -Int(p.orientation), -p.captured_power, -p.ct_hodge_power;
        periodic_self_neighbor=p.owner == p.neighbor,
    )
end

"""Per-face delta statistics over a set of paired faces.

Reports count, max-abs, L1 and L2 of `delta_f5`, the algebraic sum, owner and
orientation consistency, and an internal-face telescoping check: rebuilding each
face's opposite view from the SAME captured scalar must cancel to zero.
"""
function ct_em_face_delta_stats(pairs)
    plist = collect(pairs)
    isempty(plist) && throw(ArgumentError("EM delta stats need faces"))
    T = typeof(first(plist).delta_f5)
    max_abs = zero(T)
    l1 = zero(T)
    l2 = zero(T)
    sum_delta = zero(T)
    n = 0
    owner_ok = true
    orient_ok = true
    for p in plist
        d = p.delta_f5
        isfinite(d) || throw(ArgumentError("non-finite delta_f5 on face $(p.face_id)"))
        max_abs = max(max_abs, abs(d))
        l1 += abs(d)
        l2 += d * d
        sum_delta += d
        owner_ok &= p.owner >= 0
        orient_ok &= p.orientation in (-1, 1)
        n += 1
    end
    telescopes = true
    touched = Set{Int}()
    for p in plist
        # Opposite view is reconstructed from the SAME captured scalar; their
        # deltas must be exact negatives.
        if !(p.face_id in touched)
            opp = ct_em_face_pair_opposite(p)
            telescopes &= (opp.delta_f5 + p.delta_f5 == zero(T))
            push!(touched, p.face_id)
        end
    end
    return (nfaces=n, max_abs=max_abs, L1=l1, L2=sqrt(l2),
            sum_delta=sum_delta, owner_consistent=owner_ok,
            orientation_consistent=orient_ok,
            internal_face_telescoping=telescopes)
end
