# ===========================================================================
# B4.1 Phase 2 - Solver-side CT-Hodge shared-face power: minimal callable
#              observational interface.
# ===========================================================================
#
# This module turns the REAL solver's same-stage constrained-transport state
# into a canonical-owner, area-integrated, oriented S_Hodge shared-face power
# buffer, so that a later POINT6 / WENO7 production path can obtain a REAL
# S_Hodge face buffer from the actual solver arrays (never a synthetic
# phi/emf fixture, never a replayed Riemann solve).
#
# Data sources (all REAL, all at ONE named RK stage):
#   * face-B    Bx_face/By_face/Bz_face (oriented Phi_B=(B.n)A, staggered
#                   WITH NG ghosts) plus the RK stage base *_face_n;
#                   Phi_mid = 0.5*(base+combined).
#   * edge-EMF  Ex_edge/Ey_edge/Ez_edge (true staggered oriented line-
#                   integrals, compact NO-ghost arrays, already edge-synced
#                   + junction-resolved before rk_face_b_update).
#   * geometry  Areai/Areaj/Areak (face areas), Vol, nxi..nzk (normals).
#
# Time centre: the co-valid window [after rk_face_b_update .. next
# rk_edge_emf] of one RK stage, where face-B holds the freshly-curled stage
# value AND the edge-EMF buffers still hold the same-stage synced EMFs.
#
# Owner/orientation: production lexicographic (bid,fid) canonical owner; the
# opposite cell consumes the SAME scalar with a flipped orientation (single
# owner, telescoping).
#
# Observational only: NO energy correction, NO U5/rhs5/CT/pressure write, no
# Riemann replay, no total[5] fallback. Capture-gated (default OFF): the
# default production path is byte-identical. The GPU in-kernel path is
# explicitly NOT implemented - host/CPU readback only (see CT_SOLVER_HODGE_CAPTURE).
#
# Hodge H: the metric-aware local six-face operator R=(A'A)^{-1}A',
#   g = H . Phi_mid   (CTLocalFaceHodgeEnergy) - constant-exact, positive,
#   built from the REAL per-cell oriented face-area vectors. Documented as the
#   B4.1 initial H slot (order-agnostic), replaceable by the point6 Hodge in a
#   later WP without changing this interface's data contract.

if !@isdefined(_ct_solver_hodge_production_face_power)
    include(joinpath(@__DIR__, "..", "..", "..", "numerics", "ct", "magnetic", "ct_solver_hodge_geometry.jl"))
end

# ===========================================================================
# Capture gate. Default OFF: allocates nothing and leaves the default path
# byte-identical (mirrors CT_EM_FLUX_CAPTURE).
# ===========================================================================
if !@isdefined(CT_SOLVER_HODGE_CAPTURE)
    const CT_SOLVER_HODGE_CAPTURE::Bool = false
end

# ===========================================================================
# One captured shared-face Hodge power record.
# ===========================================================================
struct CTSolverHodgeFace{T}
    face_id::Int
    owner_bid::Int
    owner_fid::Int
    direction::Symbol
    owner_cell::Int
    neighbor_cell::Int
    owner_to_neighbor::Int8
    area::T
    stage::Int
    phi_mid_face::T
    s_hodge::T

    function CTSolverHodgeFace(
        face_id::Integer, owner_bid::Integer, owner_fid::Integer,
        direction::Symbol, owner_cell::Integer, neighbor_cell::Integer,
        owner_to_neighbor::Integer, area::T, stage::Integer,
        phi_mid_face::T, s_hodge::T,
    ) where {T<:AbstractFloat}
        owner_cell != neighbor_cell || throw(ArgumentError(
            "solver Hodge face must connect two distinct cells",
        ))
        direction in (:x, :y, :z) || throw(ArgumentError(
            "solver Hodge face direction must be :x/:y/:z",
        ))
        owner_to_neighbor in (-1, 1) || throw(ArgumentError(
            "solver Hodge face owner-to-neighbor must be -1 or +1",
        ))
        isfinite(area) && area > zero(T) || throw(ArgumentError(
            "solver Hodge face area must be finite and positive",
        ))
        all(isfinite, (phi_mid_face, s_hodge)) || throw(ArgumentError(
            "solver Hodge face phi_mid/s_hodge must be finite",
        ))
        new{T}(
            Int(face_id), Int(owner_bid), Int(owner_fid), direction,
            Int(owner_cell), Int(neighbor_cell), Int8(owner_to_neighbor),
            area, Int(stage), phi_mid_face, s_hodge,
        )
    end
end

"""Opposite view of a shared Hodge face (same physical face, neighbor cell)."""
function ct_solver_hodge_face_opposite(face::CTSolverHodgeFace{T}) where {T}
    return CTSolverHodgeFace(
        face.face_id, face.owner_bid, face.owner_fid, face.direction,
        face.neighbor_cell, face.owner_cell, -Int(face.owner_to_neighbor),
        face.area, face.stage, -face.phi_mid_face, -face.s_hodge,
    )
end

function ct_solver_hodge_validate_faces(faces)
    seen = Dict{Int,CTSolverHodgeFace}()
    for face in faces
        haskey(seen, face.face_id) && throw(ArgumentError(
            "duplicate solver Hodge face id $(face.face_id)",
        ))
        isfinite(face.s_hodge) || throw(ArgumentError(
            "non-finite solver Hodge power on face $(face.face_id)",
        ))
        seen[face.face_id] = face
    end
    return seen
end

"""Internal-face telescoping: owner and opposite views cancel to zero."""
function ct_solver_hodge_telescoping(faces)
    for face in faces
        opp = ct_solver_hodge_face_opposite(face)
        (opp.s_hodge + face.s_hodge == zero(face.s_hodge)) || return false
    end
    return true
end

# ===========================================================================
# Solver-facing capture. Host (Array) blocks only - the observational CPU
# readback path, mirroring the Phase-1F host guard.
# ===========================================================================
ct_solver_hodge_host_ok(b) =
    CT_SOLVER_HODGE_CAPTURE &&
    b.Bx_face !== nothing && b.By_face !== nothing && b.Bz_face !== nothing &&
    b.Bx_face_n !== nothing && b.By_face_n !== nothing && b.Bz_face_n !== nothing &&
    b.Ex_edge !== nothing && b.Ey_edge !== nothing && b.Ez_edge !== nothing &&
    b.Areai isa Array && b.Areaj isa Array && b.Areak isa Array &&
    b.nxi isa Array && b.nyi isa Array && b.nzi isa Array &&
    b.nxj isa Array && b.nyj isa Array && b.nzj isa Array &&
    b.nxk isa Array && b.nyk isa Array && b.nzk isa Array &&
    b.Vol isa Array &&
    b.Bx_face isa Array && b.By_face isa Array && b.Bz_face isa Array &&
    b.Ex_edge isa Array && b.Ey_edge isa Array && b.Ez_edge isa Array

"""Area of the +d face of owner cell (i,j,k) from the real metric arrays."""
@inline function _ct_solver_hodge_face_area(
    Areai, Areaj, Areak, ng, i::Integer, j::Integer, k::Integer, ::Val{:x},
)
    return Areai[i + ng + 1, j + ng, k + ng]
end
@inline function _ct_solver_hodge_face_area(
    Areai, Areaj, Areak, ng, i::Integer, j::Integer, k::Integer, ::Val{:y},
)
    return Areaj[i + ng, j + ng + 1, k + ng]
end
@inline function _ct_solver_hodge_face_area(
    Areai, Areaj, Areak, ng, i::Integer, j::Integer, k::Integer, ::Val{:z},
)
    return Areak[i + ng, j + ng, k + ng + 1]
end

@inline _ct_solver_hodge_linear(i, j, k, nx, ny, nz) =
    (k - 1) * (ny * nx) + (j - 1) * nx + i

"""Oriented mid-stage flux on the +d face of owner cell (i,j,k)."""
@inline _ct_solver_hodge_phi_mid_face(phi_mid::NTuple{6,FT}, ::Val{:x}) = phi_mid[1]
@inline _ct_solver_hodge_phi_mid_face(phi_mid::NTuple{6,FT}, ::Val{:y}) = phi_mid[3]
@inline _ct_solver_hodge_phi_mid_face(phi_mid::NTuple{6,FT}, ::Val{:z}) = phi_mid[5]

# ===========================================================================
# Observational stage capture hook, called by the production solver's
# rk_face_barrier (the legal same-stage window after rk_face_b_update and
# before the next stage's rk_edge_emf).  With the default
# CT_SOLVER_HODGE_CAPTURE=false the @static branch is parse-time eliminated:
# the default path allocates nothing and runs no readback.
#
# Reads the REAL same-stage solver state - combined face-B (stage output) and
# the _n stage base -> Phi_mid, the REAL edge-synced/junction-resolved
# edge-EMF, and the REAL metric arrays - for every host (Array) block, and
# records a bounded observational log of CTSolverHodgeFace records (one per
# canonical-owner interior face).  GPU/CuArray blocks are skipped by
# ct_solver_hodge_host_ok; the in-kernel GPU path is explicitly NOT
# implemented (host/CPU readback only).
# ===========================================================================
const CT_SOLVER_HODGE_LOG_MAX::Int = 32

"""One captured same-stage solver-Hodge sweep (step, RK stage, face records)."""
struct CTSolverHodgeStageCapture
    step::Int
    stage::Int
    nfaces::Int
    faces::Vector{CTSolverHodgeFace{FT}}
end

const _ct_solver_hodge_capture_log = CTSolverHodgeStageCapture[]

"""Snapshot of the observational capture log (oldest first, bounded)."""
ct_solver_hodge_capture_log() = copy(_ct_solver_hodge_capture_log)
ct_solver_hodge_capture_log_length() = length(_ct_solver_hodge_capture_log)
ct_solver_hodge_capture_log_clear!() = empty!(_ct_solver_hodge_capture_log)

"""Per-sweep summary scalars used by diagnostics/tests."""
function ct_solver_hodge_capture_summary(entry::CTSolverHodgeStageCapture)
    nfaces = entry.nfaces
    max_s = nfaces == 0 ? zero(FT) :
        maximum(f -> abs(f.s_hodge), entry.faces)
    nfinite = count(f -> isfinite(f.s_hodge), entry.faces)
    return (; step=entry.step, stage=entry.stage, nfaces,
            max_abs_s_hodge=max_s, nfinite,
            all_finite=nfinite == nfaces)
end

"""B4.1 task-graph entry point (rk_face_barrier).  The capture block is
@static-eliminated when CT_SOLVER_HODGE_CAPTURE=false; when true it sweeps
every host block in the window after rk_face_b_update and records the sweep.
A block whose real face data is non-finite raises from the CTSolverHodgeFace
constructor; the hook skips that block with a warning so the observational
diagnostic can never crash the production time loop."""
function _capture_solver_hodge_stage!(blocks, state, stage)
    @static if CT_SOLVER_HODGE_CAPTURE
        step = Int(state[:tt])
        faces = CTSolverHodgeFace{FT}[]
        for (bid, b) in blocks
            ct_solver_hodge_host_ok(b) || continue
            try
                append!(faces, ct_solver_hodge_capture_face_power!(
                    b, Int(bid), Int(stage); base_face_id=length(faces) + 1,
                ))
            catch err
                if err isa ArgumentError
                    @warn "B4.1 solver-Hodge capture: skipping block $(bid) " *
                          "step=$(step) stage=$(Int(stage)): " *
                          "$(sprint(showerror, err))"
                else
                    rethrow()
                end
            end
        end
        if length(_ct_solver_hodge_capture_log) >= CT_SOLVER_HODGE_LOG_MAX
            popfirst!(_ct_solver_hodge_capture_log)
        end
        push!(_ct_solver_hodge_capture_log,
              CTSolverHodgeStageCapture(step, Int(stage), length(faces), faces))
    end
    return nothing
end

"""Capture the REAL solver-side S_Hodge for every owned +d face of a window of
interior cells, storing one CTSolverHodgeFace per physical face."""
function ct_solver_hodge_capture_face_power!(
    b, bid::Integer, rk_stage::Integer;
    i_first::Union{Integer,Nothing}=nothing, i_last::Union{Integer,Nothing}=nothing,
    j_first::Union{Integer,Nothing}=nothing, j_last::Union{Integer,Nothing}=nothing,
    k_first::Union{Integer,Nothing}=nothing, k_last::Union{Integer,Nothing}=nothing,
    ng::Integer=NG, inv_mu0::FT=INV_MU0_SI,
    base_face_id::Integer=1,
)
    CT_SOLVER_HODGE_CAPTURE || return CTSolverHodgeFace{FT}[]
    faces = CTSolverHodgeFace{FT}[]
    fid = base_face_id
    nx, ny, nz = _ct_solver_hodge_nx(b), _ct_solver_hodge_ny(b), _ct_solver_hodge_nz(b)
    i_first === nothing && (i_first = 1);  i_last === nothing && (i_last = nx)
    j_first === nothing && (j_first = 1);  j_last === nothing && (j_last = ny)
    k_first === nothing && (k_first = 1);  k_last === nothing && (k_last = nz)
    ex, ey, ez = b.Ex_edge, b.Ey_edge, b.Ez_edge
    for k in k_first:k_last, j in j_first:j_last, i in i_first:i_last
        phi = ct_solver_hodge_phi_mid(
            b.Bx_face, b.Bx_face_n, b.By_face, b.By_face_n,
            b.Bz_face, b.Bz_face_n, ng, i, j, k,
        )
        av = ct_solver_hodge_area_vectors(
            b.Areai, b.Areaj, b.Areak,
            b.nxi, b.nyi, b.nzi,
            b.nxj, b.nyj, b.nzj,
            b.nxk, b.nyk, b.nzk, ng, i, j, k,
        )
        # Production metrics store inverse cell volume (Jacobian), while the
        # Hodge operator is defined with the physical cell volume V.
        vol_inv = b.Vol[i+ng, j+ng, k+ng]
        isfinite(vol_inv) && vol_inv > zero(FT) || throw(ArgumentError(
            "solver inverse cell volume must be finite and positive",
        ))
        vol = inv(vol_inv)
        g = ct_solver_hodge_covector(phi, av, vol, inv_mu0)
        for (dir, owner_fid) in ((:x, 2), (:y, 4), (:z, 6))
            lengths = if dir === :x
                (_ct_solver_hodge_block_edge_length(b, ng, i, j, k, Val(:y)),
                 _ct_solver_hodge_block_edge_length(b, ng, i, j, k, Val(:z)))
            elseif dir === :y
                (_ct_solver_hodge_block_edge_length(b, ng, i, j, k, Val(:z)),
                 _ct_solver_hodge_block_edge_length(b, ng, i, j, k, Val(:x)))
            else
                (_ct_solver_hodge_block_edge_length(b, ng, i, j, k, Val(:y)),
                 _ct_solver_hodge_block_edge_length(b, ng, i, j, k, Val(:x)))
            end
            all(isfinite, lengths) && all(>(zero(FT)), lengths) || throw(ArgumentError(
                "solver Hodge edge lengths must be finite and positive",
            ))
            area = _ct_solver_hodge_face_area(
                b.Areai, b.Areaj, b.Areak, ng, i, j, k, Val(dir),
            )
            if hasproperty(b, :x) && hasproperty(b, :y) && hasproperty(b, :z)
                # `g` is inv_mu0*B; the production-compatible contraction
                # accepts B and applies inv_mu0 exactly once.
                b_recovered = ntuple(d -> g[d] / inv_mu0, 3)
                s = _ct_solver_hodge_production_face_power(
                    b, b_recovered[1], b_recovered[2], b_recovered[3],
                    inv_mu0, i, j, k, Val(dir),
                )
            else
                s = area * ct_solver_hodge_face_flux(
                    g[1], g[2], g[3], ex, ey, ez, i, j, k, Val(dir), lengths...,
                )
            end
            owner = _ct_solver_hodge_linear(i, j, k, nx, ny, nz)
            neighbor = dir === :x ? (i+1, j, k) :
                (dir === :y ? (i, j+1, k) : (i, j, k+1))
            nb = all(neighbor .<= (nx, ny, nz)) ?
                _ct_solver_hodge_linear(neighbor..., nx, ny, nz) : 0
            pmf = _ct_solver_hodge_phi_mid_face(phi, Val(dir))
            push!(faces, CTSolverHodgeFace(
                fid, bid, owner_fid, dir, owner, nb, 1, area, rk_stage, pmf,
                s,
            ))
            fid += 1
        end
    end
    return faces
end
