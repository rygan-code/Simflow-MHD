# Interface trace schema, configuration and device capture writers.

# === interface_trace producer-native target-face capture (default OFF) ===
# This is a compact, target-cell-only diagnostic contract.  It is deliberately
# separate from the full PRODUCER_FLUX/EM buffers so a failing cell can expose the
# exact producer state chain without allocating a field-sized state ledger.
if !@isdefined(CT_DIAGNOSTIC_FLAGS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "config", "ct_diagnostic_flags.jl"))
end

# Standalone topology/reconstruction tests include this file with only the
# conservative component count defined.  Keep the diagnostic schema's
# primitive width self-contained without shadowing the production constant.
if !@isdefined(Nprim)
    const Nprim = 6
end

const CT_INTERFACE_TRACE_CAPTURE_VALID = 1
const CT_INTERFACE_TRACE_CAPTURE_AREA = 2
const CT_INTERFACE_TRACE_CAPTURE_NX = 3
const CT_INTERFACE_TRACE_CAPTURE_NY = 4
const CT_INTERFACE_TRACE_CAPTURE_NZ = 5
const CT_INTERFACE_TRACE_CAPTURE_BN = 6
const CT_INTERFACE_TRACE_CAPTURE_B0N = 7
const CT_INTERFACE_TRACE_CAPTURE_BG_X = 8
const CT_INTERFACE_TRACE_CAPTURE_BG_Y = 9
const CT_INTERFACE_TRACE_CAPTURE_BG_Z = 10
const CT_INTERFACE_TRACE_CAPTURE_PHI = 11

const CT_INTERFACE_TRACE_CAPTURE_RAW_UL = 12
const CT_INTERFACE_TRACE_CAPTURE_RAW_UR = CT_INTERFACE_TRACE_CAPTURE_RAW_UL + Ncons
const CT_INTERFACE_TRACE_CAPTURE_RAW_QL = CT_INTERFACE_TRACE_CAPTURE_RAW_UR + Ncons
const CT_INTERFACE_TRACE_CAPTURE_RAW_QR = CT_INTERFACE_TRACE_CAPTURE_RAW_QL + Nprim
const CT_INTERFACE_TRACE_CAPTURE_RECON_UL = CT_INTERFACE_TRACE_CAPTURE_RAW_QR + Nprim
const CT_INTERFACE_TRACE_CAPTURE_RECON_UR = CT_INTERFACE_TRACE_CAPTURE_RECON_UL + Ncons
const CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL = CT_INTERFACE_TRACE_CAPTURE_RECON_UR + Ncons
const CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR = CT_INTERFACE_TRACE_CAPTURE_SPLIT_UL + Ncons
const CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL = CT_INTERFACE_TRACE_CAPTURE_SPLIT_UR + Ncons
const CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR = CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UL + Ncons
const CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL = CT_INTERFACE_TRACE_CAPTURE_FACE_IN_UR + Ncons
const CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR = CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UL + Ncons
const CT_INTERFACE_TRACE_CAPTURE_FLUX = CT_INTERFACE_TRACE_CAPTURE_FACE_OUT_UR + Ncons
const CT_INTERFACE_TRACE_CAPTURE_EM_CENTRAL = CT_INTERFACE_TRACE_CAPTURE_FLUX + Ncons
const CT_INTERFACE_TRACE_CAPTURE_EM_DISS = CT_INTERFACE_TRACE_CAPTURE_EM_CENTRAL + 1
const CT_INTERFACE_TRACE_CAPTURE_META_SOLVER = CT_INTERFACE_TRACE_CAPTURE_EM_DISS + 1
const CT_INTERFACE_TRACE_CAPTURE_META_BRANCH = CT_INTERFACE_TRACE_CAPTURE_META_SOLVER + 1
const CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK = CT_INTERFACE_TRACE_CAPTURE_META_BRANCH + 1
const CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK_REASON = CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK + 1
const CT_INTERFACE_TRACE_CAPTURE_META_BLEND_WEIGHT = CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK_REASON + 1
const CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT = CT_INTERFACE_TRACE_CAPTURE_META_BLEND_WEIGHT + 1
const CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT_ALFVEN = CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT + 1
const CT_INTERFACE_TRACE_CAPTURE_META_WAVE_CONTACT = CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT_ALFVEN + 1
const CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT_ALFVEN = CT_INTERFACE_TRACE_CAPTURE_META_WAVE_CONTACT + 1
const CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT = CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT_ALFVEN + 1
const CT_INTERFACE_TRACE_CAPTURE_FIELDS = CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT

@inline function _ct_interface_trace_face_slot(
    ::Val{DIRECTION}, i, j, k, target_i, target_j, target_k,
) where {DIRECTION}
    target_i == 0 && return Int32(0)
    ii = Int32(target_i) + Int32(NG)
    jj = Int32(target_j) + Int32(NG)
    kk = Int32(target_k) + Int32(NG)
    if DIRECTION == 1
        i == ii - Int32(1) && j == jj && k == kk && return Int32(1)
        i == ii && j == jj && k == kk && return Int32(2)
    elseif DIRECTION == 2
        i == ii && j == jj - Int32(1) && k == kk && return Int32(3)
        i == ii && j == jj && k == kk && return Int32(4)
        # SG07 Ex support faces in the low/high z tangential halo.
        i == ii && j == jj - Int32(1) && k == kk - Int32(1) && return Int32(7)
        i == ii && j == jj && k == kk - Int32(1) && return Int32(8)
        i == ii && j == jj - Int32(1) && k == kk + Int32(1) && return Int32(9)
        i == ii && j == jj && k == kk + Int32(1) && return Int32(10)
    else
        i == ii && j == jj && k == kk - Int32(1) && return Int32(5)
        i == ii && j == jj && k == kk && return Int32(6)
    end
    return Int32(0)
end

@inline function _ct_interface_trace_capture_cell_pair!(
    capture, slot, U, Q, left_i, left_j, left_k,
    right_i, right_j, right_k,
)
    # The producer traverses a wider reconstruction halo than the physical
    # cell state in a few boundary modes.  interface_trace is observational, so reject an
    # incomplete pair instead of allowing an out-of-range diagnostic read to
    # corrupt or abort the numerical kernel.
    c1, c2 = size(capture, 1), size(capture, 2)
    max_state_slot = CT_INTERFACE_TRACE_CAPTURE_RAW_QR + Nprim - 1
    if slot < 1 || slot > c1 || max_state_slot > c2
        return nothing
    end
    u1, u2, u3, u4 = size(U, 1), size(U, 2), size(U, 3), size(U, 4)
    q1, q2, q3 = size(Q, 1), size(Q, 2), size(Q, 3)
    if left_i < 1 || right_i < 1 || left_j < 1 || right_j < 1 ||
       left_k < 1 || right_k < 1 ||
       left_i > u1 || right_i > u1 || left_j > u2 || right_j > u2 ||
       left_k > u3 || right_k > u3 ||
       left_i > q1 || right_i > q1 || left_j > q2 || right_j > q2 ||
       left_k > q3 || right_k > q3
        return nothing
    end
    @inbounds begin
        for n in 1:Ncons
            # CT stores only the five hydrodynamic conservative components in
            # cell U; magnetic components live in authoritative face-B. Keep
            # the full producer schema by marking unavailable U slots NaN.
            if n <= u4
                capture[slot, CT_INTERFACE_TRACE_CAPTURE_RAW_UL + n - 1] =
                    U[left_i, left_j, left_k, n]
                capture[slot, CT_INTERFACE_TRACE_CAPTURE_RAW_UR + n - 1] =
                    U[right_i, right_j, right_k, n]
            else
                capture[slot, CT_INTERFACE_TRACE_CAPTURE_RAW_UL + n - 1] = FT(NaN)
                capture[slot, CT_INTERFACE_TRACE_CAPTURE_RAW_UR + n - 1] = FT(NaN)
            end
        end
        for n in 1:Nprim
            capture[slot, CT_INTERFACE_TRACE_CAPTURE_RAW_QL + n - 1] =
                Q[left_i, left_j, left_k, n]
            capture[slot, CT_INTERFACE_TRACE_CAPTURE_RAW_QR + n - 1] =
                Q[right_i, right_j, right_k, n]
        end
    end
    return nothing
end

@inline function _ct_interface_trace_capture_state!(capture, slot, offset, state)
    @inbounds for n in 1:Ncons
        capture[slot, offset + n - 1] = state[n]
    end
    return nothing
end

@inline function _ct_interface_trace_capture_geometry!(
    capture, slot, area, normal_x, normal_y, normal_z, face_bn, background_bn,
)
    @inbounds begin
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_VALID] = one(FT)
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_AREA] = area
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_NX] = normal_x
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_NY] = normal_y
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_NZ] = normal_z
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_BN] = face_bn
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_B0N] = background_bn
    end
    return nothing
end

@inline function _ct_interface_trace_capture_background!(capture, slot, background_face)
    @inbounds begin
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_BG_X] = background_face[1]
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_BG_Y] = background_face[2]
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_BG_Z] = background_face[3]
    end
    return nothing
end

@inline function _ct_interface_trace_capture_flux!(
    capture, slot, flux, em_central, em_diss, metadata,
)
    @inbounds begin
        for n in 1:Ncons
            capture[slot, CT_INTERFACE_TRACE_CAPTURE_FLUX + n - 1] = flux[n]
        end
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_EM_CENTRAL] = em_central
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_EM_DISS] = em_diss
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_SOLVER] = FT(metadata.solver)
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_BRANCH] = FT(metadata.branch)
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK] = FT(metadata.fallback)
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_FALLBACK_REASON] =
            FT(metadata.fallback_reason)
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_BLEND_WEIGHT] = metadata.blend_weight
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT] = metadata.wave_left
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_LEFT_ALFVEN] =
            metadata.wave_left_alfven
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_CONTACT] = metadata.wave_contact
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT_ALFVEN] =
            metadata.wave_right_alfven
        capture[slot, CT_INTERFACE_TRACE_CAPTURE_META_WAVE_RIGHT] = metadata.wave_right
    end
    return nothing
end
