# Compile-time switches and prerequisites for CT flux captures.


if !@isdefined(MHD_SI_UNITS_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "state", "mhd_units.jl"))
end
if !@isdefined(STRUCTURED_FACE_QUADRATURE_LOADED)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "numerics", "operators", "structured_face_quadrature.jl"))
end

const _CT_FLUX_CAPTURE_EM_ACTIVE::Bool =
    !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE
const _CT_FLUX_CAPTURE_DIAG_ACTIVE::Bool =
    !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE

const _CT_EM_PRODUCTION_CAPTURE_REQUESTED::Bool =
    _CT_FLUX_CAPTURE_EM_ACTIVE && _CT_FLUX_CAPTURE_DIAG_ACTIVE && (
        @isdefined(ct_em_production_capture) ? ct_em_production_capture :
        lowercase(strip(get(ENV, "OPENCFD_CT_EM_PRODUCTION_CAPTURE", "false"))) in
        ("1", "true", "yes", "on")
    )

# === EM scalar electromagnetic-energy face capture flag (default OFF) ===
# When enabled, the reconstruction kernels additionally compute the REAL
# Blend_Flux(...,Val(true)) MHDFluxResult and store the applied scalar
# electromagnetic U5 face value (energy_central+energy_diss integrated by area)
# into an optional per-face buffer.  Capture-on production uses CTFullCapture; basic capture retains only
# the final flux. Both types remain synchronized through the FOFC
# low-order-replace -> transport-scale post-processing.  Default OFF: every
# new branch is `@static`-eliminated, so the default kernels are bit-identical.
# The default is env-gated (like CT_PRODUCER_FLUX_CAPTURE) so a production
# entry script or case can opt in with OPENCFD_CT_EM_FLUX_CAPTURE=on without
# touching code; any test/entry that declares the const BEFORE this include
# overrides the env default, including false. Split-energy closure and
# production-EM capture still require these buffers independently.
if !@isdefined(CT_EM_FLUX_CAPTURE)
    const CT_EM_FLUX_CAPTURE::Bool =
        (_CT_FLUX_CAPTURE_EM_ACTIVE && _CT_FLUX_CAPTURE_DIAG_ACTIVE && (
            @isdefined(ct_em_flux_capture) ? ct_em_flux_capture :
            (lowercase(strip(get(ENV, "OPENCFD_CT_EM_FLUX_CAPTURE", "false"))) in
             ("1", "true", "yes", "on") || _CT_EM_PRODUCTION_CAPTURE_REQUESTED)
        )) ||
        (_CT_FLUX_CAPTURE_EM_ACTIVE &&
         (@isdefined(CT_SPLIT_ENERGY_CLOSURE) && CT_SPLIT_ENERGY_CLOSURE))
end

# === PRODUCER_FLUX producer-native applied decomposition capture ===
# This is deliberately independent from the scalar EM capture.  The
# audit switch enables four face buffers carrying the complete 9-component
# result written by the production flux producer: total, hydro, EM-central,
# and EM-dissipative.  The decomposition is captured from one
# `MHDFluxResult`, after the same background split correction used for `Fx`.
if !@isdefined(CT_PRODUCER_FLUX_CAPTURE)
    const _CT_LOCAL_ENERGY_AUDIT_RUSANOV_REQUESTED::Bool =
        @isdefined(ct_local_energy_audit_rusanov) ? ct_local_energy_audit_rusanov :
        (lowercase(strip(get(ENV, "OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV", "false"))) in
         ("1", "true", "yes", "on"))
    const CT_PRODUCER_FLUX_CAPTURE::Bool =
        (_CT_FLUX_CAPTURE_EM_ACTIVE && _CT_FLUX_CAPTURE_DIAG_ACTIVE && (
            @isdefined(ct_producer_flux_capture) ? ct_producer_flux_capture :
            (_CT_LOCAL_ENERGY_AUDIT_RUSANOV_REQUESTED || _CT_EM_PRODUCTION_CAPTURE_REQUESTED)
        )) ||
        (_CT_FLUX_CAPTURE_EM_ACTIVE &&
         @isdefined(CT_SPLIT_ENERGY_CLOSURE) && CT_SPLIT_ENERGY_CLOSURE)
end

_CT_EM_PRODUCTION_CAPTURE_REQUESTED && !(CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE) &&
    throw(ArgumentError("ct_em_production_capture requires effective CT_EM_FLUX_CAPTURE and CT_PRODUCER_FLUX_CAPTURE"))

# === Optional G-A/G-B report, independent from required numerical capture ===
# Absence preserves the legacy automatic report when both effective captures
# exist. An explicit false (including the case parameter) suppresses only the
# report; split-energy closure may still require the captured fluxes.
if !@isdefined(CT_EM_FINAL_WRITE_REPORT)
    const CT_EM_FINAL_WRITE_REPORT::Bool =
        _CT_FLUX_CAPTURE_EM_ACTIVE && _CT_FLUX_CAPTURE_DIAG_ACTIVE && (
            @isdefined(ct_em_final_write_report) ? ct_em_final_write_report :
            let _raw_report = strip(get(ENV, "OPENCFD_CT_EM_FINAL_WRITE_REPORT", ""))
                !isempty(_raw_report) ?
                    lowercase(_raw_report) in ("1", "true", "yes", "on") :
                    CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE
            end
        )
end
CT_EM_FINAL_WRITE_REPORT && !(CT_EM_FLUX_CAPTURE && CT_PRODUCER_FLUX_CAPTURE) &&
    throw(ArgumentError("ct_em_final_write_report requires effective CT_EM_FLUX_CAPTURE and CT_PRODUCER_FLUX_CAPTURE"))
