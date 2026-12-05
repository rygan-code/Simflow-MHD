if !@isdefined(ClassicAlgorithmValidation)
    Base.include(@__MODULE__,joinpath(@__DIR__,"classic_algorithm_validation.jl"))
end

# ═══════════════════════════════════════════════════════════════════════
# equation_config.jl — Equation system abstraction layer
# ═══════════════════════════════════════════════════════════════════════
# Defines the equation type (compressible / MHD)
# and derived constants (Ncons, Nprim). All downstream code uses these
# compile-time constants for dispatch — zero runtime overhead.
#
# The native case runtime binds `equation_type` before loading this file.
#        If not set, defaults to :compressible (existing behavior).
# ═══════════════════════════════════════════════════════════════════════

# ─── Precision control (must come first) ───
#
# Defines the floating-point type `FT` used throughout the solver.
# The native runtime binds FT from structured.precision before this include.
if !@isdefined(FT)
    const FT = Float64
end
@assert FT === Float32 || FT === Float64 "FT must be Float32 or Float64, got $FT"

# MHD-only SI units. The compressible branch remains unchanged.
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "state", "mhd_units.jl"))

# ─── Equation system type ───
# Must be defined as `const equation_type = :compressible` (or :MHD)
# in the run script BEFORE including this file.
# If not defined, default to compressible:
if !@isdefined(equation_type)
    const equation_type = :compressible
end
equation_type in (:compressible,:MHD) || throw(ArgumentError(
    "the classical equation stack cannot load $equation_type; use the configured RMHD lifecycle"))

# ─── CT mode (must be before Ncons definition) ───
# ct_mode = true: B stored on face centers only, U has 5 variables (no B, no ψ)
# ct_mode = false: GLM with 9 variables (B + ψ in U)
if !@isdefined(ct_mode); const ct_mode::Bool = false; end
if !@isdefined(isothermal_mhd)
    const isothermal_mhd::Bool = false
end
if !@isdefined(isothermal_temperature)
    const isothermal_temperature::FT = one(FT)
end
if !@isdefined(entropy_reference_density)
    const entropy_reference_density::FT = one(FT)
end
if isothermal_mhd && equation_type != :MHD
    error("isothermal_mhd is only available for equation_type=:MHD")
end
if isothermal_mhd && !(
    isfinite(entropy_reference_density) &&
    entropy_reference_density > zero(FT)
)
    error(
        "isothermal entropy_reference_density must be finite and positive, " *
        "got $entropy_reference_density",
    )
end
const _EQ_DIAGNOSTICS_STATIC_ACTIVE::Bool =
    !@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE
const _EQ_EM_STATIC_ACTIVE::Bool =
    !@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE

if !@isdefined(ct_positivity_diagnostics)
    const ct_positivity_diagnostics::Bool =
        _EQ_EM_STATIC_ACTIVE && _EQ_DIAGNOSTICS_STATIC_ACTIVE &&
        lowercase(get(ENV, "OPENCFD_CT_POSITIVITY_DIAGNOSTICS", "false")) in
        ("1", "true", "yes", "on")
end
Base.include(@__MODULE__, joinpath(@__DIR__, "reconstruction_config.jl"))
ClassicAlgorithmValidation.validate_reconstruction_branch(equation_type,ct_mode,reconstruction)

# The composite Mishra x-low boundary contains a prescribed inlet aperture and
# a dielectric/slip wall outside it.  Historically the CT boundary helper
# forced the tangential edge EMF to zero on the wall segment, which is an ideal
# conducting-wall closure.  Keep that legacy behaviour as the global default,
# but allow reproduction cases that specify zero-gradient B at a dielectric
# wall to leave the reconstructed boundary EMF unconstrained.
if !@isdefined(ct_axis_inlet_dielectric_zero_tangential_emf)
    const ct_axis_inlet_dielectric_zero_tangential_emf::Bool = lowercase(get(
        ENV, "OPENCFD_CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF", "true",
    )) in ("1", "true", "yes", "on")
end
const CT_AXIS_INLET_DIELECTRIC_ZERO_TANGENTIAL_EMF::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_axis_inlet_dielectric_zero_tangential_emf

# The paper calls the non-inlet part of the composite x-low patch a `slip`
# wall, but also writes dU/dn=0.  Those are different normal-velocity
# conditions: a slip wall is impermeable, whereas component-wise
# zero-gradient velocity is an open/extrapolating boundary.  Preserve the
# physically conventional slip-wall interpretation by default and expose the
# literal zero-gradient interpretation only as a controlled reproduction A/B.
if !@isdefined(axis_inlet_dielectric_zero_gradient_velocity)
    const axis_inlet_dielectric_zero_gradient_velocity::Bool = lowercase(get(
        ENV, "OPENCFD_AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY", "false",
    )) in ("1", "true", "yes", "on")
end
const AXIS_INLET_DIELECTRIC_ZERO_GRADIENT_VELOCITY::Bool =
    axis_inlet_dielectric_zero_gradient_velocity
if !@isdefined(ct_initial_projection)
    const ct_initial_projection::Bool = true
end
if !@isdefined(ct_initial_divb_tolerance)
    const ct_initial_divb_tolerance::FT =
        FT === Float32 ? FT(5.0e-5) : FT(1.0e-11)
end

# Initial-state storage contract.  The legacy point-value path remains the
# default.  The quadrature modes are opt-in and provide direct conservative
# cell-average initializers for explicitly supported analytic cases.
const INITIAL_STATE_LEGACY_POINT = :legacy_point
const INITIAL_STATE_QUADRATURE6 = :quadrature6
const INITIAL_STATE_DIRECT_CELL_AVERAGE = :direct_cell_average
if !@isdefined(initial_state_mode)
    const initial_state_mode::Symbol = Symbol(lowercase(get(
        ENV, "OPENCFD_INITIAL_STATE_MODE", "legacy_point",
    )))
end
initial_state_mode in (
    INITIAL_STATE_LEGACY_POINT,
    INITIAL_STATE_QUADRATURE6,
    INITIAL_STATE_DIRECT_CELL_AVERAGE,
) || error(
    "Unknown initial_state_mode=$initial_state_mode; expected " *
    ":legacy_point, :quadrature6, or :direct_cell_average",
)

const CT_EMF_SG07 = Int32(2)
const CT_EMF_WENO7_SG07 = Int32(7)
if !@isdefined(ct_emf_scheme)
    const ct_emf_scheme::Int32 = CT_EMF_SG07
end
ct_emf_scheme in (CT_EMF_SG07, CT_EMF_WENO7_SG07) ||
    error("Unknown ct_emf_scheme=$ct_emf_scheme")

# WENO7 normally keeps its edge integral in smooth regions and overwrites only
# shock- or FOFC-adjacent edges with SG07.  Disabling the selector is useful for
# strict A/B tests while leaving every face and cell reconstruction unchanged.
if !@isdefined(ct_weno7_sg07_selective_only)
    const ct_weno7_sg07_selective_only::Bool = true
end

const CT_CHARACTERISTIC_PLM = Int32(2)
const CT_CHARACTERISTIC_WENO7 = Int32(7)
if !@isdefined(ct_characteristic_reconstruction)
    # Keep PLM with SG07; selecting the WENO7 CT scheme upgrades both face
    # states and edge EMFs unless a run config explicitly overrides this.
    const ct_characteristic_reconstruction::Int32 =
        ClassicAlgorithmValidation.ct_characteristic_default(ct_emf_scheme)
end
ct_characteristic_reconstruction in (
    CT_CHARACTERISTIC_PLM, CT_CHARACTERISTIC_WENO7,
) || error(
    "Unknown ct_characteristic_reconstruction=" *
    "$ct_characteristic_reconstruction",
)

const CT_CELL_B_LSQ2 = Int32(2)
const CT_CELL_B_POINT6 = Int32(6)
if !@isdefined(ct_cell_b_recovery)
    const ct_cell_b_recovery::Int32 =
        ClassicAlgorithmValidation.ct_cell_b_default(ct_characteristic_reconstruction)
end
ct_cell_b_recovery in (CT_CELL_B_LSQ2, CT_CELL_B_POINT6) ||
    error("Unknown ct_cell_b_recovery=$ct_cell_b_recovery")

const CT_PRIMITIVE_DIRECT = Int32(2)
const CT_PRIMITIVE_POINT6 = Int32(6)
if !@isdefined(ct_primitive_recovery)
    const ct_primitive_recovery::Int32 =
        ClassicAlgorithmValidation.ct_primitive_default(ct_characteristic_reconstruction)
end
ct_primitive_recovery in (CT_PRIMITIVE_DIRECT, CT_PRIMITIVE_POINT6) ||
    error("Unknown ct_primitive_recovery=$ct_primitive_recovery")

# --- Default split-field CT energy closure ----------------------------------
# The background-split representation evolves the perturbation face field
# while U[5] is advanced by the production Riemann flux.  This gate enables a
# dedicated, conservative-stage accounting path that compares the magnetic
# increment of the authoritative total field (B0+b) with the same applied EM
# energy flux used by U[5].  It is deliberately separate from COMPATIBLE/STOKES_ADJOINT/M3/M5
# experiments.  Entry scripts may define the const before loading this file;
# otherwise the opt-in environment default is used.
if !@isdefined(ct_split_energy_closure)
    const ct_split_energy_closure::Bool = lowercase(
        get(ENV, "OPENCFD_CT_SPLIT_ENERGY_CLOSURE", "false"),
    ) in ("1", "true", "yes", "on")
end
const CT_SPLIT_ENERGY_CLOSURE::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_split_energy_closure

# ─── STOKES_ADJOINT low-beta split-field conditioning flag (plan §5.8 strategy 2) ───
# CONSERVATIVE_PERTURBATION: store the per-cell perturbation total energy
#   E_pert = U5 - M(B0),  M(B0) = |B0|^2/(2 mu0)  (B0 frozen/reproducible),
# and recover pressure as
#   eint = E_pert - K - (B0.b + 0.5|b|^2)/mu0
# which removes the O(|B0|^2) cancellation present in the legacy FULL total-
# energy recovery `eint = U5 - K - M(B0+b)` near a strong background field.
# Default OFF: every new branch is `@static`-eliminated so the default
# production path is bit-identical (legacy regression gate).  The env default
# lets a production entry script or case opt in with
# OPENCFD_CT_LOWBETA_CONDITIONING=on without touching code; any test/entry
# that declares the const BEFORE this include overrides the env default.
# It is independent of COMPATIBLE energy-compatible CT (a separate §5.8 requirement).
if !@isdefined(ct_lowbeta_conditioning)
    const ct_lowbeta_conditioning::Bool =
        lowercase(get(ENV, "OPENCFD_CT_LOWBETA_CONDITIONING", "false")) in
        ("1", "true", "yes", "on")
end
const CT_LOWBETA_CONDITIONING::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_lowbeta_conditioning
if isothermal_mhd && CT_LOWBETA_CONDITIONING
    throw(ArgumentError(
        "isothermal_mhd is incompatible with CT_LOWBETA_CONDITIONING; " *
        "isothermal EOS prescribes p = rho*Rg*T0 without low-beta E_pert thermal conditioning",
    ))
end

# ─── STOKES_ADJOINT dual internal-energy conditioning flag (plan §5.8 strategy 3) ───
# Evolve an auxiliary internal-energy density rho_e_aux directly (NOT derived
# from U5 - K - M(B0+b)), so the pressure recovery at low-beta cells has no
# O(|B0|^2) cancellation.  When the primary recovery eint = U5-K-M(B0+b) falls
# below a documented low-beta criterion, the pressure uses p = (gamma-1)*
# rho_e_aux (switching with hysteresis).  Default OFF: production bit-identical.
if !@isdefined(ct_dual_internal_energy)
    const ct_dual_internal_energy::Bool = ClassicAlgorithmValidation.dual_internal_energy_default(ENV)
end
const CT_DUAL_INTERNAL_ENERGY::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_dual_internal_energy
if isothermal_mhd && CT_DUAL_INTERNAL_ENERGY
    throw(ArgumentError(
        "isothermal_mhd is incompatible with CT_DUAL_INTERNAL_ENERGY; " *
        "isothermal EOS prescribes p = rho*Rg*T0 without an auxiliary internal-energy carrier",
    ))
end

# One-time compatibility path for starting dual-energy from a legacy CT
# checkpoint that predates the evolved rho_e_aux carrier.  The checkpoint's
# U/B state is restored, then rho_e_aux is initialized from the recovered
# primitive pressure before the first RK stage.  This is intentionally opt-in
# and must not be mistaken for an exact dual-energy restart.
if !@isdefined(ct_dual_energy_bootstrap_restart)
    const ct_dual_energy_bootstrap_restart::Bool = _EQ_EM_STATIC_ACTIVE && lowercase(
        get(ENV, "OPENCFD_CT_DUAL_ENERGY_BOOTSTRAP_RESTART", "false"),
    ) in ("1", "true", "yes", "on")
end
const CT_DUAL_ENERGY_BOOTSTRAP_RESTART::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_dual_energy_bootstrap_restart

# Optional host diagnostics use bulk snapshots, never scalar GPU reads.
if !@isdefined(ct_lowbeta_diagnostics)
    const ct_lowbeta_diagnostics::Bool =
        _EQ_EM_STATIC_ACTIVE && _EQ_DIAGNOSTICS_STATIC_ACTIVE &&
        lowercase(get(ENV, "OPENCFD_CT_LOWBETA_DIAGNOSTICS", "false")) in
        ("1", "true", "yes", "on")
end
const CT_LOWBETA_DIAGNOSTICS::Bool =
    _EQ_EM_STATIC_ACTIVE && _EQ_DIAGNOSTICS_STATIC_ACTIVE && ct_lowbeta_diagnostics

# ─── Dual-energy interface-state reconstruction (default OFF) ───
# §8.24 exposes a two-representation divergence: the FLUX reconstruction
# computes the interface pressure from the raw eint = U5-K-M(B0+b) (which goes
# negative at the low-beta target cell), while the PRESSURE RECOVERY uses the
# directly-evolved auxiliary rho_e_aux (positive, ~249).  When this flag is on,
# the three production directional reconstruction kernels rebuild the degenerate
# interface-state total energy as K + M(B0+b) + rho_e_aux(owner cell) under the
# SAME low-beta criterion as the recovery (CT_DUAL_E_CONDITION_ENTER), so the
# flux and the recovery use ONE internal-energy representation.  Requires
# CT_DUAL_INTERNAL_ENERGY (rho_e_aux buffer).  Default OFF: every new branch is
# `@static`-eliminated, so the default kernels are bit-identical.
if !@isdefined(ct_dual_energy_interface_state)
    const ct_dual_energy_interface_state::Bool =
        lowercase(get(ENV, "OPENCFD_CT_DUAL_ENERGY_INTERFACE_STATE", "false")) in
        ("1", "true", "yes", "on")
end
const CT_DUAL_ENERGY_INTERFACE_STATE::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_dual_energy_interface_state

# Documented low-beta conditioning criterion (plan §5.8 strategy 3): when the
# primary recovery eint = U5-K-M(B0+b) falls below this fraction of the total
# EM energy (kinetic + magnetic), the pressure uses the directly-evolved
# auxiliary internal energy rho_e_aux (no O(|B0|^2) cancellation).  Hysteresis
# (enter/exit) is a documented refinement; this is the enter criterion.
if !@isdefined(ct_dual_e_condition_enter)
    const ct_dual_e_condition_enter::FT = let
        raw = strip(get(ENV, "OPENCFD_CT_DUAL_E_CONDITION_ENTER", "0.05"))
        value = tryparse(Float64, raw)
        (value === nothing || !isfinite(value) || !(value > 0.0)) && throw(ArgumentError(
            "OPENCFD_CT_DUAL_E_CONDITION_ENTER=$(repr(raw)) is invalid; expected a finite positive number"))
        FT(value)
    end
end
const CT_DUAL_E_CONDITION_ENTER::FT = ct_dual_e_condition_enter

# ─── Dual-energy CARRIER representation (structural positivity) ───
# legacy :internal_energy
#     rho_e_aux stores the internal energy density p/(gamma-1) and the update
#     carries an explicit -p*div(u) work sink.  That sink is unbounded relative
#     to the stored energy (only CFL on the wave speeds is enforced), so a
#     strongly expanding low-beta cell can be driven to zero and then negative
#     inside a single stage.  Measured on the Moll AGN case: the jet-base cell
#     (r=5.05, R=0.50) drained 0.406 -> 0 over 473 steps while the committed
#     pressure stayed at p=0.31, and the residual -6.5e-4 aborted the job.
# entropy (explicit opt-in; default is internal_energy)
#     rho_e_aux stores q = p*rho^(1-gamma), the conservative entropy-weighted
#     density.  Adiabatic flow gives dq/dt + div(mdot*(q/rho)_upwind) = 0, i.e.
#     a pure advection with the SAME applied mass flux that updates rho; the
#     explicit work sink disappears, positivity of q (hence of the recovered
#     p = q*rho^(gamma-1)) is structural, and no extra source-term CFL
#     restriction is needed because the carrier rides the fluid characteristics
#     already covered by the CFL limit.  Heating (Moll cooling) enters as
#     dq = dp * rho^(1-gamma).
# Default stays "internal_energy" so existing cases/checkpoints/tests keep
# their behaviour; the Moll AGN production case opts into "entropy" per run
# (`ct_dual_energy_carrier = "entropy"` in the case TOML, or the env var).
if !@isdefined(ct_dual_energy_carrier)
    const ct_dual_energy_carrier::String = _EQ_EM_STATIC_ACTIVE ?
        ClassicAlgorithmValidation.dual_energy_carrier_default(ENV) :
        "internal_energy"
end
const CT_DUAL_ENERGY_CARRIER_ENTROPY::Bool = _EQ_EM_STATIC_ACTIVE && begin
    ClassicAlgorithmValidation.validate_dual_energy_carrier(ct_dual_energy_carrier)
    ClassicAlgorithmValidation.carrier_is_entropy(ct_dual_energy_carrier)
end

# POINT6 is exact and sixth-order in smooth regions, but its fixed negative
# deconvolution weights are not positivity preserving across discontinuities.
# The adaptive path keeps the exact POINT6 result in smooth cells, switches to
# a scale-free WENO-AO(5,3) recovery in troubled cells, and finally applies a
# local convex admissibility limit if the nonlinear candidate is still invalid.
if !@isdefined(ct_point6_adaptive_recovery)
    const ct_point6_adaptive_recovery::Bool = true
end
if !@isdefined(ct_point6_smoothness_threshold)
    const ct_point6_smoothness_threshold::FT = FT(5.0e-1)
end
if !@isdefined(ct_point6_ao_high_weight)
    const ct_point6_ao_high_weight::FT = FT(0.85)
end
if !@isdefined(ct_point6_limiter_iterations)
    const ct_point6_limiter_iterations::Int32 = Int32(16)
end
if !@isdefined(ct_point6_homogeneous_axes)
    const ct_point6_homogeneous_axes::NTuple{3,Bool} = (false,false,false)
end
if !@isdefined(ct_characteristic_ao_high_weight)
    const ct_characteristic_ao_high_weight::FT = FT(0.85)
end
if !@isdefined(ct_characteristic_limiter_iterations)
    const ct_characteristic_limiter_iterations::Int32 = Int32(16)
end
isfinite(ct_characteristic_ao_high_weight) &&
    zero(FT) < ct_characteristic_ao_high_weight < one(FT) || error(
        "ct_characteristic_ao_high_weight must lie strictly between zero and one",
    )
ct_characteristic_limiter_iterations > Int32(0) || error(
    "ct_characteristic_limiter_iterations must be positive",
)

# CT-WENO7 uses one synchronized raw categorical troubled-cell mask. Each
# consumer queries only the cells in its own stencil, so a normal WENO7
# support, a tangential face quadrature, and an edge UCT support do not widen
# one another. Other equation branches retain the legacy continuous pressure
# sensor and therefore keep their established numerical behavior.
const CT_TROUBLED_SMOOTH = Int32(0)
const CT_TROUBLED_RECOVERABLE = Int32(1)
const CT_TROUBLED_STRONG = Int32(2)
# A magnetic-direction reversal/current sheet needs a more dissipative local
# reconstruction than an ordinary pressure/compression feature.  Keep this as
# a distinct mask value so Level 2 can remain on the nonlinear AO53 path.
const CT_TROUBLED_MAGNETIC_STRONG = Int32(3)
if !@isdefined(ct_troubled_mask_enabled)
    const ct_troubled_mask_enabled::Bool =
        ClassicAlgorithmValidation.troubled_mask_default(equation_type,ct_mode,ct_characteristic_reconstruction)
end
if !@isdefined(ct_troubled_state_enabled)
    const ct_troubled_state_enabled::Bool = ct_troubled_mask_enabled
end
ClassicAlgorithmValidation.validate_mask_dependency(:ct_troubled_state_enabled,
    ct_troubled_state_enabled,ct_troubled_mask_enabled)

# Consumer-local switches are diagnostic controls for separating dissipation
# introduced by the synchronized categorical mask. They do not disable the
# sensor itself, reconstruction admissibility recovery, FOFC, or junction UCT.
if !@isdefined(ct_troubled_face_reconstruction_enabled)
    const ct_troubled_face_reconstruction_enabled::Bool =
        ct_troubled_mask_enabled
end
if !@isdefined(ct_troubled_face_p2a_enabled)
    const ct_troubled_face_p2a_enabled::Bool = ct_troubled_mask_enabled
end
if !@isdefined(ct_troubled_edge_emf_enabled)
    const ct_troubled_edge_emf_enabled::Bool = ct_troubled_mask_enabled
end
for (name,enabled) in (
    (:ct_troubled_face_reconstruction_enabled,
     ct_troubled_face_reconstruction_enabled),
    (:ct_troubled_face_p2a_enabled,ct_troubled_face_p2a_enabled),
    (:ct_troubled_edge_emf_enabled,ct_troubled_edge_emf_enabled),
)
    ClassicAlgorithmValidation.validate_mask_dependency(name,enabled,ct_troubled_mask_enabled)
end

@inline ct_troubled_consumer_sensor(sensor,::Val{true}) = sensor
@inline ct_troubled_consumer_sensor(sensor,::Val{false}) = nothing

if !@isdefined(ct_troubled_compression_thresholds)
    const ct_troubled_compression_thresholds::NTuple{2,FT} =
        (FT(5.0e-2),FT(2.0e-1))
end
if !@isdefined(ct_troubled_pressure_jump_thresholds)
    const ct_troubled_pressure_jump_thresholds::NTuple{2,FT} =
        (FT(5.0e-2),FT(2.0e-1))
end
if !@isdefined(ct_troubled_pressure_curvature_thresholds)
    const ct_troubled_pressure_curvature_thresholds::NTuple{2,FT} =
        (FT(1.0e-1),FT(3.5e-1))
end
if !@isdefined(ct_troubled_total_pressure_jump_thresholds)
    const ct_troubled_total_pressure_jump_thresholds::NTuple{2,FT} =
        (FT(5.0e-2),FT(2.0e-1))
end
if !@isdefined(ct_troubled_total_pressure_curvature_thresholds)
    const ct_troubled_total_pressure_curvature_thresholds::NTuple{2,FT} =
        (FT(1.0e-1),FT(3.5e-1))
end
if !@isdefined(ct_troubled_magnetic_curvature_thresholds)
    # Vector curvature detects a grid-scale field rotation/current sheet even
    # when |B|, and therefore magnetic pressure, stays nearly constant.  A
    # linear vector field has zero curvature and remains on the high-order
    # path.  Use the same categorical thresholds as total-pressure curvature.
    const ct_troubled_magnetic_curvature_thresholds::NTuple{2,FT} =
        (FT(1.0e-1),FT(3.5e-1))
end
for (name,thresholds) in (
    (:ct_troubled_compression_thresholds,ct_troubled_compression_thresholds),
    (:ct_troubled_pressure_jump_thresholds,ct_troubled_pressure_jump_thresholds),
    (:ct_troubled_pressure_curvature_thresholds,ct_troubled_pressure_curvature_thresholds),
    (:ct_troubled_total_pressure_jump_thresholds,ct_troubled_total_pressure_jump_thresholds),
    (:ct_troubled_total_pressure_curvature_thresholds,ct_troubled_total_pressure_curvature_thresholds),
    (:ct_troubled_magnetic_curvature_thresholds,ct_troubled_magnetic_curvature_thresholds),
)
    all(isfinite,thresholds) && zero(FT) <= thresholds[1] < thresholds[2] ||
        error("$name must contain finite, ordered non-negative thresholds")
end
if !@isdefined(ct_first_order_flux_correction)
    # FOFC is an independent numerical protection. Require an explicit case
    # setting instead of deriving it from reconstruction or diagnostics.
    const ct_first_order_flux_correction::Bool = false
end
if !@isdefined(ct_fofc_max_iterations)
    # Maximum corrected-candidate closure passes after the initial high-order
    # probe. A Jacobi pass propagates a new troubled-cell coefficient by one
    # face/edge adjacency layer; the task graph skips the unused tail once the
    # global corrected candidate is admissible.
    const ct_fofc_max_iterations::Int32 = Int32(12)
end
if !@isdefined(ct_fofc_theta_safety)
    # Keep the accepted state strictly inside the admissible set instead of
    # landing on the density/pressure floor returned by the bisection.
    const ct_fofc_theta_safety::FT = FT(0.99)
end
isfinite(ct_point6_smoothness_threshold) &&
    ct_point6_smoothness_threshold >= zero(FT) || error(
        "ct_point6_smoothness_threshold must be finite and non-negative",
    )
isfinite(ct_point6_ao_high_weight) &&
    zero(FT) < ct_point6_ao_high_weight < one(FT) || error(
        "ct_point6_ao_high_weight must lie strictly between zero and one",
    )
ct_point6_limiter_iterations > Int32(0) || error(
    "ct_point6_limiter_iterations must be positive",
)
ct_point6_homogeneous_axes isa NTuple{3,Bool} || error(
    "ct_point6_homogeneous_axes must be an NTuple{3,Bool}",
)
ClassicAlgorithmValidation.validate_fofc(equation_type,ct_mode,ct_first_order_flux_correction)
# POINT6+FOFC is supported by the temporal-increment probe in ct_positivity.jl:
# the committed POINT6 point field is the absolute anchor and the local
# six-face LSQ2 recovery contributes only the candidate CT increment.
ct_fofc_max_iterations > Int32(0) || error(
    "ct_fofc_max_iterations must be positive",
)
isfinite(ct_fofc_theta_safety) &&
    zero(FT) < ct_fofc_theta_safety < one(FT) || error(
        "ct_fofc_theta_safety must lie strictly between zero and one",
    )

# Face quadrature used by the finite-volume divergence.  A point Riemann
# solve is not itself a face average in more than one dimension.  POINT6
# converts the point flux back to a face average in the two tangential
# directions.  High-order compressible, GLM, and CT-WENO7 configurations use
# POINT6.  CT-SG07 keeps midpoint fluxes because its edge-EMF construction
# consumes that representation.
const STRUCTURED_FACE_MIDPOINT = Int32(2)
const STRUCTURED_FACE_POINT6 = Int32(6)
if !@isdefined(structured_face_quadrature)
    const structured_face_quadrature::Int32 =
        ClassicAlgorithmValidation.face_average_default(equation_type,ct_mode,ct_characteristic_reconstruction)
end
structured_face_quadrature in (
    STRUCTURED_FACE_MIDPOINT, STRUCTURED_FACE_POINT6,
) || error("Unknown structured_face_quadrature=$structured_face_quadrature")
ClassicAlgorithmValidation.validate_face_average(equation_type,ct_mode,
    ct_characteristic_reconstruction,structured_face_quadrature)

# CT point geometry and the Riemann-solver face-normal field are independent
# of converting the output point flux back to a face average.  WENO7 uses the
# point metric even when output quadrature is temporarily changed for an A/B
# diagnostic; SG07 retains its midpoint geometry.
const CT_FACE_GEOMETRY_MIDPOINT = Int32(2)
const CT_FACE_GEOMETRY_POINT6 = Int32(6)
if !@isdefined(ct_face_geometry)
    const ct_face_geometry::Int32 =
        ClassicAlgorithmValidation.face_geometry_default(equation_type,ct_mode,ct_characteristic_reconstruction)
end
ct_face_geometry in (
    CT_FACE_GEOMETRY_MIDPOINT, CT_FACE_GEOMETRY_POINT6,
) || error("Unknown ct_face_geometry=$ct_face_geometry")
ClassicAlgorithmValidation.validate_face_geometry(equation_type,ct_mode,
    ct_characteristic_reconstruction,ct_face_geometry)

const CT_FACE_BN_AVERAGE = Int32(2)
const CT_FACE_BN_POINT6 = Int32(6)
const CT_FACE_BN_ADAPTIVE = Int32(7)
if !@isdefined(ct_face_bn_recovery)
    const ct_face_bn_recovery::Int32 =
        ClassicAlgorithmValidation.face_bn_default(equation_type,ct_mode,ct_face_geometry)
end
ct_face_bn_recovery in (
    CT_FACE_BN_AVERAGE, CT_FACE_BN_POINT6, CT_FACE_BN_ADAPTIVE,
) || error("Unknown ct_face_bn_recovery=$ct_face_bn_recovery")
ClassicAlgorithmValidation.validate_face_bn(equation_type,ct_mode,
    ct_face_geometry,ct_face_bn_recovery)
if !@isdefined(ct_face_bn_smoothness_threshold)
    const ct_face_bn_smoothness_threshold::FT = FT(5.0e-1)
end
if !@isdefined(ct_face_bn_ao_high_weight)
    const ct_face_bn_ao_high_weight::FT = FT(0.85)
end
isfinite(ct_face_bn_smoothness_threshold) &&
    ct_face_bn_smoothness_threshold >= zero(FT) || error(
        "ct_face_bn_smoothness_threshold must be finite and non-negative",
    )
isfinite(ct_face_bn_ao_high_weight) &&
    zero(FT) < ct_face_bn_ao_high_weight < one(FT) || error(
        "ct_face_bn_ao_high_weight must lie strictly between zero and one",
    )

# The fixed sixth-order point-to-face-average stencil has negative outer
# weights.  CT-WENO7 therefore switches to nonlinear face integration only
# when its own tangential flux stencil is non-smooth.  Compressible and GLM
# keep their established POINT6 behavior until they are validated separately.
if !@isdefined(ct_face_p2a_adaptive)
    const ct_face_p2a_adaptive::Bool =
        equation_type == :MHD && ct_mode &&
        ct_characteristic_reconstruction == CT_CHARACTERISTIC_WENO7 &&
        structured_face_quadrature == STRUCTURED_FACE_POINT6
end
if !@isdefined(ct_face_p2a_smoothness_threshold)
    const ct_face_p2a_smoothness_threshold::FT = FT(5.0e-1)
end
if !@isdefined(ct_face_p2a_ao_high_weight)
    const ct_face_p2a_ao_high_weight::FT = FT(0.85)
end
if !@isdefined(ct_face_p2a_ao_gate_fraction)
    const ct_face_p2a_ao_gate_fraction::FT = FT(0.8)
end
if !@isdefined(CT_POS_FACE_P2A_TO_AO_COUNT)
    const CT_POS_FACE_P2A_TO_AO_COUNT = 13
    const CT_POS_FACE_P2A_TO_MIDPOINT_COUNT = 14
end
if ct_face_p2a_adaptive
    equation_type == :MHD && ct_mode &&
        ct_characteristic_reconstruction == CT_CHARACTERISTIC_WENO7 || error(
            "ct_face_p2a_adaptive is currently supported only by CT-WENO7",
        )
    structured_face_quadrature == STRUCTURED_FACE_POINT6 || error(
        "ct_face_p2a_adaptive requires STRUCTURED_FACE_POINT6",
    )
end
isfinite(ct_face_p2a_smoothness_threshold) &&
    ct_face_p2a_smoothness_threshold >= zero(FT) || error(
        "ct_face_p2a_smoothness_threshold must be finite and non-negative",
    )
isfinite(ct_face_p2a_ao_high_weight) &&
    zero(FT) < ct_face_p2a_ao_high_weight < one(FT) || error(
        "ct_face_p2a_ao_high_weight must lie strictly between zero and one",
    )
isfinite(ct_face_p2a_ao_gate_fraction) &&
    zero(FT) < ct_face_p2a_ao_gate_fraction < one(FT) || error(
        "ct_face_p2a_ao_gate_fraction must lie strictly between zero and one",
    )

# Number of stored point-flux layers on each tangential side.  SG07 needs one
# layer; sixth-order face quadrature needs two.  This same offset is consumed
# by inviscid, viscous/resistive, divergence, and diagnostics kernels.
const STRUCTURED_FLUX_TANGENTIAL_HALO::Int32 =
    structured_face_quadrature == STRUCTURED_FACE_POINT6 ? Int32(2) :
    (ct_mode ? Int32(1) : Int32(0))

# ─── Variable counts (compile-time constants) ───
# Ncons always = 9 for MHD (B in U for reconstruction/Riemann compatibility)
# CT mode: div only updates 1:5, B updated by CT from face B
# GLM mode: div updates all 9
const Ncons = if equation_type == :MHD
    9   # ρ, ρu, ρv, ρw, ρE, Bx, By, Bz, ψ
else
    5   # ρ, ρu, ρv, ρw, ρE (compressible Euler/NS)
end

const Nprim = if equation_type == :MHD
    10  # ρ, u, v, w, p, T, Bx, By, Bz, ψ
else
    6   # ρ, u, v, w, p, T (compressible)
end

# CT mode: number of hydro variables updated by divergence (B updated by CT)
const Nhydro = ct_mode ? 5 : Ncons
const Ncell_cons = Nhydro

# ─── MHD parameters ───
# GLM divergence cleaning (Dedner et al. 2002):
#   ψ-equation: ∂ψ/∂t + ch²·∇·B = -(ch²/cp²)·ψ
#   ch = max fast magnetosonic speed (auto-computed each time step)
#   cr = ch/cp = damping ratio (user-configurable, typically 0.18)
if !@isdefined(cr_glm);  const cr_glm::FT  = FT(0.18);  end   # GLM damping ratio

# Resistive MHD control (analogous to `viscous` for hydrodynamic viscosity)
# resistive = false → ideal MHD (no magnetic diffusion)
# resistive = true  → resistive MHD (η_mhd > 0), including CT edge EMFs
if !@isdefined(resistive); const resistive::Bool = false; end
if !@isdefined(η_mhd);    const η_mhd::FT  = FT(0.0); end   # Magnetic resistivity
if resistive && !(isfinite(η_mhd) && η_mhd > zero(FT))
    error("resistive MHD requires finite η_mhd > 0, got $η_mhd")
end
const CT_RESISTIVE_EXPLICIT = :explicit
const CT_RESISTIVE_RKL2_STRANG = :rkl2_strang
if !@isdefined(ct_resistive_integrator)
    const ct_resistive_integrator::Symbol = CT_RESISTIVE_EXPLICIT
end
ct_resistive_integrator in (
    CT_RESISTIVE_EXPLICIT, CT_RESISTIVE_RKL2_STRANG,
) ||
    error("Unknown ct_resistive_integrator=$ct_resistive_integrator")
if !@isdefined(ct_rkl2_max_stages)
    const ct_rkl2_max_stages::Int = 64
end
if !@isdefined(ct_rkl2_safety)
    const ct_rkl2_safety::FT = FT(0.9)
end
if !@isdefined(ct_resistive_hodge_compatible)
    const ct_resistive_hodge_compatible::Bool = false
end
if !@isdefined(ct_resistive_internal_energy_ledger)
    const ct_resistive_internal_energy_ledger::Bool = false
end
if ct_resistive_integrator == CT_RESISTIVE_RKL2_STRANG
    isfinite(ct_rkl2_safety) && zero(FT) < ct_rkl2_safety <= one(FT) ||
        error("ct_rkl2_safety must lie in (0, 1], got $ct_rkl2_safety")
    ct_rkl2_max_stages >= 2 || error(
        "ct_rkl2_max_stages must be at least two, got $ct_rkl2_max_stages",
    )
end
const ct_resistive_main_explicit::Bool =
    ct_resistive_integrator == CT_RESISTIVE_EXPLICIT
const ct_resistive_rkl2_active::Bool =
    equation_type == :MHD && ct_mode && resistive &&
    ct_resistive_integrator == CT_RESISTIVE_RKL2_STRANG
const ct_resistive_strang_active::Bool = ct_resistive_rkl2_active
const CT_RESISTIVE_HODGE_COMPATIBLE::Bool =
    _EQ_EM_STATIC_ACTIVE && equation_type == :MHD && ct_mode && resistive &&
    ct_resistive_hodge_compatible
# RKL2 may evolve the magnetic field with a higher-order curl than the
# matrix-free Hodge operator while still carrying thermal energy directly when
# ct_resistive_internal_energy_ledger=true. Hodge compatibility is orthogonal to
# ledger selection.
const CT_RESISTIVE_INTERNAL_ENERGY_LEDGER::Bool =
    _EQ_EM_STATIC_ACTIVE && ct_resistive_rkl2_active &&
    ct_resistive_internal_energy_ledger

# The direct LSQ2 Hodge ledger accounts for finite (not just infinitesimal)
# magnetic work with the existing RKL2 coefficients and finalized face flux.
# POINT6 retains its separate halo/pending closure and its original algorithm.
const CT_RKL2_LEDGER_COMPATIBLE_WORK::Bool =
    _EQ_EM_STATIC_ACTIVE && CT_RESISTIVE_INTERNAL_ENERGY_LEDGER && CT_RESISTIVE_HODGE_COMPATIBLE &&
    !isothermal_mhd && ct_cell_b_recovery == CT_CELL_B_LSQ2 &&
    ct_primitive_recovery == CT_PRIMITIVE_DIRECT
const CT_RKL2_LEDGER_WORK_VERSION::Int32 =
    CT_RKL2_LEDGER_COMPATIBLE_WORK ? Int32(2) : Int32(1)

# Magnetic field is stored in Tesla; MHD formulas use MU0_SI explicitly.

# ─── MHD primitive variable index constants ───
# In Q (primitive): [ρ, u, v, w, p, T, Bx, By, Bz, ψ]
const QBX  = 7;  const QBY  = 8;  const QBZ  = 9;  const QPSI = 10
# In U (conservative): [ρ, ρu, ρv, ρw, ρE, Bx, By, Bz, ψ]
const UBX  = 6;  const UBY  = 7;  const UBZ  = 8;  const UPSI = 9
