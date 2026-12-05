# Module-load-time structured solver feature settings.
if !@isdefined(ClassicAlgorithmValidation)
    Base.include(@__MODULE__,joinpath(@__DIR__,"classic_algorithm_validation.jl"))
end


# ═══════════════════════════════════════════════════════════════════════════════
# Module-load-time evaluation of configured case feature flags.
#
# These constants are captured once inside the isolated case runtime, after
# structured parameters have been installed and before solver initialization.
#
#   _fringe_active                : true  → fringe inlet/outlet zone is built and
#                                            forcing kernel is launched each step.
#                                  false → outlet falls back to NSCBC/zero_gradient.
#   _rotating_frame_active        : true  → independent rotating-frame volume
#                                            force (Coriolis + centrifugal) on
#                                            all blocks (mutually exclusive with
#                                            diffrot_enabled).
#                                  false → no rotating-frame body force.
# ═══════════════════════════════════════════════════════════════════════════════
const _fringe_active = (!@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE) &&
                        (isdefined(@__MODULE__, :fringe_enabled) ? (@__MODULE__).fringe_enabled :
                         (isdefined(@__MODULE__, :diffrot_enabled) && (@__MODULE__).diffrot_enabled))
const _rotating_frame_active = (!@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE) &&
                               (isdefined(@__MODULE__, :rotating_frame_enabled) && Bool((@__MODULE__).rotating_frame_enabled))
if _rotating_frame_active && isdefined(@__MODULE__, :diffrot_enabled) && Bool((@__MODULE__).diffrot_enabled)
    throw(ArgumentError("rotating_frame_enabled and diffrot_enabled are mutually exclusive"))
end
const _outlet_sponge_active = (!@isdefined(ENABLE_FLOW_CONTROL_MODULE) || ENABLE_FLOW_CONTROL_MODULE) &&
                               (isdefined(@__MODULE__, :outlet_sponge) ? (@__MODULE__).outlet_sponge :
                                (isdefined(@__MODULE__, :outlet_bc) && (@__MODULE__).outlet_bc == :nscbc))

@inline function _solver_cfg_diag_flag(sym::Symbol, env_key::AbstractString)
    if isdefined(@__MODULE__, :_diagnostics_flag_enabled)
        return _diagnostics_flag_enabled(sym, env_key)
    end
    (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) || return false
    val = isdefined(@__MODULE__, sym) ? getfield(@__MODULE__, sym) : nothing
    val isa Bool && return val
    return lowercase(strip(get(ENV, env_key, "false"))) in ("1", "true", "yes", "on")
end

if !@isdefined(interface_filter_enabled)
    const interface_filter_enabled::Bool = ClassicAlgorithmValidation.interface_filter_default()
end

# Read-only CT energy-budget diagnostics. The flag is evaluated when the
# solver include chain is loaded so disabled runs retain the original path.
# OPENCFD_CT_ENERGY_AUDIT=true also activates the existing budget so each
# stage emits a real energy_flux_closure_residual (with the SSP-RK3 stage-2/3
# carry term) in addition to the single-cell b comparison.
const _ct_energy_budget_enabled =
    (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
    equation_type == :MHD && ct_mode &&
    (_solver_cfg_diag_flag(:ct_energy_budget, "OPENCFD_CT_ENERGY_BUDGET") ||
     _solver_cfg_diag_flag(:ct_energy_audit, "OPENCFD_CT_ENERGY_AUDIT"))

# Read-only carrier positivity probe (default OFF).
#
# The carrier update in ct_internal_energy_rk_value is documented as
# "pure advection with the applied mass flux ... no path to a negative carrier".
# That proof needs total-mass positivity to imply carrier positivity, which does
# not hold: q can go negative while rho stays positive whenever the outflow
# carries more entropy-weighted mass than the cell holds and the inflow carries
# less.  This probe RECORDS the inputs and outputs of that update for cells whose
# q_new is non-positive or near zero, so the claim can be checked against the
# fluxes the solver actually used.
#
# This is a `const` so the recording code can be removed with `@static`: with the
# switch off there is no buffer, no extra kernel work and no runtime branch.
const CT_CARRIER_POSITIVITY_PROBE::Bool =
    (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
    equation_type == :MHD && ct_mode &&
    _solver_cfg_diag_flag(:ct_carrier_positivity_probe, "OPENCFD_CT_CARRIER_POSITIVITY_PROBE")

# Global min(q) reduction + single-cell context capture for the entropy carrier.
# Same compile-time gating contract as the probe above: off means no buffer, no
# kernel launch and no branch in the numerical path. It is a whole-array
# reduction at a few selected points, NOT per-cell instrumentation, which is
# what made the per-cell probe unusable on this ROCm target.
const CT_CARRIER_MIN_PROBE::Bool =
    (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
    equation_type == :MHD && ct_mode &&
    _solver_cfg_diag_flag(:ct_carrier_min_probe, "OPENCFD_CT_CARRIER_MIN_PROBE")

# Entropy cooling source for the auxiliary carrier (default OFF).
#
# Production writes  dq = dp*rho^(1-g) = (dp/p)*q_eq, where q_eq = p*rho^(1-g)
# is the EQUILIBRIUM carrier.  That preserves the ABSOLUTE offset q - q_eq: it is
# not a restoring force and it never removes an existing drift.  Worse, in a
# drifted state it is over-driven by q_eq/q -- measured at 9848x in job 123207770
# cell (2,1,43), where the single increment |dq|/q = 2.18 exceeds unity and drives
# the carrier negative in one step.
#
# The true entropy source is  d(ln q) = dp/p, i.e. dq = q*dp/p, which preserves the
# RATIO q/q_eq instead.  The constant below selects it.  OFF means the production
# expression is used verbatim, so a default run is bitwise unchanged.
#
# Values: "off" (default) | "ratio" (exact entropy source, q*(p_new/p)) |
#         "exp" (q*exp(dp/p), kept only to quantify the truncation difference --
#         it is the FIRST-ORDER approximation, NOT the exact form, see
#         strict_ab/offline_entropy_source_exactness.jl).
const CT_CARRIER_ENTROPY_SOURCE::String = begin
    _v = lowercase(strip(get(ENV, "OPENCFD_CT_CARRIER_ENTROPY_SOURCE", "off")))
    isempty(_v) && (_v = "off")
    _v in ("off", "ratio") || throw(ArgumentError(
        "OPENCFD_CT_CARRIER_ENTROPY_SOURCE=$(repr(_v)) is invalid; expected \"off\" or \"ratio\""))
    _v
end
const CT_CARRIER_ENTROPY_SOURCE_ON::Bool =
    (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
    CT_CARRIER_ENTROPY_SOURCE != "off"

# Carrier trust floor on q/q_eq (default OFF; 0 disables the test).
#
# `ct_carrier_usable` is `isfinite(q) && q > 0`, which is NECESSARY BUT NOT
# SUFFICIENT for the carrier to mean anything.  The measured failing cell holds
# q/q_eq = 1.015e-4: strictly positive, and physically meaningless.  Admitting
# such a value as a trusted carrier is how a "numerically positive, physically
# dead" state gets mistaken for success.
#
# The test compares the carrier's implied internal energy against the primary's,
#
#     q/q_eq  ==  ct_carrier_internal_energy(q,rho,g) / primary_internal
#
# which is algebraically the same ratio and needs no second evaluation of p.  When
# the primary itself is degenerate (primary_internal <= 0) the test is
# automatically permissive, which is the correct dual-energy behaviour: the
# carrier is then the only admissible state and must not be discarded.  The test
# therefore only ever REMOVES trust from a carrier that is healthy-looking but
# drained; it can never make a healthy carrier unusable.
const CT_CARRIER_RATIO_FLOOR::Float64 = begin
    _v = lowercase(strip(get(ENV, "OPENCFD_CT_CARRIER_RATIO_FLOOR", "0")))
    if _v in ("", "off", "false")
        0.0
    else
        _x = tryparse(Float64, _v)
        if _x === nothing || !isfinite(_x) || _x < 0.0 || _x >= 1.0
            throw(ArgumentError(
                "OPENCFD_CT_CARRIER_RATIO_FLOOR=$(repr(_v)) is invalid; expected \"off\", \"false\", 0, or a finite number in (0, 1)"))
        end
        _x
    end
end
const CT_CARRIER_RATIO_FLOOR_ON::Bool =
    (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
    CT_CARRIER_RATIO_FLOOR > 0.0
