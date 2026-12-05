# Canonical reconstruction and CT positivity-diagnostic policy.
if !@isdefined(RECONSTRUCTION_CONSERVATIVE)
    const RECONSTRUCTION_CONSERVATIVE = :conservative
    const RECONSTRUCTION_PRIMITIVE = :primitive
    const RECONSTRUCTION_EIGEN = :eigen
end
if !@isdefined(reconstruction)
    const reconstruction = RECONSTRUCTION_CONSERVATIVE
end
reconstruction in (
    RECONSTRUCTION_CONSERVATIVE, RECONSTRUCTION_PRIMITIVE, RECONSTRUCTION_EIGEN,
) || error(
    "Unknown reconstruction=$reconstruction; expected :conservative, " *
    ":primitive, or :eigen",
)
if !@isdefined(ct_positivity_diagnostics)
    const ct_positivity_diagnostics = false
end
if !@isdefined(CT_POSITIVITY_DIAGNOSTICS)
    const CT_POSITIVITY_DIAGNOSTICS =
        (!@isdefined(ENABLE_EM_MODULE) || ENABLE_EM_MODULE) &&
        (!@isdefined(ENABLE_DIAGNOSTICS_MODULE) || ENABLE_DIAGNOSTICS_MODULE) &&
        ct_positivity_diagnostics
end
const RECONSTRUCTION_CONFIG_LOADED = true
