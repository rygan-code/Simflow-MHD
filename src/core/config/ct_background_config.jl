# Configuration shared by magnetic boundary and interface reconstruction.
# Explicit structured parameters take precedence over the environment defaults.
if !@isdefined(ct_split_primitive_magnetic_reconstruction)
    const ct_split_primitive_magnetic_reconstruction::Symbol = Symbol(lowercase(strip(
        get(ENV, "OPENCFD_CT_SPLIT_PRIMITIVE_MAGNETIC_RECONSTRUCTION", "plm"))))
end
ct_split_primitive_magnetic_reconstruction in (:plm, :weno, :plm_xy_weno_z) ||
    throw(ArgumentError("ct_split_primitive_magnetic_reconstruction must be " *
        "plm, weno, or plm_xy_weno_z; got $ct_split_primitive_magnetic_reconstruction"))
const CT_BACKGROUND_CONFIG_LOADED = true
