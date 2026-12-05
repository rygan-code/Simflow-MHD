# simflow-extension-loading: purelocal
# Physical inflow spectrum prepared inside this case's specialization module.
# Numerical configuration and the backend have already been loaded by run_case!.
const dsrfg_params = init_dsrfg_params(
    dsrfg_N_modes, FT(dsrfg_Lt), FT(dsrfg_TI), FT(dsrfg_C_sra),
    Ma_target * sqrt(γ * Rg * Tw), Re_target, R0; seed=dsrfg_seed,
)
