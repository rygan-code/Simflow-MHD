if !@isdefined(ClassicAlgorithmValidation)
    Base.include(@__MODULE__,joinpath(@__DIR__,"..","..","core","config","classic_algorithm_validation.jl"))
end
if !@isdefined(reconstruction) || !@isdefined(RECONSTRUCTION_PRIMITIVE)
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "core", "config", "reconstruction_config.jl"))
end

function validate_structured_solver!(run_state::StructuredSolverState)
    for name in (:sponge_anchor_period, :sponge_target_period,
                 :implicit_CFL_ramp_steps)
        if isdefined(@__MODULE__, name)
            period = getfield(@__MODULE__, name)
            period isa Integer && !(period isa Bool) && period > 0 ||
                throw(ArgumentError("$name must be a positive integer"))
        end
    end
    for name in (:implicit_CFL, :implicit_CFL_max)
        if isdefined(@__MODULE__, name)
            coefficient = getfield(@__MODULE__, name)
            coefficient isa Real && !(coefficient isa Bool) &&
                isfinite(coefficient) && coefficient > 0 ||
                throw(ArgumentError("$name must be finite and positive"))
        end
    end
    if isdefined(@__MODULE__, :viscous_order)
        viscous_order in (2, 4, 6) || throw(ArgumentError("viscous_order must be 2, 4 or 6"))
    end
    for name in (:C_s, :T_s)
        if isdefined(@__MODULE__, name)
            coefficient = getfield(@__MODULE__, name)
            coefficient isa Real && !(coefficient isa Bool) &&
                isfinite(coefficient) && coefficient >= 0 ||
                throw(ArgumentError("$name must be finite and non-negative"))
        end
    end
    isfinite(cr_glm) && cr_glm > 0 || throw(ArgumentError("cr_glm must be positive"))
    validate_structured_run_configuration(
        equation_type, splitMethodID; implicit=implicit, dual_time=dual_time,
        ghost_width=NG,
        wide_reconstruction=!(equation_type == :MHD && ct_mode &&
            reconstruction == RECONSTRUCTION_EIGEN &&
            ct_characteristic_reconstruction == CT_CHARACTERISTIC_PLM &&
            ct_emf_scheme != CT_EMF_WENO7_SG07),
        post_filtering=isdefined(@__MODULE__, :filtering) && filtering,
        ct_viscous=equation_type == :MHD && ct_mode && isdefined(@__MODULE__, :viscous) && viscous,
    )
    validate_structured_ct_thermodynamics(
        equation_type, ct_mode, isothermal_mhd,
        FT(γ), FT(Rg), FT(isothermal_temperature),
    )
    ClassicAlgorithmValidation.validate_runtime_combinations((;
        equation_type,
        ct_mode,
        resistive=isdefined(@__MODULE__, :resistive) ? resistive : false,
        NG,
        structured_face_quadrature=isdefined(@__MODULE__, :structured_face_quadrature) ? structured_face_quadrature : Int32(2),
        ct_emf_scheme=isdefined(@__MODULE__, :ct_emf_scheme) ? ct_emf_scheme : Int32(2),
        reconstruction,
        ct_characteristic_reconstruction=isdefined(@__MODULE__, :ct_characteristic_reconstruction) ? ct_characteristic_reconstruction : Int32(2),
        LTS=isdefined(@__MODULE__, :LTS) ? LTS : false,
        implicit,
        dual_time,
        dual_time_tol=dual_time ? dual_time_tol : nothing,
        splitMethodID,
        ct_resistive_integrator=isdefined(@__MODULE__, :ct_resistive_integrator) ? ct_resistive_integrator : :explicit,
    ))
    return nothing
end
