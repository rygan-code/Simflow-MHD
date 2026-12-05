# === Structured implicit residual, linear correction and candidate update ===
# Borrow Block's existing buffers. These operations retain the original write
# windows; a linear correction is neither a physical commit nor a rollback.

"""Borrow the correction, interior RHS and inverse diagonal without copying."""
@inline implicit_linear_workspace(block; ch_glm=nothing) = ch_glm === nothing ?
    (increment=block.ΔU, rhs=block.dU_rhs, inverse_diagonal=block.D_inv) :
    (increment=block.ΔU, rhs=block.dU_rhs, inverse_diagonal=block.D_inv, ch_glm=ch_glm)

"""Evaluate the nonlinear residual before deciding whether to solve/update."""
function compute_bdf2_nonlinear_residual!(block, candidate, history, dt_val,
        coefficients, residual_reference, nb_real, residual_fn;
        throw_on_nonfinite::Bool=true)
    residual_fn()

    # Spatial RHS capture and Krylov availability have separate original guards.
    use_gmres = isdefined(@__MODULE__, :implicit_solver) ? (implicit_solver == :gmres) : false
    if use_gmres && block.R_base !== nothing
        copyto!(block.R_base, block.dU_rhs)
    end

    nxp = block.Nx; nyp = block.Ny; nzp = block.Nz
    @gpu_launch threads=nthreads blocks=nb_real add_bdf2_source!(
        block.dU_rhs, candidate.conserved, history.step_base, history.previous,
        block.Vol, dt_val, nxp, nyp, nzp, coefficients)
    measure = throw_on_nonfinite ?
        bdf2_residual_measure(block, dt_val, residual_reference;
            step_base=history.step_base) :
        bdf2_residual_measure(block, dt_val, residual_reference;
            step_base=history.step_base, throw_on_nonfinite=false)
    return (; measure, use_gmres)
end

"""
Clear and solve the original linear correction. Ordinary implicit uses the
default use_gmres=false; only BDF supplies the existing Krylov selection.
Unused Krylov fields are not borrowed by Jacobi/LU-only callers.
"""
function solve_implicit_linear_correction!(block, workspace, nb_real;
        use_gmres=false, physical_dt=nothing, temporal_coefficient=nothing,
        residual_fn=nothing, throw_on_nonfinite::Bool=true)
    fill!(workspace.increment, zero(FT))
    ch_glm_val = hasproperty(workspace, :ch_glm) ? workspace.ch_glm : nothing
    linear_result = nothing
    if use_gmres && block.V_krylov !== nothing
        _gm = isdefined(@__MODULE__, :gmres_m) ? gmres_m : 10
        _gr = isdefined(@__MODULE__, :gmres_max_restarts) ? gmres_max_restarts : 2
        _gtol = Float64(isdefined(@__MODULE__, :gmres_tol) ? gmres_tol : 1e-3)
        linear_result = if ch_glm_val === nothing
            throw_on_nonfinite ?
                gmres_solve!(block, physical_dt, temporal_coefficient, _gm, _gr,
                    _gtol, block.V_krylov, block.R_base, residual_fn) :
                gmres_solve!(block, physical_dt, temporal_coefficient, _gm, _gr,
                    _gtol, block.V_krylov, block.R_base, residual_fn;
                    throw_on_nonfinite=false)
        else
            throw_on_nonfinite ?
                gmres_solve!(block, physical_dt, temporal_coefficient, _gm, _gr,
                    _gtol, block.V_krylov, block.R_base, residual_fn; ch_glm=ch_glm_val) :
                gmres_solve!(block, physical_dt, temporal_coefficient, _gm, _gr,
                    _gtol, block.V_krylov, block.R_base, residual_fn;
                    throw_on_nonfinite=false, ch_glm=ch_glm_val)
        end
    else
        if ch_glm_val === nothing
            lusgs_sweeps!(block; sweeps=implicit_lusgs_sweeps)
        else
            lusgs_sweeps!(block; sweeps=implicit_lusgs_sweeps, ch_glm=ch_glm_val)
        end
    end
    return linear_result
end

"""Apply the original U/Q kernel to the same inner candidate and correction."""
function apply_inner_update!(candidate, workspace, dimensions, threads_light, nb_light;
        repair_count=nothing)
    nxp, nyp, nzp = dimensions
    @gpu_launch threads=threads_light blocks=nb_light implicit_update!(
        candidate.conserved, candidate.primitive, workspace.increment, nxp, nyp, nzp,
        repair_count)
end
