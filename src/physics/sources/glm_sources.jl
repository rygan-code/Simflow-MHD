# GLM divergence cleaning: ψ-damping source term
#   ∂ψ/∂t = -(ch/cr)·ψ   (exponential decay)
# Applied via operator splitting after the flux update.

if !@isdefined(GLM_SOURCES_LOADED)
    const GLM_SOURCES_LOADED = true
end

# ── GLM ψ-damping kernel ──
# Applies exponential decay to the GLM cleaning potential ψ = U[9]
# Uses an exact source substep: ψ^{n+1} = ψ^n · exp(-dt · ch / cr).
# The time integrator owns the Strang half-step scheduling.
# where ch = ch_glm_current (auto-computed), cr = cr_glm (user-set)
function glm_source_kernel!(U, Q, dt, ch, cr, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp || j > nyp || k > nzp
        return
    end

    ii, jj, kk = i+NG, j+NG, k+NG

    # Exponential decay for ψ
    # decay_rate = ch / cr (combining parabolic + hyperbolic cleaning)
    decay = exp(-dt * ch / (cr + FT(1.0e-20)))
    @inbounds U[ii, jj, kk, 9] *= decay
    @inbounds Q[ii, jj, kk, 10] = U[ii, jj, kk, 9]

    return
end

# ── ch_glm signal-speed reduction ──
@inline function _glm_signal_speed(ρ, p, u, v, w, Bx, By, Bz)
    valid = isfinite(ρ) && ρ > zero(FT) && isfinite(p) && p > zero(FT) &&
            isfinite(u) && isfinite(v) && isfinite(w) &&
            isfinite(Bx) && isfinite(By) && isfinite(Bz)
    @static if @isdefined(positivity_is_invalid)
        valid = valid && !positivity_is_invalid(ρ, p)
    end
    valid || return FT(NaN)
    sound_squared = @static if @isdefined(mhd_sound_speed_squared)
        mhd_sound_speed_squared(ρ, p, γ)
    elseif @isdefined(isothermal_mhd) && isothermal_mhd
        p / ρ
    else
        γ * p / ρ
    end
    alfven_squared = (Bx*Bx + By*By + Bz*Bz)*INV_MU0_SI/ρ
    cf = sqrt(sound_squared + alfven_squared)
    return cf + sqrt(u*u + v*v + w*w)
end

function glm_max_signal_speed(Q, nxp, nyp, nzp)
    active_i, active_j, active_k = NG+1:NG+nxp, NG+1:NG+nyp, NG+1:NG+nzp
    # Read only physical primitives. In particular, LTS_dt must survive until
    # every RK stage has consumed its local stable time steps.
    fields = map((1,5,2,3,4,7,8,9)) do component
        @view Q[active_i,active_j,active_k,component]
    end
    return FT(mapreduce(_glm_signal_speed,max,fields...))
end
