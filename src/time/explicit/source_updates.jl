# Apply source rates with local time steps and track CT energy increments.

@inline function accumulate_ct_source_energy!(
    energy_increment, internal_increment, Q, dt, source, ii, jj, kk,
)
    @inbounds begin
        energy_increment === nothing ||
            (energy_increment[ii,jj,kk] += dt * source[5])
        if internal_increment !== nothing
            u, v, w = Q[ii,jj,kk,2], Q[ii,jj,kk,3], Q[ii,jj,kk,4]
            # Transform the conservative source to the thermal equation at the
            # same RK evaluation state. Pure mechanical work is not heating.
            thermal_source = source[5] -
                (u*source[2] + v*source[3] + w*source[4]) +
                FT(0.5)*(u*u + v*v + w*w)*source[1]
            @static if @isdefined(CT_DUAL_ENERGY_CARRIER_ENTROPY) &&
                       CT_DUAL_ENERGY_CARRIER_ENTROPY
                rho = Q[ii,jj,kk,1]
                p = Q[ii,jj,kk,5]
                if isfinite(rho) && rho > zero(FT) && isfinite(p) &&
                   isfinite(thermal_source) && isfinite(source[1])
                    gamma_m1 = FT(γ) - one(FT)
                    carrier_source = (thermal_source - (p / rho) * source[1]) *
                        gamma_m1 * rho^(-gamma_m1)
                    internal_increment[ii,jj,kk] += dt * carrier_source
                else
                    internal_increment[ii,jj,kk] = FT(NaN)
                end
            else
                internal_increment[ii,jj,kk] += dt * thermal_source
            end
        end
    end
    return nothing
end

# Source producers and divergence share the same local pseudo-time step.
@inline source_cell_dt(dt::Number, i, j, k) = dt
@inline source_cell_dt(dt, i, j, k) = @inbounds dt[i,j,k]

function add_source_kernel!(U, dU_forced, dt, Vol, nxp, nyp, nzp,
    energy_increment=nothing, internal_increment=nothing, source_Q=nothing)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    if i > nxp || j > nyp || k > nzp
        return
    end
    
    # Range is 1:nxp in local indices
    # Pad to Global-in-rank (NG+1)
    ii, jj, kk = i+NG, j+NG, k+NG
    
    # Apply source term: U += S * dt
    fact = source_cell_dt(dt,ii,jj,kk)
    if energy_increment !== nothing || internal_increment !== nothing
        @inbounds source = ntuple(n -> dU_forced[i,j,k,n], Val(5))
        accumulate_ct_source_energy!(energy_increment, internal_increment,
            source_Q, fact, source, ii, jj, kk)
    end
    for n = 1:Ncell_cons
        @inbounds U[ii, jj, kk, n] += dU_forced[i, j, k, n] * fact
    end
    return
end
