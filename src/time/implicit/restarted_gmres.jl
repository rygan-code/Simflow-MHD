# Array operations stay on the array's backend. Only the small Hessenberg
# problem and reduction scalars live on the host; no MPI occurs in this solver.
struct GMRESWorkspace{A<:AbstractArray}
    U_base::A
    Q_base::A
    rhs_base::A
    preconditioned_rhs::A
    H::Matrix{Float64}
    cs::Vector{Float64}
    sn::Vector{Float64}
    g::Vector{Float64}
    y::Vector{Float64}
end

function GMRESWorkspace(U, Q, rhs, m::Integer)
    m > 0 || throw(ArgumentError("GMRES dimension must be positive"))
    return GMRESWorkspace(similar(U), similar(Q), similar(rhs), similar(U),
        zeros(m+1,m), zeros(m), zeros(m), zeros(m+1), zeros(m))
end

function restarted_gmres!(x, rhs, basis, matvec!, workspace;
                          m=size(basis,ndims(basis))-1, max_restarts=2,
                          rtol=1e-6, atol=0.0,
                          inner_product=(a,b)->Float64(sum(a .* b)),
                          throw_on_nonfinite::Bool=true)
    m > 0 && m < size(basis,ndims(basis)) || throw(ArgumentError("invalid GMRES dimension"))
    max_restarts >= 0 || throw(ArgumentError("negative GMRES restart count"))
    isfinite(rtol) && rtol >= 0 && isfinite(atol) && atol >= 0 ||
        throw(ArgumentError("invalid GMRES tolerance"))
    T = eltype(x)
    norm_of(v) = sqrt(max(0.0,inner_product(v,v)))
    vector(j) = selectdim(basis,ndims(basis),j)
    H,cs,sn,g,y = workspace.H,workspace.cs,workspace.sn,workspace.g,workspace.y
    fill!(x,zero(T))
    fill!(basis,zero(T))
    rhs_norm = norm_of(rhs)
    threshold = max(Float64(atol),Float64(rtol)*rhs_norm)
    iterations = 0
    restarts = 0
    breakdown = false
    nonfinite_failure() = (
        converged=false,residual_norm=Inf,relative_residual=Inf,
        iterations=iterations,restarts=restarts,breakdown=true,
    )
    if !isfinite(rhs_norm)
        throw_on_nonfinite && error("non-finite GMRES right-hand side")
        return nonfinite_failure()
    end
    residual = rhs_norm
    r = vector(1)
    copyto!(r,rhs)
    rhs_norm <= threshold && return (
        converged=true,residual_norm=residual,relative_residual=0.0,
        iterations=iterations,restarts=restarts,breakdown=false,
    )
    for cycle in 0:max_restarts
        restarts = cycle
        fill!(H,0.0); fill!(g,0.0); fill!(y,0.0)
        beta = norm_of(r)
        inv_beta = beta > 0.0 ? T(inv(beta)) : zero(T)
        if !isfinite(beta)
            throw_on_nonfinite && error("non-finite GMRES residual norm")
            return nonfinite_failure()
        elseif beta <= 0.0 || !isfinite(inv_beta)
            return (
                converged=residual<=threshold,residual_norm=residual,
                relative_residual=residual/rhs_norm,iterations=iterations,
                restarts=restarts,breakdown=true,
            )
        end
        r .*= inv_beta
        g[1] = beta
        count = 0
        for j in 1:m
            w = vector(j+1)
            fill!(w,zero(T))
            matvec!(w,vector(j))
            before = norm_of(w)
            if !isfinite(before)
                throw_on_nonfinite && error("non-finite GMRES operator result")
                return nonfinite_failure()
            end
            # Two-pass modified Gram-Schmidt avoids spurious convergence when
            # nearly dependent Krylov vectors lose orthogonality.
            for pass in 1:2, i in 1:j
                projection = inner_product(w,vector(i))
                if !isfinite(projection)
                    throw_on_nonfinite && error("non-finite GMRES Arnoldi projection")
                    return nonfinite_failure()
                end
                H[i,j] += projection
                w .-= T(projection) .* vector(i)
            end
            next_norm = norm_of(w)
            if !isfinite(next_norm)
                throw_on_nonfinite && error("non-finite GMRES Arnoldi norm")
                return nonfinite_failure()
            end
            H[j+1,j] = next_norm
            inv_next = next_norm > 0.0 ? T(inv(next_norm)) : T(Inf)
            breakdown = next_norm <= 32eps(T)*max(before,floatmin(T)) || !isfinite(inv_next)
            breakdown || (w .*= inv_next)
            for i in 1:j-1
                top = cs[i]*H[i,j]+sn[i]*H[i+1,j]
                H[i+1,j] = -sn[i]*H[i,j]+cs[i]*H[i+1,j]
                H[i,j] = top
            end
            magnitude = hypot(H[j,j],H[j+1,j])
            if !isfinite(magnitude)
                throw_on_nonfinite && error("non-finite GMRES Hessenberg entry")
                return nonfinite_failure()
            elseif magnitude <= floatmin(Float64)
                breakdown = true
                break
            end
            cs[j],sn[j] = H[j,j]/magnitude,H[j+1,j]/magnitude
            H[j,j] = magnitude
            H[j+1,j] = 0.0
            g[j+1] = -sn[j]*g[j]
            g[j] *= cs[j]
            count = j
            iterations += 1
            (abs(g[j+1]) <= threshold || breakdown) && break
        end
        for i in count:-1:1
            y[i] = (g[i]-sum(H[i,j]*y[j] for j in i+1:count; init=0.0))/H[i,i]
        end
        for i in 1:count
            x .+= T(y[i]) .* vector(i)
        end
        # The estimate is only a stopping hint. Recompute b-Ax and keep x for
        # the next cycle; the acceptance norm uses this actual residual.
        fill!(r,zero(T))
        matvec!(r,x)
        r .= rhs .- r
        residual = norm_of(r)
        if !isfinite(residual)
            throw_on_nonfinite && error("non-finite GMRES true residual")
            return nonfinite_failure()
        end
        residual <= threshold && break
        breakdown && break
    end
    return (converged=residual<=threshold,residual_norm=residual,
        relative_residual=residual/rhs_norm,iterations=iterations,
        restarts=restarts,breakdown=breakdown)
end
