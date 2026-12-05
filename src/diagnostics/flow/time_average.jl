# Accumulate ordinary and Favre time averages.

function accumulate_avg_kernel!(Q_avg, Q, U, count::Int32, n_prim::Int, nxp::Int, nyp::Int, nzp::Int, NG_val::Int, do_favre::Bool)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp+2*NG_val || j > nyp+2*NG_val || k > nzp+2*NG_val || i < 1 || j < 1 || k < 1
        return
    end

    T = eltype(Q_avg)
    inv_c = one(T) / T(count)
    weight_old = T(count - 1) * inv_c

    for n = 1:n_prim
        @inbounds val = Q[i, j, k, n]
        
        if do_favre
            if n == 2 || n == 3 || n == 4
                @inbounds val = Q[i, j, k, 1] * val
            end
        end

        @inbounds Q_avg[i, j, k, n] = Q_avg[i, j, k, n] * weight_old + val * inv_c
    end
    return
end
