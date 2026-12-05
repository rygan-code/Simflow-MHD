function _implicit_glm_speed(ch_glm::Real=zero(FT))
    return (equation_type == :MHD && !ct_mode) ? FT(ch_glm) : zero(FT)
end

function _implicit_glm_rate(ch_glm::Real=zero(FT))
    speed = _implicit_glm_speed(ch_glm)
    speed > zero(FT) || return zero(FT)
    isdefined(@__MODULE__, :cr_glm) || return zero(FT)
    cr = FT(cr_glm)
    (isfinite(cr) && cr > zero(FT)) ||
        throw(ArgumentError("cr_glm must be finite and positive when GLM damping is active, got $cr_glm"))
    return speed / cr
end

function implicit_glm_source_kernel!(source, primitive, rate, nxp, nyp, nzp)
    cell_i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    cell_j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    cell_k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (cell_i > nxp || cell_j > nyp || cell_k > nzp) && return
    @inbounds source[cell_i,cell_j,cell_k,9] -=
        rate * primitive[cell_i+NG,cell_j+NG,cell_k+NG,10]
    return nothing
end

function implicit_relaxation_source_kernel!(source, state, target, strength, nxp, nyp, nzp)
    cell_i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    cell_j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    cell_k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (cell_i > nxp || cell_j > nyp || cell_k > nzp) && return
    global_i, global_j, global_k = cell_i+NG, cell_j+NG, cell_k+NG
    @inbounds rate = strength[global_i,global_j,global_k]
    for component in 1:Ncons
        @inbounds source[cell_i,cell_j,cell_k,component] += rate * (
            target[global_i,global_j,global_k,component] - state[global_i,global_j,global_k,component])
    end
    return nothing
end

function _implicit_relaxation_fields(block)
    sponge = isdefined(@__MODULE__, :_outlet_sponge_active) && _outlet_sponge_active ?
        block.sponge_sigma : nothing
    fringe = isdefined(@__MODULE__, :_fringe_active) && _fringe_active ?
        block.fringe_lambda : nothing
    return sponge, fringe
end

function apply_implicit_relaxation_sources!(block, source, launch_threads, launch_blocks;
                                            ch_glm::Real=zero(FT))
    rate = _implicit_glm_rate(ch_glm)
    if rate > zero(FT)
        @gpu_launch threads=launch_threads blocks=launch_blocks implicit_glm_source_kernel!(
            source, block.Q, rate, block.Nx, block.Ny, block.Nz)
    end
    sponge, fringe = _implicit_relaxation_fields(block)
    if sponge !== nothing
        @gpu_launch threads=launch_threads blocks=launch_blocks implicit_relaxation_source_kernel!(
            source, block.U, block.sponge_U_target, sponge, block.Nx, block.Ny, block.Nz)
    end
    if fringe !== nothing
        @gpu_launch threads=launch_threads blocks=launch_blocks implicit_relaxation_source_kernel!(
            source, block.U, block.U_target_fringe, fringe, block.Nx, block.Ny, block.Nz)
    end
    return nothing
end

@inline function _implicit_component_d_inv(d_inv::FT, vol_inv::FT, glm_rate::FT, n::Int32)
    if n == Int32(9) && glm_rate > zero(FT)
        return d_inv / (one(FT) + d_inv * (glm_rate / (vol_inv + FT(1.0e-30))))
    end
    return d_inv
end

function implicit_source_diagonal_kernel!(inverse_diagonal, inverse_volume, sponge, fringe,
                                         nxp, nyp, nzp)
    cell_i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    cell_j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    cell_k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (cell_i > nxp || cell_j > nyp || cell_k > nzp) && return
    global_i, global_j, global_k = cell_i+NG, cell_j+NG, cell_k+NG
    rate = zero(FT)
    @inbounds begin
        sponge === nothing || (rate += sponge[global_i,global_j,global_k])
        fringe === nothing || (rate += fringe[global_i,global_j,global_k])
        if rate != zero(FT)
            diagonal = inv(inverse_diagonal[global_i,global_j,global_k]) +
                rate / inverse_volume[global_i,global_j,global_k]
            inverse_diagonal[global_i,global_j,global_k] = inv(diagonal)
        end
    end
    return nothing
end

function apply_implicit_source_diagonal!(block, launch_blocks)
    sponge, fringe = _implicit_relaxation_fields(block)
    sponge === nothing && fringe === nothing && return nothing
    @gpu_launch threads=nthreads blocks=launch_blocks implicit_source_diagonal_kernel!(
        block.D_inv, block.Vol, sponge, fringe, block.Nx, block.Ny, block.Nz)
    return nothing
end
