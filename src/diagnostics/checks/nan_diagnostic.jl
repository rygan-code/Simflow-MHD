# Reusable nonfinite-state detector and detailed failure report.

# ── Allocation-free NaN check ──
# Diagnostic flag buffers live in StructuredDiagnosticsState and are passed via diag/kwargs.

function _nan_check_kernel!(flag, Q, N::Int64)
    idx = (Int64(blockIdx().x) - Int64(1)) * Int64(blockDim().x) + Int64(threadIdx().x)
    if idx <= N
        @inbounds if !isfinite(Q[idx])
            if gpu_atomic_cas!(flag, 1, Int64(0), Int64(1)) == Int64(0)
                flag[2] = idx
            end
        end
    end
    return
end

function _has_nan(Q; flag_gpu=nothing, flag_cpu=nothing)
    own_gpu = flag_gpu === nothing
    buf_gpu = own_gpu ? gpu_zeros(Int64, 2) : flag_gpu
    buf_cpu = flag_cpu === nothing ? zeros(Int64, 2) : flag_cpu
    try
        fill!(buf_gpu, Int64(0))
        n = Int64(length(Q))
        n > 0 && @gpu_launch threads=256 blocks=cld(n, 256) _nan_check_kernel!(buf_gpu, Q, n)
        gpu_sync()
        copyto!(buf_cpu, buf_gpu)
        return buf_cpu[1] != Int64(0), buf_cpu[2]
    finally
        if own_gpu && isdefined(@__MODULE__, :gpu_unsafe_free!) &&
           ((@isdefined(USE_CUDA) && USE_CUDA) || (@isdefined(USE_ROCM) && USE_ROCM)) &&
           (!isdefined(@__MODULE__, :GPUArray) || buf_gpu isa GPUArray)
            gpu_unsafe_free!(buf_gpu)
        end
    end
end


macro check_nan(array, label, block_id, rank, step, diag=nothing)
    return esc(quote
        if debug_nan
            if debug_sync
                gpu_sync()
            end
            _nan_diag = $diag
            _nan_found, _ = (_nan_diag !== nothing && hasproperty(_nan_diag, :nan_flag_gpu) && _nan_diag.nan_flag_gpu !== nothing) ?
                _has_nan($array; flag_gpu=_nan_diag.nan_flag_gpu, flag_cpu=_nan_diag.nan_flag_cpu) :
                _has_nan($array)
            if _nan_found
                # Download array to CPU to reliably find ALL NaN locations
                _cpu_array = Array($array)
                _nan_indices = findall(value -> !isfinite(value), _cpu_array)
                
                if isempty(_nan_indices)
                    _msg = "Rank $($rank) Block $($block_id) Step $($step): NaN detected in $($label) by GPU, but CPU findall found none (Async race?).\n"
                else
                    _c_idx = _nan_indices[1] # Take the first NaN found
                    _msg = "Rank $($rank) Block $($block_id) Step $($step): Nonfinite value detected in $($label) at index $(_c_idx) (Total nonfinite values: $(length(_nan_indices)))!\n"
                    
                    # Try to retrieve stretch information if block is in scope
                    _b_ptr = nothing
                    if @isdefined(b) && b isa Block
                        _b_ptr = b
                    elseif @isdefined(block) && block isa Block
                        _b_ptr = block
                    end

                    if _b_ptr !== nothing
                        try
                            _l_str = string($label)
                            _i = _c_idx[1]; _j = _c_idx[2]; _k = _c_idx[3]
                            
                            if occursin("Fx", _l_str)
                                _i += NG - 1; _j += NG; _k += NG
                            elseif occursin("Fy", _l_str)
                                _i += NG; _j += NG - 1; _k += NG
                            elseif occursin("Fz", _l_str)
                                _i += NG; _j += NG; _k += NG - 1
                            end
                            
                            _i = clamp(_i, 1, size(_b_ptr.lin_phi_i, 1))
                            _j = clamp(_j, 1, size(_b_ptr.lin_phi_j, 1))
                            _k = clamp(_k, 1, size(_b_ptr.lin_phi_j, 2))
                            
                            _lin_i = Array(_b_ptr.lin_phi_i)[_i]
                            _lin_j = Array(_b_ptr.lin_phi_j)[_j, _k]
                            _lin_k = Array(_b_ptr.lin_phi_k)[_j, _k]
                            
                            _format_region(val) = val > 0.1 ? "Stretched/Interface (lin_ϕ=$(round(val, digits=3)))" : "Smooth (lin_ϕ=$(round(val, digits=3)))"
                            
                            _msg *= "  > X-dir: $(_format_region(_lin_i))\n"
                            _msg *= "  > Y-dir: $(_format_region(_lin_j))\n"
                            _msg *= "  > Z-dir: $(_format_region(_lin_k))\n"
                            
                            # Boundary proximity check (within NG layers of interblock face)
                            _nj_tot = size(_b_ptr.lin_phi_j, 1)
                            _nk_tot = size(_b_ptr.lin_phi_j, 2)
                            _near_j_lo = _j <= NG + 4
                            _near_j_hi = _j >= _nj_tot - NG - 3
                            _near_k_lo = _k <= NG + 4
                            _near_k_hi = _k >= _nk_tot - NG - 3
                            _proximity = String[]
                            if _near_j_lo; push!(_proximity, "η- (j=$(_j))"); end
                            if _near_j_hi; push!(_proximity, "η+ (j=$(_j))"); end
                            if _near_k_lo; push!(_proximity, "ζ- (k=$(_k))"); end
                            if _near_k_hi; push!(_proximity, "ζ+ (k=$(_k))"); end
                            if isempty(_proximity)
                                _msg *= "  > Boundary proximity: interior\n"
                            else
                                _msg *= "  > Boundary proximity: $(join(_proximity, ", "))\n"
                            end
                        catch e
                            _msg *= "  > (Failed to retrieve diagnostics: $e)\n"
                        end
                    end
                end

                if isempty(_nan_indices)
                    if $rank == 0
                        @warn "NaN check: GPU flagged NaN in $($label) but CPU findall found none (Async race?). Continuing simulation."
                    end
                else
                    printstyled(_msg, color=:red)
                    flush(stdout)
                    if isdefined(@__MODULE__, :MPI) && (!isdefined(MPI, :Initialized) || MPI.Initialized())
                        MPI.Abort(MPI.COMM_WORLD, 1)
                    else
                        error(_msg)
                    end
                end
            end
        end
    end)
end