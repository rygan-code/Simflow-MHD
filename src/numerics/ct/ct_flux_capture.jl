if !@isdefined(AbstractCTCapture)
    include(joinpath(@__DIR__, "..", "..", "solver", "resources", "ct_capture_types.jl"))
end

@inline _ct_capture_store!(::Nothing,i,j,k,value) = nothing
@inline _ct_capture_store!(a::AbstractArray,i,j,k,value) = (@inbounds a[i,j,k] = value; nothing)
@inline function _ct_capture_parts_write!(p::CTFluxParts,i,j,k,total,central,dissipative)
    _ct_capture_store!(p.total,i,j,k,total)
    _ct_capture_store!(p.central,i,j,k,central)
    _ct_capture_store!(p.dissipative,i,j,k,dissipative)
    return nothing
end
@inline _ct_em_capture_write!(c::Union{CTBasicCapture,CTFullCapture},i,j,k,t,x,d) = _ct_capture_parts_write!(c.final,i,j,k,t,x,d)
@inline _ct_em_capture_write!(::CTDisabledCapture,i,j,k,t,x,d) = nothing
@inline _ct_em_capture_write_before!(c::CTFullCapture,i,j,k,t,x,d) = _ct_capture_parts_write!(c.before,i,j,k,t,x,d)
@inline _ct_em_capture_write_after!(c::CTFullCapture,i,j,k,t,x,d) = _ct_capture_parts_write!(c.after,i,j,k,t,x,d)
@inline _ct_em_capture_write_before!(::Union{CTDisabledCapture,CTBasicCapture},i,j,k,t,x,d) = nothing
@inline _ct_em_capture_write_after!(::Union{CTDisabledCapture,CTBasicCapture},i,j,k,t,x,d) = nothing
@inline function _ct_em_producer_capture_write!(c::AbstractCTCapture,i,j,k,t,x,d)
    _ct_em_capture_write!(c,i,j,k,t,x,d)
    _ct_em_capture_write_before!(c,i,j,k,t,x,d)
    _ct_em_capture_write_after!(c,i,j,k,t,x,d)
    return nothing
end
@inline _ct_capture_scale_part!(::Nothing,i,j,k,scale) = nothing
@inline _ct_capture_scale_part!(a::AbstractArray,i,j,k,scale) = (@inbounds a[i,j,k] *= scale; nothing)
@inline function _ct_em_capture_scale!(c::Union{CTBasicCapture,CTFullCapture},i,j,k,scale)
    p = c.final
    _ct_capture_scale_part!(p.total,i,j,k,scale)
    _ct_capture_scale_part!(p.central,i,j,k,scale)
    _ct_capture_scale_part!(p.dissipative,i,j,k,scale)
    return nothing
end
@inline _ct_em_capture_scale!(::CTDisabledCapture,i,j,k,scale) = nothing

if @isdefined(MHDFluxResult)
if !@isdefined(CT_PRODUCER_FLUX_PARTS_LOADED)
    include(joinpath(@__DIR__, "ct_flux_parts.jl"))
end

@inline function _ct_producer_flux_capture_write!(capture::NTuple{4}, i, j, k,
                                        result::MHDFluxResult{T,9}, area) where {T}
    total, hydro, em_central, em_diss = _ct_producer_flux_flux_parts(result)
    @inbounds for n in 1:9
        capture[1][i,j,k,n] = total[n] * area
        capture[2][i,j,k,n] = hydro[n] * area
        capture[3][i,j,k,n] = em_central[n] * area
        capture[4][i,j,k,n] = em_diss[n] * area
    end
    return nothing
end
else
@inline _ct_producer_flux_flux_parts(result) = throw(ArgumentError(
    "PRODUCER_FLUX capture requires the MHD flux contract",
))
@inline _ct_producer_flux_capture_write!(capture, i, j, k, result, area) = throw(ArgumentError(
    "PRODUCER_FLUX capture requires the MHD flux contract",
))
end

@inline function _ct_producer_flux_capture_scale!(capture::NTuple{4}, i, j, k, scale)
    @inbounds for part in 1:4, n in 1:9
        capture[part][i,j,k,n] *= scale
    end
    return nothing
end
