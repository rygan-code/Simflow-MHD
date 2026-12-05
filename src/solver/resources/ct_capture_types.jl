# Typed electromagnetic capture buffers. Storage is allocated on the host and
# Adapt preserves its backend when kernel arguments are converted to device views.
import Adapt

abstract type AbstractCTCapture end
struct CTDisabledCapture <: AbstractCTCapture end
struct CTFluxParts{A,C,D}
    total::A
    central::C
    dissipative::D
end
struct CTBasicCapture{P} <: AbstractCTCapture
    final::P
end
struct CTFullCapture{P} <: AbstractCTCapture
    final::P
    before::P
    after::P
end
Adapt.@adapt_structure CTFluxParts
Adapt.@adapt_structure CTBasicCapture
Adapt.@adapt_structure CTFullCapture

CTBasicCapture(total::AbstractArray) = CTBasicCapture(CTFluxParts(total, nothing, nothing))
ct_full_capture(allocate) = CTFullCapture(
    CTFluxParts(allocate(), allocate(), allocate()),
    CTFluxParts(allocate(), allocate(), allocate()),
    CTFluxParts(allocate(), allocate(), allocate()))
@inline ct_capture_final(c::Union{CTBasicCapture,CTFullCapture}) = c.final
@inline ct_capture_before(c::CTFullCapture) = c.before
@inline ct_capture_after(c::CTFullCapture) = c.after
@inline ct_capture_total(p::CTFluxParts) = p.total
@inline ct_capture_central(p::CTFluxParts) = p.central
@inline ct_capture_dissipative(p::CTFluxParts) = p.dissipative
@inline ct_capture_total(c::AbstractCTCapture) = ct_capture_total(ct_capture_final(c))
@inline ct_capture_central(c::AbstractCTCapture) = ct_capture_central(ct_capture_final(c))
@inline ct_capture_dissipative(c::AbstractCTCapture) = ct_capture_dissipative(ct_capture_final(c))
@inline ct_capture_total(::CTDisabledCapture) = nothing
@inline ct_capture_central(::CTDisabledCapture) = nothing
@inline ct_capture_dissipative(::CTDisabledCapture) = nothing
@inline _ct_em_capture_total(c::AbstractCTCapture) = ct_capture_total(c)
@inline _ct_em_capture_central(c::AbstractCTCapture) = ct_capture_central(c)
@inline _ct_em_capture_diss(c::AbstractCTCapture) = ct_capture_dissipative(c)
@inline _ct_em_capture_final(c::AbstractCTCapture) = ct_capture_final(c)
@inline _ct_em_capture_before(c::CTFullCapture) = ct_capture_before(c)
@inline _ct_em_capture_after(c::CTFullCapture) = ct_capture_after(c)
@inline ct_capture_arrays(p::CTFluxParts) = (p.total,p.central,p.dissipative)
@inline ct_capture_arrays(c::CTBasicCapture) = c.final.central === nothing ? (c.final.total,) : ct_capture_arrays(c.final)
@inline ct_capture_arrays(c::CTFullCapture) = (ct_capture_arrays(c.final)...,ct_capture_arrays(c.before)...,ct_capture_arrays(c.after)...)
@inline ct_capture_arrays(::CTDisabledCapture) = ()


@inline ct_capture_total(::Nothing) = nothing
