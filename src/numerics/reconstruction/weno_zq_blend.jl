# Nonlinear WENO-ZQ blending of reconstruction candidates.

@inline function weno_zq_blend(v0::FT, v1::FT, v2::FT, Is1::FT, Is2::FT, Is3::FT, Is4::FT, ss::FT) where {FT}
    β1 = Is2
    β2 = Is3
    β0 = max(Is1, max(Is2, max(Is3, Is4)))
    
    τ = abs(Is1 - Is4) * ss
    ϵ = FT(1.0e-10)
    
    γ0, γ1, γ2 = FT(0.90), FT(0.05), FT(0.05)
    
    α0 = γ0 * (one(FT) + τ / (ϵ + β0 * ss))^2
    α1 = γ1 * (one(FT) + τ / (ϵ + β1 * ss))^2
    α2 = γ2 * (one(FT) + τ / (ϵ + β2 * ss))^2
    
    invsum = one(FT) / (α0 + α1 + α2)
    ω0 = α0 * invsum
    ω1 = α1 * invsum
    ω2 = α2 * invsum
    
    v0_star = (v0 - γ1*v1 - γ2*v2) / γ0
    
    return ω0 * v0_star + ω1 * v1 + ω2 * v2
end
