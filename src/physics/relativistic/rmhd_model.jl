struct IdealMagnetofluid{E<:AbstractRelativisticEOS,S<:AbstractSpacetime}
    eos::E
    spacetime::S
end

IdealMagnetofluid(eos::AbstractRelativisticEOS) = IdealMagnetofluid(eos,MinkowskiCartesian())

const GammaLawRMHD{T} = IdealMagnetofluid{GammaLawEOS{T},MinkowskiCartesian}
const RMHD_PRIMITIVE_FIELDS = (:rho,:vx,:vy,:vz,:pressure,:Bx,:By,:Bz)
const RMHD_CONSERVATIVE_FIELDS = (:D,:Sx,:Sy,:Sz,:tau,:Bx,:By,:Bz)

@inline _hydro_part(state::SVector{8,T}) where {T} = SVector{5,T}(state[1],state[2],state[3],state[4],state[5])
@inline _magnetic_part(state::SVector{8,T}) where {T} = SVector{3,T}(state[6],state[7],state[8])
@inline _hydro_model(model::GammaLawRMHD) = IdealHydro(model.eos,model.spacetime)
