struct IdealHydro{E<:AbstractRelativisticEOS,S<:AbstractSpacetime}
    eos::E
    spacetime::S
end

IdealHydro(eos::AbstractRelativisticEOS) = IdealHydro(eos, MinkowskiCartesian())

const GammaLawSRHD{T} = IdealHydro{GammaLawEOS{T},MinkowskiCartesian}
const PRIMITIVE_FIELDS = (:rho, :vx, :vy, :vz, :pressure)
const CONSERVATIVE_FIELDS = (:D, :Sx, :Sy, :Sz, :tau)

@inline _velocity(state::SVector{5}) = SVector(state[2], state[3], state[4])
