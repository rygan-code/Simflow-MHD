# Independent scalar energy carriers use the same topology and tangential
# transforms as U. A singleton variable dimension reuses the established MPI
# packing kernels without copying or reinterpreting the energy representation.
function ct_energy_carrier_arrays(blocks, field::Symbol)
    arrays = Dict{Int,Any}()
    for (bid, block) in blocks
        carrier = getproperty(block,field)
        carrier === nothing && continue
        arrays[bid] = reshape(carrier,size(carrier)...,1)
    end
    return arrays
end

function ct_physical_energy_ghost_kernel!(
    E_pert, internal, Q, background, physical_faces, nxp, nyp, nzp,
    comm_faces=(false, false, false, false, false, false),
)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z
    (i > nxp+2NG || j > nyp+2NG || k > nzp+2NG) && return nothing
    physical = (physical_faces[1] && i <= NG) ||
        (physical_faces[2] && i > nxp+NG) ||
        (physical_faces[3] && j <= NG) ||
        (physical_faces[4] && j > nyp+NG) ||
        (physical_faces[5] && k <= NG) ||
        (physical_faces[6] && k > nzp+NG)
    comm = (comm_faces[1] && i <= NG) ||
        (comm_faces[2] && i > nxp+NG) ||
        (comm_faces[3] && j <= NG) ||
        (comm_faces[4] && j > nyp+NG) ||
        (comm_faces[5] && k <= NG) ||
        (comm_faces[6] && k > nzp+NG)
    (physical && !comm) || return nothing
    # Q already contains the imposed wall/inflow/outflow state. Reconstruct
    # only physical ghosts from that state; MPI/interblock ghosts retain the
    # independent carrier received from their owner, including on restart.
    @inbounds begin
        internal_energy = @static if @isdefined(isothermal_mhd) && isothermal_mhd
            zero(FT)
        else
            Q[i,j,k,5] / (γ-one(FT))
        end
        if internal !== nothing
            internal[i,j,k] = ct_carrier_from_internal(
                internal_energy, Q[i,j,k,1], γ)
        end
        if E_pert !== nothing
            kinetic = FT(0.5)*Q[i,j,k,1]*
                (Q[i,j,k,2]^2 + Q[i,j,k,3]^2 + Q[i,j,k,4]^2)
            bx, by, bz = Q[i,j,k,QBX], Q[i,j,k,QBY], Q[i,j,k,QBZ]
            b0x, b0y, b0z = background[i,j,k,1], background[i,j,k,2], background[i,j,k,3]
            magnetic_difference = FT(0.5)*INV_MU0_SI*(
                (bx-b0x)*(bx+b0x) + (by-b0y)*(by+b0y) + (bz-b0z)*(bz+b0z))
            E_pert[i,j,k] = internal_energy + kinetic + magnetic_difference
        end
    end
    return nothing
end

function fill_ct_physical_energy_ghosts!(
    block, physical_faces,
    comm_faces=ntuple(_ -> false, Val(6)),
)
    (block.E_pert === nothing && block.rho_e_aux === nothing) && return nothing
    any(physical_faces) || return nothing
    nb = (cld(block.Nx+2NG,nthreads[1]),cld(block.Ny+2NG,nthreads[2]),
        cld(block.Nz+2NG,nthreads[3]))
    @gpu_launch threads=nthreads blocks=nb ct_physical_energy_ghost_kernel!(
        block.E_pert,block.rho_e_aux,block.Q,block.B0_cell,physical_faces,
        block.Nx,block.Ny,block.Nz,comm_faces)
    return nothing
end
