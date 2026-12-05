function _structured_block_periodic_faces(face_bc, bid)
    face_bc === nothing && return ntuple(_ -> true, 6)
    return ntuple(face -> get(face_bc, (bid, face), BC_INTERBLOCK) == BC_PERIODIC, 6)
end

"""
Mask Cartesian wrap messages by the destination face's boundary condition.
The six-face mask describes the whole block and must agree across its ranks.
"""
function _structured_masked_cart_shift(
    comm_cart, direction, displacement, periodic_faces,
    rank_coords=nothing, rank_dims=nothing,
)
    source, destination = MPI.Cart_shift(comm_cart, direction, displacement)
    all(periodic_faces) && return source, destination
    if rank_coords === nothing || rank_dims === nothing
        rank_dims, _, rank_coords = MPI.Cart_get(comm_cart)
    end
    axis = direction + 1
    low_face = 2axis - 1
    high_face = 2axis
    coordinate = Int(rank_coords[axis])
    dimension = Int(rank_dims[axis])
    if displacement > 0
        coordinate == 0 && !periodic_faces[low_face] && (source = MPI.PROC_NULL)
        coordinate == dimension-1 && !periodic_faces[low_face] && (destination = MPI.PROC_NULL)
    else
        coordinate == dimension-1 && !periodic_faces[high_face] && (source = MPI.PROC_NULL)
        coordinate == 0 && !periodic_faces[high_face] && (destination = MPI.PROC_NULL)
    end
    return source, destination
end

"""
Collectively choose enough one-hop passes to refresh every NG-wide ghost band.
Each pass extends valid data by at least the smallest local cell count.
"""
function _structured_rank_halo_rounds(comm, cell_counts)
    minimum_counts = MPI.Comm_size(comm) == 1 ? collect(cell_counts) :
        MPI.Allreduce(collect(cell_counts), MPI.MIN, comm)
    all(>(0), minimum_counts) || throw(ArgumentError("rank halo exchange requires nonempty subdomains"))
    return ntuple(axis -> cld(NG, minimum_counts[axis]), length(cell_counts))
end
