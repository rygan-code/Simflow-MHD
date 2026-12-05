# Only physical faces may be extended. MPI and interblock halos belong to
# the solver exchange graph, including mixed physical/interface corners.
@inline function moll_mirror_cell(i,n,ng,lo,hi)
    return i<=ng && lo ? 2ng+1-i : i>ng+n && hi ? 2(ng+n)+1-i : i
end
@inline function moll_mirror_face(i,n,ng,lo,hi)
    return i<ng+1 && lo ? 2(ng+1)-i : i>ng+n+1 && hi ? 2(ng+n+1)-i : i
end
function moll_physical_faces(b,rs)
    coords=(b.rx,b.ry,b.rz)
    dims=rs.Block_Nprocs[b.id+1]
    return ntuple(6) do f
        d=(f+1)÷2
        edge=isodd(f) ? coords[d]==0 : coords[d]==dims[d]-1
        edge && get(rs.face_bc,(b.id,f),BC_INTERBLOCK)==BC_ZERO_GRADIENT
    end
end
