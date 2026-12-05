_rmhd_padded_cells(cells,ghost) = cells .+ 2ghost
_rmhd_padded_faces(cells,ghost) = _rmhd_padded_cells(cells,ghost) .+ 1
_rmhd_flux_backing(cells,axis,halo) = ntuple(d -> cells[d]+(d==axis ? 1 : 2halo),3)
_rmhd_edge_backing(cells) = cells .+ 1

"""Local structured RMHD layout. The active physical dimension specializes device kernels."""
struct RMHDDeviceLayout{D}
    cells::NTuple{3,Int32}
    ghost::Int32
    tangential_halo::Int32

    function RMHDDeviceLayout(::Val{D},cells::NTuple{3,Int};ghost::Integer,tangential_halo::Integer) where {D}
        D in (1,2,3) || throw(ArgumentError("RMHD device dimension must be 1, 2 or 3"))
        2<=ghost<=typemax(Int32)÷2 && 1<=tangential_halo<=typemax(Int32)÷2 ||
            throw(ArgumentError("invalid RMHD device halo widths"))
        limit=Int(typemax(Int32))-max(2Int(ghost)+1,2Int(tangential_halo))
        all(n -> 1<=n<=limit,cells) && all(==(1),cells[D+1:end]) ||
            throw(ArgumentError("invalid RMHD device cell extents"))
        return new{D}(Int32.(cells),Int32(ghost),Int32(tangential_halo))
    end
end
