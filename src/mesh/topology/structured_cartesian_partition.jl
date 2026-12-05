# Global cell extent owned by a zero-based Cartesian coordinate. Remainders
# belong to the first ranks, as in structured face exchange.
@inline function _nonuniform_extent(r,nprocs,nglobal)
    base = nglobal ÷ nprocs
    remainder = nglobal % nprocs
    lo = min(r,remainder)*(base+1)+max(0,r-remainder)*base+1
    return lo,lo+(r<remainder ? base : base-1)
end
