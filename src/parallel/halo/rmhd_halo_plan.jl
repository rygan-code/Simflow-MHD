"""Rank map for one periodic Cartesian block. The supplied map uses communicator-local ranks."""
struct RMHDCartesianPartition
    cells::NTuple{3,Int}
    rank_at::Array{Int,3}
    coordinate_of::Vector{CartesianIndex{3}}
    upper::NTuple{3,Vector{Int}}

    function RMHDCartesianPartition(cells::NTuple{3,Int},rank_at::AbstractArray{<:Integer,3})
        counts=size(rank_at)
        all(d -> 1<=counts[d]<=cells[d],1:3) ||
            throw(ArgumentError("RMHD partition requires nonempty Cartesian subdomains"))
        ranks=Array{Int,3}(rank_at)
        coordinates=Vector{CartesianIndex{3}}(undef,length(ranks))
        used=falses(length(ranks))
        for coordinate in CartesianIndices(ranks)
            r=ranks[coordinate]+1
            1<=r<=length(ranks) && !used[r] || throw(ArgumentError("RMHD rank map must be a zero-based permutation"))
            coordinates[r]=coordinate
            used[r]=true
        end
        upper=ntuple(d -> [last(_nonuniform_extent(i-1,counts[d],cells[d])) for i in 1:counts[d]],3)
        return new(cells,ranks,coordinates,upper)
    end
end

function rmhd_partition_ranges(partition::RMHDCartesianPartition,rank::Int)
    coordinate=partition.coordinate_of[rank+1]
    return ntuple(3) do d
        lo=coordinate[d]==1 ? 1 : partition.upper[d][coordinate[d]-1]+1
        lo:partition.upper[d][coordinate[d]]
    end
end

"""Independent Cartesian blocks with a local rank subdivision inside each block."""
struct RMHDTiledPartition
    cells::NTuple{3,Int}
    blocks::Array{RMHDCartesianPartition,3}
    upper::NTuple{3,Vector{Int}}
    rank_offsets::Vector{Int}
    rank_blocks::Vector{Int}
end

function RMHDTiledPartition(cells::NTuple{3,Int},grid::NTuple{3,Int},layouts)
    all(d -> 1<=grid[d]<=cells[d],1:3) && length(layouts)==prod(grid) ||
        throw(ArgumentError("invalid RMHD block grid or layout count"))
    upper=ntuple(d -> [last(_nonuniform_extent(i-1,grid[d],cells[d])) for i in 1:grid[d]],3)
    blocks=Array{RMHDCartesianPartition,3}(undef,grid)
    offsets=Int[]
    rank_blocks=Int[]
    for (id,index) in enumerate(CartesianIndices(grid))
        dims=_rmhd_block_cells(cells,grid,index)
        layout=layouts[id]
        all(d -> 1<=layout[d]<=dims[d],1:3) || throw(ArgumentError("empty RMHD block subdivision"))
        n=prod(layout)
        blocks[index]=RMHDCartesianPartition(dims,reshape(collect(0:n-1),layout))
        push!(offsets,length(rank_blocks))
        append!(rank_blocks,fill(id,n))
    end
    return RMHDTiledPartition(cells,blocks,upper,offsets,rank_blocks)
end

_rmhd_partition_size(partition::RMHDCartesianPartition)=length(partition.rank_at)
_rmhd_partition_size(partition::RMHDTiledPartition)=length(partition.rank_blocks)

_rmhd_partition_topology(partition::RMHDCartesianPartition) =
    (rank_grid=collect(size(partition.rank_at)),rank_map=vec(copy(partition.rank_at)))
_rmhd_partition_topology(partition::RMHDTiledPartition) =
    (block_grid=collect(size(partition.blocks)),block_rank_grids=[collect(size(tile.rank_at)) for tile in vec(partition.blocks)],
        rank_map=collect(0:_rmhd_partition_size(partition)-1),rank_blocks=copy(partition.rank_blocks))

_rmhd_block_offsets(partition::RMHDTiledPartition,index) =
    ntuple(d -> index[d]==1 ? 0 : partition.upper[d][index[d]-1],3)

function rmhd_partition_ranges(partition::RMHDTiledPartition,rank::Int)
    block=partition.rank_blocks[rank+1]
    offset=_rmhd_block_offsets(partition,CartesianIndices(partition.blocks)[block])
    local_ranges=rmhd_partition_ranges(partition.blocks[block],rank-partition.rank_offsets[block])
    return ntuple(d -> (first(local_ranges[d])+offset[d]):(last(local_ranges[d])+offset[d]),3)
end

function _rmhd_partition_owner(partition::RMHDCartesianPartition,key)
    coordinate=ntuple(d -> searchsortedfirst(partition.upper[d],key[d]),3)
    rank=partition.rank_at[coordinate...]
    lower=ntuple(d -> coordinate[d]==1 ? 1 : partition.upper[d][coordinate[d]-1]+1,3)
    return rank,lower
end

function _rmhd_partition_owner(partition::RMHDTiledPartition,key)
    coordinate=CartesianIndex(ntuple(d -> searchsortedfirst(partition.upper[d],key[d]),3))
    offset=_rmhd_block_offsets(partition,coordinate)
    block=LinearIndices(partition.blocks)[coordinate]
    rank,lower=_rmhd_partition_owner(partition.blocks[block],key .- offset)
    return partition.rank_offsets[block]+rank,lower .+ offset
end

function _rmhd_nearby_ranks(partition::RMHDCartesianPartition,owned,reach,
    periodic::NTuple{3,Bool}=(true,true,true))
    coordinates=ntuple(3) do d
        n=partition.cells[d]
        indices=if periodic[d]
            [mod1(i,n) for i in first(owned[d])-reach:last(owned[d])+reach]
        else
            [i for i in max(1,first(owned[d])-reach):min(n,last(owned[d])+reach)]
        end
        sort!(unique([searchsortedfirst(partition.upper[d],i) for i in indices]))
    end
    return (partition.rank_at[coordinate...] for coordinate in Iterators.product(coordinates...))
end

function _rmhd_nearby_ranks(partition::RMHDTiledPartition,owned,reach,
    periodic::NTuple{3,Bool}=(true,true,true))
    function touches(peer)
        target=rmhd_partition_ranges(partition,peer)
        return all(1:3) do d
            n=partition.cells[d]
            shifts=periodic[d] ? (-n,0,n) : (0,)
            any(shift -> first(owned[d])-reach<=last(target[d])+shift &&
                first(target[d])+shift<=last(owned[d])+reach,shifts)
        end
    end
    return filter(touches,0:_rmhd_partition_size(partition)-1)
end

# Every entry uses positive logical orientation. The global key of an area
# Phi or face flux is its positive-side cell. An edge key uses the positive
# side in both transverse axes. No derived primitive or GLM slot is sent.
const RMHD_HALO_FIELDS = (
    (name=:U,lane=:authority,axis=0,components=5),
    (name=:Phi_x,lane=:authority,axis=1,components=1),
    (name=:Phi_y,lane=:authority,axis=2,components=1),
    (name=:Phi_z,lane=:authority,axis=3,components=1),
    (name=:F_x,lane=:stage_flux,axis=1,components=8),
    (name=:F_y,lane=:stage_flux,axis=2,components=8),
    (name=:F_z,lane=:stage_flux,axis=3,components=8),
    (name=:EMF_x,lane=:edge,axis=1,components=1),
    (name=:EMF_y,lane=:edge,axis=2,components=1),
    (name=:EMF_z,lane=:edge,axis=3,components=1),
)
const _RMHD_HALO_LANES = (:authority,:stage_flux,:edge)

struct RMHDHaloPoint
    field::Int
    source::CartesianIndex{3}
    destination::CartesianIndex{3}
end

struct RMHDHaloBatch
    lane::Symbol
    peer::Int
    points::Vector{RMHDHaloPoint}
    scalar_count::Int
end

struct RMHDHaloPlan{P,C}
    partition::P
    rank::Int
    owned::NTuple{3,UnitRange{Int}}
    ghost::Int
    tangential_halo::Int
    communicator::C
    sends::Vector{RMHDHaloBatch}
    receives::Vector{RMHDHaloBatch}
    local_copies::Vector{RMHDHaloBatch}
end

function _rmhd_halo_storage(field,cells,ghost,halo)
    a=field.axis
    if field.lane===:authority
        shift=(ghost,ghost,ghost)
        return shift,cells .+ 2ghost .+ Int(a!=0)
    elseif field.lane===:stage_flux
        # Only the physical faces are exchanged. Tangential storage is an
        # offset into the ordinary stage flux backing array.
        shift=ntuple(d -> d==a ? 0 : halo,3)
        return shift,ntuple(d -> shift[d]+cells[d]+Int(d==a),3)
    end
    return (0,0,0),ntuple(d -> cells[d]+Int(d!=a),3)
end

function _rmhd_halo_batches(routes)
    return [RMHDHaloBatch(lane,peer,points,sum(p -> RMHD_HALO_FIELDS[p.field].components,points))
        for ((lane,peer),points) in sort!(collect(routes);by=first)]
end

"""Plan direct owner-to-replica transfers, including multi-hop-width corners.

The communicator is retained by identity; no communication occurs while
building the plan. Each lane forms one ordered message per remote peer.
"""
function _rmhd_field_domain_max(field,cells::NTuple{3,Int})
    a=field.axis
    if field.lane===:authority || field.lane===:stage_flux
        return ntuple(d -> cells[d]+Int(d==a),3)
    end
    return ntuple(d -> cells[d]+Int(d!=a),3)
end

function build_rmhd_halo_plan(partition::Union{RMHDCartesianPartition,RMHDTiledPartition},rank::Int,communicator;
    ghost::Int,tangential_halo::Int=1,periodic::NTuple{3,Bool}=(true,true,true))
    0<=rank<_rmhd_partition_size(partition) || throw(ArgumentError("RMHD rank is outside its partition"))
    room=typemax(Int)-maximum(partition.cells)-1
    1<=ghost<=room÷2 && 0<=tangential_halo<=room || throw(ArgumentError("invalid RMHD halo reach"))
    owned=rmhd_partition_ranges(partition,rank)
    route_dict()=Dict{Tuple{Symbol,Int},Vector{RMHDHaloPoint}}()
    sends,receives,local_copies=route_dict(),route_dict(),route_dict()
    for peer in _rmhd_nearby_ranks(partition,owned,ghost+1,periodic)
        target=rmhd_partition_ranges(partition,peer)
        target_cells=map(length,target)
        for (id,field) in enumerate(RMHD_HALO_FIELDS)
            shift,last_index=_rmhd_halo_storage(field,target_cells,ghost,tangential_halo)
            domain_max=_rmhd_field_domain_max(field,partition.cells)
            unique_ranges=ntuple(d -> shift[d]+1:shift[d]+target_cells[d],3)
            first_index=field.lane===:authority ? (1,1,1) : shift .+ 1
            # Six disjoint slabs cover the replica shell, with corners owned
            # by the first outside axis. This never scans the volume interior.
            for axis in 1:3, side in 1:2
                outer=side==1 ? (first_index[axis]:shift[axis]) : (last(unique_ranges[axis])+1:last_index[axis])
                ranges=ntuple(d -> d<axis ? unique_ranges[d] : d==axis ? outer : (first_index[d]:last_index[d]),3)
                for destination in CartesianIndices(ranges)
                    raw_key=ntuple(d -> first(target[d])+destination[d]-shift[d]-1,3)
                    all(d -> periodic[d] || (1<=raw_key[d]<=domain_max[d]),1:3) || continue
                    key=ntuple(d -> periodic[d] ? mod1(raw_key[d],partition.cells[d]) : min(raw_key[d],partition.cells[d]),3)
                    owner,lo=_rmhd_partition_owner(partition,key)
                    (peer==rank || owner==rank) || continue
                    nonperiodic_clamped = any(d -> !periodic[d] && raw_key[d]>partition.cells[d],1:3)
                    (owner==peer && nonperiodic_clamped) && continue
                    source=CartesianIndex(ntuple(d -> (periodic[d] ? key[d] : raw_key[d])-lo[d]+shift[d]+1,3))
                    point=RMHDHaloPoint(id,source,destination)
                    if peer==rank
                        routes=owner==rank ? local_copies : receives
                        push!(get!(() -> RMHDHaloPoint[],routes,(field.lane,owner)),point)
                    else
                        push!(get!(() -> RMHDHaloPoint[],sends,(field.lane,peer)),point)
                    end
                end
            end
        end
    end
    return RMHDHaloPlan(partition,rank,owned,ghost,tangential_halo,communicator,
        _rmhd_halo_batches(sends),_rmhd_halo_batches(receives),_rmhd_halo_batches(local_copies))
end

"""Borrow one lane's message buffers in the existing execution/transport scope."""
function begin_rmhd_halo_transport!(plan::RMHDHaloPlan,lane::Symbol;
    requests,send_buffers,receive_buffers,device_required::Bool=false)
    lane in _RMHD_HALO_LANES || throw(ArgumentError("unknown RMHD halo lane $lane"))
    sends=filter(b -> b.lane===lane,plan.sends)
    receives=filter(b -> b.lane===lane,plan.receives)
    for (buffers,batches) in ((send_buffers,sends),(receive_buffers,receives))
        length(buffers)==length(batches) && all(length(buf)==batch.scalar_count for (buf,batch) in zip(buffers,batches)) ||
            throw(DimensionMismatch("RMHD halo buffer sizes do not match the $lane plan"))
    end
    isempty(sends) && isempty(receives) && return nothing
    scope=current_transport_scope()
    scope===nothing && throw(ArgumentError("remote RMHD halo requires an active transport scope"))
    domain=execution_domain(scope.ledger.owner)
    execution_communicator(domain)===plan.communicator || throw(ArgumentError("RMHD halo communicator mismatch"))
    return begin_transport!(plan.communicator;requests,buffer_refs=(send_buffers...,receive_buffers...),
        receive_required=!isempty(receives),device_required,context=(family=:rmhd_halo,lane,rank=plan.rank))
end
