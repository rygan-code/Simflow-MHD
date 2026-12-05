function rmhd_periodic_stage_ghosts!(state,geometry,stage,time,phase)
    phase in (:faces,:primitive) || throw(ArgumentError("invalid RMHD boundary synchronization phase"))
    dimensions=geometry.dimensions
    buffer=phase==:faces ? state.U : state.primitive
    for index in CartesianIndices(size(buffer)[1:3])
        all(axis -> NG<index[axis]<=NG+dimensions[axis],1:3) && continue
        source=CartesianIndex(ntuple(axis -> NG+mod1(index[axis]-NG,dimensions[axis]),3))
        for component in axes(buffer,4)
            buffer[index,component]=buffer[source,component]
        end
    end
    if phase==:faces
        for axis in 1:3, index in CartesianIndices(state.faces[axis])
            extent=_rmhd_stage_face_dimensions(dimensions,axis)
            all(direction -> NG<index[direction]<=NG+extent[direction],1:3) && continue
            source=CartesianIndex(ntuple(direction -> NG+mod1(index[direction]-NG,dimensions[direction]),3))
            state.faces[axis][index]=state.faces[axis][source]
        end
    end
    return nothing
end

function rmhd_cartesian_periodic_stage_ghosts!(state,geometry,stage,time,phase)
    if phase === :faces
        for axis in 1:3
            faces = state.faces[axis]
            # The low-side face owns the periodic seam. CT updates the two
            # physical copies identically. Reject a disagreement before recovery.
            low = ntuple(d -> d == axis ? (NG+1:NG+1) : (NG+1:NG+geometry.dimensions[d]),3)
            high = Base.setindex(low,low[axis] .+ geometry.dimensions[axis],axis)
            isequal(view(faces,low...),view(faces,high...)) ||
                throw(ArgumentError("RMHD Cartesian periodic face mismatch at stage $stage, axis $axis"))
        end
    end
    return rmhd_periodic_stage_ghosts!(state,geometry,stage,time,phase)
end

rmhd_planar_periodic_stage_ghosts!(state,geometry,stage,time,phase) =
    rmhd_cartesian_periodic_stage_ghosts!(state,geometry,stage,time,phase)

const RMHD_BC_PERIODIC = Int32(0)
const RMHD_BC_OUTFLOW = Int32(1)
const RMHD_BC_REFLECTING = Int32(2)
const RMHD_BC_CONDUCTING_WALL = Int32(3)
const RMHD_BC_INFLOW = Int32(4)

function _rmhd_bc_code(boundary::Symbol)
    boundary === :periodic && return RMHD_BC_PERIODIC
    boundary === :outflow && return RMHD_BC_OUTFLOW
    boundary === :reflecting && return RMHD_BC_REFLECTING
    boundary === :conducting_wall && return RMHD_BC_CONDUCTING_WALL
    boundary === :inflow && return RMHD_BC_INFLOW
    throw(ArgumentError("unsupported RMHD boundary condition :$boundary"))
end

struct RMHDBoundarySpec{T<:AbstractFloat}
    kinds::NTuple{6,Int32}
    periodic::NTuple{3,Bool}
    apply_lo::NTuple{3,Bool}
    apply_hi::NTuple{3,Bool}
    inflow::NTuple{6,SVector{8,T}}
    active_dimension::Int
end

rmhd_periodic_default_boundary(::Type{T},active_dimension::Int) where {T<:AbstractFloat} =
    RMHDBoundarySpec{T}(ntuple(_ -> RMHD_BC_PERIODIC,6),(true,true,true),(false,false,false),
        (false,false,false),ntuple(_ -> zero(SVector{8,T}),6),active_dimension)

function rmhd_boundary_spec(config,::Type{T};owned=nothing) where {T<:AbstractFloat}
    dim=Simflow._rmhd_dimension(config)
    kinds=map(_rmhd_bc_code,config.mesh.boundaries)
    global_periodic=ntuple(d -> d>dim ? true : config.structured.periodic[d],3)
    cells=config.mesh.cells
    apply_lo=ntuple(d -> !global_periodic[d] && (owned===nothing || first(owned[d])==1),3)
    apply_hi=ntuple(d -> !global_periodic[d] && (owned===nothing || last(owned[d])==cells[d]),3)
    parameters=Simflow.rmhd_case_parameter_values(config)
    inflow=ntuple(6) do face
        if face<=2*dim && config.mesh.boundaries[face]===:inflow
            key=Symbol(:rmhd_inflow_,Simflow._RMHD_BOUNDARY_FACE_NAMES[face])
            raw=haskey(parameters,key) ? parameters[key] : parameters[:rmhd_inflow_state]
            SVector{8,T}(ntuple(c -> T(raw[c]),8))
        else
            zero(SVector{8,T})
        end
    end
    return RMHDBoundarySpec{T}(kinds,global_periodic,apply_lo,apply_hi,inflow,dim)
end

function _rmhd_boundary_recovery_bounds(dimensions::NTuple{3,Int},ghost::Int,bc::RMHDBoundarySpec;
    include_ghosts::Bool=false)
    if !include_ghosts
        lower=ntuple(_ -> ghost+1,3)
        return lower,dimensions
    end
    lower=ntuple(d -> bc.apply_lo[d] ? ghost+1 : 1,3)
    upper=ntuple(d -> bc.apply_hi[d] ? ghost+dimensions[d] : dimensions[d]+2*ghost,3)
    return lower,upper .- lower .+ 1
end

function _rmhd_boundary_recovery_cells(geometry,bc::RMHDBoundarySpec)
    dims=geometry.dimensions
    return CartesianIndices(ntuple(d -> (bc.apply_lo[d] ? 1 : 1-NG):(bc.apply_hi[d] ? dims[d] : dims[d]+NG),3))
end

@inline function _rmhd_transverse_range(dims::NTuple{3,Int},axis::Int,d::Int,active::Int,bc::RMHDBoundarySpec,
    has_halo_exchange::Bool,extra::Int)
    d < axis && return 1:(dims[d]+2*NG+extra)
    d > active && return (NG+1):(NG+1+extra)
    lo = (has_halo_exchange && !bc.apply_lo[d]) ? 1 : (NG+1)
    hi = (has_halo_exchange && !bc.apply_hi[d]) ? (dims[d]+2*NG+extra) : (NG+dims[d]+extra)
    return lo:hi
end

function _rmhd_apply_axis_periodic_faces!(state,dims,axis,active,bc,stage,check_periodic,has_halo_exchange)
    has_halo_exchange && return nothing
    n=dims[axis]
    cell_ranges=ntuple(d -> d==axis ? (1:(n+2*NG)) : _rmhd_transverse_range(dims,axis,d,active,bc,false,0),3)
    for idx in CartesianIndices(cell_ranges)
        (NG<idx[axis]<=NG+n) && continue
        src=CartesianIndex(Base.setindex(Tuple(idx),NG+mod1(idx[axis]-NG,n),axis))
        for c in 1:5
            state.U[idx,c]=state.U[src,c]
        end
    end
    for f_axis in 1:3
        faces=state.faces[f_axis]
        f_extent=_rmhd_stage_face_dimensions(dims,f_axis)
        if f_axis==axis && check_periodic
            lo_r=ntuple(d -> d==axis ? ((NG+1):(NG+1)) : _rmhd_transverse_range(dims,axis,d,active,bc,false,Int(d==f_axis)),3)
            hi_r=Base.setindex(lo_r,(NG+n+1):(NG+n+1),axis)
            isequal(view(faces,lo_r...),view(faces,hi_r...)) ||
                throw(ArgumentError("RMHD Cartesian periodic face mismatch at stage $stage, axis $axis"))
        end
        ranges=ntuple(d -> d==axis ? (1:size(faces,axis)) :
            _rmhd_transverse_range(dims,axis,d,active,bc,false,1),3)
        inner_hi = f_axis==axis ? NG+f_extent[axis] : NG+dims[axis]
        for idx in CartesianIndices(ranges)
            (NG<idx[axis]<=inner_hi) && continue
            src=CartesianIndex(Base.setindex(Tuple(idx),NG+mod1(idx[axis]-NG,n),axis))
            faces[idx]=faces[src]
        end
    end
    return nothing
end

function _rmhd_apply_axis_physical_faces!(state,geometry,dims,axis,side,kind,q_in::SVector{8,T},active,bc,has_halo_exchange) where {T}
    n=dims[axis]
    # Normal face flux Phi[axis]
    norm_faces=state.faces[axis]
    wall = side==1 ? (NG+1) : (NG+n+1)
    ghost_fn = side==1 ? (1:NG) : ((wall+1):size(norm_faces,axis))
    norm_ranges=ntuple(d -> d==axis ? ghost_fn : _rmhd_transverse_range(dims,axis,d,active,bc,has_halo_exchange,1),3)
    for idx in CartesianIndices(norm_ranges)
        if kind==RMHD_BC_INFLOW
            metric_idx=CartesianIndex(ntuple(d -> clamp(idx[d],1,size(geometry.metrics[4*(axis-1)+1],d)),3))
            area=geometry.metrics[4*(axis-1)+1][metric_idx]
            norm_faces[idx]=area*q_in[5+axis]
        elseif kind==RMHD_BC_OUTFLOW
            src=CartesianIndex(Base.setindex(Tuple(idx),wall,axis))
            norm_faces[idx]=norm_faces[src]
        else
            k=abs(wall-idx[axis])
            src_i=clamp(side==1 ? (wall+k) : (wall-k),1,size(norm_faces,axis))
            src=CartesianIndex(Base.setindex(Tuple(idx),src_i,axis))
            norm_faces[idx]=T(2)*norm_faces[CartesianIndex(Base.setindex(Tuple(idx),wall,axis))]-norm_faces[src]
        end
    end
    # Tangential face fluxes Phi[t]
    mirror_lo = 2*NG+1
    mirror_hi = 2*(NG+n)+1
    outflow_src = side==1 ? (NG+1) : (NG+n)
    for t in 1:3
        t==axis && continue
        tf=state.faces[t]
        ghost_cell = side==1 ? (1:NG) : ((NG+n+1):size(tf,axis))
        t_ranges=ntuple(d -> d==axis ? ghost_cell : _rmhd_transverse_range(dims,axis,d,active,bc,has_halo_exchange,1),3)
        for idx in CartesianIndices(t_ranges)
            if kind==RMHD_BC_INFLOW
                metric_idx=CartesianIndex(ntuple(d -> clamp(idx[d],1,size(geometry.metrics[4*(t-1)+1],d)),3))
                area=geometry.metrics[4*(t-1)+1][metric_idx]
                tf[idx]=area*q_in[5+t]
            elseif kind==RMHD_BC_OUTFLOW || idx[axis]>n+2*NG
                tf[idx]=tf[CartesianIndex(Base.setindex(Tuple(idx),outflow_src,axis))]
            else
                src_i=clamp(side==1 ? (mirror_lo-idx[axis]) : (mirror_hi-idx[axis]),1,NG+n)
                tf[idx]=tf[CartesianIndex(Base.setindex(Tuple(idx),src_i,axis))]
            end
        end
    end
    return nothing
end

function _rmhd_apply_axis_periodic_primitive!(state,dims,axis,active,bc,has_halo_exchange)
    has_halo_exchange && return nothing
    n=dims[axis]
    ranges=ntuple(d -> d==axis ? (1:(n+2*NG)) : _rmhd_transverse_range(dims,axis,d,active,bc,false,0),3)
    for idx in CartesianIndices(ranges)
        (NG<idx[axis]<=NG+n) && continue
        src=CartesianIndex(Base.setindex(Tuple(idx),NG+mod1(idx[axis]-NG,n),axis))
        for c in 1:8
            state.primitive[idx,c]=state.primitive[src,c]
        end
    end
    return nothing
end

function _rmhd_apply_axis_physical_primitive!(state,geometry,model,dims,axis,side,kind,q_in::SVector{8,T},active,bc,has_halo_exchange) where {T}
    n=dims[axis]
    ghost_cell = side==1 ? (1:NG) : ((NG+n+1):(n+2*NG))
    mirror_sum = side==1 ? (2*NG+1) : (2*(NG+n)+1)
    outflow_src = side==1 ? (NG+1) : (NG+n)
    ranges=ntuple(d -> d==axis ? ghost_cell : _rmhd_transverse_range(dims,axis,d,active,bc,has_halo_exchange,0),3)
    for idx in CartesianIndices(ranges)
        q = if kind==RMHD_BC_INFLOW
            q_in
        else
            src_i = kind==RMHD_BC_OUTFLOW ? outflow_src : (mirror_sum-idx[axis])
            src=CartesianIndex(Base.setindex(Tuple(idx),src_i,axis))
            raw=SVector{8,T}(ntuple(c -> state.primitive[src,c],8))
            flipped = if kind==RMHD_BC_REFLECTING
                setindex(raw,-raw[1+axis],1+axis)
            elseif kind==RMHD_BC_CONDUCTING_WALL
                SVector{8,T}(raw[1],-raw[2],-raw[3],-raw[4],raw[5],raw[6],raw[7],raw[8])
            else
                raw
            end
            mag=_rmhd_stage_cell_magnetic(state,geometry,idx)
            SVector{8,T}(flipped[1],flipped[2],flipped[3],flipped[4],flipped[5],mag[1],mag[2],mag[3])
        end
        for c in 1:8
            state.primitive[idx,c]=q[c]
        end
        if model!==nothing
            u=RelativisticHydro.primitive_to_conservative(model,q)
            for c in 1:5
                state.U[idx,c]=u[c]
            end
        end
    end
    return nothing
end

function _rmhd_extrude_inactive_axes!(state,dims,active,phase)
    for d in (active+1):3
        dims[d]==1 || continue
        n_cell=dims[d]+2*NG
        if phase===:faces
            ranges=ntuple(a -> a<=d-1 ? (1:(dims[a]+2*NG)) : a==d ? (1:n_cell) : ((NG+1):(NG+1)),3)
            for idx in CartesianIndices(ranges)
                idx[d]==NG+1 && continue
                src=CartesianIndex(Base.setindex(Tuple(idx),NG+1,d))
                for c in 1:5; state.U[idx,c]=state.U[src,c]; end
            end
            for f_axis in 1:3
                faces=state.faces[f_axis]
                n_f=size(faces,d)
                f_ranges=ntuple(a -> a<=d-1 ? (1:size(faces,a)) :
                    a==d ? (1:n_f) : ((NG+1):(NG+1+Int(a==f_axis))),3)
                for idx in CartesianIndices(f_ranges)
                    idx[d]==NG+1 && continue
                    src=CartesianIndex(Base.setindex(Tuple(idx),NG+1,d))
                    faces[idx]=faces[src]
                end
            end
        else
            ranges=ntuple(a -> a<=d-1 ? (1:(dims[a]+2*NG)) : a==d ? (1:n_cell) : ((NG+1):(NG+1)),3)
            for idx in CartesianIndices(ranges)
                idx[d]==NG+1 && continue
                src=CartesianIndex(Base.setindex(Tuple(idx),NG+1,d))
                for c in 1:8; state.primitive[idx,c]=state.primitive[src,c]; end
                for c in 1:5; state.U[idx,c]=state.U[src,c]; end
            end
        end
    end
    return nothing
end

function rmhd_stage_boundary_ghosts!(state,geometry,stage,time,phase,bc::RMHDBoundarySpec{T},
    model=nothing;check_periodic::Bool=true,has_halo_exchange::Bool=false) where {T}
    phase in (:faces,:primitive) || throw(ArgumentError("invalid RMHD boundary synchronization phase"))
    dims=geometry.dimensions
    active=bc.active_dimension
    if phase===:faces
        for axis in 1:active
            if bc.periodic[axis]
                _rmhd_apply_axis_periodic_faces!(state,dims,axis,active,bc,stage,check_periodic,has_halo_exchange)
            else
                bc.apply_lo[axis] && _rmhd_apply_axis_physical_faces!(state,geometry,dims,axis,1,
                    bc.kinds[2*(axis-1)+1],bc.inflow[2*(axis-1)+1],active,bc,has_halo_exchange)
                bc.apply_hi[axis] && _rmhd_apply_axis_physical_faces!(state,geometry,dims,axis,2,
                    bc.kinds[2*(axis-1)+2],bc.inflow[2*(axis-1)+2],active,bc,has_halo_exchange)
            end
        end
        _rmhd_extrude_inactive_axes!(state,dims,active,:faces)
    else
        for axis in 1:active
            if bc.periodic[axis]
                _rmhd_apply_axis_periodic_primitive!(state,dims,axis,active,bc,has_halo_exchange)
            else
                bc.apply_lo[axis] && _rmhd_apply_axis_physical_primitive!(state,geometry,model,dims,axis,1,
                    bc.kinds[2*(axis-1)+1],bc.inflow[2*(axis-1)+1],active,bc,has_halo_exchange)
                bc.apply_hi[axis] && _rmhd_apply_axis_physical_primitive!(state,geometry,model,dims,axis,2,
                    bc.kinds[2*(axis-1)+2],bc.inflow[2*(axis-1)+2],active,bc,has_halo_exchange)
            end
        end
        _rmhd_extrude_inactive_axes!(state,dims,active,:primitive)
    end
    return nothing
end

function rmhd_zero_conducting_wall_edges!(transport,dims::NTuple{3,Int},bc::RMHDBoundarySpec{T}) where {T}
    edges=transport.edges
    for axis in 1:bc.active_dimension
        lo_wall=bc.apply_lo[axis] && bc.kinds[2*(axis-1)+1]==RMHD_BC_CONDUCTING_WALL
        hi_wall=bc.apply_hi[axis] && bc.kinds[2*(axis-1)+2]==RMHD_BC_CONDUCTING_WALL
        (lo_wall || hi_wall) || continue
        for edge_axis in 1:3
            edge_axis==axis && continue
            buf=edges[edge_axis]
            lo_wall && (selectdim(buf,axis,1) .= zero(T))
            hi_wall && (selectdim(buf,axis,dims[axis]+1) .= zero(T))
        end
    end
    return nothing
end
