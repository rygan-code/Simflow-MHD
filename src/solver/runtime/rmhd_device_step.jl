function _rmhd_device_cell_halo!(U,cells,extent)
    i=_rmhd_device_index(extent)
    (i===nothing || (NG<i[1]<=NG+cells[1] && NG<i[2]<=NG+cells[2] && NG<i[3]<=NG+cells[3])) && return
    source=CartesianIndex(NG+mod1(i[1]-NG,cells[1]),NG+mod1(i[2]-NG,cells[2]),NG+mod1(i[3]-NG,cells[3]))
    for c in 1:5; U[i,c]=U[source,c]; end
    return
end

function _rmhd_device_phi_halo!(phi,mark,cells,extent,axis::Val{A}) where {A}
    i=_rmhd_device_index(extent)
    i===nothing && return
    (NG<i[1]<=NG+cells[1] && NG<i[2]<=NG+cells[2] && NG<i[3]<=NG+cells[3]) && return
    source=CartesianIndex(NG+mod1(i[1]-NG,cells[1]),NG+mod1(i[2]-NG,cells[2]),NG+mod1(i[3]-NG,cells[3]))
    in_trans=(A==1 || NG<i[1]<=NG+cells[1]) && (A==2 || NG<i[2]<=NG+cells[2]) && (A==3 || NG<i[3]<=NG+cells[3])
    if i[A]==NG+cells[A]+1 && in_trans
        isequal(phi[i],phi[source]) || gpu_atomic_max!(mark,1,Int32(1))
    else
        phi[i]=phi[source]
    end
    return
end

function _rmhd_device_sync_authority!(candidate,marks,cells)
    threads=_rmhd_device_threads(size(candidate.U)[1:3])
    fill!(marks,Int32(0))
    extent=size(candidate.U)[1:3]
    @gpu_launch threads=threads blocks=cld.(extent,threads) _rmhd_device_cell_halo!(candidate.U,cells,extent)
    for a in 1:3
        fextent=size(candidate.faces[a])
        fthreads=_rmhd_device_threads(fextent)
        @gpu_launch threads=fthreads blocks=cld.(fextent,fthreads) _rmhd_device_phi_halo!(candidate.faces[a],marks,cells,fextent,Val(a))
    end
    _rmhd_dev_stream_sync!()
    first(Array(view(marks,1:1)))==0 || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL periodic physical face copies disagree"))
    return nothing
end
const _rmhd_cuda_sync_authority! = _rmhd_device_sync_authority!
const _rmhd_rocm_sync_authority! = _rmhd_device_sync_authority!

@inline function _rmhd_dev_replace_axis(idx::CartesianIndex{3},val,axis::Int32)
    v=Int(val)
    return axis==Int32(1) ? CartesianIndex(v,idx[2],idx[3]) :
           axis==Int32(2) ? CartesianIndex(idx[1],v,idx[3]) :
           CartesianIndex(idx[1],idx[2],v)
end

@inline function _rmhd_dev_extrude_src(idx::CartesianIndex{3},active::Int32)
    p=NG+1
    return CartesianIndex(
        active < Int32(1) ? p : idx[1],
        active < Int32(2) ? p : idx[2],
        active < Int32(3) ? p : idx[3])
end

@inline function _rmhd_dev_clamp_metric_idx(idx::CartesianIndex{3},metric)
    return CartesianIndex(
        clamp(idx[1],1,size(metric,1)),
        clamp(idx[2],1,size(metric,2)),
        clamp(idx[3],1,size(metric,3)))
end

@inline function _rmhd_dev_valid_axis(v::Int,d::Int32,axis::Int32,cd::Int32,active::Int32,
    has_halo::Bool,al_d::Bool,ah_d::Bool,extra::Int32)
    d==axis && return true
    lo,hi = if d < axis
        Int32(1), cd+Int32(2*NG)+extra
    elseif d > active
        Int32(NG+1), Int32(NG+1)
    else
        ((has_halo && !al_d) ? Int32(1) : Int32(NG+1)),
        ((has_halo && !ah_d) ? cd+Int32(2*NG)+extra : Int32(NG)+cd+extra)
    end
    return lo <= Int32(v) <= hi
end

@inline function _rmhd_dev_valid_transverse(idx::CartesianIndex{3},axis::Int32,cells::NTuple{3,Int32},
    active::Int32,has_halo::Bool,al::NTuple{3,Bool},ah::NTuple{3,Bool},extra::Int32)
    return _rmhd_dev_valid_axis(idx[1],Int32(1),axis,cells[1],active,has_halo,al[1],ah[1],extra) &&
           _rmhd_dev_valid_axis(idx[2],Int32(2),axis,cells[2],active,has_halo,al[2],ah[2],extra) &&
           _rmhd_dev_valid_axis(idx[3],Int32(3),axis,cells[3],active,has_halo,al[3],ah[3],extra)
end

function _rmhd_device_periodic_u_axis!(U,cells::NTuple{3,Int32},axis::Int32,active::Int32,extent)
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    n=cells[axis]
    (Int32(NG) < idx[axis] <= Int32(NG)+n) && return
    _rmhd_dev_valid_transverse(idx,axis,cells,active,false,(false,false,false),(false,false,false),Int32(0)) || return
    src=_rmhd_dev_replace_axis(idx,NG+mod1(idx[axis]-NG,Int(n)),axis)
    @inbounds for c in 1:5; U[idx,c]=U[src,c]; end
    return
end

function _rmhd_device_periodic_phi_axis!(phi,mark,cells::NTuple{3,Int32},axis::Int32,f_axis::Int32,
    check_periodic::Bool,active::Int32,extent)
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    n=cells[axis]
    if Int32(NG) < idx[axis] <= Int32(NG)+n
        return
    end
    _rmhd_dev_valid_transverse(idx,axis,cells,active,false,(false,false,false),(false,false,false),Int32(1)) || return
    src=_rmhd_dev_replace_axis(idx,NG+mod1(idx[axis]-NG,Int(n)),axis)
    in_box = (axis==Int32(1) || (Int32(1) <= active ? (NG < idx[1] <= NG+Int(cells[1])) : idx[1]==NG+1)) &&
             (axis==Int32(2) || (Int32(2) <= active ? (NG < idx[2] <= NG+Int(cells[2])) : idx[2]==NG+1)) &&
             (axis==Int32(3) || (Int32(3) <= active ? (NG < idx[3] <= NG+Int(cells[3])) : idx[3]==NG+1))
    if check_periodic && f_axis==axis && idx[axis]==Int32(NG)+n+Int32(1) && in_box
        isequal(@inbounds(phi[idx]),@inbounds(phi[src])) || gpu_atomic_max!(mark,1,Int32(1))
    else
        @inbounds phi[idx]=phi[src]
    end
    return
end

@inline function _rmhd_dev_fill_face_norm!(norm_faces,metric_norm,idx,axis::Int32,n::Int32,
    apply_lo::Bool,apply_hi::Bool,kind_lo::Int32,kind_hi::Int32,q_lo::SVector{8,T},q_hi::SVector{8,T}) where {T}
    side = (apply_lo && idx[axis] <= Int32(NG)) ? Int32(1) :
        (apply_hi && Int32(NG)+n+Int32(1) < idx[axis] <= n+Int32(2*NG)+Int32(1)) ? Int32(2) : Int32(0)
    side==Int32(0) && return
    kind = side==Int32(1) ? kind_lo : kind_hi
    q_in = side==Int32(1) ? q_lo : q_hi
    wall = side==Int32(1) ? Int32(NG+1) : Int32(NG)+n+Int32(1)
    if kind==RMHD_BC_INFLOW
        m_idx=_rmhd_dev_clamp_metric_idx(idx,metric_norm)
        @inbounds norm_faces[idx]=metric_norm[m_idx]*q_in[5+axis]
    elseif kind==RMHD_BC_OUTFLOW
        src=_rmhd_dev_replace_axis(idx,wall,axis)
        @inbounds norm_faces[idx]=norm_faces[src]
    else
        k=abs(wall-idx[axis])
        src_i=clamp(side==Int32(1) ? (wall+k) : (wall-k),Int32(1),n+Int32(2*NG)+Int32(1))
        w_idx=_rmhd_dev_replace_axis(idx,wall,axis)
        s_idx=_rmhd_dev_replace_axis(idx,src_i,axis)
        @inbounds norm_faces[idx]=T(2)*norm_faces[w_idx]-norm_faces[s_idx]
    end
    return
end

@inline function _rmhd_dev_fill_face_tang!(tf,metric_t,idx,t::Int32,axis::Int32,n::Int32,
    apply_lo::Bool,apply_hi::Bool,kind_lo::Int32,kind_hi::Int32,q_lo::SVector{8,T},q_hi::SVector{8,T}) where {T}
    side = (apply_lo && idx[axis] <= Int32(NG)) ? Int32(1) :
        (apply_hi && Int32(NG)+n < idx[axis] <= n+Int32(2*NG)+Int32(1)) ? Int32(2) : Int32(0)
    side==Int32(0) && return
    kind = side==Int32(1) ? kind_lo : kind_hi
    q_in = side==Int32(1) ? q_lo : q_hi
    if kind==RMHD_BC_INFLOW
        m_idx=_rmhd_dev_clamp_metric_idx(idx,metric_t)
        @inbounds tf[idx]=metric_t[m_idx]*q_in[5+t]
    elseif kind==RMHD_BC_OUTFLOW || idx[axis]>n+Int32(2*NG)
        src_i=side==Int32(1) ? Int32(NG+1) : Int32(NG)+n
        @inbounds tf[idx]=tf[_rmhd_dev_replace_axis(idx,src_i,axis)]
    else
        mirror_sum=side==Int32(1) ? Int32(2*NG+1) : Int32(2)*(Int32(NG)+n)+Int32(1)
        src_i=clamp(mirror_sum-idx[axis],Int32(1),Int32(NG)+n)
        @inbounds tf[idx]=tf[_rmhd_dev_replace_axis(idx,src_i,axis)]
    end
    return
end

function _rmhd_device_physical_face_ghosts!(f1,f2,f3,m1,m5,m9,axis::Int32,
    apply_lo::Bool,apply_hi::Bool,kind_lo::Int32,kind_hi::Int32,q_lo::SVector{8,T},q_hi::SVector{8,T},
    cells::NTuple{3,Int32},active::Int32,has_halo::Bool,al::NTuple{3,Bool},ah::NTuple{3,Bool},extent) where {T}
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    n=cells[axis]
    # All three faces arrays have padded size cells .+ 2NG .+ 1
    _rmhd_dev_valid_transverse(idx,axis,cells,active,has_halo,al,ah,Int32(1)) || return
    if axis==Int32(1)
        _rmhd_dev_fill_face_norm!(f1,m1,idx,axis,n,apply_lo,apply_hi,kind_lo,kind_hi,q_lo,q_hi)
    else
        _rmhd_dev_fill_face_tang!(f1,m1,idx,Int32(1),axis,n,apply_lo,apply_hi,kind_lo,kind_hi,q_lo,q_hi)
    end
    if axis==Int32(2)
        _rmhd_dev_fill_face_norm!(f2,m5,idx,axis,n,apply_lo,apply_hi,kind_lo,kind_hi,q_lo,q_hi)
    else
        _rmhd_dev_fill_face_tang!(f2,m5,idx,Int32(2),axis,n,apply_lo,apply_hi,kind_lo,kind_hi,q_lo,q_hi)
    end
    if axis==Int32(3)
        _rmhd_dev_fill_face_norm!(f3,m9,idx,axis,n,apply_lo,apply_hi,kind_lo,kind_hi,q_lo,q_hi)
    else
        _rmhd_dev_fill_face_tang!(f3,m9,idx,Int32(3),axis,n,apply_lo,apply_hi,kind_lo,kind_hi,q_lo,q_hi)
    end
    return
end

function _rmhd_device_periodic_primitive_axis!(primitive,cells::NTuple{3,Int32},axis::Int32,active::Int32,extent)
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    n=cells[axis]
    (Int32(NG) < idx[axis] <= Int32(NG)+n) && return
    _rmhd_dev_valid_transverse(idx,axis,cells,active,false,(false,false,false),(false,false,false),Int32(0)) || return
    src=_rmhd_dev_replace_axis(idx,NG+mod1(idx[axis]-NG,Int(n)),axis)
    @inbounds for c in 1:8; primitive[idx,c]=primitive[src,c]; end
    return
end

function _rmhd_device_physical_primitive_ghosts!(U,primitive,f1,f2,f3,geometry,model::RelativisticHydro.GammaLawRMHD{T},
    axis::Int32,apply_lo::Bool,apply_hi::Bool,kind_lo::Int32,kind_hi::Int32,q_lo::SVector{8,T},q_hi::SVector{8,T},
    cells::NTuple{3,Int32},active::Int32,has_halo::Bool,al::NTuple{3,Bool},ah::NTuple{3,Bool},extent) where {T}
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    n=cells[axis]
    side = (apply_lo && idx[axis] <= Int32(NG)) ? Int32(1) :
        (apply_hi && idx[axis] > Int32(NG)+n) ? Int32(2) : Int32(0)
    side==Int32(0) && return
    _rmhd_dev_valid_transverse(idx,axis,cells,active,has_halo,al,ah,Int32(0)) || return
    kind = side==Int32(1) ? kind_lo : kind_hi
    q = if kind==RMHD_BC_INFLOW
        side==Int32(1) ? q_lo : q_hi
    else
        src_i = if kind==RMHD_BC_OUTFLOW
            side==Int32(1) ? Int32(NG+1) : Int32(NG)+n
        else
            (side==Int32(1) ? Int32(2*NG+1) : Int32(2)*(Int32(NG)+n)+Int32(1)) - idx[axis]
        end
        src=_rmhd_dev_replace_axis(idx,src_i,axis)
        raw=SVector{8,T}(ntuple(c -> @inbounds(primitive[src,c]),Val(8)))
        flipped = if kind==RMHD_BC_REFLECTING
            setindex(raw,-raw[1+Int(axis)],1+Int(axis))
        elseif kind==RMHD_BC_CONDUCTING_WALL
            SVector{8,T}(raw[1],-raw[2],-raw[3],-raw[4],raw[5],raw[6],raw[7],raw[8])
        else
            raw
        end
        mag=_rmhd_stage_cell_magnetic((;U,faces=(f1,f2,f3)),geometry,idx)
        SVector{8,T}(flipped[1],flipped[2],flipped[3],flipped[4],flipped[5],mag[1],mag[2],mag[3])
    end
    u=RelativisticHydro._rmhd_primitive_to_conservative_nothrow(model,q)
    @inbounds begin
        for c in 1:8; primitive[idx,c]=q[c]; end
        for c in 1:5; U[idx,c]=u[c]; end
    end
    return
end

function _rmhd_device_extrude_faces!(U,f1,f2,f3,cells::NTuple{3,Int32},active::Int32,extent)
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    src=_rmhd_dev_extrude_src(idx,active)
    src == idx && return
    if idx[1] <= Int(cells[1])+2*NG && idx[2] <= Int(cells[2])+2*NG && idx[3] <= Int(cells[3])+2*NG
        @inbounds for c in 1:5; U[idx,c]=U[src,c]; end
    end
    @inbounds begin
        f1[idx]=f1[src]
        f2[idx]=f2[src]
        f3[idx]=f3[src]
    end
    return
end

function _rmhd_device_extrude_primitive!(U,primitive,cells::NTuple{3,Int32},active::Int32,extent)
    idx=_rmhd_device_index(extent)
    idx===nothing && return
    src=_rmhd_dev_extrude_src(idx,active)
    src==idx && return
    @inbounds begin
        for c in 1:8; primitive[idx,c]=primitive[src,c]; end
        for c in 1:5; U[idx,c]=U[src,c]; end
    end
    return
end

function _rmhd_device_sync_boundary!(candidate,geometry,model,marks,cells::NTuple{3,Int},boundary,
    phase::Symbol;check_periodic::Bool=true,has_halo_exchange::Bool=false)
    if boundary===nothing || (!has_halo_exchange && all(boundary.periodic) && boundary.active_dimension==3)
        if phase===:faces
            return _rmhd_device_sync_authority!(candidate,marks,cells)
        end
        extent=size(candidate.U)[1:3]
        threads=_rmhd_device_threads(extent)
        c32=Int32.(cells)
        for ax in 1:3
            @gpu_launch threads=threads blocks=cld.(extent,threads) _rmhd_device_periodic_primitive_axis!(
                candidate.primitive,c32,Int32(ax),Int32(3),extent)
        end
        return nothing
    end
    c32=Int32.(cells)
    active=Int32(boundary.active_dimension)
    cell_ext=size(candidate.U)[1:3]
    cell_th=_rmhd_device_threads(cell_ext)
    cell_bl=cld.(cell_ext,cell_th)
    face_ext=cell_ext .+ 1
    face_th=_rmhd_device_threads(face_ext)
    face_bl=cld.(face_ext,face_th)
    al=boundary.apply_lo; ah=boundary.apply_hi
    if phase===:faces
        fill!(marks,Int32(0))
        any_check=false
        for ax in 1:boundary.active_dimension
            if boundary.periodic[ax]
                has_halo_exchange && continue
                any_check=any_check || check_periodic
                @gpu_launch threads=cell_th blocks=cell_bl _rmhd_device_periodic_u_axis!(
                    candidate.U,c32,Int32(ax),active,cell_ext)
                for fa in 1:3
                    fe=size(candidate.faces[fa])
                    ft=_rmhd_device_threads(fe)
                    @gpu_launch threads=ft blocks=cld.(fe,ft) _rmhd_device_periodic_phi_axis!(
                        candidate.faces[fa],marks,c32,Int32(ax),Int32(fa),check_periodic,active,fe)
                end
            elseif al[ax] || ah[ax]
                b1=2*(ax-1)+1; b2=b1+1
                @gpu_launch threads=face_th blocks=face_bl _rmhd_device_physical_face_ghosts!(
                    candidate.faces[1],candidate.faces[2],candidate.faces[3],
                    geometry.metrics[1],geometry.metrics[5],geometry.metrics[9],
                    Int32(ax),al[ax],ah[ax],boundary.kinds[b1],boundary.kinds[b2],
                    boundary.inflow[b1],boundary.inflow[b2],c32,active,has_halo_exchange,al,ah,face_ext)
            end
        end
        if boundary.active_dimension < 3
            @gpu_launch threads=face_th blocks=face_bl _rmhd_device_extrude_faces!(
                candidate.U,candidate.faces[1],candidate.faces[2],candidate.faces[3],c32,active,face_ext)
        end
        if any_check
            _rmhd_dev_stream_sync!()
            first(Array(view(marks,1:1)))==0 || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL periodic physical face copies disagree"))
        end
    else
        for ax in 1:boundary.active_dimension
            if boundary.periodic[ax]
                has_halo_exchange && continue
                @gpu_launch threads=cell_th blocks=cell_bl _rmhd_device_periodic_primitive_axis!(
                    candidate.primitive,c32,Int32(ax),active,cell_ext)
            elseif al[ax] || ah[ax]
                b1=2*(ax-1)+1; b2=b1+1
                @gpu_launch threads=cell_th blocks=cell_bl _rmhd_device_physical_primitive_ghosts!(
                    candidate.U,candidate.primitive,candidate.faces[1],candidate.faces[2],candidate.faces[3],
                    geometry,model,Int32(ax),al[ax],ah[ax],boundary.kinds[b1],boundary.kinds[b2],
                    boundary.inflow[b1],boundary.inflow[b2],c32,active,has_halo_exchange,al,ah,cell_ext)
            end
        end
        if boundary.active_dimension < 3
            @gpu_launch threads=cell_th blocks=cell_bl _rmhd_device_extrude_primitive!(
                candidate.U,candidate.primitive,c32,active,cell_ext)
        end
    end
    return nothing
end

function _rmhd_device_copy_state!(destination,source)
    copyto!(destination.U,source.U)
    copyto!(destination.primitive,source.primitive)
    foreach(copyto!,destination.faces,source.faces)
    return nothing
end
const _rmhd_cuda_copy_state! = _rmhd_device_copy_state!
const _rmhd_rocm_copy_state! = _rmhd_device_copy_state!

function initialize_rmhd_device_authority!(workspace,recovery,model;boundary=nothing)
    args=rmhd_device_kernel_parameters(workspace)
    cells=Int.(args.layout.cells)
    if boundary===nothing
        _rmhd_device_sync_authority!(args.candidate,recovery.marks,cells)
        iterations=recover_rmhd_device_candidate!(workspace,recovery,model;step=0,stage=0,include_ghosts=true)
    else
        _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,recovery.marks,cells,boundary,:faces;check_periodic=true)
        recovery_bounds=_rmhd_boundary_recovery_bounds(cells,Int(args.layout.ghost),boundary;include_ghosts=true)
        iterations=recover_rmhd_device_candidate!(workspace,recovery,model;step=0,stage=0,include_ghosts=true,recovery_bounds)
        _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,recovery.marks,cells,boundary,:primitive;check_periodic=false)
    end
    workspace.state,workspace.candidate=workspace.candidate,workspace.state
    return iterations
end
const initialize_rmhd_cuda_authority! = initialize_rmhd_device_authority!
const initialize_rmhd_rocm_authority! = initialize_rmhd_device_authority!

function _rmhd_device_phase(f,domain,operation,step,stage;validate_boundary::Bool=true)
    domain===nothing && return f()
    return Simflow._mpi_local_agreement!(f,domain;context=(;operation,step,stage),validate_boundary)
end
const _rmhd_cuda_phase = _rmhd_device_phase
const _rmhd_rocm_phase = _rmhd_device_phase

function _rmhd_device_step_signature!(domain,signature,step)
    domain===nothing && return nothing
    context=(operation=_rmhd_dev_op(:step_signature),step,stage=0)
    Simflow._require_mpi_available(domain,context)
    canonical=try
        domain.adapter.broadcast(domain.rank==0 ? signature : nothing,0,domain.communicator)
    catch error
        Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();context)
        rethrow()
    end
    Simflow._mpi_local_agreement!(domain;context) do
        isequal(signature,canonical) || throw(ArgumentError("RMHD $_RMHD_DEV_LABEL ranks disagree on step controls"))
    end
    return nothing
end
const _rmhd_cuda_step_signature! = _rmhd_device_step_signature!
const _rmhd_rocm_step_signature! = _rmhd_device_step_signature!

function _rmhd_device_stage_update!(args,model,marks,cells,dims,threads,blocks,edge_threads,edge_blocks,
    exchange,boundary,observe,stage,time::T,dt::T) where {T}
    observe===nothing || observe(:flux,stage,structured_rk_source_time(time,dt,stage),args)
    weight=structured_rk_weight(T,stage)
    @gpu_launch threads=threads blocks=blocks rmhd_structured_hydro_stage_kernel!(
        args.candidate.U,args.base.U,args.state.U,
        args.fluxes[1],args.fluxes[2],args.fluxes[3],args.geometry.inverse_volume,
        dt,weight,dims[1],dims[2],dims[3])
    candidate_faces,prev_faces,accepted_faces,edges=args.candidate.faces,args.base.faces,args.state.faces,args.edges
    @gpu_launch threads=edge_threads blocks=edge_blocks rmhd_structured_face_stage_kernel!(
        candidate_faces[1],candidate_faces[2],candidate_faces[3],
        prev_faces[1],prev_faces[2],prev_faces[3],
        accepted_faces[1],accepted_faces[2],accepted_faces[3],
        edges[1],edges[2],edges[3],dt,weight,dims[1],dims[2],dims[3])
    if exchange===nothing
        _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,marks,cells,boundary,:faces;check_periodic=true)
    end
    return nothing
end

function advance_rmhd_device_step!(workspace,transport,recovery,model,spacing::NTuple{3,T};
    dt::T,cfl::T,time::T=zero(T),step::Int=1,observe=nothing,exchange=nothing,domain=nothing,
    verify_signature::Bool=true,boundary=nothing,riemann::Symbol=:hll,velocity_reconstruction::Symbol=:velocity,
    spatial_order::Int=2) where {T}
    (exchange===nothing)===(domain===nothing) || throw(ArgumentError("$_RMHD_DEV_LABEL MPI step requires a matching exchange and domain"))
    phase(f,suffix,stage;validate_boundary::Bool=false)=_rmhd_device_phase(f,domain,_rmhd_dev_op(suffix),step,stage;validate_boundary)
    args=phase(:step_prepare,0;validate_boundary=verify_signature) do
        isfinite(time+dt) && dt>zero(T) && time+dt>time && zero(T)<cfl<=T(.5) && step>0 &&
            all(d -> isfinite(d) && d>zero(T),spacing) || throw(ArgumentError("invalid RMHD $_RMHD_DEV_LABEL step controls"))
        transport.lease===workspace.lease && recovery.lease===workspace.lease && eltype(workspace.state.U)===T ||
            throw(ArgumentError("RMHD $_RMHD_DEV_LABEL step requires its workspace and precision"))
        exchange===nothing || (exchange.lease===workspace.lease && exchange.plan.communicator===domain.communicator &&
            exchange.plan.rank==domain.rank && domain.size>1 && domain.terminate_handler!==nothing) ||
            throw(ArgumentError("invalid RMHD $_RMHD_DEV_LABEL distributed step binding"))
        _rmhd_device_copy_state!(workspace.base,workspace.state)
        rmhd_device_kernel_parameters(workspace)
    end
    if exchange!==nothing && verify_signature
        _rmhd_device_step_signature!(domain,(;dt,time,cfl,spacing,step,gamma=model.eos.gamma,precision=string(T),observer=observe!==nothing,
            topology=Simflow._rmhd_partition_topology(exchange.plan.partition),global_cells=exchange.plan.partition.cells,
            tag_base=exchange.tag_base,gpu_aware=exchange.gpu_aware,riemann,velocity_reconstruction,spatial_order),step)
    end
    cells=Int.(args.layout.cells)
    dims=Int32.(cells)
    threads=_rmhd_device_threads(cells)
    blocks=cld.(cells,threads)
    edge_extent=cells .+ 1
    edge_threads=_rmhd_device_threads(edge_extent)
    edge_blocks=cld.(edge_extent,edge_threads)
    recovery_bounds = boundary===nothing ? nothing :
        _rmhd_boundary_recovery_bounds(cells,Int(args.layout.ghost),boundary;include_ghosts=true)
    stats=(minimum=Ref(one(T)),limited=Ref(0))
    max_iterations=0
    max_rate=zero(T)
    for stage in 1:3
        rate,args=if exchange!==nothing && length(transport.rates)==3
            local_rates,stage_args=phase(:flux,stage) do
                (rmhd_device_transport_rates!(workspace,transport,model,spacing;
                    periodic=false,boundary,stats,riemann,velocity_reconstruction,spatial_order),
                 rmhd_device_kernel_parameters(workspace))
            end
            global_rates=try
                domain.adapter.maximum(T[local_rates[1],local_rates[2],local_rates[3]],domain.communicator)
            catch error
                Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();
                    context=(operation=_rmhd_dev_op(:flux),step,stage))
                rethrow()
            end
            value=global_rates[1]+global_rates[2]+global_rates[3]
            if !(dt*value<=cfl*(one(T)+T(64)*eps(T)))
                phase(:flux,stage) do
                    throw(RMHDPartitionCFLRejected(stage,value,dt,cfl))
                end
            end
            value,stage_args
        else
            local_value = phase(:flux,stage) do
                rmhd_device_transport!(workspace,transport,model,spacing;
                    periodic=(exchange===nothing),boundary,stats,riemann,velocity_reconstruction,spatial_order)
            end
            value = if exchange!==nothing
                global_rate = try
                    domain.adapter.maximum(T[local_value],domain.communicator)
                catch error
                    Simflow._mark_mpi_unusable!(domain,error,catch_backtrace();
                        context=(operation=_rmhd_dev_op(:flux),step,stage))
                    rethrow()
                end
                global_rate[1]
            else
                local_value
            end
            if !(dt*value<=cfl*(one(T)+T(64)*eps(T)))
                phase(:flux,stage) do
                    throw(RMHDPartitionCFLRejected(stage,value,dt,cfl))
                end
            end
            value,rmhd_device_kernel_parameters(workspace)
        end
        max_rate=max(max_rate,rate)
        if exchange!==nothing
            exchange_rmhd_device_lane!(exchange,2,args.fluxes,domain;step,stage,validate_boundary=false)
            exchange_rmhd_device_lane!(exchange,3,args.edges,domain;step,stage,validate_boundary=false)
        end
        if observe===nothing
            _rmhd_device_stage_update!(args,model,recovery.marks,cells,dims,threads,blocks,edge_threads,edge_blocks,
                exchange,boundary,observe,stage,time,dt)
        else
            phase(:update,stage) do
                _rmhd_device_stage_update!(args,model,recovery.marks,cells,dims,threads,blocks,edge_threads,edge_blocks,
                    exchange,boundary,observe,stage,time,dt)
            end
        end
        if exchange!==nothing
            exchange_rmhd_device_lane!(exchange,1,(args.candidate.U,args.candidate.faces...),domain;step,stage,validate_boundary=false)
            boundary!==nothing && _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,recovery.marks,cells,
                boundary,:faces;check_periodic=false,has_halo_exchange=true)
        end
        iterations=phase(:recovery,stage) do
            recover_rmhd_device_candidate!(workspace,recovery,model;step,stage,include_ghosts=true,recovery_bounds)
        end
        boundary!==nothing && _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,recovery.marks,cells,
            boundary,:primitive;check_periodic=false,has_halo_exchange=exchange!==nothing)
        max_iterations=max(max_iterations,iterations)
        observe===nothing || phase(:candidate,stage) do
            observe(:stage,stage,structured_rk_output_time(time,dt,stage),args)
        end
        workspace.base,workspace.candidate=workspace.candidate,workspace.base
    end
    _rmhd_dev_stream_sync!()
    workspace.state,workspace.base=workspace.base,workspace.state
    return (;time=time+dt,stages=3,maximum_iterations=max_iterations,maximum_rate=max_rate,
        minimum_theta=stats.minimum[],limited_cells=stats.limited[])
end
const advance_rmhd_cuda_step! = advance_rmhd_device_step!
const advance_rmhd_rocm_step! = advance_rmhd_device_step!

function advance_rmhd_device_step_with_retry!(workspace,transport,recovery,model,spacing::NTuple{3,T};
    dt::T,time::T=zero(T),max_retries::Int=10,kwargs...) where {T}
    max_retries >= 0 || throw(ArgumentError("max_retries must be non-negative"))
    (get(kwargs,:exchange,nothing)===nothing && get(kwargs,:domain,nothing)===nothing) ||
        throw(ArgumentError("distributed RMHD device steps must use advance_rmhd_device_partition_with_retry!"))
    for rejected in 0:max_retries
        try
            result=advance_rmhd_device_step!(workspace,transport,recovery,model,spacing;dt,time,kwargs...)
            return merge(result,(last_dt=dt,rejected_attempts=rejected))
        catch error
            recoverable=error isa RMHDDeviceRecoveryFailure && error.stage>0 &&
                error.diagnostic.result.status in (RelativisticHydro.RecoveryInvalidState,RelativisticHydro.RecoveryNoConvergence)
            (error isa RMHDPartitionCFLRejected || recoverable) && rejected<max_retries && time+dt/2>time || rethrow()
            dt/=2
        end
    end
end
const advance_rmhd_cuda_step_with_retry! = advance_rmhd_device_step_with_retry!
const advance_rmhd_rocm_step_with_retry! = advance_rmhd_device_step_with_retry!
