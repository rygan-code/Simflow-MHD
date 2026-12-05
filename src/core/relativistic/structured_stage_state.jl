struct RMHDStructuredStageState{T<:AbstractFloat}
    U::Array{T,4}
    primitive::Array{T,4}
    faces::NTuple{3,Array{T,3}}
end

struct RMHDStructuredStageGeometry{T<:AbstractFloat}
    dimensions::NTuple{3,Int}
    inverse_volume::Array{T,3}
    metrics::NTuple{12,Array{T,3}}
end

function RMHDStructuredStageState(geometry::RMHDStructuredStageGeometry{T}) where {T}
    cells = Simflow._rmhd_padded_cells(geometry.dimensions,NG)
    return RMHDStructuredStageState(fill(T(NaN), cells..., 5), fill(T(NaN), cells..., 8),
        ntuple(_ -> fill(T(NaN), Simflow._rmhd_padded_faces(geometry.dimensions,NG)...), 3))
end

struct RMHDStageWorkspace{T<:AbstractFloat}
    base::RMHDStructuredStageState{T}
    candidate::RMHDStructuredStageState{T}
end

struct RMHDStageTransport{T<:AbstractFloat}
    fluxes::NTuple{3,Array{T,4}}
    edges::NTuple{3,Array{T,3}}
end

_rmhd_stage_arrays(state::RMHDStructuredStageState) = (state.U,state.primitive,state.faces...)

function _rmhd_stage_copy(state::RMHDStructuredStageState)
    return RMHDStructuredStageState(copy(state.U),copy(state.primitive),map(copy,state.faces))
end

RMHDStageWorkspace(state::RMHDStructuredStageState) =
    RMHDStageWorkspace(_rmhd_stage_copy(state),_rmhd_stage_copy(state))

function _rmhd_copy_stage!(destination::RMHDStructuredStageState,source::RMHDStructuredStageState)
    for (output,input) in zip(_rmhd_stage_arrays(destination),_rmhd_stage_arrays(source))
        copyto!(output,input)
    end
    return destination
end

function _rmhd_stage_face_dimensions(dimensions,axis)
    return ntuple(direction -> dimensions[direction]+(direction == axis ? 1 : 0),3)
end

function _rmhd_stage_flux_dimensions(dimensions,axis)
    return Simflow._rmhd_flux_backing(dimensions,axis,STRUCTURED_FLUX_TANGENTIAL_HALO)
end

function RMHDStageTransport(geometry::RMHDStructuredStageGeometry{T}) where {T}
    fluxes = ntuple(axis -> fill(T(NaN),_rmhd_stage_flux_dimensions(geometry.dimensions,axis)...,9),3)
    edges = ntuple(_ -> fill(T(NaN),Simflow._rmhd_edge_backing(geometry.dimensions)...),3)
    return RMHDStageTransport(fluxes,edges)
end

function _rmhd_validate_stage_storage(state,geometry)
    all(>(0),geometry.dimensions) || throw(ArgumentError("RMHD cell dimensions must be positive"))
    cells = geometry.dimensions .+ 2NG
    size(state.U) == (cells...,5) && size(state.primitive) == (cells...,8) ||
        throw(DimensionMismatch("RMHD CT needs five cell conserved slots and eight primitive slots"))
    all(face -> size(face) == cells .+ 1,state.faces) ||
        throw(DimensionMismatch("RMHD face storage must use the padded structured CT layout"))
    return nothing
end

function _rmhd_validate_stage_inputs(state,workspace,geometry)
    for snapshot in (state,workspace.base,workspace.candidate)
        _rmhd_validate_stage_storage(snapshot,geometry)
    end
    cells = geometry.dimensions .+ 2NG
    size(geometry.inverse_volume) == cells || throw(DimensionMismatch("inverse-volume layout mismatch"))
    all(metric -> size(metric) == cells .+ 1,geometry.metrics) ||
        throw(DimensionMismatch("face metrics must use the padded structured CT layout"))
    arrays = (_rmhd_stage_arrays(state)...,_rmhd_stage_arrays(workspace.base)...,
        _rmhd_stage_arrays(workspace.candidate)...)
    for second in 2:length(arrays), first in 1:second-1
        Base.mightalias(arrays[first],arrays[second]) &&
            throw(ArgumentError("RMHD state, snapshot and candidate storage must not alias"))
    end
    for metric in (geometry.inverse_volume,geometry.metrics...), buffer in arrays
        Base.mightalias(metric,buffer) && throw(ArgumentError("RMHD geometry must not alias mutable state"))
    end
    for index in CartesianIndices(geometry.dimensions)
        padded = index+CartesianIndex(NG,NG,NG)
        value = geometry.inverse_volume[padded]
        isfinite(value) && value > 0 || throw(ArgumentError("invalid RMHD inverse cell volume"))
    end
    for axis in 1:3, index in CartesianIndices(_rmhd_stage_face_dimensions(geometry.dimensions,axis))
        padded = index+CartesianIndex(NG,NG,NG)
        offset = 4(axis-1)
        area = geometry.metrics[offset+1][padded]
        isfinite(area) && area > 0 || throw(ArgumentError("invalid RMHD face area"))
        normal = SVector(ntuple(component -> geometry.metrics[offset+component+1][padded],3))
        RelativisticHydro._check_unit_normal(normal)
    end
    return nothing
end

function _rmhd_reset_stage_transport!(transport)
    foreach(buffer -> fill!(buffer,eltype(buffer)(NaN)),(transport.fluxes...,transport.edges...))
    return nothing
end

function _rmhd_validate_initial_sync(candidate,base,geometry)
    for index in CartesianIndices(geometry.dimensions)
        padded = index+CartesianIndex(NG,NG,NG)
        for (updated,original) in ((candidate.U,base.U),(candidate.primitive,base.primitive))
            all(component -> isequal(updated[padded,component],original[padded,component]),1:size(updated,4)) ||
                throw(ArgumentError("stage-zero synchronization may only fill ghosts, not change the RK base"))
        end
    end
    for axis in 1:3, index in CartesianIndices(_rmhd_stage_face_dimensions(geometry.dimensions,axis))
        padded = index+CartesianIndex(NG,NG,NG)
        isequal(candidate.faces[axis][padded],base.faces[axis][padded]) ||
            throw(ArgumentError("initial physical face fluxes must be synchronized before starting the RMHD step"))
    end
    return nothing
end

function _rmhd_validate_stage_transport(transport,geometry)
    for axis in 1:3, index in CartesianIndices(_rmhd_stage_face_dimensions(geometry.dimensions,axis))
        padded = index+CartesianIndex(ntuple(direction -> direction == axis ? 0 :
            STRUCTURED_FLUX_TANGENTIAL_HALO,3))
        for component in 1:9
            isfinite(transport.fluxes[axis][padded,component]) ||
                throw(ArgumentError("RMHD producer left a nonfinite or unwritten face flux"))
        end
        iszero(transport.fluxes[axis][padded,9]) ||
            throw(ArgumentError("RMHD face slot nine must be zero, not a GLM flux"))
    end
    all(buffer -> all(isfinite,buffer),transport.edges) ||
        throw(ArgumentError("RMHD producer left a nonfinite or unwritten edge EMF"))
    return nothing
end

if !@isdefined(RMHDPartitionCFLRejected)
    struct RMHDPartitionCFLRejected{T} <: Exception
        stage::Int
        rate::T
        dt::T
        cfl::T
    end
    function Base.showerror(io::IO,error::RMHDPartitionCFLRejected)
        print(io,"partitioned RMHD stage ",error.stage," wave rate exceeds the CFL limit: dt*rate=",
            error.dt*error.rate," cfl=",error.cfl)
    end
end
