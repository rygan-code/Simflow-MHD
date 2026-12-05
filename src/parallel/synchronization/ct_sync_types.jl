# CT interface and junction exchange plans and topology records.

# CT synchronization across conformal multi-block interfaces.
#
# A face update is topologically divergence-free only when every incident
# block uses the same oriented line EMF on a shared physical edge. Therefore
# edge values are synchronized before ct_update_face_b_from_emf_kernel! runs.

if !isdefined(@__MODULE__, :StructuredFaceFrame)
    include(joinpath(@__DIR__, "..", "..", "mesh", "topology", "structured_interface_transform.jl"))
end

struct CTInterfaceExchange
    bid::Int
    fid::Int
    nb_bid::Int
    nb_fid::Int
    nb_rank::Int
    u_s::Int
    u_e::Int
    v_s::Int
    v_e::Int
    canonical_u_s::Int
    canonical_u_e::Int
    canonical_v_s::Int
    canonical_v_e::Int
    tag::Int
    transform::StructuredFaceTransform
end

mutable struct CTSyncPlan{T}
    exchanges::Vector{CTInterfaceExchange}
    send_buffers::Vector{Vector{T}}
    recv_buffers::Vector{Vector{T}}
    halo_send_buffers::Vector{Vector{T}}
    halo_recv_buffers::Vector{Vector{T}}
    local_peer::Vector{Int}
    propagation_passes::Int
end

const CT_EDGE_MERGE_AVERAGE = :average
const CT_EDGE_MERGE_CANONICAL = :canonical

@inline function _ct_validate_edge_merge_mode(edge_merge::Symbol)
    edge_merge in (CT_EDGE_MERGE_AVERAGE, CT_EDGE_MERGE_CANONICAL) ||
        throw(ArgumentError(
            "unsupported CT edge merge mode=$edge_merge; expected " *
            ":average or :canonical",
        ))
    return edge_merge
end

struct CTBlockEdge
    bid::Int
    jside::Int
    kside::Int
end

struct CTJunctionFaceMember
    edge::CTBlockEdge
    face::Int8
    normal_orientation::Int8
end

struct CTJunctionPhysicalFace
    first::CTJunctionFaceMember
    second::CTJunctionFaceMember
    negative_edge::CTBlockEdge
    positive_edge::CTBlockEdge
end

struct CTJunctionTopology
    edges::Vector{CTBlockEdge}
    orientations::Dict{CTBlockEdge,Int8}
    faces::Vector{CTJunctionPhysicalFace}
end

struct CTJunctionJob
    local_edge::CTBlockEdge
    remote_edge::CTBlockEdge
    remote_rank::Int
    global_i_s::Int
    global_i_e::Int
    tag::Int
    local_orientation::Int8
    remote_orientation::Int8
    edge_length::Int
    group_index::Int
end


CTJunctionJob(
    local_edge, remote_edge, remote_rank,
    global_i_s, global_i_e, tag,
    local_orientation, remote_orientation, edge_length,
) = CTJunctionJob(
    local_edge, remote_edge, remote_rank,
    global_i_s, global_i_e, tag,
    local_orientation, remote_orientation, edge_length, 0,
)

struct CTJunctionLocalJob
    group_index::Int
    edge::CTBlockEdge
    canonical_i_s::Int
    canonical_i_e::Int
    edge_length::Int
    orientation::Int8
    face_indices::NTuple{2,Int}
    local_faces::NTuple{2,Int8}
    normal_orientations::NTuple{2,Int8}
end

const CT_JUNCTION_PAYLOAD_CELL_EMF = 1
const CT_JUNCTION_PAYLOAD_FACE1_EMF = 2
const CT_JUNCTION_PAYLOAD_FACE1_WEIGHT = 3
const CT_JUNCTION_PAYLOAD_FACE2_EMF = 4
const CT_JUNCTION_PAYLOAD_FACE2_WEIGHT = 5
const CT_JUNCTION_PAYLOAD_EDGE_LENGTH = 6
const CT_JUNCTION_PAYLOAD_RESISTIVE_CELL_EMF = 7
const CT_JUNCTION_PAYLOAD_RESISTIVE_FACE1_EMF = 8
const CT_JUNCTION_PAYLOAD_RESISTIVE_FACE2_EMF = 9
const CT_JUNCTION_PAYLOAD_SECTOR_ANGLE = 10
const CT_JUNCTION_PAYLOAD_FOFC_SCALE = 11
const CT_JUNCTION_PAYLOAD_WIDTH = 11

mutable struct CTJunctionPlan{T}
    send_jobs::Vector{CTJunctionJob}
    recv_jobs::Vector{CTJunctionJob}
    send_buffers::Vector{Vector{T}}
    recv_buffers::Vector{Vector{T}}
    topologies::Vector{CTJunctionTopology}
    local_jobs::Vector{CTJunctionLocalJob}
    payload_device_buffers::Vector{Any}
    payload_host_buffers::Vector{Matrix{T}}
    payload_send_buffers::Vector{Matrix{T}}
    payload_recv_buffers::Vector{Matrix{T}}
    junction_masks::Dict{Int,UInt16}
    pack_epoch::Union{Nothing,Tuple{Int,Int}}
    packed_jobs::BitVector
    resistive_packed_jobs::BitVector
    solved_epoch::Union{Nothing,Tuple{Int,Int}}
    generalized::Bool
end

function CTJunctionPlan(
    send_jobs::Vector{CTJunctionJob}, recv_jobs::Vector{CTJunctionJob},
    send_buffers::Vector{Vector{T}}, recv_buffers::Vector{Vector{T}},
) where {T}
    return CTJunctionPlan{T}(
        send_jobs, recv_jobs, send_buffers, recv_buffers,
        CTJunctionTopology[], CTJunctionLocalJob[], Any[], Matrix{T}[],
        Matrix{T}[], Matrix{T}[], Dict{Int,UInt16}(), nothing, falses(0),
        falses(0), nothing, false,
    )
end

@inline ct_interface_face_supported(fid::Integer) = 1 <= fid <= 6
@inline ct_face_side_sign(fid::Integer) = isodd(fid) ? -1 : 1

const CT_INTERFACE_TAG_BASE = 12000
const CT_JUNCTION_TAG_BASE = 22000
const CT_MPI_TAG_MAX = 32767
