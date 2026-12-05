# Private device operations for the unpartitioned Float64 snapshot adapter.
# The CPU adapter keeps its scalar arithmetic and schema. These helpers never
# initialize a physical state or call the ordinary (potentially floored) c2prim.

function _unstructured_snapshot_device_arrays(block)
    arrays = Tuple(getfield(block, name) for name in fieldnames(typeof(block))
        if getfield(block, name) isa AbstractArray)
    return block.ct === nothing ? arrays : (arrays...,
        (getfield(block.ct, name) for name in fieldnames(typeof(block.ct))
            if getfield(block.ct, name) isa AbstractArray)...)
end

_unstructured_snapshot_device_retain!(handle, refs) =
    Simflow.set_transport_reuse_resources!(handle; reader_refs=refs)

"""Finish the actual checkpoint copies/kernels before releasing their borrows.

The posted, completed request batch is empty: this helper performs no MPI.
Its device borrow still records the real owner/Task/context/default stream.
An enqueue or synchronization failure retains every reachable candidate and
marks the batch unknown; neither a later exception nor close authorizes reuse.
Semantic validation is performed by callers after this completed operation.
"""
function _unstructured_snapshot_device_operation!(operation, state, context; refs=())
    owner = state.lifecycle.execution_owner
    Simflow.assert_execution_context!(owner)
    Simflow.assert_transport_owner_reusable!(owner; context)
    epoch = (:unstructured_checkpoint, context, state.run_state.accepted_steps)
    return Simflow.with_transport_scope!(owner; epoch) do
        resources = (refs, _unstructured_snapshot_device_arrays(state.block))
        handle = Simflow.begin_transport!(state.comm; requests=(), buffer_refs=resources,
            mode=:checkpoint_device, device_required=true, receive_required=false,
            context)
        _unstructured_snapshot_device_retain!(handle, resources)
        Simflow.mark_transport_posted!(handle)
        Simflow.mark_transport_mpi_complete!(handle)
        state.lifecycle.device_completion = :unknown
        try
            result = operation(handle)
            _unstructured_snapshot_device_retain!(handle, (result,))
            Simflow.mark_transport_device_enqueued!(handle; stream=:default)
            gpu_sync()
            Simflow.mark_transport_synchronized!(handle; stream=:default)
            state.lifecycle.device_completion = :complete
            return result
        catch error
            Simflow.mark_transport_failed!(handle, error; unknown=true)
            rethrow()
        end
    end
end

function _unstructured_snapshot_raw_primitive_kernel!(Q, invalid, U, ncell::Int)
    cell = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    cell > ncell && return
    finite_u = true
    @inbounds for variable in 1:Ncons
        finite_u &= isfinite(U[cell,variable])
    end
    raw = _unstruct_raw_thermodynamics(U, cell)
    admissible = finite_u && isfinite(raw[1]) && isfinite(raw[2]) &&
        isfinite(raw[3]) && isfinite(raw[4]) && isfinite(raw[5]) &&
        isfinite(raw[6]) && isfinite(raw[7]) &&
        !positivity_is_invalid(raw[1], raw[5]) && raw[6] > zero(FT)
    @inbounds invalid[cell] = admissible ? Int32(0) : Int32(1)
    if admissible
        _store_unstruct_primitive!(Q, U, cell,
            (raw[1], raw[2], raw[3], raw[4], raw[5], raw[6]))
    end
    return
end

function _unstructured_snapshot_device_raw!(handle, block, U, Q)
    invalid = gpu_zeros(Int32, block.ncell)
    _unstructured_snapshot_device_retain!(handle, (invalid,))
    @gpu_launch threads=block.nthreads_cell blocks=block.nb_cell _unstructured_snapshot_raw_primitive_kernel!(
        Q, invalid, U, block.ncell)
    return invalid
end

function _unstructured_snapshot_device_check_primitive!(U, invalid)
    _unstructured_snapshot_require(U isa Matrix{FT} && size(U, 2) == Ncons && all(isfinite, U),
        "conservative payload has invalid storage or nonfinite values")
    cell = findfirst(value -> !iszero(value), invalid)
    _unstructured_snapshot_require(cell === nothing,
        "invalid conservative thermodynamics at owned cell $cell; restore does not repair")
    return nothing
end

# Match the native reconstruction's accumulation, normalization and determinant
# order on the selected backend. Zero returned by the original singular solve
# must not accidentally qualify zero phi/carried B as recoverable geometry.
function _unstructured_snapshot_ct_geometry_kernel!(
    invalid_geometry, cell_face_offset, cell_face_list,
    face_area, face_nx, face_ny, face_nz, ncell::Int,
)
    cell = (blockIdx().x-Int32(1))*blockDim().x+threadIdx().x
    cell > ncell && return
    m11=zero(FT);m12=zero(FT);m13=zero(FT)
    m22=zero(FT);m23=zero(FT);m33=zero(FT)
    @inbounds first_face = cell_face_offset[cell]
    @inbounds last_face = cell_face_offset[cell+1]-Int32(1)
    @inbounds for entry in first_face:last_face
        face = cell_face_list[entry]
        area = face_area[face]
        nx=face_nx[face];ny=face_ny[face];nz=face_nz[face]
        weight=area*area
        m11+=weight*nx*nx;m12+=weight*nx*ny;m13+=weight*nx*nz
        m22+=weight*ny*ny;m23+=weight*ny*nz;m33+=weight*nz*nz
    end
    matrix_scale = max(abs(m11),abs(m22),abs(m33))
    if !(isfinite(matrix_scale) && matrix_scale > zero(FT))
        @inbounds invalid_geometry[cell] = Int32(1)
        return
    end
    m11/=matrix_scale;m12/=matrix_scale;m13/=matrix_scale
    m22/=matrix_scale;m23/=matrix_scale;m33/=matrix_scale
    determinant = m11*(m22*m33-m23*m23)-m12*(m12*m33-m13*m23)+
        m13*(m12*m23-m13*m22)
    @inbounds invalid_geometry[cell] =
        isfinite(determinant) && abs(determinant) > FT(100)*eps(FT) ? Int32(0) : Int32(2)
    return
end

function _unstructured_snapshot_device_ct_geometry(handle, block)
    invalid_geometry = gpu_zeros(Int32, block.ncell)
    _unstructured_snapshot_device_retain!(handle, (invalid_geometry,))
    @gpu_launch threads=block.nthreads_cell blocks=block.nb_cell _unstructured_snapshot_ct_geometry_kernel!(
        invalid_geometry, block.cell_face_offset, block.cell_face_list,
        block.face_area, block.face_nx, block.face_ny, block.face_nz, block.ncell)
    return (invalid_geometry=Array(invalid_geometry),
        primary=Array(block.periodic_face_primary), partner=Array(block.periodic_face_partner))
end

function _unstructured_snapshot_device_ct_work!(handle, block, U, phi)
    recovered = copy(U)
    _unstructured_snapshot_device_retain!(handle, (recovered,))
    _unstruct_reconstruct_ct_B_arrays!(block, recovered, phi, block.ncell;
        adjust_energy=false, update_primitive=false)
    return recovered
end

function _unstructured_snapshot_device_check_ct!(block, U, phi, recovered, geometry)
    _unstructured_snapshot_require(phi isa Vector{FT} && length(phi) == block.nface && all(isfinite, phi),
        "invalid CT face-flux payload")
    for cell in 1:block.ncell
        _unstructured_snapshot_require(geometry.invalid_geometry[cell] != Int32(1),
            "invalid CT reconstruction geometry at cell $cell")
        _unstructured_snapshot_require(iszero(geometry.invalid_geometry[cell]),
            "singular CT reconstruction geometry at cell $cell")
        _unstructured_snapshot_require(all(axis ->
            isfinite(recovered[cell,5+axis]) && recovered[cell,5+axis] == U[cell,5+axis], 1:3) &&
            iszero(U[cell,9]) && iszero(recovered[cell,9]),
            "CT carried cell B/psi disagrees with exact native face recovery at cell $cell")
    end
    for (primary, partner) in zip(geometry.primary, geometry.partner)
        _unstructured_snapshot_require(phi[partner] == -phi[primary], "CT periodic face orientation disagrees")
    end
    return nothing
end

function _unstructured_snapshot_device_topology!(state, detached)
    _unstructured_snapshot_device_operation!(state, :topology; refs=(detached,)) do handle
        build_unstruct_ct_topology!(detached)
        _unstructured_snapshot_device_retain!(handle,
            (detached.ct, _unstructured_snapshot_device_arrays(detached)))
        nothing
    end
    return detached
end

function _unstructured_snapshot_device_capture(state)
    block = state.block
    authority = _unstructured_snapshot_device_operation!(state, :capture; refs=(block,)) do handle
        U = copy(@view block.U[1:block.ncell, :])
        _unstructured_snapshot_device_retain!(handle, (U,))
        Q = gpu_zeros(FT, block.ncell, Nprim)
        _unstructured_snapshot_device_retain!(handle, (Q,))
        invalid = _unstructured_snapshot_device_raw!(handle, block, U, Q)
        phi, recovered, geometry = nothing, nothing, nothing
        if state.config.physics.ct
            phi = copy(block.ct.phi_faces)
            _unstructured_snapshot_device_retain!(handle, (phi,))
            recovered = _unstructured_snapshot_device_ct_work!(handle, block, U, phi)
            geometry = _unstructured_snapshot_device_ct_geometry(handle, block)
        end
        return (; U=Array(U), invalid=Array(invalid),
            phi=phi === nothing ? nothing : Array(phi),
            recovered=recovered === nothing ? nothing : Array(recovered), geometry)
    end
    _unstructured_snapshot_device_check_primitive!(authority.U, authority.invalid)
    state.config.physics.ct && _unstructured_snapshot_device_check_ct!(block,
        authority.U, authority.phi, authority.recovered, authority.geometry)
    return authority
end

function _unstructured_snapshot_device_candidate(state, target_block, data)
    block = state.block
    # Native storage and source bytes have already been decoded and checked.
    # The host seed is independent; only owned source U is inserted, never Q→U.
    host_u = zeros(FT, size(block.U))
    host_u[1:block.ncell, :] .= data["U"]
    result = _unstructured_snapshot_device_operation!(state, :candidate;
            refs=(target_block, data, host_u)) do handle
        U = GPUArray(host_u)
        _unstructured_snapshot_device_retain!(handle, (U,))
        Q = gpu_zeros(FT, size(block.Q)...)
        _unstructured_snapshot_device_retain!(handle, (Q,))
        invalid = _unstructured_snapshot_device_raw!(handle, block, U, Q)
        phi, recovered, geometry = nothing, nothing, nothing
        if state.config.physics.ct
            phi = GPUArray(data["CT_phi_faces"])
            _unstructured_snapshot_device_retain!(handle, (phi,))
            recovered = _unstructured_snapshot_device_ct_work!(handle, target_block, U, phi)
            geometry = _unstructured_snapshot_device_ct_geometry(handle, target_block)
        end
        candidate = UnstructBlock((name === :U ? U : name === :Q ? Q :
            getfield(target_block, name) for name in fieldnames(typeof(target_block)))...)
        _unstructured_snapshot_device_retain!(handle, (candidate,))
        validate_unstruct_boundary_support(candidate)
        fill_unstruct_ghost!(candidate)
        return (; U, Q, phi, host_u=Array(U), host_q=Array(Q), invalid=Array(invalid),
            recovered=recovered === nothing ? nothing : Array(recovered), geometry)
    end
    _unstructured_snapshot_device_check_primitive!(data["U"], result.invalid)
    state.config.physics.ct && _unstructured_snapshot_device_check_ct!(target_block,
        data["U"], data["CT_phi_faces"], result.recovered, result.geometry)
    _unstructured_snapshot_require(all(isfinite, result.host_u) && all(isfinite, result.host_q) &&
        all(>(zero(FT)), @view(result.host_q[:, 1])) &&
        all(>(zero(FT)), @view(result.host_q[:, 5])),
        "native ghost reconstruction produced an invalid candidate")
    return result
end

function _unstructured_snapshot_device_commit!(state, target_block, candidate)
    block = state.block
    _unstructured_snapshot_device_operation!(state, :commit;
            refs=(block, target_block, candidate)) do handle
        copyto!(block.U, candidate.U)
        copyto!(block.Q, candidate.Q)
        if state.config.physics.ct
            destination_ct = block.ct === nothing ? target_block.ct : block.ct
            copyto!(destination_ct.phi_faces, candidate.phi)
        end
        nothing
    end
    return nothing
end
