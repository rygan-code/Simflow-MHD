function _hodge_zero_cell_buffer!(buffer)
    fill!(buffer.qx, zero(FT))
    fill!(buffer.qy, zero(FT))
    fill!(buffer.qz, zero(FT))
    hasproperty(buffer, :cell_vol) && buffer.cell_vol !== nothing &&
        fill!(buffer.cell_vol, zero(FT))
    return nothing
end

function _hodge_zero_face_buffer!(buffer)
    fill!(buffer.gx, zero(FT))
    fill!(buffer.gy, zero(FT))
    fill!(buffer.gz, zero(FT))
    return nothing
end

function _hodge_wrap_local_periodic_cells!(buffer, periodic, nx::Integer, ny::Integer, nz::Integer)
    arrays = (buffer.qx, buffer.qy, buffer.qz, buffer.cell_vol)
    if periodic[1]
        for arr in arrays
            @views arr[1, 2:ny+1, 2:nz+1] .= arr[nx+1, 2:ny+1, 2:nz+1]
            @views arr[nx+2, 2:ny+1, 2:nz+1] .= arr[2, 2:ny+1, 2:nz+1]
        end
    end
    if periodic[2]
        for arr in arrays
            @views arr[1:nx+2, 1, 2:nz+1] .= arr[1:nx+2, ny+1, 2:nz+1]
            @views arr[1:nx+2, ny+2, 2:nz+1] .= arr[1:nx+2, 2, 2:nz+1]
        end
    end
    if periodic[3]
        for arr in arrays
            @views arr[1:nx+2, 1:ny+2, 1] .= arr[1:nx+2, 1:ny+2, nz+1]
            @views arr[1:nx+2, 1:ny+2, nz+2] .= arr[1:nx+2, 1:ny+2, 2]
        end
    end
    return nothing
end

function _hodge_wrap_local_periodic_faces!(buffer, periodic, nx::Integer, ny::Integer, nz::Integer)
    if periodic[2]
        @views buffer.gx[1:nx+1, 1, 2:nz+1] .= buffer.gx[1:nx+1, ny+1, 2:nz+1]
        @views buffer.gx[1:nx+1, ny+2, 2:nz+1] .= buffer.gx[1:nx+1, 2, 2:nz+1]
    end
    if periodic[3]
        @views buffer.gx[1:nx+1, 2:ny+1, 1] .= buffer.gx[1:nx+1, 2:ny+1, nz+1]
        @views buffer.gx[1:nx+1, 2:ny+1, nz+2] .= buffer.gx[1:nx+1, 2:ny+1, 2]
    end
    if periodic[1]
        @views buffer.gy[1, 1:ny+1, 2:nz+1] .= buffer.gy[nx+1, 1:ny+1, 2:nz+1]
        @views buffer.gy[nx+2, 1:ny+1, 2:nz+1] .= buffer.gy[2, 1:ny+1, 2:nz+1]
    end
    if periodic[3]
        @views buffer.gy[2:nx+1, 1:ny+1, 1] .= buffer.gy[2:nx+1, 1:ny+1, nz+1]
        @views buffer.gy[2:nx+1, 1:ny+1, nz+2] .= buffer.gy[2:nx+1, 1:ny+1, 2]
    end
    if periodic[1]
        @views buffer.gz[1, 2:ny+1, 1:nz+1] .= buffer.gz[nx+1, 2:ny+1, 1:nz+1]
        @views buffer.gz[nx+2, 2:ny+1, 1:nz+1] .= buffer.gz[2, 2:ny+1, 1:nz+1]
    end
    if periodic[2]
        @views buffer.gz[2:nx+1, 1, 1:nz+1] .= buffer.gz[2:nx+1, ny+1, 1:nz+1]
        @views buffer.gz[2:nx+1, ny+2, 1:nz+1] .= buffer.gz[2:nx+1, 2, 1:nz+1]
    end
    return nothing
end

function prepare_structured_hodge_covectors!(task, mode::Symbol)
    mode in (:perturbation, :total) || throw(ArgumentError("unknown Hodge prepare mode $mode"))
    hodge_plan = resistive_hodge_halo_plan(task.communication)
    for (_, b) in task.mesh.blocks
        b.Bx_face === nothing && continue
        if mode === :perturbation
            task.operations.compute_resistive_ct_edge_emf!(
                b; reset_edges=true, recompute_face_flux=true, hodge_phase=:prepare_cells,
            )
        else
            task.operations.set_resistive_ct_face_energy!(
                b; additive=false, hodge_phase=:prepare_cells,
            )
        end
    end
    if hodge_plan !== nothing
        sync_ct_resistive_hodge_cell_halo!(task.workspace.resistive_hodge_buffers, hodge_plan)
    end
    for (_, b) in task.mesh.blocks
        b.Bx_face === nothing && continue
        if mode === :perturbation
            task.operations.compute_resistive_ct_edge_emf!(
                b; reset_edges=true, recompute_face_flux=true, hodge_phase=:prepare_faces,
            )
        else
            task.operations.set_resistive_ct_face_energy!(
                b; additive=false, hodge_phase=:prepare_faces,
            )
        end
    end
    if hodge_plan !== nothing
        sync_ct_resistive_hodge_face_halo!(task.workspace.resistive_hodge_buffers, hodge_plan)
    end
    return nothing
end

function snapshot_structured_resistive_edge_emf!(task)
    buffers = hasproperty(task.workspace, :resistive_edge_buffers) ?
        task.workspace.resistive_edge_buffers : nothing
    buffers === nothing && return nothing
    for (bid, b) in task.mesh.blocks
        b.Bx_face === nothing && continue
        haskey(buffers, Int(bid)) || continue
        ebuf = buffers[Int(bid)]
        ebuf.ex .= b.Ex_edge
        ebuf.ey .= b.Ey_edge
        ebuf.ez .= b.Ez_edge
    end
    return nothing
end

function _populate_resistive_cell_emf!(
    workspace, b, ct_background_split_enabled::Bool,
)
    nb_cc = (
        cld(b.Nx+2NG, nthreads[1]), cld(b.Ny+2NG, nthreads[2]),
        cld(b.Nz+2NG, nthreads[3]),
    )
    nb_cell = (
        cld(b.Nx, nthreads[1]), cld(b.Ny, nthreads[2]),
        cld(b.Nz, nthreads[3]),
    )
    resistive_q = b.Q
    resistive_background = b.B0_cell
    if ct_background_split_enabled
        # Reconstruct b=R(phi) from the evolved perturbation faces using
        # the same compact/high-order policy as the CT state cache.  This
        # also gives physical ghosts the magnetic boundary treatment of
        # phi itself, rather than subtracting two independently finalized
        # total/background point states.
        magnetic = resistive_magnetic_state(b)
        resistive_q_scratch = resistive_perturbation_scratch(workspace)
        @gpu_launch threads=nthreads blocks=nb_cc ct_recover_cell_b_kernel!(
            resistive_q_scratch,magnetic.current.x,magnetic.current.y,magnetic.current.z,
            b.Areai,b.nxi,b.nyi,b.nzi,
            b.Areaj,b.nxj,b.nyj,b.nzj,
            b.Areak,b.nxk,b.nyk,b.nzk,
            CT_CELL_B_LSQ2,Int32(b.Nx+2NG),Int32(b.Ny+2NG),
            Int32(b.Nz+2NG),Int32(0),nothing,nothing,nothing,
        )
        @static if ct_cell_b_recovery == CT_CELL_B_POINT6
            magnetic = resistive_magnetic_state(b)
            resistive_q_scratch = resistive_perturbation_scratch(workspace)
            @gpu_launch threads=nthreads blocks=nb_cell ct_recover_cell_b_kernel!(
                resistive_q_scratch,magnetic.current.x,magnetic.current.y,magnetic.current.z,
                b.Areai,b.nxi,b.nyi,b.nzi,
                b.Areaj,b.nxj,b.nyj,b.nzj,
                b.Areak,b.nxk,b.nyk,b.nzk,
                CT_CELL_B_POINT6,Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
                Int32(NG),nothing,nothing,nothing,
            )
        end
        resistive_q = resistive_perturbation_scratch(workspace)
        resistive_background = nothing
    end
    cell_emf = resistive_cell_emf_workspace(workspace)
    @gpu_launch threads=nthreads blocks=nb_cc ct_compute_resistive_cell_emf_kernel!(
        cell_emf.x, cell_emf.y, cell_emf.z, resistive_q,
        b.Areai, b.nxi, b.nyi, b.nzi,
        b.Areaj, b.nxj, b.nyj, b.nzj,
        b.Areak, b.nxk, b.nyk, b.nzk,
        b.Vol,Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),
        resistive_background)
    return (cell_emf, resistive_q, resistive_background)
end

function initialize_structured_resistive_flux_operations!(run_state::StructuredSolverState)
    # Track 2-stage padded covector preparation per block in closure state so
    # resistive_hodge_buffers entries stay pure array NamedTuples.
    hodge_prepared = Dict{Int,Symbol}()

    run_state.compute_resistive_ct_edge_emf! = function(
        b; reset_edges::Bool, recompute_face_flux::Bool, hodge_phase::Symbol=:all,
    )
        nb_cc = (
            cld(b.Nx+2NG, nthreads[1]), cld(b.Ny+2NG, nthreads[2]),
            cld(b.Nz+2NG, nthreads[3]),
        )
        nb_ct = (
            cld(b.Nx+1, nthreads[1]), cld(b.Ny+1, nthreads[2]),
            cld(b.Nz+1, nthreads[3]),
        )
        nb_cell = (
            cld(b.Nx,nthreads[1]),cld(b.Ny,nthreads[2]),
            cld(b.Nz,nthreads[3]),
        )
        @static if CT_RESISTIVE_HODGE_COMPATIBLE
            bid = Int(b.id)
            buffer = resistive_hodge_workspace(run_state.workspace, bid)
            zero_gradient_faces = ct_resistive_zero_gradient_faces(
                bid, run_state.face_bc, (b.rx,b.ry,b.rz),
                Tuple(run_state.Block_Nprocs[bid+1]),
            )
            local_periodic = ct_local_periodic_directions(
                bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC,
            )
            cell_vol = hasproperty(buffer, :cell_vol) ? buffer.cell_vol : nothing
            is_padded = cell_vol !== nothing && size(buffer.qx, 1) == b.Nx + 2
            use_prepared = (hodge_phase === :all && get(hodge_prepared, bid, :none) === :pert_ready)
            if hodge_phase === :prepare_cells || (hodge_phase === :all && !use_prepared)
                is_padded && _hodge_zero_cell_buffer!(buffer)
                magnetic = resistive_magnetic_state(b)
                @gpu_launch threads=nthreads blocks=nb_cell ct_resistive_hodge_cell_covector_kernel!(
                    buffer.qx,buffer.qy,buffer.qz,
                    magnetic.current.x,magnetic.current.y,magnetic.current.z,
                    nothing,nothing,nothing,
                    b.Areai,b.nxi,b.nyi,b.nzi,
                    b.Areaj,b.nxj,b.nyj,b.nzj,
                    b.Areak,b.nxk,b.nyk,b.nzk,b.Vol,
                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),cell_vol)
                is_padded && _hodge_wrap_local_periodic_cells!(
                    buffer, local_periodic, b.Nx, b.Ny, b.Nz,
                )
                if hodge_phase === :prepare_cells
                    hodge_prepared[bid] = :pert_cells
                    return nothing
                end
            end
            if hodge_phase === :prepare_faces || (hodge_phase === :all && !use_prepared)
                is_padded && _hodge_zero_face_buffer!(buffer)
                @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_hodge_face_covector_kernel!(
                    buffer.gx,buffer.gy,buffer.gz,
                    buffer.qx,buffer.qy,buffer.qz,
                    b.Areai,b.nxi,b.nyi,b.nzi,
                    b.Areaj,b.nxj,b.nyj,b.nzj,
                    b.Areak,b.nxk,b.nyk,b.nzk,
                    local_periodic[1],local_periodic[2],local_periodic[3],
                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),cell_vol)
                is_padded && _hodge_wrap_local_periodic_faces!(
                    buffer, local_periodic, b.Nx, b.Ny, b.Nz,
                )
                if hodge_phase === :prepare_faces
                    hodge_prepared[bid] = :pert_ready
                    return nothing
                end
            end
            hodge_phase in (:prepare_cells, :prepare_faces) && return nothing
            hodge_prepared[bid] = :none
            magnetic = resistive_magnetic_state(b)
            @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_hodge_edge_emf_kernel!(
                magnetic.emf.x,magnetic.emf.y,magnetic.emf.z,
                buffer.gx,buffer.gy,buffer.gz,b.Vol,b.x,b.y,b.z,
                local_periodic[1],local_periodic[2],local_periodic[3],
                Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),zero_gradient_faces,
                cell_vol,!reset_edges)
            return nothing
        end
        if reset_edges
            fill!(b.Ex_edge, zero(FT))
            fill!(b.Ey_edge, zero(FT))
            fill!(b.Ez_edge, zero(FT))
        end
        cell_emf, resistive_q, resistive_background = _populate_resistive_cell_emf!(
            run_state.workspace, b, Bool(run_state.ct_background_split_enabled),
        )
        if recompute_face_flux
            nb_visc_i = (
                cld(b.Nx+2NG, run_state.threads_visc_i[1]),
                cld(b.Ny+2NG, run_state.threads_visc_i[2]),
                cld(b.Nz+2NG, run_state.threads_visc_i[3]),
            )
            nb_visc_j = (
                cld(b.Nx+2NG, run_state.threads_visc_j[1]),
                cld(b.Ny+2NG, run_state.threads_visc_j[2]),
                cld(b.Nz+2NG, run_state.threads_visc_j[3]),
            )
            nb_visc_k = (
                cld(b.Nx+2NG, run_state.threads_visc_k[1]),
                cld(b.Ny+2NG, run_state.threads_visc_k[2]),
                cld(b.Nz+2NG, run_state.threads_visc_k[3]),
            )
            face_flux = resistive_face_flux_workspace(run_state.workspace)
            @gpu_launch threads=run_state.threads_visc_i blocks=nb_visc_i viscous_flux_i(
                resistive_q, face_flux.x, b.Areai, b.Areaj, b.Areak,
                b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj,
                b.nxk, b.nyk, b.nzk, b.Vol, b.Nx, b.Ny, b.Nz,
                b.is_interblock,true,resistive_background)
            face_flux = resistive_face_flux_workspace(run_state.workspace)
            @gpu_launch threads=run_state.threads_visc_j blocks=nb_visc_j viscous_flux_j(
                resistive_q, face_flux.y, b.Areai, b.Areaj, b.Areak,
                b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj,
                b.nxk, b.nyk, b.nzk, b.Vol, b.Nx, b.Ny, b.Nz,
                b.is_interblock,true,resistive_background)
            face_flux = resistive_face_flux_workspace(run_state.workspace)
            @gpu_launch threads=run_state.threads_visc_k blocks=nb_visc_k viscous_flux_k(
                resistive_q, face_flux.z, b.Areai, b.Areaj, b.Areak,
                b.nxi, b.nyi, b.nzi, b.nxj, b.nyj, b.nzj,
                b.nxk, b.nyk, b.nzk, b.Vol, b.Nx, b.Ny, b.Nz,
                b.is_interblock,true,resistive_background)
        end
        magnetic = resistive_magnetic_state(b)
        face_flux = resistive_face_flux_workspace(run_state.workspace)
        cell_emf = resistive_cell_emf_workspace(run_state.workspace)
        @gpu_launch threads=nthreads blocks=nb_ct ct_add_resistive_edge_line_emf_kernel!(
            magnetic.emf.x, magnetic.emf.y, magnetic.emf.z,
            face_flux.x, face_flux.y, face_flux.z,
            cell_emf.x, cell_emf.y, cell_emf.z,
            b.Areai, b.nxi, b.nyi, b.nzi,
            b.Areaj, b.nxj, b.nyj, b.nzj,
            b.Areak, b.nxk, b.nyk, b.nzk,
            b.x, b.y, b.z, Int32(b.Nx), Int32(b.Ny), Int32(b.Nz))
        return nothing
    end

    run_state.finalize_local_ct_edge_emf! = function(bid, b;
        metadata=structured_boundary_run_metadata(run_state; phase=:resistive),
    )
        boundary = structured_run_boundary_context(run_state, b, :edge_emf; metadata)
        apply_structured_edge_boundary!(run_state.boundary_provider, boundary)
        local_periodic = ct_local_periodic_directions(
            bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC,
        )
        nb_ct = (
            cld(b.Nx+1, nthreads[1]), cld(b.Ny+1, nthreads[2]),
            cld(b.Nz+1, nthreads[3]),
        )
        magnetic = resistive_magnetic_state(b)
        @gpu_launch threads=nthreads blocks=nb_ct ct_sync_periodic_edge_emf_kernel!(
            magnetic.emf.x, magnetic.emf.y, magnetic.emf.z,
            local_periodic[1], local_periodic[2], local_periodic[3],
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz))
        return local_periodic
    end

    run_state.set_resistive_ct_face_energy! = function(
        b; additive::Bool, hodge_phase::Symbol=:all, edge_emf=nothing,
        consume_prepared::Bool=!additive,
    )
        b.Bx_face === nothing && return nothing
        nb_ct = (
            cld(b.Nx+1, nthreads[1]), cld(b.Ny+1, nthreads[2]),
            cld(b.Nz+1, nthreads[3]),
        )
        @static if CT_RESISTIVE_HODGE_COMPATIBLE
            bid = Int(b.id)
            if hodge_phase === :invalidate
                hodge_prepared[bid] = :none
                return nothing
            end
            buffer = resistive_hodge_workspace(run_state.workspace, bid)
            local_periodic = ct_local_periodic_directions(
                bid,run_state.face_bc,run_state.Block_Nprocs,BC_PERIODIC,
            )
            nb_cell = (
                cld(b.Nx,nthreads[1]),cld(b.Ny,nthreads[2]),
                cld(b.Nz,nthreads[3]),
            )
            cell_vol = hasproperty(buffer, :cell_vol) ? buffer.cell_vol : nothing
            is_padded = cell_vol !== nothing && size(buffer.qx, 1) == b.Nx + 2
            use_prepared = (hodge_phase === :all && get(hodge_prepared, bid, :none) === :total_ready)
            # The resistive edge EMF is the curl response of the evolved
            # perturbation.  Energy is the derivative of total magnetic
            # energy, so rebuild the covectors with the frozen background
            # only after the edge EMF has been finalized and synchronized.
            if hodge_phase === :prepare_cells || (hodge_phase === :all && !use_prepared)
                is_padded && _hodge_zero_cell_buffer!(buffer)
                magnetic = resistive_magnetic_state(b)
                @gpu_launch threads=nthreads blocks=nb_cell ct_resistive_hodge_cell_covector_kernel!(
                    buffer.qx,buffer.qy,buffer.qz,
                    magnetic.current.x,magnetic.current.y,magnetic.current.z,
                    magnetic.background.x,magnetic.background.y,magnetic.background.z,
                    b.Areai,b.nxi,b.nyi,b.nzi,
                    b.Areaj,b.nxj,b.nyj,b.nzj,
                    b.Areak,b.nxk,b.nyk,b.nzk,b.Vol,
                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),cell_vol)
                is_padded && _hodge_wrap_local_periodic_cells!(
                    buffer, local_periodic, b.Nx, b.Ny, b.Nz,
                )
                if hodge_phase === :prepare_cells
                    hodge_prepared[bid] = :total_cells
                    return nothing
                end
            end
            if hodge_phase === :prepare_faces || (hodge_phase === :all && !use_prepared)
                is_padded && _hodge_zero_face_buffer!(buffer)
                @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_hodge_face_covector_kernel!(
                    buffer.gx,buffer.gy,buffer.gz,
                    buffer.qx,buffer.qy,buffer.qz,
                    b.Areai,b.nxi,b.nyi,b.nzi,
                    b.Areaj,b.nxj,b.nyj,b.nzj,
                    b.Areak,b.nxk,b.nyk,b.nzk,
                    local_periodic[1],local_periodic[2],local_periodic[3],
                    Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),cell_vol)
                is_padded && _hodge_wrap_local_periodic_faces!(
                    buffer, local_periodic, b.Nx, b.Ny, b.Nz,
                )
                if hodge_phase === :prepare_faces
                    hodge_prepared[bid] = :total_ready
                    return nothing
                end
            end
            hodge_phase in (:prepare_cells, :prepare_faces) && return nothing
            consume_prepared && (hodge_prepared[bid] = :none)
            magnetic = resistive_magnetic_state(b)
            emf = edge_emf !== nothing ? edge_emf :
                (additive ? resistive_explicit_edge_emf(run_state.workspace, bid, b) : magnetic.emf)
            face_flux = resistive_face_flux_workspace(run_state.workspace)
            @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_hodge_face_energy_kernel!(
                face_flux.x,face_flux.y,face_flux.z,
                buffer.qx,buffer.qy,buffer.qz,
                buffer.gx,buffer.gy,buffer.gz,
                emf.x,emf.y,emf.z,
                b.Areai,b.nxi,b.nyi,b.nzi,
                b.Areaj,b.nxj,b.nyj,b.nzj,
                b.Areak,b.nxk,b.nyk,b.nzk,
                local_periodic[1],local_periodic[2],local_periodic[3],
                Int32(b.Nx),Int32(b.Ny),Int32(b.Nz),cell_vol,additive)
            return nothing
        end
        magnetic = resistive_magnetic_state(b)
        emf = edge_emf !== nothing ? edge_emf :
            (additive ? resistive_explicit_edge_emf(run_state.workspace, b.id, b) : magnetic.emf)
        face_flux = resistive_face_flux_workspace(run_state.workspace)
        @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_energy_flux_i_from_edges_kernel!(
            face_flux.x, b.Q, magnetic.current.x, emf.x, emf.y, emf.z,
            b.Areai, b.nxi, b.nyi, b.nzi, b.x, b.y, b.z,
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), additive,
            magnetic.background.x)
        magnetic = resistive_magnetic_state(b)
        face_flux = resistive_face_flux_workspace(run_state.workspace)
        @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_energy_flux_j_from_edges_kernel!(
            face_flux.y, b.Q, magnetic.current.y, emf.x, emf.y, emf.z,
            b.Areaj, b.nxj, b.nyj, b.nzj, b.x, b.y, b.z,
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), additive,
            magnetic.background.y)
        magnetic = resistive_magnetic_state(b)
        face_flux = resistive_face_flux_workspace(run_state.workspace)
        @gpu_launch threads=nthreads blocks=nb_ct ct_resistive_energy_flux_k_from_edges_kernel!(
            face_flux.z, b.Q, magnetic.current.z, emf.x, emf.y, emf.z,
            b.Areak, b.nxk, b.nyk, b.nzk, b.x, b.y, b.z,
            Int32(b.Nx), Int32(b.Ny), Int32(b.Nz), additive,
            magnetic.background.z)
        return nothing
    end
    return nothing
end
