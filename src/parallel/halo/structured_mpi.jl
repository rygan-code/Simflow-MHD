# Transport facts are package-owned; absent a runtime scope all markers are inert.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end

# MPI ghost cell exchange - supports both GPU-aware and CPU-staged modes
if !isdefined(@__MODULE__, :_halo_failure_domain)
    include(joinpath(@__DIR__, "mpi_overlap_failure.jl"))
end
include(joinpath(@__DIR__, "structured_face_exchange.jl"))
include(joinpath(@__DIR__, "structured_local_halo.jl"))
if !isdefined(@__MODULE__, :_structured_masked_cart_shift)
    include(joinpath(@__DIR__, "structured_rank_halo.jl"))
end

function exchange_ghost(Q, NV, comm_cart, nxp, nyp, nzp, buffers...;
    compute_fn=nothing, kwargs...)
    Simflow.assert_transport_communicator_reusable!(comm_cart;
        context=(operation=:structured_rank_halo,))
    axis_rounds = _structured_rank_halo_rounds(comm_cart, (nxp, nyp, nzp))
    layout = MPI.Cart_get(comm_cart)[1]
    periodic_faces = get(kwargs, :periodic_faces, ntuple(_ -> true, 6))
    rounds = maximum(ntuple(3) do axis
        asymmetric = periodic_faces[2axis-1] != periodic_faces[2axis]
        layout[axis] > 1 || asymmetric ? axis_rounds[axis] : 1
    end)
    for pass in 1:rounds
        _exchange_ghost_pass!(Q, NV, comm_cart, nxp, nyp, nzp, buffers...;
            compute_fn=pass == 1 ? compute_fn : nothing, kwargs...)
    end
    return nothing
end

# Phase B optimization: x+/x-, y+/y- and z+/z- use non-blocking Isend/Irecv
# with separate ± buffers so both directions of each axis execute
# concurrently, saving 1 gpu_sync + MPI overlap. Double-buffered staging
# arrays (`sbuf_*2` / `rbuf_*2`) are required on every call.
# compute_fn(1) runs once after posting and before Waitall on the first remote
# double-buffered axis, or after all copies for a fully local exchange.
# Optional progress_trace(event, axis) records :posted/:interior/:waiting/:finished.
function _exchange_ghost_pass!(Q, NV, comm_cart, nxp, nyp, nzp,
    sbuf_hx, sbuf_dx, rbuf_hx, rbuf_dx,
    sbuf_hy, sbuf_dy, rbuf_hy, rbuf_dy,
    sbuf_hz, sbuf_dz, rbuf_hz, rbuf_dz;
    sbuf_hx2=nothing, sbuf_dx2=nothing, rbuf_hx2=nothing, rbuf_dx2=nothing,
    sbuf_hy2=nothing, sbuf_dy2=nothing, rbuf_hy2=nothing, rbuf_dy2=nothing,
    sbuf_hz2=nothing, sbuf_dz2=nothing, rbuf_hz2=nothing, rbuf_dz2=nothing,
    compute_fn=nothing, progress_trace=nothing, failure_domain=nothing,
    periodic_faces=(true, true, true, true, true, true),
    rank_coords=(0, 0, 0), rank_dims=(1, 1, 1))
    any(isnothing, (
        sbuf_hx2, sbuf_dx2, rbuf_hx2, rbuf_dx2,
        sbuf_hy2, sbuf_dy2, rbuf_hy2, rbuf_dy2,
        sbuf_hz2, sbuf_dz2, rbuf_hz2, rbuf_dz2,
    )) && throw(ArgumentError(
        "exchange_ghost requires double-buffered halo staging arrays (sbuf_*2/rbuf_*2)",
    ))
    transport_buffers = (Q, sbuf_hx, sbuf_dx, rbuf_hx, rbuf_dx,
        sbuf_hy, sbuf_dy, rbuf_hy, rbuf_dy, sbuf_hz, sbuf_dz, rbuf_hz, rbuf_dz,
        sbuf_hx2, sbuf_dx2, rbuf_hx2, rbuf_dx2, sbuf_hy2, sbuf_dy2, rbuf_hy2, rbuf_dy2,
        sbuf_hz2, sbuf_dz2, rbuf_hz2, rbuf_dz2)
    # GPU-aware MPI uses the same nonblocking schedule, with device buffers.
    # The callback is consumed once, after requests are posted on the first
    # active axis. x -> y -> z completion still propagates edge/corner ghosts.
    compute_pending = compute_fn
    failure_domain === nothing && (failure_domain=_halo_failure_domain(comm_cart))
    transport_requests = Any[]
    agreed_callback_failure = false
    try
        failure_domain.status === :available || Simflow._require_mpi_available(
            failure_domain,(operation=:structured_halo_transport,))
        Simflow.assert_transport_communicator_reusable!(comm_cart;
            context=(operation=:structured_halo_transport,))
        # Host staging is checked after the original pack synchronization.
        Simflow.assert_transport_reusable!((sbuf_dx,rbuf_dx,sbuf_dy,rbuf_dy,sbuf_dz,rbuf_dz,
            sbuf_dx2,rbuf_dx2,sbuf_dy2,rbuf_dy2,sbuf_dz2,rbuf_dz2);access=:ordered,
            context=(operation=:structured_halo_staging,))
        local_rank = MPI.Comm_rank(comm_cart)
        if gpu_aware_mpi
            sbuf_hx, rbuf_hx, sbuf_hx2, rbuf_hx2 = sbuf_dx, rbuf_dx, sbuf_dx2, rbuf_dx2
            sbuf_hy, rbuf_hy, sbuf_hy2, rbuf_hy2 = sbuf_dy, rbuf_dy, sbuf_dy2, rbuf_dy2
            sbuf_hz, rbuf_hz, sbuf_hz2, rbuf_hz2 = sbuf_dz, rbuf_dz, sbuf_dz2, rbuf_dz2
        end
        use_async_comm = !gpu_aware_mpi &&
            !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
            isdefined(@__MODULE__, :gpu_comm_stream) &&
            isdefined(@__MODULE__, :gpu_comm_events) &&
            isdefined(@__MODULE__, :structured_copy_halo_d2h_async!) &&
            isdefined(@__MODULE__, :structured_copy_halo_h2d_async!) &&
            isdefined(@__MODULE__, :gpu_event_record!) &&
            isdefined(@__MODULE__, :gpu_event_sync!) &&
            isdefined(@__MODULE__, :gpu_stream_wait_event!) &&
            isdefined(@__MODULE__, :gpu_stream) &&
            (gpu_comm_stream() !== nothing)
        use_default_stream_async = !use_async_comm && !gpu_aware_mpi &&
            !(isdefined(@__MODULE__, :USE_CPU) && getfield(@__MODULE__, :USE_CPU)) &&
            isdefined(@__MODULE__, :structured_copy_halo_d2h_async!) &&
            isdefined(@__MODULE__, :structured_copy_halo_h2d_async!)
        cstream = use_async_comm ? gpu_comm_stream() : nothing
        pack_ev, dma_ev = use_async_comm ? gpu_comm_events() : (nothing, nothing)
        h2d_ev = if use_async_comm
            ev = isdefined(@__MODULE__, :gpu_comm_h2d_event) ? gpu_comm_h2d_event() : nothing
            ev === nothing ? dma_ev : ev
        else
            nothing
        end

        nthreadsx = (NG, 8, 8)
        nthreadsy = (8, NG, 8)
        nthreadsz = (8, 8, NG)

        nblocksx = (1, cld((nyp + 2 * NG), 8), cld((nzp + 2 * NG), 8))
        nblocksy = (cld((nxp + 2 * NG), 8), 1, cld((nzp + 2 * NG), 8))
        nblocksz = (cld((nxp + 2 * NG), 8), cld((nyp + 2 * NG), 8), 1)

        # ═══ x+/x- pipelined non-blocking exchange ═══
        src_xp, dst_xp = _structured_masked_cart_shift(
            comm_cart, 0, 1, periodic_faces, rank_coords, rank_dims,
        )
        src_xm, dst_xm = _structured_masked_cart_shift(
            comm_cart, 0, -1, periodic_faces, rank_coords, rank_dims,
        )
        has_xp = (src_xp != MPI.PROC_NULL || dst_xp != MPI.PROC_NULL)
        has_xm = (src_xm != MPI.PROC_NULL || dst_xm != MPI.PROC_NULL)

        # Pipelined non-blocking x+/x- exchange
        use_pipeline = has_xp || has_xm

        axis_failure=nothing
        deferred_unpack=nothing
        axis_transport=nothing
        local_x = src_xp == dst_xp == src_xm == dst_xm == local_rank
        if local_x
            transport = Simflow.begin_transport!(comm_cart;buffer_refs=transport_buffers,
                mode=:local_device,device_required=true,context=(operation=:structured_local_halo,axis=1))
            Simflow.set_transport_reuse_resources!(transport;ordered_refs=(Q,))
            Simflow.mark_transport_posted!(transport)
            Simflow.mark_transport_mpi_complete!(transport)
            structured_local_periodic_axis!(Q, NV, nxp, nyp, nzp, Val(1))
            Simflow.mark_transport_device_enqueued!(transport;stream=:default)
            progress_trace === nothing || progress_trace(:local_copy, 1)
        elseif use_pipeline
            reqs = MPI.Request[]
            push!(transport_requests,reqs)
            context=(operation=:structured_halo,stage=1)
            buffer_refs=(Q,sbuf_hx,rbuf_hx,sbuf_hy,rbuf_hy,sbuf_hz,rbuf_hz,
                sbuf_hx2,rbuf_hx2,sbuf_hy2,rbuf_hy2,sbuf_hz2,rbuf_hz2)
            transport = Simflow.begin_transport!(comm_cart; requests=reqs,
                buffer_refs=transport_buffers, mode=gpu_aware_mpi ? :gpu_aware : :host_staged,
                device_required=true, context=context)
            axis_transport=transport
            Simflow.set_transport_reuse_resources!(transport;
                ordered_refs=(Q,sbuf_dx,rbuf_dx,sbuf_dx2,rbuf_dx2))
            # Step 1: Launch both pack kernels (no sync between them)
            if has_xp && dst_xp != MPI.PROC_NULL
                @gpu_launch threads=nthreadsx blocks=nblocksx pack_R(sbuf_dx, Q, NV, nxp, nyp, nzp)
            end
            if has_xm && dst_xm != MPI.PROC_NULL
                @gpu_launch threads=nthreadsx blocks=nblocksx pack_L(sbuf_dx2, Q, NV, nxp, nyp, nzp)
            end

            if use_async_comm
                # Stage D2H on the dedicated comm stream ordered after default-stream
                # packs via events, keeping concurrent compute_stream work unstalled.
                gpu_event_record!(pack_ev)
                gpu_stream_wait_event!(cstream, pack_ev)
                if has_xp && dst_xp != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hx, sbuf_dx, NV; stream=cstream)
                end
                if has_xm && dst_xm != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hx2, sbuf_dx2, NV; stream=cstream)
                end
                gpu_event_record!(dma_ev, cstream)
                gpu_event_sync!(dma_ev)
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((sbuf_hx,rbuf_hx,sbuf_hx2,rbuf_hx2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=1))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hx,rbuf_hx,sbuf_hx2,rbuf_hx2),
                    reader_refs=(rbuf_hx,rbuf_hx2))
            elseif use_default_stream_async
                Simflow.assert_transport_reusable!((sbuf_hx,sbuf_hx2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=1))
                if has_xp && dst_xp != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hx, sbuf_dx, NV; stream=nothing)
                end
                if has_xm && dst_xm != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hx2, sbuf_dx2, NV; stream=nothing)
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((sbuf_hx,rbuf_hx,sbuf_hx2,rbuf_hx2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=1))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hx,rbuf_hx,sbuf_hx2,rbuf_hx2),
                    reader_refs=(rbuf_hx,rbuf_hx2))
            else
                # Step 2: Single gpu_sync for both packs
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                gpu_aware_mpi || Simflow.assert_transport_reusable!((sbuf_hx,rbuf_hx,sbuf_hx2,rbuf_hx2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=1))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hx,rbuf_hx,sbuf_hx2,rbuf_hx2),
                    reader_refs=gpu_aware_mpi ? () : (rbuf_hx,rbuf_hx2))

                # Step 3: D2H both directions
                if has_xp && dst_xp != MPI.PROC_NULL; gpu_aware_mpi || structured_copy_halo!(sbuf_hx, sbuf_dx, NV); end
                if has_xm && dst_xm != MPI.PROC_NULL; gpu_aware_mpi || structured_copy_halo!(sbuf_hx2, sbuf_dx2, NV); end
            end

            # Step 4: Non-blocking MPI sends/receives (both directions simultaneously)
            _post_halo_batch!(reqs,failure_domain,context,buffer_refs;transport=transport) do
                if has_xp
                    push!(reqs, MPI.Isend(structured_active_halo_buffer(sbuf_hx, NV), comm_cart; dest=dst_xp, tag=9901))
                    push!(reqs, MPI.Irecv!(structured_active_halo_buffer(rbuf_hx, NV), comm_cart; source=src_xp, tag=9901))
                end
                if has_xm
                    push!(reqs, MPI.Isend(structured_active_halo_buffer(sbuf_hx2, NV), comm_cart; dest=dst_xm, tag=9902))
                    push!(reqs, MPI.Irecv!(structured_active_halo_buffer(rbuf_hx2, NV), comm_cart; source=src_xm, tag=9902))
                end

            end

            axis_failure=_complete_halo_batch!(reqs,failure_domain,context,buffer_refs;transport=transport,
                on_finished=() -> (progress_trace===nothing || progress_trace(:finished,1))) do
                progress_trace === nothing || progress_trace(:posted, 1)
                if compute_pending !== nothing
                    progress_trace === nothing || progress_trace(:interior, 1)
                    compute_pending(1)
                    compute_pending = nothing
                end
                progress_trace === nothing || progress_trace(:waiting, 1)
            end


            deferred_unpack=let transport=transport
                () -> begin
                    # Step 7: H2D + unpack both directions
                    if use_async_comm
                        any_h2d = false
                        if has_xp && src_xp != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dx, rbuf_hx, NV; stream=cstream)
                            any_h2d = true
                        end
                        if has_xm && src_xm != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dx2, rbuf_hx2, NV; stream=cstream)
                            any_h2d = true
                        end
                        if any_h2d
                            gpu_event_record!(h2d_ev, cstream)
                            gpu_stream_wait_event!(gpu_stream(), h2d_ev)
                        end
                        if has_xp && src_xp != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsx blocks=nblocksx unpack_L(rbuf_dx, Q, NV, nxp, nyp, nzp)
                        end
                        if has_xm && src_xm != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsx blocks=nblocksx unpack_R(rbuf_dx2, Q, NV, nxp, nyp, nzp)
                        end
                    elseif use_default_stream_async
                        if has_xp && src_xp != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dx, rbuf_hx, NV; stream=nothing)
                        end
                        if has_xm && src_xm != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dx2, rbuf_hx2, NV; stream=nothing)
                        end
                        if has_xp && src_xp != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsx blocks=nblocksx unpack_L(rbuf_dx, Q, NV, nxp, nyp, nzp)
                        end
                        if has_xm && src_xm != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsx blocks=nblocksx unpack_R(rbuf_dx2, Q, NV, nxp, nyp, nzp)
                        end
                    else
                        if has_xp && src_xp != MPI.PROC_NULL
                            gpu_aware_mpi || structured_copy_halo!(rbuf_dx, rbuf_hx, NV)
                            @gpu_launch threads=nthreadsx blocks=nblocksx unpack_L(rbuf_dx, Q, NV, nxp, nyp, nzp)
                        end
                        if has_xm && src_xm != MPI.PROC_NULL
                            gpu_aware_mpi || structured_copy_halo!(rbuf_dx2, rbuf_hx2, NV)
                            @gpu_launch threads=nthreadsx blocks=nblocksx unpack_R(rbuf_dx2, Q, NV, nxp, nyp, nzp)
                        end
                    end
                    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
                end
            end
        end

        try
            _agree_halo_callback!(failure_domain,axis_failure,(operation=:structured_halo,stage=1))
        catch
            if failure_domain.status===:failed && isempty(failure_domain.pending)
                agreed_callback_failure=true
                if axis_transport!==nothing && !axis_transport.released &&
                   axis_transport.posted && axis_transport.mpi_complete &&
                   !axis_transport.device_enqueued && !axis_transport.unknown &&
                   axis_transport.failure===nothing
                    Simflow.discard_transport_receive!(axis_transport)
                end
            end
            rethrow()
        end
        deferred_unpack===nothing || deferred_unpack()

        # ═══ y+/y- pipelined non-blocking exchange ═══
        src_yp, dst_yp = _structured_masked_cart_shift(
            comm_cart, 1, 1, periodic_faces, rank_coords, rank_dims,
        )
        src_ym, dst_ym = _structured_masked_cart_shift(
            comm_cart, 1, -1, periodic_faces, rank_coords, rank_dims,
        )
        has_yp = (src_yp != MPI.PROC_NULL || dst_yp != MPI.PROC_NULL)
        has_ym = (src_ym != MPI.PROC_NULL || dst_ym != MPI.PROC_NULL)

        # Pipelined non-blocking y+/y- exchange
        use_y_pipeline = has_yp || has_ym

        axis_failure=nothing
        deferred_unpack=nothing
        axis_transport=nothing
        local_y = src_yp == dst_yp == src_ym == dst_ym == local_rank
        if local_y
            transport = Simflow.begin_transport!(comm_cart;buffer_refs=transport_buffers,
                mode=:local_device,device_required=true,context=(operation=:structured_local_halo,axis=2))
            Simflow.set_transport_reuse_resources!(transport;ordered_refs=(Q,))
            Simflow.mark_transport_posted!(transport)
            Simflow.mark_transport_mpi_complete!(transport)
            structured_local_periodic_axis!(Q, NV, nxp, nyp, nzp, Val(2))
            Simflow.mark_transport_device_enqueued!(transport;stream=:default)
            progress_trace === nothing || progress_trace(:local_copy, 2)
        elseif use_y_pipeline
            reqs_y = MPI.Request[]
            push!(transport_requests,reqs_y)
            context=(operation=:structured_halo,stage=2)
            buffer_refs=(Q,sbuf_hx,rbuf_hx,sbuf_hy,rbuf_hy,sbuf_hz,rbuf_hz,
                sbuf_hx2,rbuf_hx2,sbuf_hy2,rbuf_hy2,sbuf_hz2,rbuf_hz2)
            transport = Simflow.begin_transport!(comm_cart; requests=reqs_y,
                buffer_refs=transport_buffers, mode=gpu_aware_mpi ? :gpu_aware : :host_staged,
                device_required=true, context=context)
            axis_transport=transport
            Simflow.set_transport_reuse_resources!(transport;
                ordered_refs=(Q,sbuf_dy,rbuf_dy,sbuf_dy2,rbuf_dy2))
            # Step 1: Launch both pack kernels (no sync between them)
            if has_yp && dst_yp != MPI.PROC_NULL
                @gpu_launch threads=nthreadsy blocks=nblocksy pack_U(sbuf_dy, Q, NV, nxp, nyp, nzp)
            end
            if has_ym && dst_ym != MPI.PROC_NULL
                @gpu_launch threads=nthreadsy blocks=nblocksy pack_D(sbuf_dy2, Q, NV, nxp, nyp, nzp)
            end

            if use_async_comm
                # Stage D2H on the dedicated comm stream ordered after default-stream
                # packs via events, keeping concurrent compute_stream work unstalled.
                gpu_event_record!(pack_ev)
                gpu_stream_wait_event!(cstream, pack_ev)
                if has_yp && dst_yp != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hy, sbuf_dy, NV; stream=cstream)
                end
                if has_ym && dst_ym != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hy2, sbuf_dy2, NV; stream=cstream)
                end
                gpu_event_record!(dma_ev, cstream)
                gpu_event_sync!(dma_ev)
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((sbuf_hy,rbuf_hy,sbuf_hy2,rbuf_hy2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=2))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hy,rbuf_hy,sbuf_hy2,rbuf_hy2),
                    reader_refs=(rbuf_hy,rbuf_hy2))
            elseif use_default_stream_async
                Simflow.assert_transport_reusable!((sbuf_hy,sbuf_hy2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=2))
                if has_yp && dst_yp != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hy, sbuf_dy, NV; stream=nothing)
                end
                if has_ym && dst_ym != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hy2, sbuf_dy2, NV; stream=nothing)
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((sbuf_hy,rbuf_hy,sbuf_hy2,rbuf_hy2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=2))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hy,rbuf_hy,sbuf_hy2,rbuf_hy2),
                    reader_refs=(rbuf_hy,rbuf_hy2))
            else
                # Step 2: Single gpu_sync for both packs
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                gpu_aware_mpi || Simflow.assert_transport_reusable!((sbuf_hy,rbuf_hy,sbuf_hy2,rbuf_hy2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=2))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hy,rbuf_hy,sbuf_hy2,rbuf_hy2),
                    reader_refs=gpu_aware_mpi ? () : (rbuf_hy,rbuf_hy2))

                # Step 3: D2H both directions
                if has_yp && dst_yp != MPI.PROC_NULL; gpu_aware_mpi || structured_copy_halo!(sbuf_hy, sbuf_dy, NV); end
                if has_ym && dst_ym != MPI.PROC_NULL; gpu_aware_mpi || structured_copy_halo!(sbuf_hy2, sbuf_dy2, NV); end
            end

            # Step 4: Non-blocking MPI sends/receives (both directions simultaneously)
            _post_halo_batch!(reqs_y,failure_domain,context,buffer_refs;transport=transport) do
                if has_yp
                    push!(reqs_y, MPI.Isend(structured_active_halo_buffer(sbuf_hy, NV), comm_cart; dest=dst_yp, tag=9903))
                    push!(reqs_y, MPI.Irecv!(structured_active_halo_buffer(rbuf_hy, NV), comm_cart; source=src_yp, tag=9903))
                end
                if has_ym
                    push!(reqs_y, MPI.Isend(structured_active_halo_buffer(sbuf_hy2, NV), comm_cart; dest=dst_ym, tag=9904))
                    push!(reqs_y, MPI.Irecv!(structured_active_halo_buffer(rbuf_hy2, NV), comm_cart; source=src_ym, tag=9904))
                end

            end

            axis_failure=_complete_halo_batch!(reqs_y,failure_domain,context,buffer_refs;transport=transport,
                on_finished=() -> (progress_trace===nothing || progress_trace(:finished,2))) do
                progress_trace === nothing || progress_trace(:posted, 2)
                if compute_pending !== nothing
                    progress_trace === nothing || progress_trace(:interior, 2)
                    compute_pending(1)
                    compute_pending = nothing
                end
                progress_trace === nothing || progress_trace(:waiting, 2)
            end


            deferred_unpack=let transport=transport
                () -> begin
                    # Step 6: H2D + unpack both directions
                    if use_async_comm
                        any_h2d = false
                        if has_yp && src_yp != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dy, rbuf_hy, NV; stream=cstream)
                            any_h2d = true
                        end
                        if has_ym && src_ym != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dy2, rbuf_hy2, NV; stream=cstream)
                            any_h2d = true
                        end
                        if any_h2d
                            gpu_event_record!(h2d_ev, cstream)
                            gpu_stream_wait_event!(gpu_stream(), h2d_ev)
                        end
                        if has_yp && src_yp != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsy blocks=nblocksy unpack_D(rbuf_dy, Q, NV, nxp, nyp, nzp)
                        end
                        if has_ym && src_ym != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsy blocks=nblocksy unpack_U(rbuf_dy2, Q, NV, nxp, nyp, nzp)
                        end
                    elseif use_default_stream_async
                        if has_yp && src_yp != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dy, rbuf_hy, NV; stream=nothing)
                        end
                        if has_ym && src_ym != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dy2, rbuf_hy2, NV; stream=nothing)
                        end
                        if has_yp && src_yp != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsy blocks=nblocksy unpack_D(rbuf_dy, Q, NV, nxp, nyp, nzp)
                        end
                        if has_ym && src_ym != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsy blocks=nblocksy unpack_U(rbuf_dy2, Q, NV, nxp, nyp, nzp)
                        end
                    else
                        if has_yp && src_yp != MPI.PROC_NULL
                            gpu_aware_mpi || structured_copy_halo!(rbuf_dy, rbuf_hy, NV)
                            @gpu_launch threads=nthreadsy blocks=nblocksy unpack_D(rbuf_dy, Q, NV, nxp, nyp, nzp)
                        end
                        if has_ym && src_ym != MPI.PROC_NULL
                            gpu_aware_mpi || structured_copy_halo!(rbuf_dy2, rbuf_hy2, NV)
                            @gpu_launch threads=nthreadsy blocks=nblocksy unpack_U(rbuf_dy2, Q, NV, nxp, nyp, nzp)
                        end
                    end
                    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
                end
            end
        end

        try
            _agree_halo_callback!(failure_domain,axis_failure,(operation=:structured_halo,stage=2))
        catch
            if failure_domain.status===:failed && isempty(failure_domain.pending)
                agreed_callback_failure=true
                if axis_transport!==nothing && !axis_transport.released &&
                   axis_transport.posted && axis_transport.mpi_complete &&
                   !axis_transport.device_enqueued && !axis_transport.unknown &&
                   axis_transport.failure===nothing
                    Simflow.discard_transport_receive!(axis_transport)
                end
            end
            rethrow()
        end
        deferred_unpack===nothing || deferred_unpack()

        # ═══ z+/z- pipelined non-blocking exchange ═══
        src_zp, dst_zp = _structured_masked_cart_shift(
            comm_cart, 2, 1, periodic_faces, rank_coords, rank_dims,
        )
        src_zm, dst_zm = _structured_masked_cart_shift(
            comm_cart, 2, -1, periodic_faces, rank_coords, rank_dims,
        )
        has_zp = (src_zp != MPI.PROC_NULL || dst_zp != MPI.PROC_NULL)
        has_zm = (src_zm != MPI.PROC_NULL || dst_zm != MPI.PROC_NULL)

        # Pipelined non-blocking z+/z- exchange
        use_z_pipeline = has_zp || has_zm

        axis_failure=nothing
        deferred_unpack=nothing
        axis_transport=nothing
        local_z = src_zp == dst_zp == src_zm == dst_zm == local_rank
        if local_z
            transport = Simflow.begin_transport!(comm_cart;buffer_refs=transport_buffers,
                mode=:local_device,device_required=true,context=(operation=:structured_local_halo,axis=3))
            Simflow.set_transport_reuse_resources!(transport;ordered_refs=(Q,))
            Simflow.mark_transport_posted!(transport)
            Simflow.mark_transport_mpi_complete!(transport)
            structured_local_periodic_axis!(Q, NV, nxp, nyp, nzp, Val(3))
            Simflow.mark_transport_device_enqueued!(transport;stream=:default)
            progress_trace === nothing || progress_trace(:local_copy, 3)
        elseif use_z_pipeline
            reqs_z = MPI.Request[]
            push!(transport_requests,reqs_z)
            context=(operation=:structured_halo,stage=3)
            buffer_refs=(Q,sbuf_hx,rbuf_hx,sbuf_hy,rbuf_hy,sbuf_hz,rbuf_hz,
                sbuf_hx2,rbuf_hx2,sbuf_hy2,rbuf_hy2,sbuf_hz2,rbuf_hz2)
            transport = Simflow.begin_transport!(comm_cart; requests=reqs_z,
                buffer_refs=transport_buffers, mode=gpu_aware_mpi ? :gpu_aware : :host_staged,
                device_required=true, context=context)
            axis_transport=transport
            Simflow.set_transport_reuse_resources!(transport;
                ordered_refs=(Q,sbuf_dz,rbuf_dz,sbuf_dz2,rbuf_dz2))
            # Step 1: Launch both pack kernels (no sync between them)
            if has_zp && dst_zp != MPI.PROC_NULL
                @gpu_launch threads=nthreadsz blocks=nblocksz pack_F(sbuf_dz, Q, NV, nxp, nyp, nzp)
            end
            if has_zm && dst_zm != MPI.PROC_NULL
                @gpu_launch threads=nthreadsz blocks=nblocksz pack_B(sbuf_dz2, Q, NV, nxp, nyp, nzp)
            end

            if use_async_comm
                # Stage D2H on the dedicated comm stream ordered after default-stream
                # packs via events, keeping concurrent compute_stream work unstalled.
                gpu_event_record!(pack_ev)
                gpu_stream_wait_event!(cstream, pack_ev)
                if has_zp && dst_zp != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hz, sbuf_dz, NV; stream=cstream)
                end
                if has_zm && dst_zm != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hz2, sbuf_dz2, NV; stream=cstream)
                end
                gpu_event_record!(dma_ev, cstream)
                gpu_event_sync!(dma_ev)
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((sbuf_hz,rbuf_hz,sbuf_hz2,rbuf_hz2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=3))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hz,rbuf_hz,sbuf_hz2,rbuf_hz2),
                    reader_refs=(rbuf_hz,rbuf_hz2))
            elseif use_default_stream_async
                Simflow.assert_transport_reusable!((sbuf_hz,sbuf_hz2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=3))
                if has_zp && dst_zp != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hz, sbuf_dz, NV; stream=nothing)
                end
                if has_zm && dst_zm != MPI.PROC_NULL
                    structured_copy_halo_d2h_async!(sbuf_hz2, sbuf_dz2, NV; stream=nothing)
                end
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                Simflow.assert_transport_reusable!((sbuf_hz,rbuf_hz,sbuf_hz2,rbuf_hz2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=3))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hz,rbuf_hz,sbuf_hz2,rbuf_hz2),
                    reader_refs=(rbuf_hz,rbuf_hz2))
            else
                # Step 2: Single gpu_sync for both packs
                gpu_sync()
                Simflow.mark_transport_synchronized!(;stream=:default)
                gpu_aware_mpi || Simflow.assert_transport_reusable!((sbuf_hz,rbuf_hz,sbuf_hz2,rbuf_hz2);
                    access=:host,context=(operation=:structured_halo_host_staging,axis=3))
                Simflow.set_transport_reuse_resources!(transport;
                    mpi_refs=(sbuf_hz,rbuf_hz,sbuf_hz2,rbuf_hz2),
                    reader_refs=gpu_aware_mpi ? () : (rbuf_hz,rbuf_hz2))

                # Step 3: D2H both directions
                if has_zp && dst_zp != MPI.PROC_NULL; gpu_aware_mpi || structured_copy_halo!(sbuf_hz, sbuf_dz, NV); end
                if has_zm && dst_zm != MPI.PROC_NULL; gpu_aware_mpi || structured_copy_halo!(sbuf_hz2, sbuf_dz2, NV); end
            end

            # Step 4: Non-blocking MPI sends/receives (both directions simultaneously)
            _post_halo_batch!(reqs_z,failure_domain,context,buffer_refs;transport=transport) do
                if has_zp
                    push!(reqs_z, MPI.Isend(structured_active_halo_buffer(sbuf_hz, NV), comm_cart; dest=dst_zp, tag=9905))
                    push!(reqs_z, MPI.Irecv!(structured_active_halo_buffer(rbuf_hz, NV), comm_cart; source=src_zp, tag=9905))
                end
                if has_zm
                    push!(reqs_z, MPI.Isend(structured_active_halo_buffer(sbuf_hz2, NV), comm_cart; dest=dst_zm, tag=9906))
                    push!(reqs_z, MPI.Irecv!(structured_active_halo_buffer(rbuf_hz2, NV), comm_cart; source=src_zm, tag=9906))
                end

            end

            axis_failure=_complete_halo_batch!(reqs_z,failure_domain,context,buffer_refs;transport=transport,
                on_finished=() -> (progress_trace===nothing || progress_trace(:finished,3))) do
                progress_trace === nothing || progress_trace(:posted, 3)
                if compute_pending !== nothing
                    progress_trace === nothing || progress_trace(:interior, 3)
                    compute_pending(1)
                    compute_pending = nothing
                end
                progress_trace === nothing || progress_trace(:waiting, 3)
            end


            deferred_unpack=let transport=transport
                () -> begin
                    # Step 6: H2D + unpack both directions
                    if use_async_comm
                        any_h2d = false
                        if has_zp && src_zp != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dz, rbuf_hz, NV; stream=cstream)
                            any_h2d = true
                        end
                        if has_zm && src_zm != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dz2, rbuf_hz2, NV; stream=cstream)
                            any_h2d = true
                        end
                        if any_h2d
                            gpu_event_record!(h2d_ev, cstream)
                            gpu_stream_wait_event!(gpu_stream(), h2d_ev)
                        end
                        if has_zp && src_zp != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsz blocks=nblocksz unpack_B(rbuf_dz, Q, NV, nxp, nyp, nzp)
                        end
                        if has_zm && src_zm != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsz blocks=nblocksz unpack_F(rbuf_dz2, Q, NV, nxp, nyp, nzp)
                        end
                    elseif use_default_stream_async
                        if has_zp && src_zp != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dz, rbuf_hz, NV; stream=nothing)
                        end
                        if has_zm && src_zm != MPI.PROC_NULL
                            structured_copy_halo_h2d_async!(rbuf_dz2, rbuf_hz2, NV; stream=nothing)
                        end
                        if has_zp && src_zp != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsz blocks=nblocksz unpack_B(rbuf_dz, Q, NV, nxp, nyp, nzp)
                        end
                        if has_zm && src_zm != MPI.PROC_NULL
                            @gpu_launch threads=nthreadsz blocks=nblocksz unpack_F(rbuf_dz2, Q, NV, nxp, nyp, nzp)
                        end
                    else
                        if has_zp && src_zp != MPI.PROC_NULL
                            gpu_aware_mpi || structured_copy_halo!(rbuf_dz, rbuf_hz, NV)
                            @gpu_launch threads=nthreadsz blocks=nblocksz unpack_B(rbuf_dz, Q, NV, nxp, nyp, nzp)
                        end
                        if has_zm && src_zm != MPI.PROC_NULL
                            gpu_aware_mpi || structured_copy_halo!(rbuf_dz2, rbuf_hz2, NV)
                            @gpu_launch threads=nthreadsz blocks=nblocksz unpack_F(rbuf_dz2, Q, NV, nxp, nyp, nzp)
                        end
                    end
                    Simflow.mark_transport_device_enqueued!(transport;stream=:default)
                end
            end
        end
        try
            _agree_halo_callback!(failure_domain,axis_failure,(operation=:structured_halo,stage=3))
        catch
            if failure_domain.status===:failed && isempty(failure_domain.pending)
                agreed_callback_failure=true
                if axis_transport!==nothing && !axis_transport.released &&
                   axis_transport.posted && axis_transport.mpi_complete &&
                   !axis_transport.device_enqueued && !axis_transport.unknown &&
                   axis_transport.failure===nothing
                    Simflow.discard_transport_receive!(axis_transport)
                end
            end
            rethrow()
        end
        deferred_unpack===nothing || deferred_unpack()
        # Fully local halos post no MPI requests. Preserve the once-only interior
        # callback contract for callers supplying double buffers and an overlap job.
        local_callback_error=nothing
        try
        if compute_pending !== nothing && (local_x || local_y || local_z)
            gpu_sync()
            Simflow.mark_transport_synchronized!(;stream=:default)
            first_local_axis = local_x ? 1 : local_y ? 2 : 3
            progress_trace === nothing || progress_trace(:interior, first_local_axis)
            compute_pending(1)
        end
        catch error
            local_callback_error=error
        end
        try
            _agree_halo_callback!(failure_domain,local_callback_error,(operation=:structured_halo_local,))
        catch
            if failure_domain.status===:failed && isempty(failure_domain.pending)
                agreed_callback_failure=true
            end
            rethrow()
        end
        return nothing
    catch error
        if !agreed_callback_failure
            Simflow.retain_failed_transport!(comm_cart,transport_requests,transport_buffers,error;
                context=(operation=:structured_halo_transport,))
        end
        if failure_domain.status===:available
            _mark_mpi_unusable!(failure_domain,error,catch_backtrace();
                context=(operation=:structured_halo_transport,),buffer_refs=(Q,),
                post_complete=false)
        end
        rethrow()
    end
end


function pack_R(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > NG || j > nyp + 2 * NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds buf[i, j, k, n] = Q[nxp+i, j, k, n]
    end
    return
end

function pack_U(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds buf[i, j, k, n] = Q[i, nyp+j, k, n]
    end
    return
end

function pack_F(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > nyp + 2 * NG || k > NG
        return
    end

    for n = 1:NV
        @inbounds buf[i, j, k, n] = Q[i, j, nzp+k, n]
    end
    return
end

function pack_L(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > NG || j > nyp + 2 * NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds buf[i, j, k, n] = Q[NG+i, j, k, n]
    end
    return
end

function pack_D(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds buf[i, j, k, n] = Q[i, NG+j, k, n]
    end
    return
end

function pack_B(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > nyp + 2 * NG || k > NG
        return
    end

    for n = 1:NV
        @inbounds buf[i, j, k, n] = Q[i, j, NG+k, n]
    end
    return
end

function unpack_L(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > NG || j > nyp + 2 * NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds Q[i, j, k, n] = buf[i, j, k, n]
    end
    return
end

function unpack_D(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds Q[i, j, k, n] = buf[i, j, k, n]
    end
    return
end

function unpack_B(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > nyp + 2 * NG || k > NG
        return
    end

    for n = 1:NV
        @inbounds Q[i, j, k, n] = buf[i, j, k, n]
    end
    return
end

function unpack_R(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > NG || j > nyp + 2 * NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds Q[i+nxp+NG, j, k, n] = buf[i, j, k, n]
    end
    return
end

function unpack_U(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > NG || k > nzp + 2 * NG
        return
    end

    for n = 1:NV
        @inbounds Q[i, j+nyp+NG, k, n] = buf[i, j, k, n]
    end
    return
end

function unpack_F(buf, Q, NV, nxp, nyp, nzp)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    j = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    k = (blockIdx().z - Int32(1)) * blockDim().z + threadIdx().z

    if i > nxp + 2 * NG || j > nyp + 2 * NG || k > NG
        return
    end

    for n = 1:NV
        @inbounds Q[i, j, k+nzp+NG, n] = buf[i, j, k, n]
    end
    return
end


include(joinpath(@__DIR__, "structured_mpi_interblock_ghost.jl"))
include(joinpath(@__DIR__, "structured_mpi_metric_sync.jl"))
