function plotFile_multiblock(
    tt, time, blocks, world_rank, Nblocks, Block_Nprocs, block_comms;
    force::Bool=false,
)
    if plt_out && (force || (step_plt > 0 && tt % step_plt == 0) || tt == maxStep)
        # Fix NFS/GPFS directory creation latency by running mkpath on all ranks
        plt_dir_err = try
            mkpath(structured_plot_directory())
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(plt_dir_err, "Plot output directory setup failed at step $tt")
        xdmf_enabled = Bool(_structured_config_value(:plt_xdmf, true))
        if xdmf_enabled
            xdmf_err = nothing
            if world_rank == 0
                try
                    nblocks_total = (isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing) ? 2 * Nblocks : Nblocks
                    write_XDMF_multiblock(tt, time, nblocks_total)
                catch err
                    xdmf_err = err
                end
            end
            xdmf_flag = xdmf_err === nothing ? 0 : 1
            xdmf_failed = MPI.Comm_size(MPI.COMM_WORLD) == 1 ? xdmf_flag : MPI.Allreduce(xdmf_flag, +, MPI.COMM_WORLD)
            if xdmf_failed != 0
                xdmf_err !== nothing ? throw(xdmf_err) : error("Rank-0 XDMF metadata write failed at step $tt")
            end
        end
        # Ensure directory is ready
        MPI.Barrier(MPI.COMM_WORLD)

        # Phase 1: detach all local host payloads before opening any collective HDF5 file.
        payloads = Dict{Int,Any}()
        prep_err = try
            for bid in sort!(collect(keys(blocks)))
                haskey(block_comms, bid) || error("Missing plot communicator for block $bid")
                payloads[bid] = _prepare_plt_for_block(blocks[bid], Nblocks)
            end
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(prep_err, "Plot payload preparation failed at step $tt")

        # ─── 1. Write Main-flow blocks (0 to Nblocks-1) ───
        for bid in 0:(Nblocks - 1)
            block_err = try
                if haskey(payloads, bid)
                    _write_plt_for_block(
                        tt, blocks[bid], block_comms[bid], Nblocks;
                        payload=payloads[bid],
                    )
                end
                nothing
            catch err
                err
            end
            _checkpoint_collective_check(block_err, "Plot main-block write failed at step $tt")
        end
        # Barrier: ensure all nodes finish writing main blocks before proceeding
        MPI.Barrier(MPI.COMM_WORLD)

        # ─── 2. Write Precursor Blocks (Nblocks to 2*Nblocks-1) ───
        if isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
            for bid in Nblocks:(2 * Nblocks - 1)
                block_err = try
                    if haskey(payloads, bid)
                        _write_plt_for_block(
                            tt, blocks[bid], block_comms[bid], Nblocks;
                            payload=payloads[bid],
                        )
                    end
                    nothing
                catch err
                    err
                end
                _checkpoint_collective_check(block_err, "Plot precursor-block write failed at step $tt")
            end
            # Barrier: ensure all nodes finish writing precursor blocks
            MPI.Barrier(MPI.COMM_WORLD)
        end
    end
end

@inline function _cebl_main_block_count(total_blocks::Integer=0)
    if isdefined((@__MODULE__), :Nblocks_main)
        return Int(getfield((@__MODULE__), :Nblocks_main))
    elseif isdefined((@__MODULE__), :Nblocks)
        return Int(getfield((@__MODULE__), :Nblocks))
    elseif total_blocks > 0 && iseven(total_blocks)
        return Int(total_blocks ÷ 2)
    end
    return 5
end

function averageFile(tt, blocks, world_rank, Block_Nprocs, block_comms; avg_count::Integer=0)
    if !average; return; end
    if (tt % avg_total == 0 || tt == maxStep)
        # Fix NFS/GPFS directory creation latency by running mkpath on all ranks
        avg_dir_err = try
            mkpath(structured_average_directory())
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(avg_dir_err, "Average output directory setup failed at step $tt")
        MPI.Barrier(MPI.COMM_WORLD)

        is_cebl = Bool(_structured_config_value(:cebl_forcing, false)) ||
                  (isdefined((@__MODULE__), :cebl_forcing) && Bool((@__MODULE__).cebl_forcing))
        # Phase 1: prepare all local average payloads before opening any HDF5 file.
        payloads = Dict{Int,Any}()
        prep_err = try
            for bid in sort!(collect(keys(blocks)))
                haskey(block_comms, bid) || error("Missing average communicator for block $bid")
                payloads[bid] = _prepare_avg_for_block(blocks[bid]; avg_count=avg_count)
            end
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(prep_err, "Average payload preparation failed at step $tt")

        local_max_bid = isempty(blocks) ? -1 : maximum(keys(blocks))
        global_max_bid = MPI.Comm_size(MPI.COMM_WORLD) > 1 ?
            MPI.Allreduce(local_max_bid, max, MPI.COMM_WORLD) : local_max_bid
        upper_bid = max(length(Block_Nprocs) - 1, global_max_bid)
        cebl_main = _cebl_main_block_count(length(Block_Nprocs))
        main_upper = is_cebl ? min(cebl_main - 1, upper_bid) : upper_bid

        # ─── 1. Write Main-flow averages (0 to cebl_main-1, or all when !cebl) ───
        for bid in 0:main_upper
            block_err = try
                payload = get(payloads, bid, nothing)
                if payload !== nothing
                    _write_avg_for_block(tt, blocks[bid], block_comms[bid]; payload=payload)
                end
                nothing
            catch err
                err
            end
            _checkpoint_collective_check(block_err, "Average main-block write failed at step $tt")
        end
        # Barrier: ensure all nodes finish writing main averages
        MPI.Barrier(MPI.COMM_WORLD)

        # ─── 2. Write Precursor Averages (cebl_main to upper_bid) ───
        if is_cebl
            for bid in cebl_main:upper_bid
                block_err = try
                    payload = get(payloads, bid, nothing)
                    if payload !== nothing
                        _write_avg_for_block(tt, blocks[bid], block_comms[bid]; payload=payload)
                    end
                    nothing
                catch err
                    err
                end
                _checkpoint_collective_check(block_err, "Average precursor-block write failed at step $tt")
            end
            # Barrier: ensure all nodes finish writing precursor averages
            MPI.Barrier(MPI.COMM_WORLD)
        end
    end
end

# ── XDMF metadata for multi-block (GridType="Collection") ──
const _structured_xdmf_geometry = Dict{Tuple{String,String},Tuple{String,Int}}()

function _write_structured_xdmf_geometry(mesh_path, block_id)
    directory = abspath(structured_plot_directory())
    key = (abspath(mesh_path), directory)
    cached = get(_structured_xdmf_geometry, key, nothing)
    if cached !== nothing && isfile(joinpath(directory, cached[1]))
        return cached
    end
    coordinates = h5open(mesh_path, "r") do source
        if haskey(source, "coords")
            combined = read(source["coords"])
            ntuple(axis -> combined[axis,:,:,:], 3)
        else
            Tuple(read(source[name]) for name in ("x", "y", "z"))
        end
    end
    filename = "geometry-b$(block_id).h5"
    mkpath(directory)
    h5open(joinpath(directory, filename), "w") do destination
        for (name, coordinate) in zip(("x", "y", "z"), coordinates)
            destination[name] = coordinate
        end
    end
    result = (filename, sizeof(eltype(first(coordinates))))
    _structured_xdmf_geometry[key] = result
    return result
end

function write_XDMF_multiblock(tt, time, Nblocks; observer::Bool=false)
    fname = joinpath(structured_plot_directory(),string("plt-",tt,".xmf"))
    # Primitive/limiter datasets are written at FT; mesh coordinates retain
    # their independent source precision (often Float64 for Float32 runs).
    field_prec = sizeof(FT)
    is_cebl = isdefined((@__MODULE__), :cebl_forcing) && (@__MODULE__).cebl_forcing
    cebl_main = isdefined((@__MODULE__), :Nblocks_main) ?
        Int(getfield((@__MODULE__), :Nblocks_main)) :
        (isdefined((@__MODULE__), :Nblocks) ? Int(getfield((@__MODULE__), :Nblocks)) : 5)

    file_writer = observer ? ((operation,path,mode) ->
        Simflow._observer_file!(operation,@__MODULE__,path,mode)) : open
    file_writer(fname, "w") do f
        write(f, "<?xml version=\"1.0\" ?>\n")
        write(f, "<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n")
        write(f, "<Xdmf xmlns:xi=\"http://www.w3.org/2003/XInclude\" Version=\"2.2\">\n")
        write(f, " <Domain>\n")
        write(f, "  <Grid Name=\"MultiBlock\" GridType=\"Collection\" CollectionType=\"Spatial\">\n")
        write(f, "  <Time Value=\"$time\" />\n")

        for bid = 0:Nblocks-1
            # Use mesh_dir from config; fallback to "MESH" for legacy run scripts
            _mesh_dir = @isdefined(mesh_dir) ? mesh_dir : "MESH"
            ref_bid = is_cebl && bid >= cebl_main ? bid - cebl_main : bid
            m_path = joinpath(_mesh_dir, "mesh_b$ref_bid.h5")
            
            # Skip if reference file is missing, empty, or corrupt
            if !isfile(m_path) || filesize(m_path) < 1000
                continue
            end
            
            has_nx = false
            try
                h5open(m_path, "r") do mf
                    has_nx = haskey(mf, "Nx")
                end
            catch exception
                @warn "skipping unreadable mesh while writing XDMF" path=abspath(m_path) exception=(exception, catch_backtrace())
            end
            if !has_nx
                continue
            end
            
            meshname, coord_prec = _write_structured_xdmf_geometry(m_path, ref_bid)
            ny = h5read(m_path, "Ny")
            nz = h5read(m_path, "Nz")
            nx = is_cebl && bid >= cebl_main ? (@__MODULE__).cebl_Nx : h5read(m_path, "Nx")
            
            h5name = string("plt-", tt, "-b", bid, ".h5")

            write(f, "   <Grid Name=\"Block_$bid\" GridType=\"Uniform\">\n")
            write(f, "    <Topology TopologyType=\"3DSMesh\" NumberOfElements=\"$(nz+1) $(ny+1) $(nx+1)\" />\n")
            
            # Geometry: X_Y_Z with separate x, y, z datasets
            nz_tot = nz + 1; ny_tot = ny + 1; nx_tot = nx + 1
            item_coord_prec = (is_cebl && bid >= cebl_main) ? field_prec : coord_prec
            write(f, "    <Geometry GeometryType=\"X_Y_Z\">\n")
            for coord_name in ["x", "y", "z"]
                write(f, "     <DataItem Dimensions=\"$nz_tot $ny_tot $nx_tot\" NumberType=\"Float\" Precision=\"$item_coord_prec\" Format=\"HDF\">\n")
                if is_cebl && bid >= cebl_main
                    write(f, "      $h5name:/$coord_name\n")
                else
                    write(f, "      $meshname:/$coord_name\n")
                end
                write(f, "     </DataItem>\n")
            end
            write(f, "    </Geometry>\n")

            varnames = ["rho", "u", "v", "w", "p", "T", "phi"]
            if equation_type == :MHD
                push!(varnames, "Bx", "By", "Bz")
                if Nprim >= 10
                    push!(varnames, "psi")
                end
            end
            for varname in varnames
                write(f, "    <Attribute Name=\"$varname\" AttributeType=\"Scalar\" Center=\"Cell\">\n")
                write(f, "     <DataItem Dimensions=\"$nz $ny $nx\" NumberType=\"Float\" Precision=\"$field_prec\" Format=\"HDF\">\n")
                write(f, "      $h5name:/$varname\n")
                write(f, "     </DataItem>\n")
                write(f, "    </Attribute>\n")
            end

            write(f, "   </Grid>\n")
        end

        write(f, "  </Grid>\n")
        write(f, " </Domain>\n")
        write(f, "</Xdmf>\n")
    end
end

function saveRpoFile(path_prefix, time, blocks, world_rank, Block_Nprocs, block_comms; manager=nothing, run_state=nothing)
    cebl_main = _cebl_main_block_count(length(Block_Nprocs))
    protection_error=try
        resolved_manager = manager !== nothing ? manager :
            (run_state !== nothing ? _structured_checkpoint_manager(; run_state=run_state) : _structured_checkpoint_manager())
        targets=["$(path_prefix)-b$(b.id).h5" for b in values(blocks)
            if !(b.id >= cebl_main && Bool(_structured_config_value(:cebl_forcing,false)))]
        any(path -> _checkpoint_path_protected(resolved_manager,path),targets) &&
            error("RPO output would overwrite a borrowed input checkpoint")
        nothing
    catch error
        error
    end
    _checkpoint_collective_check(protection_error,"RPO output protection failed")
    rpo_dir_err = try
        mkpath(dirname(path_prefix))
        nothing
    catch err
        err
    end
    _checkpoint_collective_check(rpo_dir_err, "RPO output directory setup failed")
    MPI.Barrier(MPI.COMM_WORLD)
    is_cebl = Bool(_structured_config_value(:cebl_forcing, false))
    payloads = Dict{Int,Any}()
    rpo_prep_err = try
        for bid in sort!(collect(keys(blocks)))
            b = blocks[bid]
            if b.id >= cebl_main && is_cebl
                continue
            end
            haskey(block_comms, bid) || error("Missing RPO communicator for block $bid")
            filename = "$(path_prefix)-b$(b.id).h5"
            Q_h = Array(b.Q)
            Q_interior = Array(@view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :])
            lox = b.ox + 1; hix = b.ox + b.Nx
            loy = b.oy + 1; hiy = b.oy + b.Ny
            loz = b.oz + 1; hiz = b.oz + b.Nz
            local Nx_b, Ny_b, Nz_b
            if isdefined((@__MODULE__), :Nx_b) && length((@__MODULE__).Nx_b) >= b.id + 1
                Nx_b = (@__MODULE__).Nx_b[b.id + 1]
                Ny_b = (@__MODULE__).Ny_b[b.id + 1]
                Nz_b = (@__MODULE__).Nz_b[b.id + 1]
            else
                Nx_b = b.Nx
                Ny_b = b.Ny
                Nz_b = b.Nz
            end
            single_rank = MPI.Comm_size(block_comms[bid]) == 1
            payloads[bid] = (;
                filename, Q_interior, lox, hix, loy, hiy, loz, hiz,
                Nx_b, Ny_b, Nz_b, single_rank, comm=block_comms[bid],
            )
        end
        nothing
    catch err
        err
    end
    _checkpoint_collective_check(rpo_prep_err, "RPO payload preparation failed")

    local_max_bid = isempty(blocks) ? -1 : maximum(keys(blocks))
    global_max_bid = MPI.Comm_size(MPI.COMM_WORLD) > 1 ?
        MPI.Allreduce(local_max_bid, max, MPI.COMM_WORLD) : local_max_bid
    upper_bid = max(length(Block_Nprocs) - 1, global_max_bid)
    for bid in 0:upper_bid
        bid >= cebl_main && is_cebl && continue
        rpo_block_err = try
            if haskey(payloads, bid)
                p = payloads[bid]
                _h5f = p.single_rank ? h5open(p.filename, "w") : h5open(p.filename, "w", p.comm)
                try
                    if p.single_rank
                        _h5f["Q"] = p.Q_interior
                    else
                        dset = create_dataset(
                            _h5f, "Q", datatype(FT),
                            dataspace(p.Nx_b, p.Ny_b, p.Nz_b, Nprim);
                            chunk=structured_hdf5_chunk((p.Nx_b, p.Ny_b, p.Nz_b, Nprim), FT),
                            dxpl_mpio=:collective
                        )
                        dset[p.lox:p.hix, p.loy:p.hiy, p.loz:p.hiz, :] = p.Q_interior
                    end
                finally
                    close(_h5f)
                end
            end
            nothing
        catch err
            err
        end
        _checkpoint_collective_check(rpo_block_err, "RPO block write failed")
    end
    empty!(payloads)
    GC.gc()
    MPI.Barrier(MPI.COMM_WORLD)
    
    write_err = nothing
    if world_rank == 0
        try
            for bid in 0:(length(Block_Nprocs)-1)
                if bid >= cebl_main && Bool(_structured_config_value(:cebl_forcing, false))
                    continue
                end
                filename = "$(path_prefix)-b$(bid).h5"
                h5open(filename, "r+") do f
                    f["time"] = Float64(time)
                end
            end
            println(">>> RPO output saved to prefix: $path_prefix")
        catch err
            write_err = err
        end
    end
    err_flag = write_err === nothing ? 0 : 1
    any_failed = (MPI.Comm_size(MPI.COMM_WORLD) > 1 ? MPI.Allreduce(err_flag, +, MPI.COMM_WORLD) : err_flag) > 0
    if any_failed
        write_err !== nothing ? throw(write_err) : error("RPO rank-0 HDF5 time metadata write failed")
    end
    MPI.Barrier(MPI.COMM_WORLD)
end

function write_precursor_mesh(bid, x_pre_h, y_pre_h, z_pre_h, nxp_pre, nyp, nzp, NG, ox_pre, oy, oz, block_comm)
    _mesh_base = isdefined((@__MODULE__), :mesh_dir) ? (@__MODULE__).mesh_dir : "MESH"
    mpath = joinpath(_mesh_base, "mesh_b$(bid).h5")
    
    Nx_global = (@__MODULE__).cebl_Nx
    cebl_main = _cebl_main_block_count()
    Ny_global = (@__MODULE__).Ny_b[bid - cebl_main + 1]
    Nz_global = (@__MODULE__).Nz_b[bid - cebl_main + 1]
    
    x_local = x_pre_h[NG+1:NG+nxp_pre+1, NG+1:NG+nyp+1, NG+1:NG+nzp+1]
    y_local = y_pre_h[NG+1:NG+nxp_pre+1, NG+1:NG+nyp+1, NG+1:NG+nzp+1]
    z_local = z_pre_h[NG+1:NG+nxp_pre+1, NG+1:NG+nyp+1, NG+1:NG+nzp+1]
    
    lox = ox_pre + 1; hix = ox_pre + nxp_pre + 1
    loy = oy + 1; hiy = oy + nyp + 1
    loz = oz + 1; hiz = oz + nzp + 1
    
    single_rank = MPI.Comm_size(block_comm) == 1
    body_err = nothing
    _h5f = nothing
    try
        _h5f = single_rank ? h5open(mpath, "w") : h5open(mpath, "w", block_comm)
        if single_rank
            _h5f["NG"] = Int32(NG)
            _h5f["Nx"] = Int32(Nx_global)
            _h5f["Ny"] = Int32(Ny_global)
            _h5f["Nz"] = Int32(Nz_global)
            _h5f["x"] = Array(x_local)
            _h5f["y"] = Array(y_local)
            _h5f["z"] = Array(z_local)
        else
            for (name, data) in [("x", x_local), ("y", y_local), ("z", z_local)]
                dset = create_dataset(
                    _h5f, name, datatype(FT),
                    dataspace(Nx_global + 1, Ny_global + 1, Nz_global + 1);
                    chunk=structured_hdf5_chunk((Nx_global + 1, Ny_global + 1, Nz_global + 1), FT),
                    dxpl_mpio=:collective
                )
                dset[lox:hix, loy:hiy, loz:hiz] = data
            end
        end
    catch err
        body_err = err
    finally
        if _h5f !== nothing
            try
                close(_h5f)
            catch close_err
                body_err === nothing && (body_err = close_err)
            end
        end
    end
    body_failed = single_rank ? (body_err === nothing ? 0 : 1) :
        MPI.Allreduce(body_err === nothing ? 0 : 1, +, block_comm)
    if body_failed != 0
        body_err !== nothing ? throw(body_err) :
            error("Precursor mesh HDF5 write failed on peer rank for block $bid")
    end
    if !single_rank
        MPI.Barrier(block_comm)
        write_err = nothing
        if MPI.Comm_rank(block_comm) == 0
            try
                h5open(mpath, "r+") do f
                    f["NG"] = Int32(NG)
                    f["Nx"] = Int32(Nx_global)
                    f["Ny"] = Int32(Ny_global)
                    f["Nz"] = Int32(Nz_global)
                end
            catch err
                write_err = err
            end
        end
        failed = MPI.Allreduce(write_err === nothing ? 0 : 1, +, block_comm)
        if failed != 0
            write_err !== nothing ? throw(write_err) : error("Precursor mesh rank-0 metadata write failed for block $bid")
        end
        MPI.Barrier(block_comm)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Helper functions to write separate blocks sequentially with global barriers
# ─────────────────────────────────────────────────────────────────────────────

function _prepare_plt_for_block(b, Nblocks)
    
    Q_h = Array(b.Q)
    ϕ_h = Array(b.ϕ)

    ρ    = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 1]
    u    = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 2]
    v    = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 3]
    w    = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 4]
    p    = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 5]
    T    = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 6]
    ϕ_ng = @view ϕ_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG]
    var_list = Any[("rho", ρ), ("u", u), ("v", v), ("w", w), ("p", p), ("T", T), ("phi", ϕ_ng)]
    if equation_type == :MHD
        Bx = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 7]
        By = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 8]
        Bz = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 9]
        push!(var_list, ("Bx", Bx), ("By", By), ("Bz", Bz))
        if Nprim >= 10
            ψv = @view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, 10]
            push!(var_list, ("psi", ψv))
        end
    end

    lox = b.ox + 1; hix = b.ox + b.Nx
    loy = b.oy + 1; hiy = b.oy + b.Ny
    loz = b.oz + 1; hiz = b.oz + b.Nz

    local Nx_b, Ny_b, Nz_b
    cebl_main = Nblocks > 0 ? Int(Nblocks) : _cebl_main_block_count()
    if isdefined((@__MODULE__), :Nx_b) && length((@__MODULE__).Nx_b) >= b.id + 1
        Nx_b = (@__MODULE__).Nx_b[b.id + 1]
        Ny_b = (@__MODULE__).Ny_b[b.id + 1]
        Nz_b = (@__MODULE__).Nz_b[b.id + 1]
    elseif b.id >= cebl_main && isdefined((@__MODULE__), :cebl_Nx) && isdefined((@__MODULE__), :Ny_b)
        Nx_b = (@__MODULE__).cebl_Nx
        Ny_b = (@__MODULE__).Ny_b[b.id - cebl_main + 1]
        Nz_b = (@__MODULE__).Nz_b[b.id - cebl_main + 1]
    else
        Nx_b = b.Nx; Ny_b = b.Ny; Nz_b = b.Nz
    end

    return (; var_list, lox, hix, loy, hiy, loz, hiz, Nx_b, Ny_b, Nz_b)
end

function _write_plt_for_block(tt, b, comm, Nblocks; payload=nothing,on_collective_error=nothing,cleanup_errors=nothing)
    fname = joinpath(structured_plot_directory(),string("plt-",tt,"-b",b.id,".h5"))
    if payload === nothing
        if MPI.Comm_size(comm) > 1
            prep_err = nothing
            try
                payload = _prepare_plt_for_block(b, Nblocks)
            catch err
                prep_err = err
            end
            prep_failed = MPI.Allreduce(prep_err === nothing ? 0 : 1, +, comm)
            if prep_failed != 0
                prep_err !== nothing ? throw(prep_err) :
                    error("Plot payload preparation failed for block $(b.id)")
            end
        else
            payload = _prepare_plt_for_block(b, Nblocks)
        end
    end
    (; var_list, lox, hix, loy, hiy, loz, hiz, Nx_b, Ny_b, Nz_b) = payload

    if b.id >= Nblocks
        # Precursor blocks: Gather and serial write
        gathered_vars = Any[]
        for (name, data) in var_list
            g_data = _gather_block_data(data, b, comm, Nx_b, Ny_b, Nz_b)
            if MPI.Comm_rank(comm) == 0
                push!(gathered_vars, (name, g_data))
            end
        end
        # Also gather coordinates
        gx = _gather_node_data(b.x, b, comm, Nx_b, Ny_b, Nz_b)
        gy = _gather_node_data(b.y, b, comm, Nx_b, Ny_b, Nz_b)
        gz = _gather_node_data(b.z, b, comm, Nx_b, Ny_b, Nz_b)
        if MPI.Comm_rank(comm) == 0
            push!(gathered_vars, ("x", gx), ("y", gy), ("z", gz))
        end
        pre_err = nothing
        if MPI.Comm_rank(comm) == 0
            try
                _h5f = h5open(fname, "w")
                try
                    for (name, g_data) in gathered_vars
                        _h5f[name] = g_data
                    end
                finally
                    close(_h5f)
                end
            catch err
                pre_err = err
            end
        end
        p_flag = pre_err === nothing ? 0 : 1
        p_failed = MPI.Comm_size(comm) == 1 ? p_flag : MPI.Allreduce(p_flag, +, comm)
        if p_failed != 0
            pre_err !== nothing ? throw(pre_err) : error("Rank-0 precursor plot write failed for block $(b.id)")
        end
    else
        # Main-flow blocks: Parallel collective HDF5
        single_rank = MPI.Comm_size(comm) == 1
        _h5f = single_rank ? h5open(fname, "w") : h5open(fname, "w", comm)
        try
            for (name, data) in var_list
                if single_rank
                    _h5f[name] = Array(data)
                else
                    dset = create_dataset(
                        _h5f, name, datatype(FT),
                        dataspace(Nx_b, Ny_b, Nz_b);
                        chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b), FT),
                        dxpl_mpio=:collective
                    )
                    dset[lox:hix, loy:hiy, loz:hiz] = data
                end
            end
        catch error
            if !single_rank && on_collective_error!==nothing
                on_collective_error(error,catch_backtrace(),_h5f)
            elseif cleanup_errors!==nothing
                _attempt_cleanup!(cleanup_errors,:plot_file_close,() -> close(_h5f)) ||
                    Simflow._retain_case_resource_owner!(_h5f)
            else
                close(_h5f) # Existing ordinary writer failure semantics.
            end
            rethrow()
        end
        try
            close(_h5f)
        catch error
            if single_rank && cleanup_errors!==nothing
                Simflow._retain_case_resource_owner!(_h5f)
            end
            single_rank || on_collective_error===nothing ||
                on_collective_error(error,catch_backtrace(),_h5f)
            rethrow()
        end
    end
    payload = nothing
    GC.gc()
end


function _prepare_avg_for_block(b; avg_count::Integer=0)
    hasproperty(b, :Q_avg) && b.Q_avg !== nothing || return nothing
    Q_h = Array(b.Q_avg)
    avg_count = Int(avg_count)
    if isdefined((@__MODULE__), :avg_density_weighted) && avg_density_weighted
        if avg_count > 0
            for n in 2:4, k in axes(Q_h, 3), j in axes(Q_h, 2), i in axes(Q_h, 1)
                rho_bar = Q_h[i, j, k, 1]
                Q_h[i, j, k, n] = rho_bar > zero(FT) ? Q_h[i, j, k, n] / rho_bar : zero(FT)
            end
        else
            for n in 2:4
                @views fill!(Q_h[:, :, :, n], zero(FT))
            end
        end
    end
    avg = Array(@view Q_h[1+NG:b.Nx+NG, 1+NG:b.Ny+NG, 1+NG:b.Nz+NG, :])
    lox = b.ox + 1; hix = b.ox + b.Nx
    loy = b.oy + 1; hiy = b.oy + b.Ny
    loz = b.oz + 1; hiz = b.oz + b.Nz
    cebl_main = _cebl_main_block_count()
    is_cebl_precursor = Bool(_structured_config_value(:cebl_forcing, false)) && b.id >= cebl_main
    local Nx_b, Ny_b, Nz_b
    if isdefined((@__MODULE__), :Nx_b) && length((@__MODULE__).Nx_b) >= b.id + 1
        Nx_b = (@__MODULE__).Nx_b[b.id + 1]
        Ny_b = (@__MODULE__).Ny_b[b.id + 1]
        Nz_b = (@__MODULE__).Nz_b[b.id + 1]
    elseif is_cebl_precursor && isdefined((@__MODULE__), :cebl_Nx) && isdefined((@__MODULE__), :Ny_b)
        Nx_b = (@__MODULE__).cebl_Nx
        Ny_b = (@__MODULE__).Ny_b[b.id - cebl_main + 1]
        Nz_b = (@__MODULE__).Nz_b[b.id - cebl_main + 1]
    else
        Nx_b = b.Nx; Ny_b = b.Ny; Nz_b = b.Nz
    end
    return (; avg, lox, hix, loy, hiy, loz, hiz, Nx_b, Ny_b, Nz_b, is_cebl_precursor)
end

struct _AvgPayloadUnset end
const _AVG_PAYLOAD_UNSET = _AvgPayloadUnset()

function _write_avg_for_block(tt, b, comm; payload=_AVG_PAYLOAD_UNSET, avg_count::Integer=0)
    fname = joinpath(structured_average_directory(), string("avg-", tt, "-b", b.id, ".h5"))
    resolved = payload === _AVG_PAYLOAD_UNSET ? begin
        if MPI.Comm_size(comm) > 1
            prep_err = nothing
            prep_val = nothing
            try
                prep_val = _prepare_avg_for_block(b; avg_count=avg_count)
            catch err
                prep_err = err
            end
            prep_failed = MPI.Allreduce(prep_err === nothing ? 0 : 1, +, comm)
            if prep_failed != 0
                prep_err !== nothing ? throw(prep_err) :
                    error("Average payload preparation failed for block $(b.id)")
            end
            prep_val
        else
            _prepare_avg_for_block(b; avg_count=avg_count)
        end
    end : payload
    resolved === nothing && return nothing
    (; avg, lox, hix, loy, hiy, loz, hiz, Nx_b, Ny_b, Nz_b, is_cebl_precursor) = resolved
    if is_cebl_precursor
        # Precursor average: Gather and serial write
        g_avg = _gather_block_data(avg, b, comm, Nx_b, Ny_b, Nz_b)
        avg_err = nothing
        if MPI.Comm_rank(comm) == 0
            try
                _h5f = h5open(fname, "w")
                try
                    _h5f["avg"] = g_avg
                finally
                    close(_h5f)
                end
            catch err
                avg_err = err
            end
        end
        a_flag = avg_err === nothing ? 0 : 1
        a_failed = MPI.Comm_size(comm) == 1 ? a_flag : MPI.Allreduce(a_flag, +, comm)
        if a_failed != 0
            avg_err !== nothing ? throw(avg_err) : error("Rank-0 precursor average write failed for block $(b.id)")
        end
    else
        # Main-flow average: Parallel collective HDF5
        single_rank = MPI.Comm_size(comm) == 1
        _h5f = single_rank ? h5open(fname, "w") : h5open(fname, "w", comm)
        try
            if single_rank
                _h5f["avg"] = avg
            else
                dset = create_dataset(
                    _h5f, "avg", datatype(FT),
                    dataspace(Nx_b, Ny_b, Nz_b, Nprim);
                    chunk=structured_hdf5_chunk((Nx_b, Ny_b, Nz_b, Nprim), FT),
                    dxpl_mpio=:collective
                )
                dset[lox:hix, loy:hiy, loz:hiz, :] = avg
            end
        finally
            close(_h5f)
        end
    end
end

function _gather_block_data(data_local::AbstractArray{T, N}, b, comm, Nx_b, Ny_b, Nz_b) where {T, N}
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)
    
    if rank == 0
        global_shape = N == 3 ? (Nx_b, Ny_b, Nz_b) : (Nx_b, Ny_b, Nz_b, size(data_local, 4))
        global_data = Array{T, N}(undef, global_shape...)
        
        lox = b.ox + 1; hix = b.ox + b.Nx
        loy = b.oy + 1; hiy = b.oy + b.Ny
        loz = b.oz + 1; hiz = b.oz + b.Nz
        if N == 3
            global_data[lox:hix, loy:hiy, loz:hiz] .= data_local
        else
            global_data[lox:hix, loy:hiy, loz:hiz, :] .= data_local
        end
        
        for r in 1:(nprocs-1)
            info = Vector{Int32}(undef, 6)
            MPI.Recv!(info, comm; source=r, tag=500 + r)
            ox_r, oy_r, oz_r, Nx_r, Ny_r, Nz_r = info[1], info[2], info[3], info[4], info[5], info[6]
            
            slab_shape = N == 3 ? (Nx_r, Ny_r, Nz_r) : (Nx_r, Ny_r, Nz_r, size(data_local, 4))
            slab = Array{T, N}(undef, slab_shape...)
            MPI.Recv!(slab, comm; source=r, tag=600 + r)
            
            lox_r = ox_r + 1; hix_r = ox_r + Nx_r
            loy_r = oy_r + 1; hiy_r = oy_r + Ny_r
            loz_r = oz_r + 1; hiz_r = oz_r + Nz_r
            if N == 3
                global_data[lox_r:hix_r, loy_r:hiy_r, loz_r:hiz_r] .= slab
            else
                global_data[lox_r:hix_r, loy_r:hiy_r, loz_r:hiz_r, :] .= slab
            end
        end
        return global_data
    else
        info = Int32[b.ox, b.oy, b.oz, b.Nx, b.Ny, b.Nz]
        MPI.Send(info, comm; dest=0, tag=500 + rank)
        MPI.Send(Array(data_local), comm; dest=0, tag=600 + rank)
        return nothing
    end
end

function _gather_node_data(data_local::AbstractArray{T, 3}, b, comm, Nx_b, Ny_b, Nz_b) where {T}
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)
    
    # Extract interior nodes: 1+NG : b.Nx+NG+1, etc.
    local_nodes = @view data_local[1+NG:b.Nx+NG+1, 1+NG:b.Ny+NG+1, 1+NG:b.Nz+NG+1]
    
    if rank == 0
        global_data = Array{T, 3}(undef, Nx_b + 1, Ny_b + 1, Nz_b + 1)
        
        lox = b.ox + 1; hix = b.ox + b.Nx + 1
        loy = b.oy + 1; hiy = b.oy + b.Ny + 1
        loz = b.oz + 1; hiz = b.oz + b.Nz + 1
        
        global_data[lox:hix, loy:hiy, loz:hiz] .= Array(local_nodes)
        
        for r in 1:(nprocs-1)
            info = Vector{Int32}(undef, 6)
            MPI.Recv!(info, comm; source=r, tag=700 + r)
            ox_r, oy_r, oz_r, Nx_r, Ny_r, Nz_r = info[1], info[2], info[3], info[4], info[5], info[6]
            
            slab = Array{T, 3}(undef, Nx_r + 1, Ny_r + 1, Nz_r + 1)
            MPI.Recv!(slab, comm; source=r, tag=800 + r)
            
            lox_r = ox_r + 1; hix_r = ox_r + Nx_r + 1
            loy_r = oy_r + 1; hiy_r = oy_r + Ny_r + 1
            loz_r = oz_r + 1; hiz_r = oz_r + Nz_r + 1
            
            global_data[lox_r:hix_r, loy_r:hiy_r, loz_r:hiz_r] .= slab
        end
        return global_data
    else
        info = Int32[b.ox, b.oy, b.oz, b.Nx, b.Ny, b.Nz]
        MPI.Send(info, comm; dest=0, tag=700 + rank)
        MPI.Send(Array(local_nodes), comm; dest=0, tag=800 + rank)
        return nothing
    end
end
