# Build fixed external magnetic-field caches for local blocks.

function build_structured_external_field_caches(
    host_module::Module, blocks, face_bc, bc_params, Block_Nprocs,
    world_rank::Integer,
)
    caches = Dict{Int,Any}()
    enabled = isdefined(host_module, :external_magnetic_field) &&
        Bool(getfield(host_module, :external_magnetic_field))
    enabled || return caches

    equation_type == :MHD && ct_mode || throw(ArgumentError(
        "external magnetic-field caching requires structured CT-MHD",
    ))

    start_ns = time_ns()
    local_bytes = Int64(0)
    for (bid, block) in blocks
        boundary_types, boundary_parameters =
            _structured_face_boundary_data(face_bc, bc_params, bid)
        nprocs = ntuple(
            direction -> Int32(Block_Nprocs[bid + 1][direction]), Val(3),
        )
        structured_external_field_cache_required(
            boundary_types, block.rx, block.ry, block.rz, nprocs,
        ) || continue

        cache = gpu_zeros(
            FT, block.Nx + 2*NG, block.Ny + 2*NG,
            block.Nz + 2*NG, 3,
        )
        nb = (
            cld(block.Nx + 2*NG, nthreads[1]),
            cld(block.Ny + 2*NG, nthreads[2]),
            cld(block.Nz + 2*NG, nthreads[3]),
        )
        bc_x_lo, bc_x_hi, bc_y_lo, bc_y_hi, bc_z_lo, bc_z_hi =
            boundary_types
        bcp_x_lo, bcp_x_hi, bcp_y_lo, bcp_y_hi, bcp_z_lo, bcp_z_hi =
            boundary_parameters
        @gpu_launch threads=nthreads blocks=nb precompute_finite_solenoid_external_field_cache_kernel!(
            cache, block.x, block.y, block.z,
            Int32(block.rx), Int32(block.ry), Int32(block.rz),
            Int32(block.Nx), Int32(block.Ny), Int32(block.Nz), nprocs,
            bc_x_lo, bc_x_hi, bc_y_lo, bc_y_hi, bc_z_lo, bc_z_hi,
            bcp_x_lo, bcp_x_hi, bcp_y_lo, bcp_y_hi, bcp_z_lo, bcp_z_hi,
        )
        caches[bid] = cache
        local_bytes += Int64(length(cache) * sizeof(FT))
    end
    isempty(caches) || gpu_sync()

    elapsed = (time_ns() - start_ns) / 1.0e9
    global_count = MPI.Allreduce(Int64(length(caches)), MPI.SUM, MPI.COMM_WORLD)
    global_bytes = MPI.Allreduce(local_bytes, MPI.SUM, MPI.COMM_WORLD)
    max_elapsed = MPI.Allreduce(elapsed, MPI.MAX, MPI.COMM_WORLD)
    if world_rank == 0
        println(
            ">>> External-field ghost cache: $global_count local block partitions, " *
            "$(round(global_bytes / 1024^2; digits=2)) MiB total, " *
            "precomputed in $(round(max_elapsed; digits=3)) s",
        )
    end
    return caches
end
