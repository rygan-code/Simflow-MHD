# Extract point probes and write their MPI-collected records.

using LinearAlgebra: det
using StaticArrays: SVector

# Helper to find nearest index in coordinates on GPU (converted to host for search)
function _find_nearest_index(coord_arr, val)
    # coord_arr is a 1D slice of coordinates (strictly monotonic)
    arr_cpu = Array(coord_arr)
    # Binary search
    idx = searchsortedfirst(arr_cpu, val)
    if idx > length(arr_cpu)
        return length(arr_cpu)
    elseif idx == 1
        return 1
    else
        # check which one is closer
        if abs(arr_cpu[idx] - val) < abs(arr_cpu[idx-1] - val)
            return idx
        else
            return idx-1
        end
    end
end

@inline function _probe_trilinear_geometry(coefficients, reference)
    param_x, param_y, param_z = reference
    position = coefficients[1] +
        param_x * coefficients[2] + param_y * coefficients[3] +
        param_z * coefficients[4] + param_x * param_y * coefficients[5] +
        param_x * param_z * coefficients[6] + param_y * param_z * coefficients[7] +
        param_x * param_y * param_z * coefficients[8]
    derivative_x = coefficients[2] + param_y * coefficients[5] +
        param_z * coefficients[6] + param_y * param_z * coefficients[8]
    derivative_y = coefficients[3] + param_x * coefficients[5] +
        param_z * coefficients[7] + param_x * param_z * coefficients[8]
    derivative_z = coefficients[4] + param_x * coefficients[6] +
        param_y * coefficients[7] + param_x * param_y * coefficients[8]
    return position, hcat(derivative_x, derivative_y, derivative_z)
end

function _probe_trilinear_contains_from(coefficients, probe, reference, tolerance)
    reference_tolerance = 16 * tolerance
    for iteration in 1:32
        position, jacobian = _probe_trilinear_geometry(coefficients, reference)
        determinant = det(jacobian)
        isfinite(determinant) && !iszero(determinant) || return false
        residual = position - probe
        residual_norm = maximum(abs, residual)
        if residual_norm <= tolerance
            return all(value -> -reference_tolerance <= value <= 1 + reference_tolerance, reference)
        end
        correction = jacobian \ residual
        all(isfinite, correction) || return false
        step_scale = 1.0
        accepted = false
        for backtrack in 1:12
            candidate = clamp.(
                reference - step_scale * correction,
                -reference_tolerance, 1 + reference_tolerance,
            )
            candidate_position, _ = _probe_trilinear_geometry(coefficients, candidate)
            if maximum(abs, candidate_position - probe) < residual_norm
                reference = candidate
                accepted = true
                break
            end
            step_scale *= 0.5
        end
        accepted || return false
    end
    return false
end

function _probe_cell_contains(x_coords, y_coords, z_coords, cell_i, cell_j, cell_k,
                              probe_x, probe_y, probe_z)
    corners = (
        (Float64(x_coords[cell_i,   cell_j,   cell_k]),   Float64(y_coords[cell_i,   cell_j,   cell_k]),   Float64(z_coords[cell_i,   cell_j,   cell_k])),
        (Float64(x_coords[cell_i+1, cell_j,   cell_k]),   Float64(y_coords[cell_i+1, cell_j,   cell_k]),   Float64(z_coords[cell_i+1, cell_j,   cell_k])),
        (Float64(x_coords[cell_i,   cell_j+1, cell_k]),   Float64(y_coords[cell_i,   cell_j+1, cell_k]),   Float64(z_coords[cell_i,   cell_j+1, cell_k])),
        (Float64(x_coords[cell_i+1, cell_j+1, cell_k]),   Float64(y_coords[cell_i+1, cell_j+1, cell_k]),   Float64(z_coords[cell_i+1, cell_j+1, cell_k])),
        (Float64(x_coords[cell_i,   cell_j,   cell_k+1]), Float64(y_coords[cell_i,   cell_j,   cell_k+1]), Float64(z_coords[cell_i,   cell_j,   cell_k+1])),
        (Float64(x_coords[cell_i+1, cell_j,   cell_k+1]), Float64(y_coords[cell_i+1, cell_j,   cell_k+1]), Float64(z_coords[cell_i+1, cell_j,   cell_k+1])),
        (Float64(x_coords[cell_i,   cell_j+1, cell_k+1]), Float64(y_coords[cell_i,   cell_j+1, cell_k+1]), Float64(z_coords[cell_i,   cell_j+1, cell_k+1])),
        (Float64(x_coords[cell_i+1, cell_j+1, cell_k+1]), Float64(y_coords[cell_i+1, cell_j+1, cell_k+1]), Float64(z_coords[cell_i+1, cell_j+1, cell_k+1])),
    )
    all(corner -> all(isfinite, corner), corners) || return false
    lower = SVector(ntuple(component -> minimum(corner[component] for corner in corners), 3))
    upper = SVector(ntuple(component -> maximum(corner[component] for corner in corners), 3))
    extent = upper - lower
    all(value -> isfinite(value) && value > 0.0, extent) || return false
    probe = (SVector(Float64(probe_x), Float64(probe_y), Float64(probe_z)) - lower) ./ extent
    tolerance = 256.0 * eps(Float64)
    all(value -> -tolerance <= value <= 1 + tolerance, probe) || return false
    normalized = map(corner -> (SVector(corner) - lower) ./ extent, corners)
    coefficients = (
        normalized[1],
        normalized[2] - normalized[1],
        normalized[3] - normalized[1],
        normalized[5] - normalized[1],
        normalized[4] - normalized[2] - normalized[3] + normalized[1],
        normalized[6] - normalized[2] - normalized[5] + normalized[1],
        normalized[7] - normalized[3] - normalized[5] + normalized[1],
        normalized[8] - normalized[4] - normalized[6] - normalized[7] +
            normalized[2] + normalized[3] + normalized[5] - normalized[1],
    )
    if all(coefficient -> all(iszero, coefficient), coefficients[5:8])
        position, jacobian = _probe_trilinear_geometry(coefficients, zero(probe))
        determinant = det(jacobian)
        isfinite(determinant) && !iszero(determinant) || return false
        reference = jacobian \ (probe - position)
        return all(value -> -16tolerance <= value <= 1 + 16tolerance, reference)
    end
    for seed_index in 0:8
        seed = seed_index == 0 ? SVector(0.5, 0.5, 0.5) :
            SVector(ntuple(axis -> ((seed_index - 1) >> (axis - 1)) & 1 == 0 ? 0.25 : 0.75, 3))
        _probe_trilinear_contains_from(coefficients, probe, seed, tolerance) && return true
    end
    return false
end

"""
    extract_probe_value(blocks, xp, yp, zp)

Search for a coordinate (xp, yp, zp) across all local blocks.
Shared points use the smallest block ID, then the first cell in (k, j, i) order.
Returns a Tuple: (found::Bool, Q_values::Vector{FT})
"""
function extract_probe_value(blocks, xp, yp, zp)
    for bid in sort!(collect(keys(blocks)))
        b = blocks[bid]
        # Convert coords to CPU to check bounds
        x_cpu = Array(b.x)
        y_cpu = Array(b.y)
        z_cpu = Array(b.z)
        
        # Bounding box check (considering only real cells)
        NGp = NG + 1
        nx_end, ny_end, nz_end = b.Nx + NG, b.Ny + NG, b.Nz + NG
        
        nodes = (NGp:nx_end+1, NGp:ny_end+1, NGp:nz_end+1)
        xmin, xmax = extrema(view(x_cpu, nodes...))
        ymin, ymax = extrema(view(y_cpu, nodes...))
        zmin, zmax = extrema(view(z_cpu, nodes...))
        
        # Check if probe is inside this block
        if xp >= xmin && xp <= xmax && yp >= ymin && yp <= ymax && zp >= zmin && zp <= zmax
            for cell_k in NGp:nz_end, cell_j in NGp:ny_end, cell_i in NGp:nx_end
                if _probe_cell_contains(
                    x_cpu, y_cpu, z_cpu, cell_i, cell_j, cell_k,
                    xp, yp, zp,
                )
                    Q_val = Vector{FT}(Array(view(b.Q, cell_i, cell_j, cell_k, :)))
                    return (true, Q_val)
                end
            end
        end
    end
    return (false, FT[])
end

"""
    write_probe_data(tt, activeTime, blocks, probe_coords, file_path, world_rank, comm_world)

Extract values at the given probe coordinates and write them to a CSV file.
`probe_coords` is an array of Tuples/SVectors: [(x1,y1,z1), (x2,y2,z2), ...]
Each probe is written once, using the lowest communicator rank that contains it.
Records are ordered by probe ID; probes absent from all ranks are omitted.
"""
function write_probe_data(tt, activeTime, blocks, probe_coords, file_path, world_rank, comm_world)
    local_probes = Dict{Int, Vector{FT}}()
    
    # 1. Search locally
    for (pid, coord) in enumerate(probe_coords)
        xp, yp, zp = coord[1], coord[2], coord[3]
        found, val = extract_probe_value(blocks, xp, yp, zp)
        if found
            local_probes[pid] = val
        end
    end
    
    # 2. Gather to Rank 0
    # Create serialization buffer: [pid, activeTime, Q1, Q2, ...]
    data_list = Float64[]
    for (pid, val) in local_probes
        push!(data_list, Float64(pid))
        push!(data_list, Float64(activeTime))
        for v in val
            push!(data_list, Float64(v))
        end
    end
    
    # Gather size of serialization buffers
    local_sz = length(data_list)
    sizes = MPI.Gather(local_sz, 0, comm_world)
    
    write_err = nothing
    if world_rank == 0
        total_sz = sum(sizes)
        recv_buf = Vector{Float64}(undef, total_sz)
        # Gather all data buffers
        MPI.Gatherv!(data_list, VBuffer(recv_buf, sizes), 0, comm_world)
        
        # Parse received buffer
        # Each entry has size: 2 + Nprim (pid, time, primitives...)
        stride = 2 + Nprim
        num_entries = div(total_sz, stride)
        record_offsets = Dict{Int,Int}()
        for entry in 1:num_entries
            offset = (entry - 1) * stride
            probe_id = round(Int, recv_buf[offset + 1])
            get!(record_offsets, probe_id, offset)
        end
        
        try
            dir = dirname(file_path)
            isempty(dir) || mkpath(dir)
            # Open file in append mode
            open(file_path, "a") do io
                # Write header if file is new
                if filesize(file_path) == 0
                    header = ["step", "time", "probe_id", "x_coord", "y_coord", "z_coord", "rho", "u", "v", "w", "p", "T"]
                    @static if equation_type == :MHD
                        append!(header, ["Bx", "By", "Bz", "psi"])
                    end
                    println(io, join(header, ","))
                end
                
                for pid in sort!(collect(keys(record_offsets)))
                    offset = record_offsets[pid]
                    time_val = recv_buf[offset + 2]
                    q_vals = recv_buf[(offset + 3):(offset + stride)]
                    
                    coord = probe_coords[pid]
                    row = [tt, time_val, pid, coord[1], coord[2], coord[3]]
                    append!(row, q_vals)
                    println(io, join(row, ","))
                end
            end
        catch err
            write_err = err
        end
    else
        MPI.Gatherv!(data_list, nothing, 0, comm_world)
    end
    err_flag = write_err === nothing ? 0 : 1
    any_failed = (MPI.Comm_size(comm_world) > 1 ? MPI.Allreduce(err_flag, +, comm_world) : err_flag) > 0
    if any_failed
        write_err !== nothing ? throw(write_err) : error("Rank-0 probe data write failed for $file_path")
    end
end
