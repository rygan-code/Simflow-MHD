# unstructured_io.jl — VTK output for unstructured FVM
# Part of the second-order unstructured FVM branch
#
# Shared infrastructure (must be included BEFORE this file):
#   gpu_backend.jl, case-module physics constants, unstructured_mesh.jl
#
# Writes VTK XML UnstructuredGrid format (.vtu) for visualization
# in ParaView. Cell data includes ρ, u, v, w, p, T.

# ═════════════════════════════════════════════════════════════
# Write VTK UnstructuredGrid (.vtu)
# ═════════════════════════════════════════════════════════════

function _unstructured_vtk_faces(block)
    coordinates = (Array(block.node_x), Array(block.node_y), Array(block.node_z))
    normals = (Array(block.face_nx), Array(block.face_ny), Array(block.face_nz))
    cell_offsets = Array(block.cell_face_offset)
    cell_faces = Array(block.cell_face_list)
    cell_signs = Array(block.cell_face_sign)
    node_offsets = Array(block.face_node_offset)
    face_nodes = Array(block.face_node_list)
    topology = Vector{Vector{Vector{Int}}}(undef, block.ncell)
    for cell_id in 1:block.ncell
        faces = Vector{Int}[]
        for entry in cell_offsets[cell_id]:cell_offsets[cell_id+1]-1
            face_id = cell_faces[entry]
            nodes = collect(face_nodes[node_offsets[face_id]:node_offsets[face_id+1]-1])
            length(nodes) >= 3 || error("VTK face $face_id has fewer than three nodes")
            origin = ntuple(axis -> coordinates[axis][nodes[1]], 3)
            area_vector = zeros(eltype(coordinates[1]), 3)
            for vertex in 2:length(nodes)-1
                first_edge = ntuple(axis -> coordinates[axis][nodes[vertex]]-origin[axis], 3)
                second_edge = ntuple(axis -> coordinates[axis][nodes[vertex+1]]-origin[axis], 3)
                area_vector[1] += first_edge[2]*second_edge[3]-first_edge[3]*second_edge[2]
                area_vector[2] += first_edge[3]*second_edge[1]-first_edge[1]*second_edge[3]
                area_vector[3] += first_edge[1]*second_edge[2]-first_edge[2]*second_edge[1]
            end
            orientation = cell_signs[entry] * sum(
                area_vector[axis]*normals[axis][face_id] for axis in 1:3)
            isfinite(orientation) && !iszero(orientation) ||
                error("VTK face $face_id has degenerate geometry")
            orientation < 0 && reverse!(nodes)
            push!(faces, nodes)
        end
        topology[cell_id] = faces
    end
    return topology
end

function write_vtu(block::UnstructBlock, filepath::String, tt::Int)
    # Pull data to host
    node_x = Array(block.node_x)
    node_y = Array(block.node_y)
    node_z = Array(block.node_z)
    Q_h = Array(block.Q)
    cell_faces = _unstructured_vtk_faces(block)

    nnode = block.nnode
    ncell = block.ncell

    open(filepath, "w") do io
        # VTK XML header
        println(io, """<?xml version="1.0"?>""")
        println(io, """<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">""")
        println(io, """  <UnstructuredGrid>""")

        # Piece
        println(io, """    <Piece NumberOfPoints="$nnode" NumberOfCells="$ncell">""")

        # Points
        println(io, """      <Points>""")
        println(io, """        <DataArray type="Float64" NumberOfComponents="3" format="ascii">""")
        for n in 1:nnode
            print(io, node_x[n], " ", node_y[n], " ", node_z[n], " ")
            if n % 5 == 0; println(io); end
        end
        println(io)
        println(io, """        </DataArray>""")
        println(io, """      </Points>""")

        # Cells: connectivity + offsets + types
        println(io, """      <Cells>""")

        cell_nodes = [unique(reduce(vcat, faces)) for faces in cell_faces]

        # Connectivity
        println(io, """        <DataArray type="Int32" Name="connectivity" format="ascii">""")
        for c in 1:ncell
            for n in cell_nodes[c]
                print(io, n - 1, " ")  # VTK uses 0-based
            end
            println(io)
        end
        println(io, """        </DataArray>""")

        # Offsets
        println(io, """        <DataArray type="Int32" Name="offsets" format="ascii">""")
        offset = 0
        for c in 1:ncell
            offset += length(cell_nodes[c])
            print(io, offset, " ")
            if c % 10 == 0; println(io); end
        end
        println(io)
        println(io, """        </DataArray>""")

        println(io, """        <DataArray type="UInt8" Name="types" format="ascii">""")
        for cell_id in 1:ncell
            print(io, 42, " ")
        end
        println(io)
        println(io, """        </DataArray>""")
        println(io, """        <DataArray type="Int32" Name="faces" format="ascii">""")
        for faces in cell_faces
            print(io, length(faces), " ")
            for nodes in faces
                print(io, length(nodes), " ")
                for node_id in nodes
                    print(io, node_id-1, " ")
                end
            end
            println(io)
        end
        println(io, """        </DataArray>""")
        println(io, """        <DataArray type="Int32" Name="faceoffsets" format="ascii">""")
        face_offset = 0
        for faces in cell_faces
            face_offset += 1 + sum(nodes -> 1+length(nodes), faces)
            print(io, face_offset, " ")
        end
        println(io)
        println(io, """        </DataArray>""")

        println(io, """      </Cells>""")

        if block.partition !== nothing
            metadata = block.partition
            println(io, """      <PointData>""")
            println(io, """        <DataArray type="Int64" Name="GlobalNodeId" format="ascii">""")
            for node_id in metadata.node_global_ids
                print(io, node_id, " ")
            end
            println(io)
            println(io, """        </DataArray>""")
            println(io, """      </PointData>""")
        end

        # Cell Data
        println(io, """      <CellData>""")
        @static if equation_type == :MHD
            var_names = ["rho", "u", "v", "w", "p", "T", "Bx", "By", "Bz", "psi"]
        else
            var_names = ["rho", "u", "v", "w", "p", "T"]
        end
        for v in 1:Nprim
            println(io, """        <DataArray type="Float64" Name="$(var_names[v])" format="ascii">""")
            for c in 1:ncell
                print(io, Q_h[c, v], " ")
                if c % 10 == 0; println(io); end
            end
            println(io)
            println(io, """        </DataArray>""")
        end
        if block.partition !== nothing
            metadata = block.partition
            println(io, """        <DataArray type="Int64" Name="GlobalCellId" format="ascii">""")
            for cell_id in metadata.cell_global_ids[1:ncell]
                print(io, cell_id, " ")
            end
            println(io)
            println(io, """        </DataArray>""")
            println(io, """        <DataArray type="Int32" Name="PartitionId" format="ascii">""")
            for _ in 1:ncell
                print(io, metadata.rank, " ")
            end
            println(io)
            println(io, """        </DataArray>""")
        end
        println(io, """      </CellData>""")

        println(io, """    </Piece>""")
        println(io, """  </UnstructuredGrid>""")
        println(io, """</VTKFile>""")
    end

    @info "  VTK output written: $filepath (ncell=$ncell)"
    return
end
