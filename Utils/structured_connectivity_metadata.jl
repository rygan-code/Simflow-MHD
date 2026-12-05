# Mesh-file builder boundary: convert imported v-only orientation metadata
# into canonical signed-axis rows before writing HDF5.

"""Build HDF5-ready signed-axis rows from legacy connectivity flags."""
function structured_connectivity_axis_map(connectivity_rows, reverse_tan)
    size(connectivity_rows, 2) == 4 || throw(ArgumentError(
        "connectivity rows must have four columns",
    ))
    length(reverse_tan) == size(connectivity_rows, 1) || throw(ArgumentError(
        "reverse_tan length must match connectivity rows",
    ))
    axis_map = zeros(Int64, size(connectivity_rows, 1), 3)
    for row in axes(connectivity_rows, 1)
        transform = structured_face_transform(
            Int(connectivity_rows[row, 2]), Int(connectivity_rows[row, 4]);
            reverse_v=Bool(reverse_tan[row]),
        )
        axis_map[row, :] .= Int.(transform.source_for_destination)
    end
    return axis_map
end
