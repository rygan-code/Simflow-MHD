"""Immutable metadata descriptor for a loadable Simflow solver module."""
struct SolverModuleSpec
    id::Symbol
    category::Symbol
    display_name::String
    summary::String
    depends_on::Tuple{Vararg{Symbol}}
    conflicts_with::Tuple{Vararg{Symbol}}
    supported_topologies::Tuple{Vararg{Symbol}}
    supported_backends::Tuple{Vararg{Symbol}}
    compile_flags::Tuple{Vararg{Symbol}}
    workspace_key::Union{Nothing,Symbol}
    config_sections::Tuple{Vararg{String}}
    control_file::String
end

function SolverModuleSpec(
    id::Symbol,
    category::Symbol,
    display_name::String,
    summary::String,
    depends_on::Tuple{Vararg{Symbol}},
    conflicts_with::Tuple{Vararg{Symbol}},
    supported_topologies::Tuple{Vararg{Symbol}},
    supported_backends::Tuple{Vararg{Symbol}},
    compile_flags::Tuple{Vararg{Symbol}},
    workspace_key::Union{Nothing,Symbol},
    config_sections::Tuple{Vararg{String}},
)
    return SolverModuleSpec(
        id, category, display_name, summary,
        depends_on, conflicts_with, supported_topologies,
        supported_backends, compile_flags, workspace_key,
        config_sections, "config/modules/$(id).toml",
    )
end
