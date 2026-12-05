"""Validate the selected repository baseline before loading the user's script.

This prelude reads package metadata only. CUDA/MPI initialization order remains
the responsibility of the selected solver/worker entrypoint.
"""
module SimflowStableEnvironment
using TOML, SHA

const ROOT = normpath(joinpath(@__DIR__, ".."))
const CATALOG = TOML.parsefile(joinpath(ROOT, "environments", "stable", "catalog.toml"))
const EXPECTED_MANIFEST = joinpath(ROOT, CATALOG["manifest"])

function validate()
    VERSION == VersionNumber(CATALOG["julia_version"]) || throw(ArgumentError(
        "stable baseline requires Julia $(CATALOG["julia_version"]), got $VERSION"))
    Base.active_project() == joinpath(ROOT, "Project.toml") || throw(ArgumentError(
        "stable entrypoint must use this repository's Project.toml"))
    isfile(EXPECTED_MANIFEST) || throw(ArgumentError("stable lock file missing; bootstrap the stable environment"))
    Base.project_file_manifest_path(Base.active_project()) == EXPECTED_MANIFEST || throw(ArgumentError(
        "Julia did not select the stable versioned manifest"))
    bytes2hex(sha256(read(EXPECTED_MANIFEST))) == CATALOG["manifest_sha256"] ||
        throw(ArgumentError("stable lock differs from the validated catalog"))
    length(DEPOT_PATH) == 1 || throw(ArgumentError("stable baseline requires one private platform depot"))
    for key in ("JULIA_MPI_HAS_CUDA", "JULIA_MPI_HAS_ROCM")
        haskey(ENV, key) && throw(ArgumentError("MPI accelerator capability overrides are forbidden"))
    end
    actual = TOML.parsefile(EXPECTED_MANIFEST)["deps"]
    project = TOML.parsefile(Base.active_project())
    for (name, expected) in CATALOG["packages"]
        haskey(actual, name) && length(actual[name]) == 1 &&
            only(actual[name])["version"] == expected &&
            only(actual[name])["uuid"] == project["deps"][name] ||
            throw(ArgumentError("stable package $name must be $expected; instantiate the committed lock"))
    end
    for uuid in ("76a88914-d11a-5bdc-97e0-2f5a05c973a2", "d1e2174e-dfdc-576e-b43e-73b79eb1aca8")
        preferences = Base.get_preferences(Base.UUID(uuid))
        get(preferences, "version", nothing) == CATALOG["cuda_target"] &&
            get(preferences, "local", nothing) == "false" ||
            throw(ArgumentError("stable CUDA runtime/compiler preference stack differs"))
    end
    if haskey(CATALOG, "cuda_driver_compat")
        preferences = Base.get_preferences(Base.UUID("4ee394cb-3365-5eb0-8335-949819d2adfc"))
        get(preferences, "compat", nothing) === CATALOG["cuda_driver_compat"] ||
            throw(ArgumentError("stable CUDA compatibility-driver preference differs"))
    end
    nothing
end

function info()
    Dict("baseline" => CATALOG["name"], "julia" => string(VERSION),
         "cuda_target" => CATALOG["cuda_target"], "packages" => CATALOG["packages"],
         "cuda_driver_compat" => get(CATALOG, "cuda_driver_compat", "not_pinned"),
         "project" => Base.active_project(), "manifest" => EXPECTED_MANIFEST,
         "depots" => DEPOT_PATH, "runtime_measured" => false,
         "native_qualification" => false)
end

validate()
end
