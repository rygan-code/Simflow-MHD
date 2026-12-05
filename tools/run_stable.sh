#!/usr/bin/env bash
# Linux/HPC entrypoint: does not depend on a recent system Python.
set -euo pipefail
stable_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
stable_catalog="$stable_repo/environments/stable/catalog.toml"
stable_value() {
    awk -v section="$1" -v key="$2" '
      BEGIN { active=(section=="") }
      /^\[/ { active=($0=="[" section "]"); next }
      active && $1==key && $2=="=" { gsub(/^"|"$/, "", $3); print $3; exit }
    ' "$stable_catalog"
}
stable_relative=$(stable_value linux cache)
stable_base=${SIMFLOW_STABLE_HOME:-"$HOME/$stable_relative"}
stable_julia="$stable_base/$(stable_value linux runtime)"
stable_depot="$stable_base/$(stable_value linux depot)"
stable_preferences=$(stable_value "" preferences)
stable_cuda_cache=$(stable_value linux cuda_cache)
stable_cuda_cache="$stable_base/${stable_cuda_cache:-cache}"
if [[ ! -x "$stable_julia" ]]; then
    printf 'Stable Julia is missing: %s\nInstall the catalog-pinned portable runtime first.\n' "$stable_julia" >&2
    exit 2
fi
if [[ -v JULIA_MPI_HAS_CUDA || -v JULIA_MPI_HAS_ROCM ]]; then
    printf 'MPI accelerator capability overrides are forbidden.\n' >&2
    exit 2
fi
mkdir -p -- "$stable_depot" "$stable_base/tmp" "$stable_cuda_cache"
export JULIA_DEPOT_PATH="$stable_depot"
export JULIA_LOAD_PATH="@:$stable_repo/$stable_preferences:@stdlib"
export JULIA_PKG_PRECOMPILE_AUTO=0 JULIA_PKG_OFFLINE=true
export TMPDIR="$stable_base/tmp" CUDA_CACHE_PATH="$stable_cuda_cache"
unset JULIA_PROJECT JULIA_CUDA_VERSION JULIA_CUDA_USE_BINARYBUILDER JULIA_CUDA_USE_COMPAT
stable_arguments=("$@")
case "${1:-}" in
    --info)
        [[ "$#" == 1 ]] || exit 64
        stable_arguments=(--eval 'using TOML; TOML.print(SimflowStableEnvironment.info(); sorted=true)')
        ;;
    --bootstrap)
        [[ "$#" == 1 ]] || exit 64
        export JULIA_PKG_OFFLINE=false
        stable_arguments=("$stable_repo/tools/bootstrap_stable.jl")
        ;;
esac
cd -- "$stable_repo"
exec "$stable_julia" --startup-file=no --history-file=no "--project=$stable_repo" \
    "--load=$stable_repo/tools/stable_prelude.jl" "${stable_arguments[@]}"
