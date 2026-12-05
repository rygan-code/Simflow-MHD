#!/bin/bash
#SBATCH --job-name=moll-sphere-test
#SBATCH --partition=Intel-8358-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd /data/user/yuchangping/tmp_runs/moll_spherical_20260909
export JULIA_DEPOT_PATH="$PWD/depot:$HOME/.julia:"
export JULIA_PKG_PRECOMPILE_AUTO=0
export OPENBLAS_NUM_THREADS=1
export JULIA_NUM_THREADS=8
printf 'START %s HOST %s JOB %s\n' "$(date -Is)" "$(hostname)" "$SLURM_JOB_ID"
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. cases/agn_moll_spherical/test_boundary.jl > boundary_test.log 2>&1
julia --project=. cases/agn_moll_spherical/run.jl --r0=5 --tau-k=2 --rotation=false > control.log 2>&1
julia --project=. cases/agn_moll_spherical/run.jl --r0=5 --tau-k=2 --rotation=true > rotation.log 2>&1
printf 'COMPLETED %s\n' "$(date -Is)" > job_completed.txt
