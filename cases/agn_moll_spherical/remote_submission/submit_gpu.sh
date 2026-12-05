#!/bin/bash
#SBATCH --job-name=moll-gpu-check
#SBATCH --partition=A800-N
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd /data/user/yuchangping/tmp_runs/moll_gpu_20260909
export JULIA_DEPOT_PATH="$PWD/depot:$HOME/.julia:"
export JULIA_PKG_OFFLINE=true
export JULIA_PKG_PRECOMPILE_AUTO=0
export OPENBLAS_NUM_THREADS=1
export JULIA_NUM_THREADS=8
printf 'START %s HOST %s JOB %s\n' "$(date -Is)" "$(hostname)" "$SLURM_JOB_ID"
test -f dependencies_ready.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
julia --project=. -e 'using CUDA; CUDA.functional() || error("CUDA unavailable"); CUDA.versioninfo()'
julia --project=. cases/agn_moll_spherical/test_boundary.jl > boundary_test.log 2>&1
julia --project=. cases/agn_moll_spherical/run.jl --device=cpu --r0=5 --tau-k=2 --rotation=true > cpu.log 2>&1
julia --project=. cases/agn_moll_spherical/run.jl --device=cuda --r0=5 --tau-k=2 --rotation=true > gpu.log 2>&1
python3 compare.py
julia --project=. compare_fields.jl
printf 'COMPLETED %s\n' "$(date -Is)" > job_completed.txt
