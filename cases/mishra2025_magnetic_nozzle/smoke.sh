#!/usr/bin/env bash
# ============================================================================
# Smoke test for the Mishra & Gurugubelli (2025) magnetic-nozzle reproduction.
#
# The mesh generation + geometry self-tests PASS.  The time-march currently
# aborts on step 1 with a CT magnetic-field NaN at the inlet corner — a
# documented solver-core blocker (docs/reproduction_notes.md §5.7) reproduced
# in both the Cartesian-slab and faithful-wedge meshes.  This script therefore
# (a) runs the geometry self-tests, (b) attempts the ideal-MHD and
# uniform-resistive runs, and (c) reports the blocker, not a false pass.
#
# Requires: julia in PATH (override JULIA=...).  Run from the case directory.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")"
JULIA="${JULIA:-julia}"
ROOT="$(cd ../.. && pwd)"
LOAD_PATH="${JULIA_LOAD_PATH:-$HOME/.julia/environments/v1.11:$ROOT:@stdlib}"

echo "=== [1/4] mesh generation (tiny, Cartesian slab) + geometry self-tests ==="
$JULIA gen_mesh.jl --tiny || { echo "MESH GEOMETRY CHECKS FAILED"; exit 1; }
echo "geometry self-checks: PASS"

echo
echo "=== [2/4] ideal-MHD attempt (B0=0.0125 T, 30 steps, CFL-safe first step) ==="
set +e
JULIA_LOAD_PATH="$LOAD_PATH" $JULIA run_case.jl 30 --tiny --b0 0.0125 --time 1e-7 --dt 2e-9
ideal_rc=$?
set -e
echo "ideal run exit=$ideal_rc (0 would indicate it cleared step 1)"

echo
echo "=== [3/4] uniform-resistive attempt (B0=0.0125 T, 20 steps) ==="
set +e
JULIA_LOAD_PATH="$LOAD_PATH" $JULIA run_case.jl 20 --tiny --resistive --b0 0.0125 --time 1e-7 --dt 2e-9
resist_rc=$?
set -e
echo "resistive run exit=$resist_rc"

echo
echo "=== [4/4] status ==="
if [ "$ideal_rc" -eq 0 ] && [ "$resist_rc" -eq 0 ]; then
  echo "BOTH RUNS CLEARED STEP 1 (positive sign)."
else
  echo "BLOCKER: time-march aborts at the step-1 post-CT-state reconciliation"
  echo "         NaN at the inlet corner -> docs/reproduction_notes.md ##5.7."
  echo "         Mesh + geometry self-tests pass; solver-core CT fix required."
  exit 1
fi