#!/usr/bin/env bash
# ============================================================================
# Regression check for the magnetic-nozzle step-1 corner NaN fix.
#
# Before the fix, the first RK step aborted at the post-CT-state reconciliation
# with a NaN corner B at cell (5,5,4)/(5,5,5) on both the Cartesian slab and
# the r-z wedge.  After the fix the first step completes with finite B/rho/U/p.
#
# This check asserts the case clears step 1 (no step-1 STRICT CT failure).  It
# does NOT assert long-time advancement, which is separately blocked by the
# documented low-beta background-field cancellation (reproduction_notes.md 5.7).
#
# Requires: julia in PATH (override JULIA=...).  Run from the case directory.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")"
JULIA="${JULIA:-julia}"
ROOT="$(cd ../.. && pwd)"
LOAD_PATH="${JULIA_LOAD_PATH:-$HOME/.julia/environments/v1.11:$ROOT:@stdlib}"

echo "=== build tiny mesh (Cartesian slab) + geometry self-tests ==="
$JULIA gen_mesh.jl --tiny || { echo "MESH FAILED"; exit 1; }

echo "=== run 4 steps (B0=0.025 T) ==="
set +e
JULIA_LOAD_PATH="$LOAD_PATH" $JULIA run_case.jl 4 --tiny --b0 0.025 --time 1e-7 --dt 2e-9 \
    > /tmp/mn_corner_regress.log 2>&1
rc=$?
set -e

echo "exit=$rc"
if grep -q "STRICT CT POSITIVITY VIOLATION.*step=1" /tmp/mn_corner_regress.log; then
    echo "FAIL: corner NaN / positivity failure at step 1 (fix regressed)."
    grep -m1 "STRICT CT POSITIVITY VIOLATION" /tmp/mn_corner_regress.log || true
    exit 1
fi
if grep -q "taskgraph post-step complete: step=1" /tmp/mn_corner_regress.log; then
    echo "PASS: step 1 completed with finite B/state (corner NaN fixed)."
    echo "  (run later aborts on the known low-beta blocker, not the corner NaN.)"
    exit 0
fi
echo "FAIL: did not reach completion of step 1 (see /tmp/mn_corner_regress.log)."
exit 1
