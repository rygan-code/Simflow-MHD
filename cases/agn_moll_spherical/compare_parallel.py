"""Compare identical four-block meshes run on one and four MPI ranks.

Use --monolithic only to measure decomposition sensitivity; that comparison
uses a different interface stencil and is not an MPI equivalence test.
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", type=Path)
parser.add_argument("--step", type=int, default=4)
parser.add_argument("--monolithic", action="store_true")
parser.add_argument("--rtol", type=float, default=1e-11)
parser.add_argument("--atol", type=float, default=1e-13)
args = parser.parse_args()
report = {}
for name in ["rho", "p", "u", "v", "w", "Bx", "By", "Bz"]:
    actual = []
    reference = []
    for bid in range(4):
        with h5py.File(args.base / f"PLT/plt-{args.step}-b{bid}.h5") as f:
            actual.append(f[name][:])
        if not args.monolithic:
            with h5py.File(args.base / f"blocks4-rank1/PLT/plt-{args.step}-b{bid}.h5") as f:
                reference.append(f[name][:])
    if args.monolithic:
        with h5py.File(args.base / f"serial/PLT/plt-{args.step}-b0.h5") as f:
            a = f[name][:]
        b = np.concatenate([np.concatenate(actual[:2], axis=1),
                            np.concatenate(actual[2:], axis=1)], axis=0)
    else:
        a = np.concatenate([x.ravel() for x in reference])
        b = np.concatenate([x.ravel() for x in actual])
    report[name] = {
        "max_abs": float(np.max(np.abs(a-b))),
        "relative_l2": float(np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-300)),
        "finite": bool(np.isfinite(b).all() and np.isfinite(a).all()),
        "within_tolerance": bool(np.allclose(a, b, rtol=args.rtol, atol=args.atol)),
    }
result = {"comparison": "decomposition_sensitivity" if args.monolithic else "mpi_equivalence",
          "step": args.step, "rtol": args.rtol, "atol": args.atol, "fields": report}
print(json.dumps(result, indent=2))
filename = "decomposition_comparison.json" if args.monolithic else "mpi_same_mesh_comparison.json"
(args.base / filename).write_text(json.dumps(result, indent=2), encoding="utf-8")
if not args.monolithic and not all(v["within_tolerance"] and v["finite"] for v in report.values()):
    raise SystemExit("MPI equivalence check failed")
