"""Check real solver smoke outputs; no third-party Python dependencies."""
import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent / "outputs"
summary = []
for model in ("hel2", "uni"):
    for amplitude in (0.0, 0.01):
        runs = sorted(p for p in root.glob(f"{model}-smoke-a{amplitude}-*")
                      if (p / "completed.txt").is_file())
        assert runs, (model, amplitude, "no completed run")
        run = runs[-1]
        with (run / "diagnostics.csv").open() as stream:
            rows = [{k: float(v) for k, v in row.items()}
                    for row in csv.DictReader(stream)]
        assert len(rows) == 5, run
        assert all(math.isfinite(v) for r in rows for v in r.values()), run
        assert [r["step"] for r in rows] == list(range(5)), run
        for n, row in enumerate(rows):
            assert abs(row["time"] - n * 0.0005) < 1e-14, (run, row)
            assert row["rho_min"] > 0 and row["p_min"] > 0, run
            assert row["relative_divb"] < 1e-10, run
        assert abs(rows[0]["seed_projection"] - amplitude) < 1e-12, run
        assert (run / "PLT" / "effective_case.toml").is_file(), run
        assert list((run / "PLT").glob("*.xmf")), run
        assert list((run / "PLT").glob("*.h5")), run
        summary.append(dict(
            model=model, amplitude=amplitude, directory=str(run),
            final_time=rows[-1]["time"],
            min_pressure=min(r["p_min"] for r in rows),
            min_density=min(r["rho_min"] for r in rows),
            max_relative_divb=max(r["relative_divb"] for r in rows),
            initial_transverse_ke=rows[0]["transverse_ke"],
            final_transverse_ke=rows[-1]["transverse_ke"],
        ))
(root / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print("PASS: four real solver runs, times, positivity, CT divergence, seed and output artifacts")
