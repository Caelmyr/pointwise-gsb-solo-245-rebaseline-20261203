"""Final receipt statistics (full precision) for both batches, saved as JSON."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

sys.path.insert(0, "/workspace/work/scripts")
from receipt_fit2 import load_gate_sums, batch_irf, physical_roots, NPIX

import json

out = {}
for batch in ("r1", "r2"):
    base = Path(f"/workspace/work/data/{batch}/extract")
    h = batch_irf(base / "visit-25")
    pairs = []
    for v in range(1, 17):
        sums = load_gate_sums(base / f"visit-{v:02d}")
        row = {"visit": v, "trigger_serial": v}
        for label in ("fast", "slow"):
            entries = sums[label]
            assert len(entries) == 3 and all(e[3] == NPIX[label] for e in entries)
            S = np.array([e[2] / NPIX[label] for e in entries])
            roots = physical_roots(S, h)
            assert len(roots) == 1, (batch, v, label, roots)
            tau, A, B = roots[0]
            row[label] = {"tau_ns": tau, "amplitude": A, "background_per_tick": B}
        row["diff_ns"] = row["slow"]["tau_ns"] - row["fast"]["tau_ns"]
        pairs.append(row)
    diffs = np.array([p["diff_ns"] for p in pairs])
    n = len(diffs)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / np.sqrt(n)
    lower = mean - 1.96 * se
    out[batch] = {
        "n_pairs": n,
        "pairs": pairs,
        "mean_diff_ns": mean,
        "sample_sd_ns": sd,
        "se_of_mean_ns": float(se),
        "lower_bound_ns": float(lower),
        "card_lower_bound_ns": 3.885,
        "passes": bool(lower >= 3.885),
    }
    print(f"{batch}: n={n} mean={mean:.5f} sd={sd:.5f} SE={se:.5f} lower={lower:.5f} pass={lower >= 3.885}")
    print("  diffs:", " ".join(f"{d:.4f}" for d in diffs))

Path("/workspace/work/receipt_stats.json").write_text(json.dumps(out, indent=1))
print("written /workspace/work/receipt_stats.json")
