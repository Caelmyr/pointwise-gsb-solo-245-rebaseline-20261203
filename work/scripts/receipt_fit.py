"""Receipt analysis: per-visit paired lifetime fits from the programmed 3 gates.

IRF: batch visit-25 body-mean trace, dark 1 count/tick subtracted, clipped, normalized;
zero response beyond tick 16 per the work card.
Per visit 1-16, per film: region gate sums S1,S2,S3 -> solve (tau, A, B) exactly:
  S_k = N * (A * C_k(tau) + B * w_k), k=1..3
Given tau, A and B solve linearly from gates 1&3; gate 2 residual -> root in tau.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header

TICK = 0.25
GATES = ((0, 3), (9, 18), (41, 45))
REGIONS = {"fast": (14, 29, 27, 47), "slow": (40, 29, 55, 47)}
NPIX = {k: (x1 - x0) * (y1 - y0) for k, (x0, y0, x1, y1) in REGIONS.items()}


def decay_kernel(tau, n=64):
    a = np.arange(n) * TICK
    return np.exp(-a / tau) * (-np.expm1(-TICK / tau))


def load_gate_sums(vdir):
    """Per gate, per film region sums for one receipt visit."""
    out = {}
    for png in sorted(Path(vdir).glob("count-*.png")):
        native = np.array(Image.open(png), dtype=np.int64)
        valid = np.ones(native.shape, dtype=bool)
        mask_png = png.with_name(png.name.replace("count-", "mask-"))
        if mask_png.exists():
            valid &= np.array(Image.open(mask_png).convert("L")) >= 128
        fields, _ = header(native, valid)
        first, stop = fields[2], fields[3]
        for label, (x0, y0, x1, y1) in REGIONS.items():
            reg = native[y0:y1, x0:x1]
            rv = valid[y0:y1, x0:x1]
            n_valid = int(rv.sum())
            total = float(reg[rv].sum())
            out.setdefault(label, []).append((first, stop, total, n_valid))
    for label in out:
        out[label].sort()
    return out


def batch_irf(vdir):
    means = {}
    for png in sorted(Path(vdir).glob("count-*.png")):
        native = np.array(Image.open(png), dtype=np.int64)
        fields, _ = header(native, np.ones(native.shape, dtype=bool))
        means[fields[2]] = native[24:60, 10:247].mean()
    h = np.zeros(64)
    for first, m in means.items():
        h[first] = m
    h = np.maximum(h - 1.0, 0.0)  # timing dark 1 count/tick
    return h / h.sum()


def solve_film(sums, widths, h, lo=0.05, hi=30.0):
    """Exact 3x3 solve for (tau, A, B) given gate sums (per-pixel)."""
    S = np.asarray(sums, dtype=float)
    w = np.asarray(widths, dtype=float)

    def residual(tau):
        conv = np.convolve(decay_kernel(tau), h)[:64]
        C = np.array([conv[s:e].sum() for s, e in GATES])
        # solve A, B from gates 0 and 2: A*C0 + B*w0 = S0 ; A*C2 + B*w2 = S2
        M = np.array([[C[0], w[0]], [C[2], w[2]]])
        try:
            A, B = np.linalg.solve(M, [S[0], S[2]])
        except np.linalg.LinAlgError:
            return np.nan
        return A * C[1] + B * w[1] - S[1]

    # bracket the root
    grid = np.geomspace(lo, hi, 600)
    vals = []
    for tau in grid:
        vals.append(residual(tau))
    vals = np.asarray(vals)
    roots = []
    for i in range(len(grid) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            a, b = grid[i], grid[i + 1]
            fa, fb = vals[i], vals[i + 1]
            for _ in range(80):
                m = 0.5 * (a + b)
                fm = residual(m)
                if fa * fm <= 0:
                    b, fb = m, fm
                else:
                    a, fa = m, fm
            roots.append(0.5 * (a + b))
    if len(roots) != 1:
        return None
    tau = roots[0]
    conv = np.convolve(decay_kernel(tau), h)[:64]
    C = np.array([conv[s:e].sum() for s, e in GATES])
    M = np.array([[C[0], w[0]], [C[2], w[2]]])
    A, B = np.linalg.solve(M, [S[0], S[2]])
    return tau, A, B


def run_batch(batch):
    base = Path(f"/workspace/work/data/{batch}/extract")
    h = batch_irf(base / "visit-25")
    print(f"=== {batch}: IRF ticks {np.flatnonzero(h > 1e-9)[:8]}... weights {np.round(h[h > 1e-9], 4)[:6]}")
    diffs = []
    rows = []
    for v in range(1, 17):
        vdir = base / f"visit-{v:02d}"
        sums = load_gate_sums(vdir)
        row = {"visit": v}
        ok = True
        for label in ("fast", "slow"):
            entries = sums[label]
            if len(entries) != 3 or any(e[3] != NPIX[label] for e in entries):
                print(f"  visit {v} {label}: SUPPORT/GATE PROBLEM {entries}")
                ok = False
                continue
            gate_sums = [e[2] / NPIX[label] for e in entries]  # per-pixel
            widths = [e[1] - e[0] for e in entries]
            fit = solve_film(gate_sums, widths, h)
            if fit is None:
                print(f"  visit {v} {label}: no unique root")
                ok = False
                continue
            tau, A, B = fit
            row[label] = (tau, A, B)
        if ok:
            diff = row["slow"][0] - row["fast"][0]
            row["diff"] = diff
            diffs.append(diff)
            rows.append(row)
            print(f"  visit {v:2d}: tau_fast={row['fast'][0]:.4f} (A={row['fast'][1]:8.1f}, B={row['fast'][2]:.3f})  "
                  f"tau_slow={row['slow'][0]:.4f} (A={row['slow'][1]:8.1f}, B={row['slow'][2]:.3f})  diff={diff:.4f}")
    diffs = np.array(diffs)
    n = len(diffs)
    mean = diffs.mean()
    sd = diffs.std(ddof=1)
    se = sd / np.sqrt(n)
    lower = mean - 1.96 * se
    print(f"  n={n} mean_diff={mean:.4f} ns  sample_sd={sd:.4f}  SE={se:.4f}  "
          f"lower_bound(mean-1.96*SE)={lower:.4f}  card_bound=3.885  PASS={lower >= 3.885}")
    return rows, diffs


if __name__ == "__main__":
    for batch in ("r1", "r2"):
        run_batch(batch)
