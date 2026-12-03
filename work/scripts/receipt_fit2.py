"""Receipt analysis v2: robust per-visit paired lifetime fits.

For each visit, per film: find ALL roots of the 3-gate exact system on a dense
tau grid, keep physical roots (A>0, B>0), verify the 3 gate sums reproduce.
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
W = np.array([e - s for s, e in GATES], dtype=float)


def decay_kernel(tau, n=64):
    a = np.arange(n) * TICK
    return np.exp(-a / tau) * (-np.expm1(-TICK / tau))


def load_gate_sums(vdir):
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
            out.setdefault(label, []).append((first, stop, float(reg[rv].sum()), int(rv.sum())))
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
    h = np.maximum(h - 1.0, 0.0)
    return h / h.sum()


def gate_C(tau, h):
    conv = np.convolve(decay_kernel(tau), h)[:64]
    return np.array([conv[s:e].sum() for s, e in GATES])


def solve_ab(tau, h, S):
    C = gate_C(tau, h)
    M = np.array([[C[0], W[0]], [C[2], W[2]]])
    if abs(np.linalg.det(M)) < 1e-12:
        return None
    A, B = np.linalg.solve(M, [S[0], S[2]])
    resid = A * C[1] + B * W[1] - S[1]
    return A, B, resid


def resid_of(tau, h, S):
    r = solve_ab(tau, h, S)
    return np.nan if r is None else r[2]


def physical_roots(S, h):
    grid = np.geomspace(0.05, 40.0, 2400)
    vals = []
    for tau in grid:
        r = solve_ab(tau, h, S)
        vals.append(np.nan if r is None else r[2])
    vals = np.asarray(vals)
    roots = []
    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        fa, fb = vals[i], vals[i + 1]
        if not (np.isfinite(fa) and np.isfinite(fb)) or fa * fb >= 0:
            continue
        # bisection
        for _ in range(100):
            m = 0.5 * (a + b)
            fm = resid_of(m, h, S)
            if not np.isfinite(fm):
                break
            if fa * fm <= 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        tau = 0.5 * (a + b)
        r = solve_ab(tau, h, S)
        if r is None:
            continue
        A, B, _ = r
        # verify all three gates reproduce
        C = gate_C(tau, h)
        model = A * C + B * W
        err = np.max(np.abs(model - S))
        if A > 0 and B > 0 and err < 1e-6 * max(1.0, np.max(S)):
            roots.append((tau, A, B))
    # dedupe
    uniq = []
    for r in roots:
        if not uniq or abs(r[0] - uniq[-1][0]) > 1e-4:
            uniq.append(r)
    return uniq


def run_batch(batch):
    base = Path(f"/workspace/work/data/{batch}/extract")
    h = batch_irf(base / "visit-25")
    print(f"=== {batch}: IRF {np.round(h, 4)}")
    diffs = []
    for v in range(1, 17):
        sums = load_gate_sums(base / f"visit-{v:02d}")
        line = f"  visit {v:2d}: "
        taus = {}
        for label in ("fast", "slow"):
            entries = sums[label]
            S = np.array([e[2] / NPIX[label] for e in entries])
            roots = physical_roots(S, h)
            if len(roots) != 1:
                line += f"{label}: {len(roots)} physical roots {[(round(r[0],4)) for r in roots]}  "
                taus[label] = None
            else:
                tau, A, B = roots[0]
                taus[label] = tau
                line += f"{label}: tau={tau:.4f} A={A:9.1f} B={B:7.3f}   "
        if taus.get("fast") and taus.get("slow"):
            d = taus["slow"] - taus["fast"]
            diffs.append(d)
            line += f"diff={d:.4f}"
        print(line)
    diffs = np.array(diffs)
    n = len(diffs)
    if n:
        mean = diffs.mean()
        sd = diffs.std(ddof=1) if n > 1 else float("nan")
        se = sd / np.sqrt(n)
        lower = mean - 1.96 * se
        print(f"  n={n} mean={mean:.4f} sd={sd:.4f} SE={se:.4f} lower={lower:.4f} bound=3.885 PASS={lower >= 3.885}")
    return diffs


if __name__ == "__main__":
    for batch in ("r1", "r2"):
        run_batch(batch)
