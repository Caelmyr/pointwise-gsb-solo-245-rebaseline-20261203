"""Trade-off numbers for the adopted gate set + Monte Carlo validation of CRLB SEs."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/work/scripts")
from photondecay.clock import header
from gate_search2 import impulse_irf, decay_kernel, d_decay_kernel, se_all, NPIX, FILMS, CONDS, LABELS

SE = np.load("/workspace/work/scripts/se_matrix.npy")
starts = np.load("/workspace/work/scripts/gate_starts.npy")
ends = np.load("/workspace/work/scripts/gate_ends.npy")
names = [f"{c}/{l}" for c in CONDS for l in LABELS]
flat = SE.reshape(len(SE), 4)

print("best achievable per metric (over all 1,050,168 legal sets):")
for k, nm in enumerate(names):
    i = np.argmin(flat[:, k])
    print(f"  {nm}: {flat[i, k]:.5f}  at [{starts[i][0]},{ends[i][0]})[{starts[i][1]},{ends[i][1]})[{starts[i][2]},{ends[i][2]})")

tidx = np.flatnonzero((starts == [0, 9, 41]).all(axis=1) & (ends == [3, 18, 45]).all(axis=1))[0]
print(f"\nadopted [[0,3),[9,18),[41,45)]: {dict(zip(names, np.round(flat[tidx], 5)))}")

# minimax optimum
mm = np.argmin(flat.max(axis=1))
print(f"minimax set [{starts[mm][0]},{ends[mm][0]})[{starts[mm][1]},{ends[mm][1]})[{starts[mm][2]},{ends[mm][2]}): "
      f"{dict(zip(names, np.round(flat[mm], 5)))}")

# best slow-film SE achievable if fast SE must stay within 2x and 5x of adopted
for factor in (2.0, 5.0):
    for ci, cond in enumerate(CONDS):
        cap = factor * flat[tidx][names.index(f"{cond}/fast")]
        ok = flat[:, names.index(f"{cond}/fast")] <= cap
        j = np.flatnonzero(ok)[np.argmin(flat[ok][:, names.index(f"{cond}/slow")])]
        print(f"  {cond}: fast<={cap:.4f} -> best slow {flat[j, names.index(f'{cond}/slow')]:.5f} "
              f"(adopted slow {flat[tidx][names.index(f'{cond}/slow')]:.5f}, "
              f"loss {(flat[tidx][names.index(f'{cond}/slow')] / flat[j, names.index(f'{cond}/slow')] - 1) * 100:.0f}%)")

# ---- Monte Carlo validation of the exact-solve estimator under the adopted gates ----
print("\nMonte Carlo validation (region sums, 4000 reps):")
GATES = ((0, 3), (9, 18), (41, 45))
W = np.array([e - s for s, e in GATES], dtype=float)
base = Path("/workspace/work/data/planning/extract")
irfs = {"as-found": impulse_irf(base / "visit-21"), "repeat-timing": impulse_irf(base / "visit-22")}
rng = np.random.default_rng(7)


def solve_one(S, h):
    grid = np.geomspace(0.05, 40.0, 800)
    def resid(tau):
        conv = np.convolve(decay_kernel(tau), h)[:64]
        C = np.array([conv[s:e].sum() for s, e in GATES])
        M = np.array([[C[0], W[0]], [C[2], W[2]]])
        if abs(np.linalg.det(M)) < 1e-12:
            return np.nan
        A, B = np.linalg.solve(M, [S[0], S[2]])
        return A * C[1] + B * W[1] - S[1]
    vals = np.array([resid(t) for t in grid])
    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        fa, fb = vals[i], vals[i + 1]
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = resid(m)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            tau = 0.5 * (a + b)
            conv = np.convolve(decay_kernel(tau), h)[:64]
            C = np.array([conv[s:e].sum() for s, e in GATES])
            A, B = np.linalg.solve(np.array([[C[0], W[0]], [C[2], W[2]]]), [S[0], S[2]])
            if A > 0 and B > 0:
                return tau
    return np.nan


for cond in CONDS:
    h = irfs[cond]
    for label in LABELS:
        p = FILMS[label]
        conv = np.convolve(decay_kernel(p["tau"]), h)[:64]
        C = np.array([conv[s:e].sum() for s, e in GATES])
        mu = NPIX[label] * (p["A"] * C + p["B"] * W)
        taus = []
        for _ in range(4000):
            S = rng.poisson(mu) / NPIX[label]
            taus.append(solve_one(S, h))
        taus = np.asarray(taus)
        good = np.isfinite(taus)
        sd = taus[good].std(ddof=1)
        crlb = flat[tidx][names.index(f"{cond}/{label}")]
        print(f"  {cond}/{label}: MC sd={sd:.5f} ns  CRLB={crlb:.5f} ns  solved={good.mean() * 100:.1f}%  "
              f"bias={taus[good].mean() - p['tau']:+.5f}")
