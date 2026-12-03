"""Planning analysis: fit film decay parameters from the full-grid planning references.

Model per tick t (0.25 ns): mu[t] = A * conv[t] + B   (counts per pixel)
  conv = decay(tau) (x) h     -- native-tick convolution with the measured IRF
  decay[t] = integral of exp(-t/tau) over tick t
IRF: impulse visit body-mean trace, dark 2 counts/tick subtracted, clipped, normalized.
Poisson ML: profile over tau, IRLS for (A, B) at each tau.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header

TICK = 0.25
REGIONS = {"fast": (14, 29, 27, 47), "slow": (40, 29, 55, 47)}
NPIX = {k: (x1 - x0) * (y1 - y0) for k, (x0, y0, x1, y1) in REGIONS.items()}


def load_traces(vdir):
    """Per-tick region-sum traces and body-mean trace for a 64-gate planning visit."""
    gates = {}
    for png in sorted(Path(vdir).glob("count-*.png")):
        native = np.array(Image.open(png), dtype=np.int64)
        valid = np.ones(native.shape, dtype=bool)
        mask_png = png.with_name(png.name.replace("count-", "mask-"))
        if mask_png.exists():
            valid &= np.array(Image.open(mask_png).convert("L")) >= 128
        fields, _ = header(native, valid)
        gates[fields[1]] = (native, valid)
    n = len(gates)
    traces = {label: np.zeros(n) for label in REGIONS}
    body = np.zeros(n)
    for o in range(n):
        native, valid = gates[o]
        for label, (x0, y0, x1, y1) in REGIONS.items():
            reg = native[y0:y1, x0:x1]
            rv = valid[y0:y1, x0:x1]
            assert rv.all()
            traces[label][o] = reg.sum() / NPIX[label]  # per-pixel mean
        b = native[24:60, 10:247]
        body[o] = b.mean()
    return traces, body


def decay_kernel(tau, n=64):
    a = np.arange(n) * TICK
    return np.exp(-a / tau) * (-np.expm1(-TICK / tau))


def convolved(tau, h, n=64):
    return np.convolve(decay_kernel(tau, n), h)[:n]


def irls_ab(c, y):
    """Poisson ML fit of y ~ A*c + B (per-pixel counts). Returns A, B, mu."""
    A, B = max((y - 2.0).max(), 1.0), 2.0
    for _ in range(200):
        mu = np.maximum(A * c + B, 1e-9)
        w = 1.0 / mu
        # weighted least squares update for [A, B]
        X = np.stack([c, np.ones_like(c)], axis=1)
        WX = X * w[:, None]
        beta = np.linalg.solve(X.T @ WX, X.T @ (w * y))
        A_new, B_new = beta
        if B_new < 0:
            B_new = 0.0
        if A_new < 0:
            A_new = 0.0
        if abs(A_new - A) < 1e-12 and abs(B_new - B) < 1e-12:
            A, B = A_new, B_new
            break
        A, B = A_new, B_new
    mu = A * c + B
    return A, B, mu


def poisson_dev(y, mu):
    mu = np.maximum(mu, 1e-12)
    term = np.where(y > 0, y * np.log(y / mu) - (y - mu), mu)
    return 2.0 * np.sum(term)


def fit_trace(y, h):
    """Profile Poisson ML over tau. Returns tau, A, B, dev."""
    best = None
    taus = np.geomspace(0.2, 12.0, 400)
    for tau in taus:
        c = convolved(tau, h)
        A, B, mu = irls_ab(c, y)
        d = poisson_dev(y, mu)
        if best is None or d < best[0]:
            best = (d, tau, A, B)
    # refine around best
    d0, tau0, A0, B0 = best
    for tau in np.linspace(tau0 * 0.97, tau0 * 1.03, 61):
        c = convolved(tau, h)
        A, B, mu = irls_ab(c, y)
        d = poisson_dev(y, mu)
        if d < d0:
            d0, tau0, A0, B0 = d, tau, A, B
    return tau0, A0, B0, d0


base = Path("/workspace/work/data/planning/extract")
out = {}
for cond, svisit, ivisit in (("as-found", "visit-01", "visit-21"), ("repeat-timing", "visit-02", "visit-22")):
    traces, _ = load_traces(base / svisit)
    _, impulse = load_traces(base / ivisit)
    h = np.maximum(impulse - 2.0, 0.0)
    h = h / h.sum()
    print(f"=== condition {cond}: IRF nonzero ticks {np.flatnonzero(h > 1e-6)} "
          f"weights {np.round(h[h > 1e-6], 4)}")
    for label in ("fast", "slow"):
        tau, A, B, dev = fit_trace(traces[label], h)
        print(f"  {label}: tau={tau:.4f} ns  A={A:.1f} counts/pixel  B={B:.3f} counts/pixel/tick  dev={dev:.1f} (60 dof)")
        out[(cond, label)] = dict(tau=tau, A=A, B=B)

import json
print(json.dumps({f"{c}/{l}": v for (c, l), v in out.items()}, indent=1))
