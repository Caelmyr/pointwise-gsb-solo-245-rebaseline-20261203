"""Vectorized enumeration of legal 3-gate schedules scored by Fisher CRLB SE of tau."""
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header

TICK = 0.25
NPIX = {"fast": 234, "slow": 270}
FILMS = {
    "fast": dict(tau=0.5699, A=7762.9, B=8.760),
    "slow": dict(tau=4.4051, A=8202.8, B=8.883),
}
CONDS = ("as-found", "repeat-timing")
LABELS = ("fast", "slow")


def impulse_irf(vdir):
    gates = {}
    for png in sorted(Path(vdir).glob("count-*.png")):
        native = np.array(Image.open(png), dtype=np.int64)
        fields, _ = header(native, np.ones(native.shape, dtype=bool))
        gates[fields[1]] = native[24:60, 10:247].mean()
    h = np.maximum(np.array([gates[o] for o in sorted(gates)]) - 2.0, 0.0)
    return h / h.sum()


def decay_kernel(tau, n=64):
    a = np.arange(n) * TICK
    return np.exp(-a / tau) * (-np.expm1(-TICK / tau))


def d_decay_kernel(tau, n=64):
    a = np.arange(n) * TICK
    e = np.exp(-a / tau)
    q = -np.expm1(-TICK / tau)
    return e * (a / tau**2) * q - e * np.exp(-TICK / tau) * (TICK / tau**2)


def all_gate_sets():
    """Arrays (n,3) starts and (n,3) ends for every legal schedule."""
    starts, ends = [], []
    for w0, w1, w2 in (w for w in product(range(2, 11), repeat=3) if sum(w) == 16):
        # 0<=s0, s0+w0+1<=s1, s1+w1+1<=s2, s2+w2<=64
        # substitute t0=s0, t1=s1-w0-1, t2=s2-w0-w1-2 -> 0<=t0<=t1<=t2<=64-18
        hi = 64 - 18
        t = np.array([(a, b, c) for a in range(hi + 1) for b in range(a, hi + 1)
                      for c in range(b, hi + 1)], dtype=np.int64)
        s = np.stack([t[:, 0], t[:, 1] + w0 + 1, t[:, 2] + w0 + w1 + 2], axis=1)
        e = s + np.array([w0, w1, w2])
        starts.append(s)
        ends.append(e)
    return np.concatenate(starts), np.concatenate(ends)


def se_all(starts, ends, conv, dconv, A, B, npx):
    """Vectorized CRLB SE(tau) for all schedules. Params (tau, A, B)."""
    cc = np.concatenate([[0.0], np.cumsum(conv)])
    cd = np.concatenate([[0.0], np.cumsum(dconv)])
    C = cc[ends] - cc[starts]          # (n,3)
    dC = cd[ends] - cd[starts]
    w = (ends - starts).astype(float)
    S = npx * (A * C + B * w)          # gate mean counts (region sums)
    g_tau = npx * A * dC
    g_A = npx * C
    g_B = npx * w
    # Fisher components
    Itt = np.sum(g_tau * g_tau / S, axis=1)
    ItA = np.sum(g_tau * g_A / S, axis=1)
    ItB = np.sum(g_tau * g_B / S, axis=1)
    IAA = np.sum(g_A * g_A / S, axis=1)
    IAB = np.sum(g_A * g_B / S, axis=1)
    IBB = np.sum(g_B * g_B / S, axis=1)
    # (0,0) element of inverse = cofactor / det
    cof = IAA * IBB - IAB * IAB
    det = (Itt * IAA * IBB + 2 * ItA * ItB * IAB
           - Itt * IAB * IAB - IAA * ItB * ItB - IBB * ItA * ItA)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = cof / det
    var[det <= 0] = np.inf
    return np.sqrt(var)


def main():
    base = Path("/workspace/work/data/planning/extract")
    irfs = {
        "as-found": impulse_irf(base / "visit-21"),
        "repeat-timing": impulse_irf(base / "visit-22"),
    }
    starts, ends = all_gate_sets()
    n = len(starts)
    print(f"legal gate sets: {n}", flush=True)

    SE = np.zeros((n, 2, 2))  # set x cond x film
    for ci, cond in enumerate(CONDS):
        h = irfs[cond]
        for fi, label in enumerate(LABELS):
            p = FILMS[label]
            conv = np.convolve(decay_kernel(p["tau"]), h)[:64]
            dconv = np.convolve(d_decay_kernel(p["tau"]), h)[:64]
            SE[:, ci, fi] = se_all(starts, ends, conv, dconv, p["A"], p["B"], NPIX[label])

    keys = [(ci, fi) for ci in range(2) for fi in range(2)]
    names = [f"{c}/{l}" for c in CONDS for l in LABELS]

    # sequential Pareto sweep sorted by max SE (a dominator must have max <= ours)
    order = np.argsort(SE.max(axis=(1, 2)), kind="stable")
    front_idx = []
    front_vecs = []
    for i in order:
        v = SE[i].reshape(4)
        if not any(np.all(fv <= v + 1e-15) and np.any(fv < v - 1e-15) for fv in front_vecs):
            front_idx.append(i)
            front_vecs.append(v)
    print(f"Pareto front size: {len(front_idx)}")

    def fmt(gates):
        s, e = gates
        return "[" + ",".join(f"[{a},{b})" for a, b in zip(s, e)) + "]"

    print("\nPareto-optimal sets (sorted by minimax):")
    for i in front_idx[:30]:
        v = SE[i]
        print(f"  {fmt((starts[i], ends[i]))}  " + "  ".join(f"{nm}={v.flat[k]:.4f}" for k, nm in enumerate(names))
              + f"  max={v.max():.4f}")

    target = np.array([[0, 9, 41]]), np.array([[3, 18, 45]])
    tidx = np.flatnonzero((starts == target[0][0]).all(axis=1) & (ends == target[1][0]).all(axis=1))[0]
    v = SE[tidx]
    print(f"\nreceipt-programmed set {fmt((starts[tidx], ends[tidx]))}:")
    print("  " + "  ".join(f"{nm}={v.flat[k]:.4f}" for k, nm in enumerate(names)) + f"  max={v.max():.4f}")
    on_front = tidx in set(front_idx)
    print(f"  on Pareto front: {on_front}")
    if not on_front:
        doms = [i for i in range(n) if np.all(SE[i] <= v + 1e-15) and np.any(SE[i] < v - 1e-15)]
        print(f"  dominated by {len(doms)} sets; best 12 by minimax:")
        doms.sort(key=lambda i: SE[i].max())
        for i in doms[:12]:
            dv = SE[i]
            print(f"    {fmt((starts[i], ends[i]))}  " + "  ".join(f"{nm}={dv.flat[k]:.4f}" for k, nm in enumerate(names))
                  + f"  max={dv.max():.4f}")

    np.save("/workspace/work/scripts/se_matrix.npy", SE)
    np.save("/workspace/work/scripts/gate_starts.npy", starts)
    np.save("/workspace/work/scripts/gate_ends.npy", ends)


if __name__ == "__main__":
    main()
