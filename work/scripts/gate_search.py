"""Enumerate legal 3-gate schedules and score each by Fisher CRLB SE of tau.

Films (from planning fits, averaged over the two trigger conditions):
  fast: tau=0.5699 ns, A=7762.9 counts/pixel, B=8.760 counts/pixel/tick, 234 px
  slow: tau=4.4051 ns, A=8202.8 counts/pixel, B=8.883 counts/pixel/tick, 270 px
Conditions: as-found IRF (visit 21), repeat-timing IRF (visit 22).
Gate law: 3 gates, each 2..10 ticks, >=1 closed tick between, total open 16 ticks, inside 64.
Estimator: per-film region-sum 3-gate Poisson fit of (tau, A, B); SE from inverse Fisher.
"""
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
    # d/dtau [e * q] with q = 1 - exp(-TICK/tau)
    return e * (a / tau**2) * q - e * np.exp(-TICK / tau) * (TICK / tau**2)


def gate_sets():
    """Yield ((s0,e0),(s1,e1),(s2,e2)) legal schedules."""
    widths = [w for w in product(range(2, 11), repeat=3) if sum(w) == 16]
    for w0, w1, w2 in widths:
        for s0 in range(0, 64 - 16 - 2 + 1):
            e0 = s0 + w0
            for s1 in range(e0 + 1, 64 - 16 + (16 - w0 - w1) - 1 + 1):
                e1 = s1 + w1
                lo2 = e1 + 1
                hi2 = 64 - w2
                for s2 in range(lo2, hi2 + 1):
                    yield ((s0, e0), (s1, e1), (s2, e1 + w2 if False else s2 + w2))


def se_tau(conv, dconv, A, B, npx, gates):
    """CRLB SE of tau for region-sum 3-gate Poisson fit of (tau, A, B)."""
    I = np.zeros((3, 3))  # params: tau, A, B
    for s, e in gates:
        C = conv[s:e].sum()
        dC = dconv[s:e].sum()
        w = e - s
        S = npx * (A * C + B * w)
        grad = np.array([npx * A * dC, npx * C, npx * w])
        I += np.outer(grad, grad) / S
    try:
        cov = np.linalg.inv(I)
    except np.linalg.LinAlgError:
        return np.inf
    return np.sqrt(cov[0, 0])


def main():
    base = Path("/workspace/work/data/planning/extract")
    irfs = {
        "as-found": impulse_irf(base / "visit-21"),
        "repeat-timing": impulse_irf(base / "visit-22"),
    }
    # precompute convolutions
    convs = {}
    for cond, h in irfs.items():
        for label, p in FILMS.items():
            convs[cond, label] = (
                np.convolve(decay_kernel(p["tau"]), h)[:64],
                np.convolve(d_decay_kernel(p["tau"]), h)[:64],
            )

    results = []
    for gates in gate_sets():
        row = {}
        for cond in irfs:
            for label, p in FILMS.items():
                conv, dconv = convs[cond, label]
                row[cond, label] = se_tau(conv, dconv, p["A"], p["B"], NPIX[label], gates)
        results.append((gates, row))
    print(f"evaluated {len(results)} legal gate sets")

    # Pareto front over the 4 metrics
    keys = [("as-found", "fast"), ("as-found", "slow"), ("repeat-timing", "fast"), ("repeat-timing", "slow")]

    def dominated(a, b):
        return all(b[k] <= a[k] + 1e-15 for k in keys) and any(b[k] < a[k] - 1e-15 for k in keys)

    front = []
    for i, (g, r) in enumerate(results):
        if not any(dominated(r, r2) for _, r2 in results):
            front.append((g, r))
    print(f"Pareto front size: {len(front)}")

    # sort front by worst-case SE
    front.sort(key=lambda gr: max(gr[1][k] for k in keys))
    print("\nTop 25 Pareto-optimal sets by minimax SE:")
    for g, r in front[:25]:
        print(f"  {g}  " + "  ".join(f"{c}/{l}={r[c, l]:.4f}" for c, l in keys)
              + f"  max={max(r[k] for k in keys):.4f}")

    # the receipt-programmed set
    target = ((0, 3), (9, 18), (41, 45))
    for g, r in results:
        if g == target:
            print(f"\nreceipt-programmed set {g}: "
                  + "  ".join(f"{c}/{l}={r[c, l]:.4f}" for c, l in keys)
                  + f"  max={max(r[k] for k in keys):.4f}")
            on = any(g == fg for fg, _ in front)
            print(f"  on Pareto front: {on}")
            # find dominators
            doms = [(fg, fr) for fg, fr in results if dominated(r, fr)]
            print(f"  dominated by {len(doms)} sets")
            for fg, fr in sorted(doms, key=lambda x: max(x[1][k] for k in keys))[:10]:
                print(f"    {fg}  " + "  ".join(f"{c}/{l}={fr[c, l]:.4f}" for c, l in keys))
            break


if __name__ == "__main__":
    main()
