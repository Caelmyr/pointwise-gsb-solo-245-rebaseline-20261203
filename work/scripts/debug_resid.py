"""Debug the 3-gate solve residual for r1 visit-01."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

sys.path.insert(0, "/workspace/work/scripts")
from receipt_fit import load_gate_sums, batch_irf, decay_kernel, GATES, NPIX

base = Path("/workspace/work/data/r1/extract")
h = batch_irf(base / "visit-25")
sums = load_gate_sums(base / "visit-01")

for label in ("fast", "slow"):
    entries = sums[label]
    S = np.array([e[2] / NPIX[label] for e in entries])
    w = np.array([e[1] - e[0] for e in entries], dtype=float)
    print(f"{label}: gate sums per pixel {S}, widths {w}")

    def residual(tau):
        conv = np.convolve(decay_kernel(tau), h)[:64]
        C = np.array([conv[s:e].sum() for s, e in GATES])
        M = np.array([[C[0], w[0]], [C[2], w[2]]])
        det = np.linalg.det(M)
        A, B = np.linalg.solve(M, [S[0], S[2]])
        return A * C[1] + B * w[1] - S[1], A, B, det, C

    for tau in (0.1, 0.3, 0.5, 0.57, 0.7, 1.0, 2.0, 3.0, 4.0, 4.4, 5.0, 8.0, 15.0, 30.0):
        r, A, B, det, C = residual(tau)
        print(f"  tau={tau:6.2f} resid={r:12.3f} A={A:10.2f} B={B:8.3f} det={det:10.5f} C={np.round(C, 6)}")
