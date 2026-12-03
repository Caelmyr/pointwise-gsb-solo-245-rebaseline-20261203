#!/usr/bin/env python3
"""Run PhotonDecay's genuine apparent-lifetime Map handler on each course,
and bootstrap-check the prescribed Poisson Fisher SE scale."""
import sys, json
sys.path.insert(0, "/workspace/scratch/pylibs")
sys.path.insert(0, "/workspace")
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

from photondecay.frame import from_upload
from photondecay import lifetime

SRC = Path("/workspace/scratch/extract/intake")
MAN = json.loads((SRC/"captures.json").read_text())
BY_NAME = {r["metadata"]["name"]: r for r in MAN["captures"]}

def frames_for(prefix):
    recs = [r for r in MAN["captures"] if r["metadata"]["name"].startswith(prefix + "-gate-")]
    out = []
    for rec in recs:
        photo = SRC / rec["photo"]; supp = SRC / rec["support"]
        params = dict(rec["metadata"])
        out.append(from_upload(open(photo, "rb"), params,
                               support_upload=open(supp, "rb"),
                               source_name=photo.name, support_name=supp.name))
    return out

print("=== PhotonDecay 'Map the native single-decay lifetime' (apparent_lifetime) ===")
ordinary = {}
for prefix in ["course-A", "course-B", "course-C", "history-A", "history-B"]:
    frames = frames_for(prefix)
    for drate in (6, 24):
        opts = {"x": 62, "y": 35, "fit_start_ns": 0.0, "dark_rate_counts_per_ns": drate,
                "minimum_lifetime_ns": 0.2, "maximum_lifetime_ns": 10.0}
        try:
            report, arrays = lifetime.apparent_lifetime(frames, opts)
            st = report["statistics"]
            key = f"{prefix}|darkrate={drate}"
            ordinary[key] = st
            print(f"{key:<28} tau={st['lifetime_ns']:<9} mag={st['magnitude']:<12} "
                  f"resid={st['relative_residual']:<10} gates_used={st['gates_used']} "
                  f"first={st['first_fitted_gate_ns']} last={st['last_fitted_gate_ns']} "
                  f"eligible={report['eligibility']['eligible']}")
        except Exception as e:
            print(f"{prefix} darkrate={drate} ERROR {type(e).__name__}: {e}")

Path("/workspace/scratch/ordinary-readings.json").write_text(json.dumps(ordinary, ensure_ascii=False, indent=1))
print("WROTE ordinary-readings.json (pre-bootstrap)")

# bootstrap validation of Fisher SE
print("\n=== parametric Poisson bootstrap (200 sims, joint 3-param fit) ===")
A0, TAU0, K0, B = 2687.5, 1.63, 0.486, 12.0
def design(prefix_rows):
    arr = np.array(prefix_rows, float)
    return arr[:,0], arr[:,1], arr[:,2]
cc = [(3.5,0.35,0.0),(5.5,0.35,0.35),(0.0,0.35,0.70),(4.0,0.35,1.05),(2.5,0.35,1.40),
      (5.0,0.35,1.75),(4.5,0.35,2.10),(6.0,0.35,2.45),(3.0,0.35,2.80),(0.5,0.35,3.15),(2.0,0.35,3.50)]
mb = [(4.0,0.16,0.0),(3.5,0.16,0.16),(0.0,0.16,0.32),(3.0,0.16,0.48),(4.5,0.16,0.64),(5.0,0.16,0.80)]
rng = np.random.default_rng(777)
def boot(des, nsim=200):
    t,d,D = design(des)
    m = B + A0*d*np.exp(-t/TAU0 - K0*D)
    taus=[]; kap=[]; As=[]
    for _ in range(nsim):
        y = rng.poisson(m)
        def resid(th):
            return B + th[0]*d*np.exp(-t/th[1]-th[2]*D) - y
        best=None
        for x0 in ([A0,TAU0,K0],[2000,1.2,0.3],[3000,2.0,0.8]):
            sol = least_squares(resid, x0, bounds=([1e-6,.05,0],[1e6,60,20]), max_nfev=4000)
            if best is None or sol.cost<best.cost: best=sol
        As.append(best.x[0]); taus.append(best.x[1]); kap.append(best.x[2])
    return np.std(taus), np.std(kap), np.std(As), np.mean(taus), np.mean(kap)
for name, des in [("course-C design", cc), ("margin n6 .16", mb)]:
    sd_t, sd_k, sd_A, mt, mk = boot(des)
    print(f"{name}: bootstrap SD(tau)={sd_t:.5f} ns mean tau={mt:.4f} | SD(kappa)={sd_k:.5f} mean k={mk:.4f} | SD(A)={sd_A:.1f}")

Path("/workspace/scratch/ordinary-readings.json").write_text(json.dumps(ordinary, ensure_ascii=False, indent=1))
print("WROTE ordinary-readings.json")
