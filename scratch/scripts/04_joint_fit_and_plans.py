#!/usr/bin/env python3
"""
Joint A/tau/kappa fit per actual course + prescribed 3-param Poisson Fisher
precision for existing designs and for legal next-round designs.
"""
import sys, json, itertools, math
sys.path.insert(0, "/workspace/scratch/pylibs")
sys.path.insert(0, "/workspace")
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

SCR = Path("/workspace/scratch")
cards = {r["name"]: r for r in json.loads((SCR/"card-table.json").read_text())}
RUL = json.loads((SCR/"ruler-readings.json").read_text())["readings"]

TICK_NS = 0.25
GATE_W_TICKS = 2
ALLOWED_FIRST_TICKS = list(range(0, 27, 2))          # 0..26 even -> 14 positions
DOSE_LOCKS = [0.16, 0.35]
SE_LIMIT = 0.057
A0, TAU0, K0, B_DARK = 2687.5, 1.63, 0.486, 12.0      # preflight representative standard
NEXT_SHIFT_MIN = 2120
BASE_PROBE_N = 3500.0

COURSES = ["course-A", "course-B", "course-C"]
HIST = ["history-A", "history-B"]
CHECKS = ["reference-before", "check-A-first", "check-A-second", "check-B-first",
          "check-B-second", "check-C-second", "check-D-first", "check-D-second"]

def course_design(prefix):
    """Return gates in ACTUAL capture order with t, d, D and measured net y."""
    names = sorted([n for n in cards if n.startswith(prefix + "-gate-")],
                   key=lambda n: cards[n]["order"])
    rows = []
    cum = 0.0
    for n in names:
        c = cards[n]; rd = RUL[n]
        d_meter = rd["dose_meter"]["net"] / 1000.0
        d_receipt = c.get("mon", 0) / 1000.0
        y = rd["sample"]["raw_med"] - 12.0
        rows.append({"name": n, "order": c["order"], "open_tick": c["ot"],
                     "t_ns": c["ot"] * TICK_NS, "close_tick": c["ct"],
                     "d_meter": d_meter, "d_receipt": d_receipt,
                     "D_before": cum, "y_net": y,
                     "sample_raw": rd["sample"]["raw_med"],
                     "sample_mask9": rd["sample"]["all9"]})
        cum += d_meter
    return rows

def model(theta, t, d, D, b=B_DARK):
    A, tau, k = theta
    return b + A * d * np.exp(-t / tau - k * D)

def fisher(theta, t, d, D, b=B_DARK):
    A, tau, k = theta
    t = np.asarray(t, float); d = np.asarray(d, float); D = np.asarray(D, float)
    mu = model(theta, t, d, D, b)
    s = mu - b
    dA = s / A
    dtau = s * t / tau**2
    dk = -s * D
    J = np.stack([dA, dtau, dk], axis=1)
    F = (J / np.sqrt(mu)[:, None]).T @ (J / np.sqrt(mu)[:, None])
    return F, mu, J

def se_tau(theta, t, d, D, b=B_DARK):
    F, mu, J = fisher(theta, t, d, D, b)
    try:
        cov = np.linalg.inv(F)
        se = float(math.sqrt(max(cov[1, 1], 0)))
        eig = np.linalg.eigvalsh(F)
        cond = float(eig.max() / max(eig.min(), 1e-300))
        rank = int(np.sum(eig > 1e-10 * eig.max()))
        corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        return se, cond, rank, cov, corr, F
    except np.linalg.LinAlgError:
        return None, np.inf, 0, None, None, F

def fit_joint(rows):
    t = np.array([r["t_ns"] for r in rows]); d = np.array([r["d_meter"] for r in rows])
    D = np.array([r["D_before"] for r in rows]); y = np.array([r["y_net"] for r in rows])
    def resid(th):
        return model(th, t, d, D) - (y + B_DARK)   # fit raw-ish: model includes dark b
    # fit against RAW median counts = y_net + 12
    yraw = y + B_DARK
    def resid_raw(th):
        return model(th, t, d, D) - yraw
    best = None
    for x0 in ([A0, TAU0, K0], [2000.0, 1.2, 0.3], [3000.0, 2.0, 0.8], [500.0, 0.8, 0.1]):
        try:
            sol = least_squares(resid_raw, x0, bounds=([1e-6, 0.05, 0.0], [1e6, 60.0, 20.0]),
                                method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
            if best is None or sol.cost < best.cost:
                best = sol
        except Exception as e:
            print("fit start failed", x0, e)
    th = best.x
    rms = float(np.sqrt(np.mean(best.fun**2)))
    se_fit, cond, rank, cov, corr, F = se_tau(th, t, d, D)
    se_pre, cond_pre, rank_pre, _, _, Fpre = se_tau([A0, TAU0, K0], t, d, D)
    # NLS covariance via Jacobian (residual scale) for cross-check
    Jn = best.jac
    dof = max(len(y) - 3, 1)
    sigma2 = 2 * best.cost / dof
    try:
        cov_nls = sigma2 * np.linalg.inv(Jn.T @ Jn)
        se_tau_nls = float(math.sqrt(cov_nls[1, 1]))
    except Exception:
        se_tau_nls = None
    return {"theta_hat": {"A": float(th[0]), "tau_ns": float(th[1]), "kappa": float(th[2])},
            "rms_residual_counts": rms, "max_abs_resid": float(np.max(np.abs(best.fun))),
            "poisson_fisher_se_tau_at_fit_ns": se_fit, "fisher_cond_at_fit": cond, "fisher_rank": rank,
            "poisson_fisher_se_tau_at_preflight_ns": se_pre, "fisher_cond_at_preflight": cond_pre,
            "fisher_rank_preflight": rank_pre,
            "nls_se_tau_ns": se_tau_nls,
            "tau_corr_matrix_at_fit": corr.tolist() if corr is not None else None,
            "pred": [float(v) for v in model(th, t, d, D)],
            "y_raw": [float(v) for v in yraw]}

print("="*100)
print("ACTUAL COURSE DESIGNS (order = original card capture_sequence; D = prior within-course dose)")
print("="*100)
analysis = {"courses": {}}
for prefix in COURSES + HIST:
    rows = course_design(prefix)
    print(f"\n--- {prefix} (visit {cards[rows[0]['name']]['visit']}, n={len(rows)}, dose lock "
          f"{sorted(set(r['d_meter'] for r in rows))}) ---")
    print(f"{'ord':>3} {'file':<22} {'tick':>5} {'t_ns':>6} {'d':>5} {'D_before':>7} {'y_net':>7} {'d_receipt':>9}")
    for r in rows:
        print(f"{r['order']:>3} {r['name']:<22} {r['open_tick']:>5} {r['t_ns']:>6.2f} "
              f"{r['d_meter']:>5.2f} {r['D_before']:>7.2f} {r['y_net']:>7.0f} {r['d_receipt']:>9.2f}")
    fit = fit_joint(rows)
    analysis["courses"][prefix] = {"rows": rows, "fit": fit}
    print("JOINT FIT:", json.dumps(fit["theta_hat"], ensure_ascii=False))
    print(f"  RMS resid={fit['rms_residual_counts']:.4f} max|res|={fit['max_abs_resid']:.3f}")
    se_f = fit['poisson_fisher_se_tau_at_fit_ns']; se_p = fit['poisson_fisher_se_tau_at_preflight_ns']
    print(f"  Fisher rank={fit['fisher_rank']} cond@fit={fit['fisher_cond_at_fit']} "
          f"SE(tau)@fit={se_f} ns SE(tau)@preflight={se_p} ns "
          f"cond@pre={fit['fisher_cond_at_preflight']} NLS_SE={fit['nls_se_tau_ns']}")
    print("  pred raw:", [round(v,1) for v in fit["pred"]], " observed raw:", fit["y_raw"])

# ---- recovery normalization ----
print("\n" + "="*100)
print("STABLE-WITNESS NORMALIZED RETENTION READINGS  N = (S_dark/W_dark)*3000")
print("="*100)
recovery = {}
for name in CHECKS:
    rd = RUL[name]
    s = rd["sample"]; w = rd["stable"]; e = rd["elapsed_meter"]; dm = rd["dose_meter"]
    s_ok = s["all9"]; w_ok = w["all9"]
    s_net = s["raw_med"] - 12.0 if s_ok else None
    w_net = w["raw_med"] - 12.0 if w_ok else None
    N = (s_net / w_net * 3000.0) if (s_ok and w_ok and w_net) else None
    elapsed_s = e["net"] / 10.0 if e["all9"] else None
    recovery[name] = {"sample_net": s_net, "stable_net": w_net, "sample_mask9": s_ok,
                      "stable_mask9": w_ok, "normalized_N": N, "elapsed_wait_s": elapsed_s,
                      "dose_code_net": dm["net"], "usable": bool(N is not None)}
    print(f"{name:<18} S_net={s_net if s_net is None else round(s_net)} W_net={w_net if w_net is None else round(w_net)} "
          f"maskS={s_ok} maskW={w_ok} N={N if N is None else round(N,1)} wait_s={elapsed_s} usable={recovery[name]['usable']}")
analysis["recovery"] = recovery

# ---- next-round design optimization ----
print("\n" + "="*100)
print("NEXT-ROUND DESIGN SEARCH (Fisher at preflight point; legal gates/order/dose)")
print("="*100)
T_OPTS = [p * TICK_NS for p in ALLOWED_FIRST_TICKS]

def design_se_from_assignment(assign_t_idx, n, delta):
    ts = [T_OPTS[i] for i in assign_t_idx]
    Ds = [k * delta for k in range(n)]
    ds = [delta] * n
    se, cond, rank, cov, corr, F = se_tau([A0, TAU0, K0], ts, ds, Ds)
    return se, cond, rank

def hill_climb(n, delta, rng, restarts=40, steps=400):
    best = None
    nT = len(T_OPTS)
    for rs in range(restarts):
        perm = rng.permutation(nT)[:n].tolist()          # ordered time-index assignment to ordinal slots
        # maybe shuffle assignment order too: perm already is the assignment sequence
        def obj(a):
            se, cond, rank = design_se_from_assignment(a, n, delta)
            if se is None or rank < 3:
                return 1e9
            return se
        cur = obj(perm); cur_a = perm[:]
        for _ in range(steps):
            cand = cur_a[:]
            move = rng.random()
            if move < 0.5 and n >= 2:  # swap two ordinal slots
                i, j = rng.choice(n, 2, replace=False)
                cand[i], cand[j] = cand[j], cand[i]
            else:  # replace one chosen time with an unused time
                used = set(cand)
                unused = [i for i in range(nT) if i not in used]
                if not unused:
                    continue
                pos = int(rng.integers(n))
                cand[pos] = int(rng.choice(unused))
            o = obj(cand)
            if o < cur:
                cur, cur_a = o, cand
        if best is None or cur < best[0]:
            best = (cur, cur_a[:])
    return best

rng = np.random.default_rng(24503)
plan_table = []
best_by_key = {}
for delta in DOSE_LOCKS:
    for n in range(3, 12):
        se, assign = hill_climb(n, delta, rng, restarts=80, steps=600)
        ts = [T_OPTS[i] for i in assign]
        Ds = [k*delta for k in range(n)]
        se2, cond, rank = design_se_from_assignment(assign, n, delta)
        if se2 is None:
            se2 = float("inf")
        Q = n * delta
        N_proj = BASE_PROBE_N * math.exp(-K0 * Q)
        row = {"dose": delta, "n": n, "total_dose_Q": Q, "se_tau_ns": (None if math.isinf(se2) else se2),
               "cond": cond if np.isfinite(cond) else None, "rank": int(rank),
               "assignment_ticks": [ALLOWED_FIRST_TICKS[i] for i in assign],
               "order_t_ns": [round(t, 3) for t in ts], "D_slots": Ds,
               "projected_probe_N_conservative": round(N_proj, 1),
               "meets_se_limit": bool(se2 <= SE_LIMIT),
               "meets_margin_2120": bool(N_proj >= NEXT_SHIFT_MIN)}
        plan_table.append(row)
        best_by_key[(delta, n)] = row
        print(f"d={delta:.2f} n={n:>2} Q={Q:>4.2f} SEtau={se2 if math.isinf(se2) else round(se2,5)} ns "
              f"cond={cond:.2e} rank={rank} "
              f"Nproj={N_proj:7.1f} SEok={row['meets_se_limit']} marginOk={row['meets_margin_2120']} "
              f"ticks_order={row['assignment_ticks']}")

analysis["plan_search"] = plan_table

# choose recommended margin-preserving plan: smallest Q among SE-passing designs
def seval(p):
    return p["se_tau_ns"] if p["se_tau_ns"] is not None else float("inf")
se_pass = [p for p in plan_table if p["meets_se_limit"] and p["rank"] == 3 and p["se_tau_ns"] is not None]
margin_pass = [p for p in se_pass if p["meets_margin_2120"]]
print("\nSE-passing designs (rank3):")
for p in sorted(se_pass, key=lambda p: (p["total_dose_Q"], seval(p))):
    print(f"  d={p['dose']} n={p['n']} Q={p['total_dose_Q']} SE={p['se_tau_ns']:.5f} Nproj={p['projected_probe_N_conservative']} "
          f"margin={p['meets_margin_2120']} ticks={p['assignment_ticks']}")
rec = min(margin_pass if margin_pass else se_pass, key=lambda p: (p["total_dose_Q"], seval(p)))
acc = min(plan_table, key=seval)
print("\nRECOMMENDED MARGIN PLAN:", json.dumps(rec, ensure_ascii=False))
print("ACCURACY BEST PLAN:", json.dumps(acc, ensure_ascii=False))
analysis["recommended_margin_plan"] = rec
analysis["accuracy_best_plan"] = acc
analysis["se_pass_margin_feasible"] = margin_pass

(SCR/"analysis-results.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=1))
print("\nWROTE analysis-results.json")
