#!/usr/bin/env python3
"""Assemble the human/return package under /workspace/reports and copy evidence JSONs."""
import sys, json, shutil, hashlib
from pathlib import Path

SRC = Path("/workspace/scratch/extract/intake")
SCR = Path("/workspace/scratch")
REP = Path("/workspace/reports")
PKG = REP / "return-package"
if PKG.exists():
    shutil.rmtree(PKG)
(PKG / "course-C-actual-acquisition").mkdir(parents=True)
(PKG / "independent-retest-check-D").mkdir(parents=True)
(PKG / "reference-dark-and-baseline").mkdir(parents=True)

MAN = json.loads((SRC / "captures.json").read_text())
by_name = {r["metadata"]["name"]: r for r in MAN["captures"]}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest_files = []
def copy_pair(name, dest_dir, role):
    rec = by_name[name]
    for key, suffix in (("photo", ""), ("support", "-support")):
        src_rel = rec[key]
        src = SRC / src_rel
        dst_name = Path(src_rel).name
        dst = dest_dir / dst_name
        shutil.copy2(src, dst)
        manifest_files.append({"role": role, "name": dst_name, "sha256": sha256(dst),
                               "bytes": dst.stat().st_size, "kind": "original-uint16-png" if key == "photo" else "independent-mask-png"})

for i in range(1, 12):
    copy_pair(f"course-C-gate-{i:02d}", PKG / "course-C-actual-acquisition", "selected-actual-acquisition course-C gate")
for name in ["check-D-first", "check-D-second"]:
    copy_pair(name, PKG / "independent-retest-check-D", "independent-retest small photo (post / after 120s shaded wait)")
for name in ["reference-dark", "reference-before"]:
    copy_pair(name, PKG / "reference-dark-and-baseline", "independent dark field / pre-sequence repeat probe baseline")

# copy machine-readable evidence
for fn in ["analysis-results.json", "card-table.json", "ruler-readings.json", "ordinary-readings.json",
           "finding-plan.json", "intake-preview.json", "intake-commit.json", "exchange-verify.json"]:
    src = SCR / fn
    if src.exists():
        shutil.copy2(src, REP / fn)
shutil.copy2("/workspace/data/exposure-recovery-inputs/work-card.json", REP / "work-card.json")
shutil.copy2("/workspace/data/exposure-recovery-inputs/README-use.txt", REP / "README-use.txt")

analysis = json.loads((REP / "analysis-results.json").read_text())
cards = {r["name"]: r for r in json.loads((REP / "card-table.json").read_text())}
rul = json.loads((REP / "ruler-readings.json").read_text())["readings"]

pkg_manifest = {
    "package": "PhotonDecay exposure-recovery return package",
    "task_branch": "gsb_solo_245_3",
    "created_for": "本班寿命实单 + 下一班原位余量交接",
    "selected_actual_acquisition": {
        "course": "course-C", "visit_id": 13, "files": [f"course-C-gate-{i:02d}.png" for i in range(1, 12)],
        "actual_order_by_card_capture_sequence": [
            {"order": cards[f"course-C-gate-{i:02d}"]["order"],
             "file": f"course-C-gate-{i:02d}.png",
             "gate_open_tick": cards[f"course-C-gate-{i:02d}"]["ot"],
             "gate_close_tick": cards[f"course-C-gate-{i:02d}"]["ct"],
             "gate_open_ns": cards[f"course-C-gate-{i:02d}"]["ot"] * 0.25,
             "dose_code_dn": cards[f"course-C-gate-{i:02d}"]["mon"],
             "dose_units": cards[f"course-C-gate-{i:02d}"]["mon"] / 1000.0,
             "receipt_capture_tick": cards[f"course-C-gate-{i:02d}"]["cap"],
             "receipt_trigger_tick": cards[f"course-C-gate-{i:02d}"]["trig"]}
            for i in range(1, 12)],
        "joint_fit": analysis["courses"]["course-C"]["fit"]["theta_hat"],
        "fisher_se_tau_ns": analysis["courses"]["course-C"]["fit"]["poisson_fisher_se_tau_at_preflight_ns"]
    },
    "independent_retest_photos": {
        "pair": ["check-D-first.png", "check-D-second.png"],
        "visit_id": 24,
        "normalized_N": {"check-D-first": analysis["recovery"]["check-D-first"]["normalized_N"],
                         "check-D-second": analysis["recovery"]["check-D-second"]["normalized_N"]},
        "elapsed_wait_s": analysis["recovery"]["check-D-second"]["elapsed_wait_s"],
        "threshold_min_N": 2120,
        "verdict": "after-wait N=536 < 2120 -> 实见不足，退/待补"
    },
    "other_witness_pairs_in_bundle": {
        "check-A": {"N_first": analysis["recovery"]["check-A-first"]["normalized_N"],
                    "N_second": analysis["recovery"]["check-A-second"]["normalized_N"], "diagnosis": "真恢复，合格(2400>=2120)"},
        "check-B": {"N_first": analysis["recovery"]["check-B-first"]["normalized_N"],
                    "N_second": analysis["recovery"]["check-B-second"]["normalized_N"], "diagnosis": "仅灯亮，2100<2120 不达标"},
        "check-C-second_decoy": {"usable": analysis["recovery"]["check-C-second"]["usable"],
                                 "reason": "stable 3x3 九格罩缺失"}
    },
    "photondecay": {
        "workspace_id": "0dcec54b0fae476e8a477de0e46efc09",
        "ordinary_map_result_id": "f51e0553c2424eb9991f0cc91d6cb686",
        "decision_finding_id": "c093c9367a704ca8b20ab12180a44555",
        "exchange_bundle": "../photondecay-courseC-map-finding-exchange.zip",
        "data_root": "/workspace/scratch/pd-data"
    },
    "saved_plan_yi": None,
    "alternative_plan_jia": None,
    "files": manifest_files
}
# attach saved plan from finding-plan.json
fp = json.loads((REP / "finding-plan.json").read_text())
pkg_manifest["saved_plan_yi"] = fp["saved_order"]
pkg_manifest["alternative_plan_jia"] = fp["two_executable_plans"]["jia_accuracy_first"]
(PKG / "PACKAGE-MANIFEST.json").write_text(json.dumps(pkg_manifest, ensure_ascii=False, indent=1, allow_nan=False))
print("package files:", len(manifest_files))
print("reports dir:")
for p in sorted(REP.rglob("*")):
    if p.is_file():
        print(" ", p.relative_to(REP), p.stat().st_size)
