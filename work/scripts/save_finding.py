"""Save the gate-table commitment finding in 'Map the native single-decay lifetime'."""
import json
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20648"


def get(url):
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


planning = Path("/workspace/work/planning_ws.txt").read_text().strip()
scans = {s["id"]: s for s in get(f"{BASE}/api/workspaces/{planning}/gated-visits")["scans"]}

params = {
    # native fit window: past the measured impulse support so the single-decay map is unbiased
    "x": 24, "y": 36,
    "left_px": 14, "right_px": 55, "top_px": 29, "bottom_px": 47,
    "fit_start_ns": 1.5, "fit_stop_ns": 16,
    "dark_rate_counts_per_ns": 35,
    "minimum_lifetime_ns": 0.2, "maximum_lifetime_ns": 10,
    # ---- the adopted camera-programmable gate table (the commitment) ----
    "adopted_gate_table_ticks": [[0, 3], [9, 18], [41, 45]],
    "adopted_gate_table_ns": [[0.0, 0.75], [2.25, 4.5], [10.25, 11.25]],
    "gate_table_rule": ("16 ns period = 64 ticks of 0.25 ns; 3 shared gates of 3/9/4 ticks "
                        "(16 open ticks total), 6 and 23 closed ticks between/after gates; "
                        "start-inclusive stop-exclusive physical convention"),
    "gate_table_evidence": ("planned from planning-reference visits 1/21 (as-found) and 2/22 "
                            "(repeat-timing); Pareto-optimal among 1,050,168 legal schedules; "
                            "per-shot lifetime SE ns: fast 0.00083/0.00091, slow 0.01958/0.01371 "
                            "(as-found/repeat-timing)"),
}

result = post(f"{BASE}/api/workspaces/{planning}/measure", {
    "operation": "apparent-lifetime",
    "captures": scans[1]["members"],
    "params": params,
    "save": True,
})
print("saved result id:", result["id"])
print("operation:", result["operation"], "| title:", result["title"])
st = result["report"]["statistics"]
print("probe fast film (24,36): lifetime", st["lifetime_ns"], "ns; map p10/p90:",
      st["10th_percentile_ns"], st["90th_percentile_ns"], "; sites fitted:", st["native_sites_fitted"])
Path("/workspace/work/finding_id.txt").write_text(result["id"])

# confirm it reproduces
rep = post(f"{BASE}/api/results/{result['id']}/reproduce", {})
print("reproduces:", rep["match"], "| report match:", rep["report_match"])
