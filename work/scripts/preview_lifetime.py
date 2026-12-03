"""Run apparent-lifetime on planning visits (unsaved preview) to choose the record."""
import json
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20648"


def get(url):
    with urllib.request.urlopen(url) as resp:
        return json.load(resp)


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


planning = Path("/workspace/work/planning_ws.txt").read_text().strip()
scans = {s["id"]: s for s in get(f"{BASE}/api/workspaces/{planning}/gated-visits")["scans"]}

for vid, probe in ((1, (24, 36)), (2, (24, 36)), (1, (49, 36)), (2, (49, 36))):
    x, y = probe
    rep = post(f"{BASE}/api/workspaces/{planning}/measure", {
        "operation": "apparent-lifetime",
        "captures": scans[vid]["members"],
        "params": {
            "x": x, "y": y,
            "left_px": 14, "right_px": 55, "top_px": 29, "bottom_px": 47,
            "fit_start_ns": 0, "fit_stop_ns": 16,
            "dark_rate_counts_per_ns": 35,
            "minimum_lifetime_ns": 0.2, "maximum_lifetime_ns": 10,
        },
        "save": False,
    })
    st = rep["report"]["statistics"]
    print(f"visit {vid} probe ({x},{y}): lifetime={st['lifetime_ns']} ns  magnitude={st['magnitude']:.1f}  "
          f"resid={st['relative_residual']:.4f}  gates_used={st['gates_used']}  "
          f"sites_fitted={st['native_sites_fitted']}  p10={st['10th_percentile_ns']}  p90={st['90th_percentile_ns']}  "
          f"eligible={rep['report']['eligibility']['eligible']}")
