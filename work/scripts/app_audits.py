"""Run the app's native audits: gate card reading + absolute trigger receipts per visit."""
import json
import sys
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


def visits(ws):
    return get(f"{BASE}/api/workspaces/{ws}/gated-visits")["scans"]


def measure(ws, operation, captures, params=None, save=False):
    return post(f"{BASE}/api/workspaces/{ws}/measure",
                {"operation": operation, "captures": captures, "params": params or {}, "save": save})


def main():
    # 1. gate card on one capture of planning visit 1 and of each receipt batch visit 1
    planning = Path("/workspace/work/planning_ws.txt").read_text().strip()
    r1 = Path("/workspace/work/r1_ws.txt").read_text().strip()
    r2 = Path("/workspace/work/r2_ws.txt").read_text().strip()

    pv = {s["id"]: s for s in visits(planning)}
    card = measure(planning, "gate-card", [pv[1]["members"][0]])
    print("planning visit-1 gate-01 card:", json.dumps(card["report"]["statistics"], indent=1))

    for name, ws in (("R1", r1), ("R2", r2)):
        rv = {s["id"]: s for s in visits(ws)}
        print(f"=== {name} absolute-clock-audit per visit ===")
        ok = True
        for vid in sorted(rv):
            if vid == 25:
                continue
            rep = measure(ws, "absolute-clock-audit", rv[vid]["members"])
            st = rep["report"]["statistics"]
            events = rep["report"]["trigger_events"]
            gates = [(round(g["gate_open_ns"], 2), round(g["gate_close_ns"], 2)) for g in rep["report"]["absolute_gate_receipts"]]
            serials = [e["trigger_serial"] for e in events]
            elig = rep["report"]["eligibility"]["eligible"]
            line = (f"  visit {vid:2d}: clock={st['clock_serial']} receipts={st['absolute_native_receipts']} "
                    f"missing={st['missing_absolute_receipts']} triggers={serials} gates_ns={gates} eligible={elig}")
            print(line)
            ok &= elig and st["missing_absolute_receipts"] == 0
        # impulse visit 25
        rep = measure(ws, "absolute-clock-audit", rv[25]["members"])
        st = rep["report"]["statistics"]
        print(f"  visit 25 (impulse): clock={st['clock_serial']} receipts={st['absolute_native_receipts']} "
              f"missing={st['missing_absolute_receipts']} triggers={[e['trigger_serial'] for e in rep['report']['trigger_events']]} "
              f"eligible={rep['report']['eligibility']['eligible']}")
        print(f"  {name} all receipts present and consistent: {ok}")


if __name__ == "__main__":
    main()
