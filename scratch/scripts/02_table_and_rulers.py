#!/usr/bin/env python3
"""Compact card/receipt table and 3x3 ruler readings for every original."""
import sys, json
sys.path.insert(0, "/workspace/scratch/pylibs")
sys.path.insert(0, "/workspace")

from pathlib import Path
import numpy as np
from PIL import Image

from photondecay.frame import from_upload
from photondecay.clock import Exposure, native_plane
from photondecay.receipts import read_receipt

SRC = Path("/workspace/scratch/extract/intake")
MANIFEST = json.loads((SRC / "captures.json").read_text())
MARKS = {"sample": [62, 35], "stable": [182, 35], "dose_meter": [219, 45], "elapsed_meter": [229, 53]}

def load(rec):
    photo = SRC / rec["photo"]; supp = SRC / rec["support"]
    params = dict(rec["metadata"])
    frame = from_upload(open(photo, "rb"), params,
                        support_upload=open(supp, "rb") if supp.exists() else None,
                        source_name=photo.name, support_name=supp.name)
    return frame

def block_read(native, valid, x, y):
    """3x3 median at (x,y); returns (median, all_mask, values)."""
    box = np.s_[y-1:y+2, x-1:x+2]
    vals = native[box]
    m = valid[box]
    return float(np.median(vals)), bool(m.all()), [int(v) for v in vals.ravel()], int(m.sum())

# dark reference ruler medians
dark_frame = load(next(r for r in MANIFEST["captures"] if r["metadata"]["name"] == "reference-dark"))
dark_native = native_plane(dark_frame)
dark_marks = {}
for k, (x, y) in MARKS.items():
    med, ok, vals, ms = block_read(dark_native, dark_frame.valid, x, y)
    dark_marks[k] = {"median": med, "all_mask": ok, "mask_count": ms, "vals": vals}
print("REFERENCE-DARK ruler blocks:", json.dumps(dark_marks, ensure_ascii=False))

table = []
readings = {}
for rec in MANIFEST["captures"]:
    name = rec["metadata"]["name"]
    frame = load(rec)
    native = native_plane(frame)
    row = {"name": name}
    try:
        exp = Exposure.read(frame); c = exp.clock
        row.update(visit=c.visit, order=c.order, ot=c.first_tick, ct=c.stop_tick,
                   period=c.period_tick, resets=c.resets, role=c.role)
        r = read_receipt(native, frame.valid, c.bounds)
        if r:
            row.update(rclock=r.clock_serial, cap=r.capture_tick, trig=r.trigger_tick,
                       tser=r.trigger_serial, active=int(r.excitation_active), mon=r.monitor_value)
    except Exception as e:
        row["card_error"] = f"{type(e).__name__}: {e}"
    rd = {}
    for k, (x, y) in MARKS.items():
        med, ok, vals, ms = block_read(native, frame.valid, x, y)
        dmed = dark_marks[k]["median"]
        rd[k] = {"raw_med": med, "dark_med": dmed, "net": med - dmed if ok and dark_marks[k]["all_mask"] else None,
                 "all9": ok, "mask_n": ms}
    readings[name] = rd
    table.append(row)

print("\n=== CARD TABLE (name | visit order open close period resets role | rcap rtrig rser active mon) ===")
for r in table:
    print(f"{r['name']:<24} v{r.get('visit')} ord={r.get('order'):>2} gate=[{r.get('ot')},{r.get('ct')}] "
          f"per={r.get('period')} res={r.get('resets')} role={r.get('role')} | "
          f"cap={r.get('cap')} trig={r.get('trig')} tser={r.get('tser')} act={r.get('active')} mon={r.get('mon')} "
          f"{r.get('card_error','')}")

print("\n=== RULER NET READINGS (net = 3x3 median minus reference-dark median; None unless all 9 masked) ===")
for name, rd in readings.items():
    parts = []
    for k in MARKS:
        d = rd[k]
        parts.append(f"{k}: raw={d['raw_med']:.0f} net={d['net']} mask9={d['all9']}")
    print(f"{name:<24} " + " | ".join(parts))

Path("/workspace/scratch/card-table.json").write_text(json.dumps(table, ensure_ascii=False, indent=1))
Path("/workspace/scratch/ruler-readings.json").write_text(json.dumps({"dark": dark_marks, "readings": readings}, ensure_ascii=False, indent=1))
print("\nWROTE card-table.json ruler-readings.json")
