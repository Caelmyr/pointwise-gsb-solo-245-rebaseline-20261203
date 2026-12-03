#!/usr/bin/env python3
"""Decode every original in the intake bundle using PhotonDecay's own readers."""
import sys, json
sys.path.insert(0, "/workspace/scratch/pylibs")
sys.path.insert(0, "/workspace")

from pathlib import Path
import numpy as np
from PIL import Image

from photondecay.frame import Frame, Scene, from_upload
from photondecay.clock import Exposure, header, native_bounds, native_plane, TICK_NS
from photondecay.receipts import read_receipt

SRC = Path("/workspace/scratch/extract/intake")
manifest = json.loads((SRC / "captures.json").read_text())

def load_frame(rec):
    photo = SRC / rec["photo"]
    supp = SRC / rec["support"]
    params = dict(rec["metadata"])
    params.setdefault("specimen_kind", "photon-gate")
    params.setdefault("captured_at", rec["metadata"]["captured_at"])
    frame = from_upload(open(photo, "rb"), params,
                               support_upload=open(supp, "rb") if supp.exists() else None,
                               source_name=photo.name, support_name=supp.name)
    return frame

rows = []
for rec in manifest["captures"]:
    name = rec["metadata"]["name"]
    frame = load_frame(rec)
    native = native_plane(frame)
    info = {"name": name, "shape": list(native.shape),
            "dtype_mode": Image.open(SRC / rec["photo"]).mode,
            "mask_sum": int(frame.valid.sum())}
    try:
        exp = Exposure.read(frame)
        c = exp.clock
        info["card"] = c.public()
        info["card_fields_raw"] = dict(visit=c.visit, order=c.order, open_tick=c.first_tick,
                                      close_tick=c.stop_tick, period_tick=c.period_tick,
                                      resets=c.resets, role=c.role)
        info["bounds"] = list(c.bounds)
        r = read_receipt(native, frame.valid, c.bounds)
        info["receipt"] = r.public() if r else None
    except Exception as e:
        info["card_error"] = f"{type(e).__name__}: {e}"
    rows.append(info)

print(json.dumps(rows, ensure_ascii=False, indent=1))
out = Path("/workspace/scratch/decoded-cards.json")
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print("WROTE", out)
