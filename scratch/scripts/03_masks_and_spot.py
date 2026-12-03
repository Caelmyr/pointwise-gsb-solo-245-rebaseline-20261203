#!/usr/bin/env python3
"""Inspect support masks and spot pixel structure."""
import sys, json
sys.path.insert(0, "/workspace/scratch/pylibs")
sys.path.insert(0, "/workspace")
from pathlib import Path
import numpy as np
from PIL import Image

SRC = Path("/workspace/scratch/extract/intake")
MAN = json.loads((SRC/"captures.json").read_text())
MARKS = {"sample": (62,35), "stable": (182,35), "dose": (219,45), "elapsed": (229,53)}

for rec in MAN["captures"]:
    name = rec["metadata"]["name"]
    mask_img = Image.open(SRC/rec["support"]).convert("L")
    m = np.asarray(mask_img) >= 128
    holes = int((~m).sum())
    hole_locs = np.argwhere(~m)
    info = f"{name:<24} mask_mode={Image.open(SRC/rec['support']).mode} holes={holes}"
    if holes and holes <= 30:
        info += " locs(y,x)=" + str([(int(y),int(x)) for y,x in hole_locs[:30]])
    elif holes:
        ys, xs = hole_locs[:,0], hole_locs[:,1]
        info += f" bbox y[{ys.min()},{ys.max()}] x[{xs.min()},{xs.max()}]"
    # check 3x3 mask at marks
    for k,(x,y) in MARKS.items():
        block = m[y-1:y+2, x-1:x+2]
        if not block.all():
            info += f" | {k}3x3_MASK_HOLE n={int(block.sum())}/9"
    print(info)

# sample spot pixels for course-A-gate-01 and reference-dark
for name in ["reference-dark","reference-before","course-A-gate-01","course-A-gate-02","course-C-gate-01","check-D-first"]:
    rec = next(r for r in MAN["captures"] if r["metadata"]["name"]==name)
    im = np.asarray(Image.open(SRC/rec["photo"]), dtype=np.int64)
    x,y = MARKS["sample"]
    print(f"\n{name} sample neighborhood y={y-3}..{y+3}, x={x-3}..{x+3}:")
    print(im[y-3:y+4, x-3:x+4])
    ys,xs = np.where(im>100)
    print("  pixels>100 count:", len(xs), "bbox x", (int(xs.min()),int(xs.max())) if len(xs) else None, "y", (int(ys.min()),int(ys.max())) if len(ys) else None)
