"""Decode gate cards from planning visit PNGs using photondecay's own reader."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header, native_bounds, TICK_NS

BASE = Path("/workspace/work/data/planning/extract")

for vdir in sorted(BASE.iterdir()):
    counts = sorted(vdir.glob("count-*.png"))
    rows = []
    for png in counts:
        native = np.array(Image.open(png), dtype=np.int64)
        valid = np.ones(native.shape, dtype=bool)
        mask_png = png.with_name(png.name.replace("count-", "mask-"))
        if mask_png.exists():
            mask = np.array(Image.open(mask_png).convert("L")) >= 128
            valid &= mask
        fields, cells = header(native, valid)
        bounds = native_bounds(native, valid)
        visit, order, first, stop, period, resets, role = fields
        rows.append((order, visit, first, stop, period, resets, role, bounds))
    rows.sort()
    visits = {r[1] for r in rows}
    roles = {r[6] for r in rows}
    periods = {r[4] for r in rows}
    bounds = {r[7] for r in rows}
    print(f"{vdir.name}: {len(rows)} gates, visits={visits}, roles={roles}, period_ticks={periods}, bounds={bounds}")
    for r in rows[:6]:
        print(f"   order={r[0]:3d} visit={r[1]} gate=[{r[2]},{r[3]}) ticks = [{r[2]*TICK_NS:.2f},{r[3]*TICK_NS:.2f}) ns resets={r[5]} role={r[6]}")
    if len(rows) > 6:
        print(f"   ... last: order={rows[-1][0]} gate=[{rows[-1][2]},{rows[-1][3]})")
