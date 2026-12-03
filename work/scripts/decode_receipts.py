"""Decode gate cards and independent receipts for all receipt-batch visits."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header, native_bounds, TICK_NS
from photondecay.receipts import read_receipt

for batch in ("r1", "r2"):
    base = Path(f"/workspace/work/data/{batch}/extract")
    print(f"===== batch {batch} =====")
    for vdir in sorted(base.iterdir()):
        rows = []
        for png in sorted(vdir.glob("count-*.png")):
            native = np.array(Image.open(png), dtype=np.int64)
            valid = np.ones(native.shape, dtype=bool)
            mask_png = png.with_name(png.name.replace("count-", "mask-"))
            if mask_png.exists():
                valid &= np.array(Image.open(mask_png).convert("L")) >= 128
            fields, cells = header(native, valid)
            bounds = native_bounds(native, valid)
            visit, order, first, stop, period, resets, role = fields
            receipt = read_receipt(native, valid, bounds)
            rows.append(dict(order=order, visit=visit, first=first, stop=stop, period=period,
                             resets=resets, role=role, bounds=bounds,
                             receipt=None if receipt is None else receipt.public()))
        rows.sort(key=lambda r: r["order"])
        visits = {r["visit"] for r in rows}
        roles = {r["role"] for r in rows}
        gates = sorted({(r["first"], r["stop"]) for r in rows})
        periods = {r["period"] for r in rows}
        n_receipts = sum(r["receipt"] is not None for r in rows)
        print(f"{vdir.name}: {len(rows)} gates visits={visits} roles={roles} gates(ticks)={gates} period={periods} receipts={n_receipts}/{len(rows)}")
        for r in rows:
            rc = r["receipt"]
            if rc:
                print(f"   order={r['order']} gate=[{r['first']},{r['stop']}) resets={r['resets']} "
                      f"clock={rc['clock_serial']} cap_tick={rc['absolute_capture_tick']} trig_tick={rc['absolute_trigger_tick']} "
                      f"trig_serial={rc['trigger_serial']} emitter={rc['emitter_enabled']} monitor={rc['independent_monitor_code']} "
                      f"delay_ns={rc['capture_delay_from_receipt_trigger_ns']}")
            else:
                print(f"   order={r['order']} gate=[{r['first']},{r['stop']}) resets={r['resets']} NO RECEIPT")
