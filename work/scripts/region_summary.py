"""Per-visit, per-gate valid-pixel and count summary for both film regions in each batch."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header, native_bounds

REGIONS = {
    "fast": (14, 29, 27, 47),   # exclusive x0,y0,x1,y1
    "slow": (40, 29, 55, 47),
}

for batch in ("r1", "r2"):
    base = Path(f"/workspace/work/data/{batch}/extract")
    print(f"===== batch {batch} =====")
    for vdir in sorted(base.iterdir()):
        if vdir.name == "visit-25":
            continue
        lines = []
        for png in sorted(vdir.glob("count-*.png")):
            native = np.array(Image.open(png), dtype=np.int64)
            valid = np.ones(native.shape, dtype=bool)
            mask_png = png.with_name(png.name.replace("count-", "mask-"))
            if mask_png.exists():
                valid &= np.array(Image.open(mask_png).convert("L")) >= 128
            fields, _ = header(native, valid)
            visit, order, first, stop, period, resets, role = fields
            parts = []
            for label, (x0, y0, x1, y1) in REGIONS.items():
                reg_valid = valid[y0:y1, x0:x1]
                reg = native[y0:y1, x0:x1]
                n = int(reg_valid.sum())
                tot = int(reg_valid.size)
                sat = int((reg >= 65535).sum())
                mean = float(reg[reg_valid].mean()) if n else float("nan")
                parts.append(f"{label}: valid {n}/{tot} sat={sat} mean={mean:.1f}")
            lines.append(f"  gate[{first:2d},{stop:2d}) " + "  ".join(parts))
        print(vdir.name)
        for ln in lines:
            print(ln)
