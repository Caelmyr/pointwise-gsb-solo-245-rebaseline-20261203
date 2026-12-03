"""Extract per-tick traces from planning visits: film regions and impulse."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header, native_bounds

REGIONS = {
    "fast": (14, 29, 27, 47),
    "slow": (40, 29, 55, 47),
}

def load_visit(vdir):
    """Return dict order-> (fields, native, valid)."""
    out = {}
    for png in sorted(Path(vdir).glob("count-*.png")):
        native = np.array(Image.open(png), dtype=np.int64)
        valid = np.ones(native.shape, dtype=bool)
        mask_png = png.with_name(png.name.replace("count-", "mask-"))
        if mask_png.exists():
            valid &= np.array(Image.open(mask_png).convert("L")) >= 128
        fields, _ = header(native, valid)
        out[fields[1]] = (fields, native, valid)
    return out

base = Path("/workspace/work/data/planning/extract")
for name in ("visit-01", "visit-02", "visit-21", "visit-22"):
    gates = load_visit(base / name)
    orders = sorted(gates)
    print(f"===== {name} ({len(orders)} gates) role={gates[orders[0]][0][6]} =====")
    # region means per tick
    traces = {label: [] for label in REGIONS}
    whole = []
    for o in orders:
        fields, native, valid = gates[o]
        for label, (x0, y0, x1, y1) in REGIONS.items():
            reg = native[y0:y1, x0:x1]
            rv = valid[y0:y1, x0:x1]
            traces[label].append(float(reg[rv].mean()))
        body = native[24:60, 10:247]
        bv = valid[24:60, 10:247]
        whole.append(float(body[bv].mean()))
    for label in REGIONS:
        t = np.array(traces[label])
        print(f"  {label}: " + " ".join(f"{v:.0f}" for v in t))
    print(f"  body-mean: " + " ".join(f"{v:.0f}" for v in whole))
