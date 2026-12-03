"""Compare R1 vs R2 images per visit/gate: where do they differ spatially?"""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

REGIONS = {"fast": (14, 29, 27, 47), "slow": (40, 29, 55, 47)}

for v in (1, 5, 9, 16):
    for g in range(3):
        p1 = Path(f"/workspace/work/data/r1/extract/visit-{v:02d}/count-{v:02d}-{g:02d}.png")
        p2 = Path(f"/workspace/work/data/r2/extract/visit-{v:02d}/count-{v:02d}-{g:02d}.png")
        a = np.array(Image.open(p1), dtype=np.int64)
        b = np.array(Image.open(p2), dtype=np.int64)
        body_a = a[24:60, 10:247]
        body_b = b[24:60, 10:247]
        diff = body_a - body_b
        line = f"v{v:02d} g{g}: "
        for label, (x0, y0, x1, y1) in REGIONS.items():
            ra = a[y0:y1, x0:x1]
            rb = b[y0:y1, x0:x1]
            # Poisson-standardized mean difference
            d = (ra - rb).astype(float)
            z = d.mean() / (np.sqrt((ra + rb).mean()) / np.sqrt(d.size))
            line += f"{label}: meanA={ra.mean():8.1f} meanB={rb.mean():8.1f} z={z:7.2f}   "
        # whole-body difference
        d = (body_a - body_b).astype(float)
        z = d.mean() / (np.sqrt((body_a + body_b).mean()) / np.sqrt(d.size))
        line += f"body z={z:7.2f}"
        print(line)
