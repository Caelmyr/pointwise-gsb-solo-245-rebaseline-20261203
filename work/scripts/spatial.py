"""Spatial profile of planning sample visit-01 gate at tick 1 (peak) and late tick."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

vdir = Path("/workspace/work/data/planning/extract/visit-01")
for name in ("count-01-01.png", "count-01-40.png"):
    native = np.array(Image.open(vdir / name), dtype=np.int64)
    body = native[24:60, 10:247]
    print(f"== {name} body shape {body.shape}")
    # column sums to find film x-extents
    colsum = body.sum(axis=0)
    rowsum = body.sum(axis=1)
    xs = np.nonzero(colsum > colsum.max() * 0.01)[0]
    ys = np.nonzero(rowsum > rowsum.max() * 0.01)[0]
    print("  cols with >1% max signal:", xs.min(), "to", xs.max(), "(native x", xs.min()+10, "to", xs.max()+10, ")")
    print("  rows with >1% max signal:", ys.min(), "to", ys.max(), "(native y", ys.min()+24, "to", ys.max()+24, ")")
    # profile across x at mid row
    mid = body[12]  # native y=36
    print("  row y=36:", " ".join(str(v) for v in mid[:70]))
