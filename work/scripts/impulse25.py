"""Extract impulse traces from receipt visit-25 in both batches."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from PIL import Image

sys.path.insert(0, "/workspace")
from photondecay.clock import header

for batch in ("r1", "r2"):
    vdir = Path(f"/workspace/work/data/{batch}/extract/visit-25")
    print(f"===== {batch} visit-25 =====")
    for png in sorted(vdir.glob("count-*.png")):
        native = np.array(Image.open(png), dtype=np.int64)
        valid = np.ones(native.shape, dtype=bool)
        mask_png = png.with_name(png.name.replace("count-", "mask-"))
        if mask_png.exists():
            valid &= np.array(Image.open(mask_png).convert("L")) >= 128
        fields, _ = header(native, valid)
        order, first, stop = fields[1], fields[2], fields[3]
        body = native[24:60, 10:247]
        bv = valid[24:60, 10:247]
        # also check spatial distribution: column profile of bright pixels
        bright = (body > 100) & bv
        ys, xs = np.nonzero(bright)
        if len(xs):
            print(f"  gate[{first:2d},{stop:2d}) body-mean={body[bv].mean():8.1f} bright={len(xs):5d} "
                  f"xrange=({xs.min()+10},{xs.max()+10}) yrange=({ys.min()+24},{ys.max()+24}) max={body[bv].max()}")
        else:
            print(f"  gate[{first:2d},{stop:2d}) body-mean={body[bv].mean():8.1f} bright=0 max={body[bv].max()}")
