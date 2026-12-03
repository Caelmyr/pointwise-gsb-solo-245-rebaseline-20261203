"""Verify exact lossless transport of the original native detector count plane."""

from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image

from .clock import Exposure, native_plane
from .values import InputError


def png_native(counts):
    temporary=BytesIO()
    Image.fromarray(counts.astype(np.uint16)).save(temporary,format="PNG")
    return temporary.getvalue()


def transport(frame,options):
    original=Exposure.read(frame)
    observed=native_plane(frame)
    frozen=png_native(observed)
    duplicate=np.array(Image.open(BytesIO(frozen)),dtype=np.int64)
    transported_mask=png_native(frame.valid.astype(np.uint16)*65535)
    replay_mask=np.array(Image.open(BytesIO(transported_mask)),dtype=np.uint16)==65535
    x0,y0,x1,y1=original.clock.bounds
    sample=np.s_[y0:y1,x0:x1]
    changed=observed!=duplicate
    continued=frame.valid==replay_mask
    trustworthy=np.zeros(frame.shape,dtype=bool)
    trustworthy[sample]=original.support
    if duplicate.shape!=frame.shape or replay_mask.shape!=frame.shape:
        raise InputError("The lossless encoded native raster returned with different dimensions.")
    sizes={
        "native_original_bytes":len(frame.original),"lossless_png_bytes":len(frozen),
        "unsigned_native_levels":int(np.unique(observed[sample][original.support]).size),
        "count_values_changed":int(np.count_nonzero(changed)),
        "support_values_changed":int(np.count_nonzero(~continued)),
        "distinct_raw_counts_above_8bit":int(np.unique(observed[sample][original.support&(original.counts>255)]).size),
        "original_sha256":sha256(frame.original).hexdigest(),"lossless_png_sha256":sha256(frozen).hexdigest(),
    }
    discrepancy=changed|~continued
    result={
        "statistics":sizes,"eligibility":{"eligible":not discrepancy.any()},
        "legend":"Native values and independent acquisition support are reproduced as separate unsigned 16-bit planes."
    }
    arrays={"main":np.where(trustworthy,observed.astype(float),np.nan),"support":trustworthy,"unusual":discrepancy}
    return result,arrays
