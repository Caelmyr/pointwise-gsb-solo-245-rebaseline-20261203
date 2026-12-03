"""Original monochrome count statistics and spatial detector readouts."""

import numpy as np
from scipy.ndimage import gaussian_filter

from .clock import Exposure
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


DIAGNOSTIC_REFERENCE_COUNT=4096


def centre_spread(values):
    median=np.median(values,axis=0)
    spread=1.4826*np.median(np.abs(values-median),axis=0)
    return median,spread


def robust_location(values):
    if not len(values):
        return np.nan,np.nan
    return centre_spread(values)


def detector_plane(frame):
    exposure=Exposure.read(frame)
    left,top,right,bottom=exposure.clock.bounds
    raw=np.zeros(frame.shape,dtype=np.int64)
    observed=np.zeros(frame.shape,dtype=bool)
    raw[top:bottom,left:right]=exposure.counts
    observed[top:bottom,left:right]=exposure.support
    return raw,observed


def luminance_from_frame(frame):
    samples,good=detector_plane(frame)
    return np.where(good,samples/DIAGNOSTIC_REFERENCE_COUNT,np.nan),good


def inspect_point(frame,x,y,aperture):
    height,width=frame.shape
    col=integer(x,"Pixel column",0,width-1)
    row=integer(y,"Pixel row",0,height-1)
    radius=integer(aperture,"Reading radius",0,30)
    row_range=slice(max(0,row-radius),min(height,row+radius+1))
    col_range=slice(max(0,col-radius),min(width,col+radius+1))
    yy,xx=np.ogrid[row_range.start:row_range.stop,col_range.start:col_range.stop]
    disk=(yy-row)**2+(xx-col)**2<=radius**2
    values,support=detector_plane(frame)
    available=disk&support[row_range,col_range]
    measured=values[row_range,col_range][available]
    median,spread=robust_location(measured)
    return {
        "x":col,"y":row,"aperture_radius":radius,"valid":int(available.sum()),"requested":int(disk.sum()),
        "centre_counts":int(values[row,col]) if support[row,col] else None,
        "median_counts":rounded(median,3),"count_mad":rounded(spread,3),
        "minimum_counts":int(measured.min()) if measured.size else None,
        "maximum_counts":int(measured.max()) if measured.size else None,
    }


def local_average(data, valid, sigma, limit=0.65):
    smooth = gaussian_filter(np.where(valid, data, 0), sigma=sigma, mode="constant")
    divisor = gaussian_filter(valid.astype(float), sigma=sigma, mode="constant")
    mean = np.divide(smooth, divisor, out=np.zeros_like(smooth), where=divisor > 0)
    return mean, divisor >= limit


def exposure_falloff(frame, params):
    border, selected = read_polygon(params.get("points"), frame.shape)
    image, native = luminance_from_frame(frame)
    sigma = value_range(params.get("radius", 12), "Illumination averaging radius", 1, 75)
    limit = value_range(params.get("limit", 0.18), "Allowed relative exposure falloff", 0.02, 0.8)
    broad, supported = local_average(image, native, sigma)
    use = native & supported & selected
    if np.count_nonzero(use) < 12:
        raise InputError("Draw an area with usable exposure evidence.")
    target = np.percentile(broad[use], 80)
    expected = np.maximum(target, 0.08)
    relative = np.where(use, broad / expected, np.nan)
    dim = use & (relative < 1 - limit)
    tallies = []
    h, w = frame.shape
    for name, section in [
        ("upper left", (slice(0, h // 2), slice(0, w // 2))),
        ("upper right", (slice(0, h // 2), slice(w // 2, w))),
        ("lower left", (slice(h // 2, h), slice(0, w // 2))),
        ("lower right", (slice(h // 2, h), slice(w // 2, w))),
    ]:
        valid = use[section]
        values = relative[section][valid]
        tallies.append({
            "zone": name, "samples": int(valid.sum()), "relative_light": rounded(np.median(values), 5) if len(values) else None,
            "below_limit": int(np.count_nonzero(dim[section])),
        })
    return {
        "title": "Detector count field consistency", "annotation": border.tolist(),
        "statistics": {"checkable_pixels": int(use.sum()), "dim_pixels": int(dim.sum()), "reference_light": rounded(target, 5)},
        "quadrants": tallies,
        "legend": "The relative field is compared with the supported upper exposure quantile.",
    }, {"main": relative, "support": use, "shade": dim}


