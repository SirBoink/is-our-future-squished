"""
measures firing fields. every group of cells, fake or real, is measured with the same function.

"""
import numpy as np


def width(curve, base=0.0, peak=None):
    """
    curve = the response at each lag (curve[i] is lag i), with NaN where there is no data
    base = the background level
    peak = the lag to measure around (by default the curve's highest point)

    later bounces back above half are ignored, so noise can only make a field look narrower. the width is NaN
    (unmeasurable) if the height at the peak is not above base, or if a side hits the end of the curve or a NaN lag first.

    the full width at half height above base. it walks outward from the peak, and on each side the edge is the first
    lag that is below half height, linearly interpolated.

    returns (peak lag, width).

    """
    c = np.asarray(curve, float) - base
    p = int(np.nanargmax(c)) if peak is None else int(peak)
    h = c[p] / 2
    stop = np.isnan(c) | (c < h)
    left, right = np.flatnonzero(stop[:p]), p + np.flatnonzero(stop[p:])
    if not c[p] > 0 or len(left) == 0 or len(right) == 0:
        return p, np.nan
    i, j = left[-1], right[0]
    if np.isnan(c[i]) or np.isnan(c[j]):  # the data ran out before the field dropped to half
        return p, np.nan
    return p, (j - (h - c[j]) / (c[j - 1] - c[j])) - (i + (h - c[i]) / (c[i + 1] - c[i]))
