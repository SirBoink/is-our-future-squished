"""
Firing field measurements, applied the same way to all four populations in the width experiment.

"""
import numpy as np


def width(curve, base=0.0, peak=None):
    """
    Full width at half height above base. curve[i] is the response at lag i (unit spacing); NaN = no data at that lag.

    Walks outward from peak (default: the curve's highest point). On each side the edge is the first lag below half height
    (first crossing), linearly interpolated; later bounces back above half are ignored, so noise can only narrow a field.
    Width is NaN (unmeasurable) if the height at peak is not above base, or a side reaches the curve's end or a NaN lag first.

    Returns (peak lag, width).

    """
    c = np.asarray(curve, float) - base
    p = int(np.nanargmax(c)) if peak is None else int(peak)
    h = c[p] / 2
    stop = np.isnan(c) | (c < h)
    left, right = np.flatnonzero(stop[:p]), p + np.flatnonzero(stop[p:])
    if not c[p] > 0 or len(left) == 0 or len(right) == 0:
        return p, np.nan
    i, j = left[-1], right[0]
    if np.isnan(c[i]) or np.isnan(c[j]):  # data ran out before the field dropped to half
        return p, np.nan
    return p, (j - (h - c[j]) / (c[j - 1] - c[j])) - (i + (h - c[i]) / (c[i + 1] - c[i]))