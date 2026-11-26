"""
Firing field measurements, applied the same way to all four populations in the width experiment.

"""
import numpy as np


def width(curve, base=0.0):
    """
    Full width at half height above base, around the peak. curve[i] is the response at lag i (unit spacing).

    Crossings are linearly interpolated. Width is NaN if either flank never drops below half height (unmeasurable).
    
    Returns (peak lag, width).

    """
    c = np.asarray(curve, float) - base
    p = int(np.argmax(c))
    h = c[p] / 2
    left, right = np.flatnonzero(c[:p] < h), p + np.flatnonzero(c[p:] < h)
    if c[p] <= 0 or len(left) == 0 or len(right) == 0:
        return p, np.nan
    i, j = left[-1], right[0]
    return p, (j - (h - c[j]) / (c[j - 1] - c[j])) - (i + (h - c[i]) / (c[i + 1] - c[i]))