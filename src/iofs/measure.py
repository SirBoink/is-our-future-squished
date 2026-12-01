"""
measures firing fields, and every group of cells, fake or real, is measured with the same function.

"""
import numpy as np


def width(curve, base=0.0, peak=None):
    """
    curve = the response at each lag (curve[i] is lag i), with NaN where there is no data
    base = the background level
    peak = the lag to measure around, which is the curve's highest point by default

    Later bounces back above half height are ignored, so noise can only make a field look narrower, and the width
    is NaN (unmeasurable) if the height at the peak is not above base, or if a side hits the end of the curve or a
    NaN lag first.

    It measures the full width at half height above base, by walking outwards from the peak, where on each side the
    edge is the first lag that is below half height, linearly interpolated.

    returns (peak lag, width).

    """
    # the curve above the background, shape (lags,)
    height = np.asarray(curve, float) - base
    if peak is None:
        peak = int(np.nanargmax(height))
    else:
        peak = int(peak)
    half = height[peak] / 2

    # the lags where the walk outwards has to stop, because they are below half height or have no data
    stops = np.isnan(height) | (height < half)
    stops_left = np.flatnonzero(stops[:peak])
    stops_right = peak + np.flatnonzero(stops[peak:])
    if not height[peak] > 0 or len(stops_left) == 0 or len(stops_right) == 0:
        return peak, np.nan

    # the first stop on each side of the peak
    left, right = stops_left[-1], stops_right[0]
    # the data ran out before the field dropped to half height
    if np.isnan(height[left]) or np.isnan(height[right]):
        return peak, np.nan

    # where the curve crosses half height, interpolated between the stop and its neighbour towards the peak
    right_crossing = right - (half - height[right]) / (height[right - 1] - height[right])
    left_crossing = left + (half - height[left]) / (height[left + 1] - height[left])
    return peak, right_crossing - left_crossing
