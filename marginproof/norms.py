from math import isfinite


def feature_scales(dimension, scales):
    scales = (1.0,) * dimension if scales is None else tuple(map(float, scales))
    if dimension != len(scales) or any(not isfinite(x) or x < 0 for x in scales):
        raise ValueError('feature scales must be finite nonnegative values matching the center')
    return scales
