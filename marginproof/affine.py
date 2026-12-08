from .box import Box
from .numeric import add_bound, mul_bound


def affine_bounds(weights, bias, box):
    lower, upper = [], []
    for row, intercept in zip(weights, bias):
        lo = hi = intercept
        for weight, a, b in zip(row, box.lower, box.upper):
            if weight < 0:
                a, b = b, a
            lo = add_bound(lo, mul_bound(weight, a, -1), -1)
            hi = add_bound(hi, mul_bound(weight, b, 1), 1)
        lower.append(lo)
        upper.append(hi)
    return Box(tuple(lower), tuple(upper))
