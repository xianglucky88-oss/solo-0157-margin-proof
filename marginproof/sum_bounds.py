from .box import Box
from .numeric import add_bound


def sum_bounds(left, right):
    return Box(tuple(add_bound(a, b, -1) for a, b in zip(left.lower, right.lower)),
               tuple(add_bound(a, b, 1) for a, b in zip(left.upper, right.upper)))
