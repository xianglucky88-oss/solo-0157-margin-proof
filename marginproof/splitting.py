from .box import Box
from .midpoint import stable_midpoint


def split(box):
    widths = (b - a for a, b in zip(box.lower, box.upper))
    axes = sorted(enumerate(widths), key=lambda pair: (-pair[1], pair[0]))
    for axis, _ in axes:
        a, b = box.lower[axis], box.upper[axis]
        midpoint = stable_midpoint(a, b)
        if not a < midpoint < b:
            continue
        upper = (*box.upper[:axis], midpoint, *box.upper[axis + 1:])
        lower = (*box.lower[:axis], midpoint, *box.lower[axis + 1:])
        return Box(box.lower, upper), Box(lower, box.upper)
    return None
