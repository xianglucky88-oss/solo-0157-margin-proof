from .box import Box
from .margin import output_margins
from .midpoint import center
from .propagation import propagate


def clamped_margins(network, box, label):
    """Compare one-at-a-time feature clamps at the box center."""
    middle = center(box)
    results = []
    for i, fixed in enumerate(middle):
        lo = box.lower[:i] + (fixed,) + box.lower[i + 1:]
        hi = box.upper[:i] + (fixed,) + box.upper[i + 1:]
        bounds = output_margins(propagate(network, Box(lo, hi)).output, label)
        results.append(min(bounds.lower))
    return tuple(results)
