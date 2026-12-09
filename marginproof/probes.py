from fractions import Fraction

from .domain import ExactBox
from .midpoint import center


def probe_points(box):
    """Candidate points for a float or exact box.

    Midpoint, corners and face points are yielded first in the historical
    order, so existing witnesses are selected unchanged.  Exact rational
    corners and face points follow; these are the only points that can
    describe a misclassification whose location sits between two adjacent
    floating-point ticks.  Duplicates collapse on the exact rational value.
    """
    exact = isinstance(box, ExactBox)
    if exact:
        midpoint = tuple((Fraction(a) + Fraction(b)) / 2
                         for a, b in zip(box.lower, box.upper))
        lower, upper = box.lower, box.upper
    else:
        midpoint = center(box)
        lower = tuple(Fraction(x) for x in box.lower)
        upper = tuple(Fraction(x) for x in box.upper)

    yield midpoint
    if box.lower != midpoint:
        yield box.lower
    if box.upper != midpoint and box.upper != box.lower:
        yield box.upper
    for i, (lo, hi) in enumerate(zip(box.lower, box.upper)):
        for end in dict.fromkeys((lo, hi)):
            if midpoint[i] != end:
                yield midpoint[:i] + (end,) + midpoint[i + 1:]

    seen = {tuple(Fraction(x) for x in midpoint), lower, upper}

    def offer(point):
        if point not in seen:
            seen.add(point)
            return point
        return None

    exact_middle = tuple((a + b) / 2 for a, b in zip(lower, upper))
    offered = offer(exact_middle)
    if offered is not None:
        yield offered
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        for end in dict.fromkeys((lo, hi)):
            point = exact_middle[:i] + (end,) + exact_middle[i + 1:]
            offered = offer(point)
            if offered is not None:
                yield offered
