from .midpoint import center


def probe_points(box):
    midpoint = center(box)
    yield midpoint
    if box.lower != midpoint:
        yield box.lower
    if box.upper != midpoint and box.upper != box.lower:
        yield box.upper
    for i, (lo, hi) in enumerate(zip(box.lower, box.upper)):
        for end in dict.fromkeys((lo, hi)):
            if midpoint[i] != end:
                yield midpoint[:i] + (end,) + midpoint[i + 1:]
