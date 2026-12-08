def stable_midpoint(left, right):
    difference = right - left
    if difference == float('inf'):
        return left / 2 + right / 2
    return left + difference / 2


def center(box):
    return tuple(stable_midpoint(a, b) for a, b in zip(box.lower, box.upper))
