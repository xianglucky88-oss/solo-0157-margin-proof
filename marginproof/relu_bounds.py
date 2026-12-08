from dataclasses import dataclass
from .box import Box


@dataclass(frozen=True, slots=True)
class ActivationCount:
    active: int
    inactive: int
    crossing: int


def relu_bounds(box):
    return Box(tuple(max(0, x) for x in box.lower), tuple(max(0, x) for x in box.upper))


def activation_count(box):
    active = sum(x > 0 for x in box.lower)
    inactive = sum(x <= 0 for x in box.upper)
    return ActivationCount(active, inactive, len(box) - active - inactive)
