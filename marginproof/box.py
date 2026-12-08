from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Box:
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __post_init__(self):
        lo, hi = tuple(map(float, self.lower)), tuple(map(float, self.upper))
        if (not lo or len(lo) != len(hi) or any(not isfinite(a) or not isfinite(b) or a > b
                                                for a, b in zip(lo, hi))):
            raise ValueError('invalid finite input box')
        object.__setattr__(self, 'lower', lo)
        object.__setattr__(self, 'upper', hi)

    def __len__(self):
        return len(self.lower)

    def contains(self, point):
        return len(point) == len(self) and all(a <= x <= b for a, x, b in zip(self.lower, point, self.upper))
