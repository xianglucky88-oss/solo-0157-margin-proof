"""Exact perturbation domains shared by both coordinate conventions.

The continuous L-infinity perturbation region around a center is first
represented with rational (``Fraction``) endpoints.  Both the original
coordinates (inputs measured directly) and centered coordinates (inputs
measured as offsets from the nominal point) derive every floating-point
artifact from this single exact description, so the two conventions can
never disagree about the region being analyzed.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, nextafter

from .norms import feature_scales


@dataclass(frozen=True, slots=True)
class ExactBox:
    """A box whose endpoints are exact rationals."""

    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]

    def __post_init__(self):
        lower = tuple(Fraction(value) for value in self.lower)
        upper = tuple(Fraction(value) for value in self.upper)
        if not lower or len(lower) != len(upper) or any(a > b for a, b in zip(lower, upper)):
            raise ValueError('invalid exact input box')
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)

    def __len__(self):
        return len(self.lower)

    def contains(self, point):
        return (len(point) == len(self)
                and all(a <= Fraction(x) <= b for a, x, b in zip(self.lower, point, self.upper)))


def project_endpoint(exact, direction):
    """Round an exact endpoint outward so the float box covers the region."""
    rounded = float(exact)
    if not isfinite(rounded):
        raise ArithmeticError('perturbation endpoint is not finite')
    if (direction > 0 and rounded < exact) or (direction < 0 and rounded > exact):
        rounded = nextafter(rounded, float('inf') if direction > 0 else float('-inf'))
    if not isfinite(rounded):
        raise ArithmeticError('perturbation endpoint is not finite')
    return rounded


def _domain_limits(domain):
    if domain is None:
        return None
    return (tuple(Fraction(value) for value in domain.lower),
            tuple(Fraction(value) for value in domain.upper))


def offset_domain(center, radius, scales=None, *, domain=None):
    """Exact box of valid offsets ``delta`` (centered-coordinate origin)."""
    center = tuple(map(float, center))
    radius = float(radius)
    if not center or not all(map(isfinite, center)) or not isfinite(radius) or radius < 0:
        raise ValueError('a finite center and nonnegative radius are required')
    scales = feature_scales(len(center), scales)
    limits = _domain_limits(domain)
    if limits is not None and not all(lo <= Fraction(value) <= hi
                                      for value, lo, hi in zip(center, limits[0], limits[1])):
        raise ValueError('center lies outside feature domain')
    exact_radius = Fraction(radius)
    lower, upper = [], []
    for i, (value, scale) in enumerate(zip(center, scales)):
        point = Fraction(value)
        width = exact_radius * Fraction(scale)
        a, b = -width, width
        if limits is not None:
            a, b = max(a, limits[0][i] - point), min(b, limits[1][i] - point)
        lower.append(a)
        upper.append(b)
    return ExactBox(tuple(lower), tuple(upper))


def exact_perturbation(center, radius, *, scales=None, domain=None):
    """Exact box of valid inputs (original-coordinate region)."""
    center = tuple(map(float, center))
    radius = float(radius)
    if not center or not all(map(isfinite, center)) or not isfinite(radius) or radius < 0:
        raise ValueError('a finite center and nonnegative radius are required')
    scales = feature_scales(len(center), scales)
    limits = _domain_limits(domain)
    if limits is not None and not all(lo <= Fraction(value) <= hi
                                      for value, lo, hi in zip(center, limits[0], limits[1])):
        raise ValueError('center lies outside feature domain')
    exact_radius = Fraction(radius)
    lower, upper = [], []
    for i, (value, scale) in enumerate(zip(center, scales)):
        point = Fraction(value)
        width = exact_radius * Fraction(scale)
        a, b = point - width, point + width
        if limits is not None:
            a, b = max(a, limits[0][i]), min(b, limits[1][i])
        lower.append(a)
        upper.append(b)
    return ExactBox(tuple(lower), tuple(upper))


def enclosing_box(exact):
    """Tightest outward-rounded float box covering an exact region."""
    from .box import Box
    return Box(tuple(project_endpoint(value, -1) for value in exact.lower),
               tuple(project_endpoint(value, 1) for value in exact.upper))


def leaf_region(exact, leaf, shift=()):
    """Intersect the root exact region with one float split leaf.

    ``exact`` is the root continuous region and ``leaf`` is a float enclosure
    produced by splitting the root enclosure.  ``shift`` translates the leaf's
    float coordinates into ``exact``'s frame: zeros for original-coordinate
    leaves, the nominal center when the leaf is stored in input coordinates but
    ``exact`` is an offset region.
    """
    if not shift:
        shift = (Fraction(0),) * len(exact)
    shift = tuple(Fraction(value) for value in shift)
    lower, upper = [], []
    for a, b, lo, hi, s in zip(exact.lower, exact.upper, leaf.lower, leaf.upper, shift):
        lower.append(max(a, Fraction(lo) - s))
        upper.append(min(b, Fraction(hi) - s))
    return ExactBox(tuple(lower), tuple(upper))


def translate_region(exact, center):
    """Translate an offset region back into original input coordinates."""
    center = tuple(Fraction(value) for value in center)
    return ExactBox(tuple(a + c for a, c in zip(exact.lower, center)),
                    tuple(b + c for b, c in zip(exact.upper, center)))
