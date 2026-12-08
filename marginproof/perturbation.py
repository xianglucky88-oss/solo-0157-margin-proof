from fractions import Fraction
from math import inf, isfinite, nextafter
from .box import Box
from .norms import feature_scales


def _project_endpoint(exact, direction):
    rounded = float(exact)
    if (direction > 0 and rounded < exact) or (direction < 0 and rounded > exact):
        rounded = nextafter(rounded, inf if direction > 0 else -inf)
    return rounded


def perturbation(center, radius, *, scales=None, domain=None):
    """Build the enclosing floating-point box for a scaled L-infinity ball."""
    center = tuple(map(float, center))
    radius = float(radius)
    if not center or not all(map(isfinite, center)) or not isfinite(radius) or radius < 0:
        raise ValueError('a finite center and nonnegative radius are required')
    if domain is not None and not domain.contains(center):
        raise ValueError('center lies outside feature domain')
    scales = feature_scales(len(center), scales)
    exact_radius = Fraction(radius)
    lower, upper = [], []
    for i, (value, scale) in enumerate(zip(center, scales)):
        point = Fraction(value)
        width = exact_radius * Fraction(scale)
        a, b = point - width, point + width
        if domain is not None:
            a, b = max(a, Fraction(domain.lower[i])), min(b, Fraction(domain.upper[i]))
        lower.append(_project_endpoint(a, -1))
        upper.append(_project_endpoint(b, 1))
    return Box(tuple(lower), tuple(upper))
