from fractions import Fraction

from .domain import ExactBox


def radius_membership(center, radius, scales, domain):
    center = tuple(map(Fraction, center))
    limits = tuple(Fraction(radius) * Fraction(scale) for scale in scales)

    def contains(point):
        return (len(point) == len(center) and (domain is None or domain.contains(point))
                and all(abs(Fraction(x) - c) <= allowed for x, c, allowed in zip(point, center, limits)))

    return contains


def box_membership(exact_box):
    """Membership predicate for an exact (input or offset) box."""
    if not isinstance(exact_box, ExactBox):
        exact_box = ExactBox(tuple(Fraction(x) for x in exact_box.lower),
                             tuple(Fraction(x) for x in exact_box.upper))

    def contains(point):
        return exact_box.contains(point)

    return contains
