from fractions import Fraction


def radius_membership(center, radius, scales, domain):
    center = tuple(map(Fraction, center))
    limits = tuple(Fraction(radius) * Fraction(scale) for scale in scales)

    def contains(point):
        return (len(point) == len(center) and (domain is None or domain.contains(point))
                and all(abs(Fraction(x) - c) <= allowed for x, c, allowed in zip(point, center, limits)))

    return contains
