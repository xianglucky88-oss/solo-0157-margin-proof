from dataclasses import dataclass
from fractions import Fraction
from math import nextafter

from .exact_forward import exact_forward
from .margin import exact_margin
from .probes import probe_points


@dataclass(frozen=True, slots=True)
class Witness:
    # ``point`` is the exact rational point in the original input coordinates.
    point: tuple
    exact_margin: Fraction
    winner: int
    # Float tick inside the same domain that re-verifies via ``classify``;
    # None when no neighboring tick reproduces the flip (exact tie case).
    float_point: tuple | None = None
    # Exact offset from the nominal center (centered coordinates), if known.
    offset: tuple[Fraction, ...] | None = None


def float_representatives(exact_point):
    """Nearest float tick of an exact point and its immediate neighbors."""
    exact_point = tuple(Fraction(x) for x in exact_point)
    nearest = tuple(float(x) for x in exact_point)
    candidates = [nearest]
    for direction in (-1, 1):
        candidate = tuple(nextafter(value, direction * float('inf')) for value in nearest)
        if candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def _resolve_float(network, exact_point, required, membership, expected):
    """Pick a float tick inside the domain that still misclassifies exactly.

    Returns None when every nearby tick is outside the domain or no longer
    flips the label; the exact point and exact margin stay authoritative.
    """
    for candidate in float_representatives(exact_point):
        if membership is not None and not membership(candidate):
            continue
        logits = exact_forward(network, candidate)
        if exact_margin(logits, expected) <= required:
            return candidate
    return None


def _original_membership(center, offset_membership):
    def contains(point):
        offset = tuple(Fraction(x) - Fraction(c) for x, c in zip(point, center))
        return offset_membership(offset)
    return contains


def find_witness(network, box, expected, required, accepts, *, exact_box=None,
                 shifted=None, center=None):
    """Search probe points for an exact misclassification.

    Legacy mode (``exact_box is None``) probes the float enclosure directly and
    keeps the historical witness selection.  Exact mode probes the continuous
    region of the current leaf, so a witness may sit between two float ticks;
    it additionally records a float representative re-verifiable through
    ``classify`` and the centered-coordinate offset.  When ``shifted`` is
    supplied the exact region is an offset box evaluated on ``f(delta)``.
    """
    if exact_box is None:
        for point in probe_points(box):
            if not accepts(point):
                continue
            logits = exact_forward(network, point)
            margin = exact_margin(logits, expected)
            if margin <= required:
                winner = max(range(len(logits)), key=logits.__getitem__)
                float_point = tuple(map(float, point))
                return Witness(float_point, margin, winner, float_point, None)
        return None

    offset_space = shifted is not None
    for probe in probe_points(exact_box):
        if not accepts(probe):
            continue
        logits = exact_forward(shifted if offset_space else network, probe)
        margin = exact_margin(logits, expected)
        if margin > required:
            continue
        winner = max(range(len(logits)), key=logits.__getitem__)
        if offset_space:
            offset = tuple(Fraction(x) for x in probe)
            exact_point = tuple(Fraction(c) + d for c, d in zip(center, offset))
            original_accepts = _original_membership(center, accepts)
            float_point = _resolve_float(network, exact_point, required,
                                         original_accepts, expected)
        else:
            exact_point = tuple(Fraction(x) for x in probe)
            offset = (tuple(Fraction(x) - Fraction(c)
                            for x, c in zip(exact_point, center))
                      if center is not None else None)
            float_point = _resolve_float(network, exact_point, required,
                                         accepts, expected)
        return Witness(exact_point, margin, winner, float_point, offset)
    return None
