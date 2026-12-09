from dataclasses import dataclass
from math import isfinite

from .certify import certify
from .coordinates import shift_network
from .domain import enclosing_box, exact_perturbation, offset_domain
from .label import classify
from .membership import box_membership
from .midpoint import stable_midpoint
from .norms import feature_scales
from .verdict import Status, Verdict

COORDINATES = ('original', 'centered')


@dataclass(frozen=True, slots=True)
class RadiusResult:
    certified_radius: float | None
    search_ceiling: float
    evaluations: tuple[tuple[float, Verdict], ...]


def _run_search(network, center, ceiling, *, scales, domain, steps, max_boxes,
                required_margin, coordinates):
    """Shared bisection core.

    Both conventions build the *same* exact continuous region and the *same*
    outward-rounded float enclosure at every radius.  The only difference is
    the witness bookkeeping: centered mode evaluates offset probes on the
    shifted network and records offsets alongside original-coordinate points.
    """
    label = classify(network, center)
    shifted = shift_network(network, center) if coordinates == 'centered' else None
    evaluations = []

    def probe(radius):
        exact = exact_perturbation(center, radius, scales=scales, domain=domain)
        bounds = enclosing_box(exact)
        if coordinates == 'centered':
            offsets = offset_domain(center, radius, scales=scales, domain=domain)
            witness_accepts = box_membership(offsets)
            witness = dict(exact_box=offsets, shifted=shifted, center=center)
        else:
            witness_accepts = box_membership(exact)
            witness = dict(exact_box=exact, shifted=None, center=None)
        result = certify(network, bounds, label, required_margin=required_margin,
                         max_boxes=max_boxes, witness_in_domain=witness_accepts, **witness)
        evaluations.append((radius, result))
        return result.status == Status.CERTIFIED

    if not probe(0.0):
        return RadiusResult(None, 0.0, tuple(evaluations))
    if ceiling == 0 or probe(ceiling):
        return RadiusResult(ceiling, ceiling, tuple(evaluations))
    lower, upper = 0.0, ceiling
    for _ in range(steps):
        middle = stable_midpoint(lower, upper)
        if middle in (lower, upper):
            break
        if probe(middle):
            lower = middle
        else:
            upper = middle
    return RadiusResult(lower, upper, tuple(evaluations))


def radius_search(network, center, ceiling, *, scales=None, domain=None, steps=10,
                  max_boxes=7, required_margin=0.0, coordinates='original'):
    center = tuple(map(float, center))
    scales = feature_scales(len(center), scales)
    if not isfinite(ceiling) or ceiling < 0 or type(steps) is not int or steps < 0:
        raise ValueError('invalid radius search limits')
    if coordinates not in COORDINATES:
        raise ValueError('coordinates must be one of %r' % (COORDINATES,))
    return _run_search(network, center, ceiling, scales=scales, domain=domain,
                       steps=steps, max_boxes=max_boxes,
                       required_margin=required_margin, coordinates=coordinates)
