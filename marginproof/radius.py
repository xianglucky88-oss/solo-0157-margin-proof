from dataclasses import dataclass
from math import isfinite

from .certify import certify
from .label import classify
from .membership import radius_membership
from .midpoint import stable_midpoint
from .norms import feature_scales
from .perturbation import perturbation
from .verdict import Status, Verdict


@dataclass(frozen=True, slots=True)
class RadiusResult:
    certified_radius: float | None
    search_ceiling: float
    evaluations: tuple[tuple[float, Verdict], ...]


def radius_search(network, center, ceiling, *, scales=None, domain=None, steps=10, max_boxes=7, required_margin=0.0):
    center = tuple(map(float, center))
    scales = feature_scales(len(center), scales)
    if not isfinite(ceiling) or ceiling < 0 or type(steps) is not int or steps < 0:
        raise ValueError('invalid radius search limits')
    label = classify(network, center)
    evaluations = []

    def probe(radius):
        bounds = perturbation(center, radius, scales=scales, domain=domain)
        result = certify(network, bounds, label, required_margin=required_margin, max_boxes=max_boxes,
                         witness_in_domain=radius_membership(center, radius, scales, domain))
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
