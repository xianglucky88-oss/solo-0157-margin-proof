from collections import deque
from fractions import Fraction
from math import isfinite

from .budget import box_budget
from .equivalence import reportable_bound, safe_network_margins
from .label import validate_label
from .splitting import split
from .verdict import Status, Verdict
from .witness import find_witness


def certify(network, inputs, label, *, required_margin=0.0, max_boxes=1, witness_in_domain=None):
    validate_label(label, network.classes)
    if not isfinite(required_margin) or required_margin < 0:
        raise ValueError('required margin must be finite and nonnegative')
    budget = box_budget(max_boxes)
    required = Fraction(required_margin)
    queue = deque((inputs,))
    checked = stalled = 0
    leaf_bounds = []
    accepts = witness_in_domain or inputs.contains
    while queue and checked < budget:
        current = queue.popleft()
        bounds = safe_network_margins(network, current, label)
        lower = min(bounds.lower)
        checked += 1
        if lower > required:
            leaf_bounds.append(lower)
            continue
        witness = find_witness(network, current, label, required, accepts)
        if witness is not None:
            return Verdict(Status.COUNTEREXAMPLE, label, checked, len(leaf_bounds), len(queue) + stalled, None, witness)
        children = split(current)
        if children is None:
            stalled += 1
        else:
            queue.extend(children)
    unresolved = len(queue) + stalled
    if unresolved:
        return Verdict(Status.UNKNOWN, label, checked, len(leaf_bounds), unresolved, None)
    return Verdict(Status.CERTIFIED, label, checked, len(leaf_bounds), 0,
                   reportable_bound(min(leaf_bounds)))
