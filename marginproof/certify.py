from collections import deque
from fractions import Fraction
from math import isfinite

from .budget import box_budget
from .domain import leaf_region
from .label import validate_label
from .margin import output_margins
from .propagation import propagate
from .splitting import split
from .verdict import Status, Verdict
from .witness import find_witness


def certify(network, inputs, label, *, required_margin=0.0, max_boxes=1, witness_in_domain=None,
            exact_box=None, shifted=None, center=None):
    validate_label(label, network.classes)
    if not isfinite(required_margin) or required_margin < 0:
        raise ValueError('required margin must be finite and nonnegative')
    budget = box_budget(max_boxes)
    required = Fraction(required_margin)
    queue = deque((inputs,))
    checked = stalled = 0
    leaf_bounds = []
    accepts = witness_in_domain or inputs.contains
    offset_space = shifted is not None
    while queue and checked < budget:
        current = queue.popleft()
        # Interval bounds always come from the shared float enclosure, so the
        # original and centered conventions drive identical split decisions.
        bounds = output_margins(propagate(network, current).output, label)
        lower = min(bounds.lower)
        checked += 1
        if lower > required:
            leaf_bounds.append(lower)
            continue
        if exact_box is None:
            witness = find_witness(network, current, label, required, accepts)
        else:
            # Restrict the continuous region to this split leaf so witness
            # evidence is local to the box the interval analysis rejected.
            shift = center if offset_space else ()
            region = leaf_region(exact_box, current, shift)
            witness = find_witness(network, current, label, required, accepts,
                                   exact_box=region, shifted=shifted, center=center)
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
    return Verdict(Status.CERTIFIED, label, checked, len(leaf_bounds), 0, min(leaf_bounds))
