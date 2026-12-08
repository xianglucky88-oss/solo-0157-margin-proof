from dataclasses import dataclass
from .certify import certify
from .verdict import Status


@dataclass(frozen=True, slots=True)
class Coverage:
    verdicts: tuple
    certified: int
    counterexamples: int
    unknown: int


def certify_many(network, cases, *, max_boxes=1, required_margin=0.0):
    verdicts = tuple(certify(network, box, label, max_boxes=max_boxes, required_margin=required_margin)
                     for box, label in cases)
    return Coverage(verdicts, *(sum(v.status == s for v in verdicts) for s in Status))
