from dataclasses import dataclass
from fractions import Fraction
from .exact_forward import exact_forward
from .margin import exact_margin
from .probes import probe_points


@dataclass(frozen=True, slots=True)
class Witness:
    point: tuple
    exact_margin: Fraction
    winner: int


def find_witness(network, box, expected, required, accepts):
    for point in probe_points(box):
        if not accepts(point):
            continue
        logits = exact_forward(network, point)
        margin = exact_margin(logits, expected)
        if margin <= required:
            return Witness(point, margin, max(range(len(logits)), key=logits.__getitem__))
    return None
