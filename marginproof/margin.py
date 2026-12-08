from fractions import Fraction
from .box import Box
from .label import validate_label
from .numeric import add_bound


def output_margins(output, label):
    validate_label(label, len(output))
    lower, upper = [], []
    for other in range(len(output)):
        if other == label:
            continue
        lower.append(add_bound(output.lower[label], -output.upper[other], -1))
        upper.append(add_bound(output.upper[label], -output.lower[other], 1))
    return Box(tuple(lower), tuple(upper))


def exact_margin(logits: tuple[Fraction, ...], label):
    return logits[label] - max(value for index, value in enumerate(logits) if index != label)
