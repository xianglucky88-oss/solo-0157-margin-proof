from .graph_trace import reachable_layers
from .margin import output_margins
from .propagation import propagate


def explain(network, box, label):
    trace = propagate(network, box)
    summary = []
    for name in reachable_layers(network):
        bounds = trace.boxes[name]
        widths = tuple(hi - lo for lo, hi in zip(bounds.lower, bounds.upper))
        summary.append((name, max(widths), trace.activations.get(name)))
    return output_margins(trace.output, label), tuple(summary)
