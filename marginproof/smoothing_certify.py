"""Centralized convenience entry sharing the distributed aggregation logic.

The reference evaluator feeds its ordered draws through the same
:class:`SmoothingAggregator` used by worker deployments, so a centralized run
and any sharded/reordered run on the same draws produce identical verdicts.
"""
from .smoothing_noise import draw_label
from .smoothing_schedule import smoothing_schedule
from .smoothing_shards import LabelShard, SmoothingAggregator


def smooth_certify(network, center, sigma, *, budget, risk, seed=0, schedule=None,
                   first=8, growth=2.0, weights=None):
    """Certify one input with Gaussian smoothing under a fixed total budget."""
    plan = schedule or smoothing_schedule(budget, risk, first=first, growth=growth, weights=weights)
    aggregator = SmoothingAggregator(plan, network.classes, sigma)
    cursor = 0
    for checkpoint in plan:
        labels = tuple(draw_label(network, center, sigma, index, seed)
                       for index in range(cursor, checkpoint.samples))
        aggregator.add_labels(LabelShard(cursor, checkpoint.samples, labels))
        cursor = checkpoint.samples
        if aggregator.verdict is not None:
            return aggregator.stop()
    return aggregator.finish()
