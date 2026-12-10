"""Inspect certificates and exact counterexamples on small synthetic networks."""
from itertools import product
from math import inf, isclose, nextafter
import json
import sys

from marginproof import (Add, Box, CountShard, Dense, LabelShard, Network, Relu, Status,
                         SmoothingAggregator, certify, certify_many, classify,
                         clamped_margins, draw_shard, explain, forward, perturbation,
                         propagate, radius_search, smooth_certify, smoothing_schedule)


def classifier():
    return Network(1, (Dense('logits', 'input', ((0,), (1,)), (0.6, 0)),), 'logits')


def correlated():
    return Network(1, (Dense('pair', 'input', ((1,), (1,)), (0, 0)),
                       Relu('gate', 'pair'), Dense('classification', 'gate', ((1, -1), (0, 0)), (0.6, 0))),
                   'classification')


def clipped_inputs():
    limits = Box((0, -1), (1, 1))
    bounds = perturbation((0.1, .25), .4, scales=(1, 0), domain=limits)
    assert bounds.lower == (0, .25) and bounds.upper == (nextafter(.5, inf), .25)
    try:
        perturbation((2, 0), .5, domain=limits)
    except ValueError:
        return [bounds.lower, bounds.upper]
    raise AssertionError('center outside the feature domain accepted')


def dense_enclosure():
    network = Network(2, (Dense('logits', 'input', ((-2, 1), (1, 2)), (.5, 0)),), 'logits')
    bounds = Box((1, -2), (3, 2))
    actual = propagate(network, bounds).output
    for corner in product(*zip(bounds.lower, bounds.upper)):
        assert actual.contains(forward(network, corner))
    return [actual.lower, actual.upper]


def activation():
    network = Network(1, (Dense('signed', 'input', ((1,), (1,), (1,)), (-2, 0, 2)),
                          Relu('gate', 'signed'), Dense('logits', 'gate', ((1, 1, 1), (0, 0, 1)), (1, 0))), 'logits')
    trace = propagate(network, Box((-1,), (1,)))
    stats = trace.activations['gate']
    assert (stats.active, stats.inactive, stats.crossing) == (1, 1, 1)
    return [stats.active, stats.inactive, stats.crossing]


def residual():
    network = Network(2, (Dense('projection', 'input', ((1, 0), (0, -1)), (0, 0)),
                          Relu('gate', 'projection'), Add('residual', 'input', 'gate')), 'residual')
    bounds = Box((0, -1), (1, 1))
    assert forward(network, (.5, -.5)) == (1, 0)
    margins, trace = explain(network, bounds, 0)
    assert [row[0] for row in trace] == ['projection', 'gate', 'residual']
    assert margins.lower[0] < margins.upper[0]
    return [margins.lower, margins.upper]


def certified():
    outcome = certify(classifier(), Box((0,), (.5,)), 0)
    assert outcome.status == Status.CERTIFIED and outcome.lower_bound > .09
    return outcome.lower_bound


def concrete_witness():
    network = classifier()
    box = Box((0,), (1,))
    outcome = certify(network, box, 0)
    assert outcome.status == Status.COUNTEREXAMPLE
    assert box.contains(outcome.witness.point) and classify(network, outcome.witness.point) == 1
    return [outcome.witness.point, str(outcome.witness.exact_margin)]


def refinement():
    network = correlated()
    box = Box((0,), (1,))
    initial = certify(network, box, 0)
    refined = certify(network, box, 0, max_boxes=3)
    assert initial.status == Status.UNKNOWN and refined.status == Status.CERTIFIED
    assert refined.checked == 3 and refined.proved_leaves == 2
    return [initial.status, refined.status, refined.lower_bound]


def feature_clamp():
    net = Network(2, (Dense('logits', 'input', ((1, 0), (0, 1)), (0.3, 0)),), 'logits')
    margins = clamped_margins(net, Box((0, 0), (4, 1)), 0)
    assert margins[0] > 1 and margins[1] < 0
    return margins


def coverage():
    network = classifier()
    summary = certify_many(network, [(Box((0,), (.5,)), 0), (Box((0,), (1,)), 0)])
    assert (summary.certified, summary.counterexamples, summary.unknown) == (1, 1, 0)
    return [v.status for v in summary.verdicts]


def radius():
    search = radius_search(classifier(), (0,), 1.0, steps=10, max_boxes=3)
    assert 0.599 <= search.certified_radius < 0.6 and 0.6 <= search.search_ceiling < 0.601
    assert isclose(search.search_ceiling - search.certified_radius, 1 / 1024)
    return [search.certified_radius, search.search_ceiling]


def smoothing_network():
    return Network(2, (Dense('logits', 'input', ((2, -1), (-2, 1)), (0.3, -0.3)),), 'logits')


def smoothing_centralized():
    """One total budget and one risk limit; alpha slices sum to the risk."""
    network = smoothing_network()
    plan = smoothing_schedule(256, 0.01)
    assert plan[-1].samples == 256 and isclose(sum(point.alpha for point in plan), 0.01)
    verdict = smooth_certify(network, (1.5, -0.5), 0.4, budget=256, risk=0.01, seed=7,
                             schedule=plan)
    assert verdict.status == Status.CERTIFIED and verdict.label == 0
    assert verdict.radius > 0 and verdict.samples <= 256
    return [verdict.status, verdict.label, verdict.samples, verdict.radius]


def smoothing_distributed():
    """Workers return tallies in any arrival order; the merge is centralized-equivalent."""
    network = smoothing_network()
    plan = smoothing_schedule(256, 0.01)
    bounds = [point.samples for point in plan]
    reference = smooth_certify(network, (1.5, -0.5), 0.4, budget=256, risk=0.01, seed=7,
                               schedule=plan)
    aggregator = SmoothingAggregator(plan, network.classes, 0.4)
    ranges = list(zip([0] + bounds[:-1], bounds))
    reports = [(start, stop, draw_shard(network, (1.5, -0.5), 0.4, start, stop, 7,
                                        classes=network.classes)) for start, stop in ranges]
    for start, stop, counts in reversed(reports):  # deliberately out of order
        aggregator.add_counts(CountShard(start, stop, counts))
    distributed = aggregator.stop() if aggregator.verdict is not None else aggregator.finish()
    assert distributed == reference
    return [distributed.status, distributed.samples, distributed.radius]


def smoothing_ordered_shards():
    """One ordered batch split across workers; arbitrary cuts still match centrally."""
    from marginproof import draw_label
    network = smoothing_network()
    plan = smoothing_schedule(256, 0.01)
    reference = smooth_certify(network, (1.5, -0.5), 0.4, budget=256, risk=0.01, seed=7,
                               schedule=plan)
    aggregator = SmoothingAggregator(plan, network.classes, 0.4)
    cuts = (31, 97, 180)
    parts = list(zip((0,) + cuts, cuts + (256,)))
    shards = [LabelShard(start, stop, tuple(draw_label(network, (1.5, -0.5), 0.4, index, 7)
                                            for index in range(start, stop)))
              for start, stop in parts]
    for shard in reversed(shards):
        aggregator.add_labels(shard)
    merged = aggregator.stop() if aggregator.verdict is not None else aggregator.finish()
    assert merged == reference and aggregator.verdicts
    return [len(aggregator.verdicts), merged.status, merged.radius]


def smoothing_abstains():
    """Balanced evidence never crosses p_bar > 1/2; an exhausted budget stays unknown."""
    plan = smoothing_schedule(60, 0.02, first=20, growth=2.0)
    aggregator = SmoothingAggregator(plan, 2, 1.0)
    cursor = 0
    for point in plan:
        width = point.samples - cursor
        aggregator.add_labels(LabelShard(cursor, point.samples, tuple(index % 2 for index in range(width))))
        cursor = point.samples
    verdict = aggregator.finish()
    assert verdict.status == Status.UNKNOWN and verdict.label is None and verdict.radius is None
    assert verdict.samples == 60
    return [verdict.status, verdict.samples, verdict.probability_lower_bound]


WORKFLOWS = {work.__name__: work for work in (clipped_inputs, dense_enclosure, activation, residual,
    certified, concrete_witness, refinement, feature_clamp, coverage, radius,
    smoothing_centralized, smoothing_distributed, smoothing_ordered_shards, smoothing_abstains)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
