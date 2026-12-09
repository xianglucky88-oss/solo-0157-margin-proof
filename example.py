"""Inspect certificates and exact counterexamples on small synthetic networks."""
from itertools import product
from math import inf, isclose, nextafter
import json
import sys

from marginproof import (Add, Box, ColumnEndpoint, ColumnPartition, Dense,
                         Network, Relu, Status, certify, certify_many, classify,
                         clamped_margins, distributed_training, explain, forward,
                         interval_training, perturbation, propagate,
                         radius_search, sgd_step)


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


def column_training():
    """Column-split interval training: max-CE loss and per-endpoint gradients."""
    network = Network(3, (
        Dense('hidden', 'input',
              ((0.6, -0.4, 0.2), (0.1, 0.7, -0.3), (-0.5, 0.2, 0.9)),
              (0.1, -0.2, 0.05)),
        Relu('gate', 'hidden'),
        Dense('logits', 'gate',
              ((0.5, -0.3, 0.2), (0.2, 0.4, -0.5), (-0.4, 0.1, 0.6)),
              (0.05, -0.1, 0.0)),
    ), 'logits')
    samples = (
        Box((-0.2, 0.1, -0.3), (0.3, 0.5, 0.2)),
        Box((0.0, -0.4, 0.1), (0.2, -0.1, 0.4)),
        Box((-0.1, 0.0, -0.2), (0.4, 0.3, 0.1)),
    )
    identities = ('sample-a', 'sample-b', 'sample-c')
    labels = (0, 2, 1)
    label_by_id = dict(zip(identities, labels))

    central = interval_training(network, samples, labels)

    # Endpoint A owns canonical columns (0, 2); its rows arrive in a different
    # sample order and its local column order is reversed.  Endpoint B owns (1).
    box_by_id = dict(zip(identities, samples))
    a_order = ('sample-c', 'sample-a', 'sample-b')
    a_columns = (2, 0)
    endpoint_a = ColumnEndpoint(
        'collector-a', a_columns, a_order,
        tuple(tuple(box_by_id[s].lower[c] for c in a_columns) for s in a_order),
        tuple(tuple(box_by_id[s].upper[c] for c in a_columns) for s in a_order))
    endpoint_b = ColumnEndpoint(
        'collector-b', (1,), identities,
        tuple((box_by_id[s].lower[1],) for s in identities),
        tuple((box_by_id[s].upper[1],) for s in identities))
    partition = ColumnPartition(3, (endpoint_a, endpoint_b))

    distributed = distributed_training(network, partition, label_by_id,
                                       sample_ids=identities)

    # Loss and every assembled gradient must match centralised training exactly.
    assert distributed.loss == central.loss
    max_gradient_gap = 0.0
    for name, grad in central.gradients.items():
        other = distributed.gradients[name]
        for row_a, row_b in zip(grad.weights, other.weights):
            for x, y in zip(row_a, row_b):
                assert x == y
                max_gradient_gap = max(max_gradient_gap, abs(x - y))
        for x, y in zip(grad.bias, other.bias):
            assert x == y

    # Each endpoint's returned slice is the corresponding canonical weight columns.
    endpoint_norms = []
    for endpoint_grad in distributed.endpoint_gradients:
        for layer_name, slice_grad in endpoint_grad.weight_gradients.items():
            full = central.gradients[layer_name].weights
            for local_index, column in enumerate(endpoint_grad.columns):
                for i, row in enumerate(slice_grad):
                    assert row[local_index] == full[i][column]
            norm = sum(value * value for row in slice_grad for value in row) ** 0.5
            endpoint_norms.append((endpoint_grad.endpoint, layer_name, round(norm, 9)))

    # A central finite-difference check on one first-layer weight.
    layer = network.nodes[0]
    i, j = 0, 1
    eps = 1e-6

    def loss_at(delta):
        weights = [list(row) for row in layer.weights]
        weights[i][j] += delta
        perturbed = Network(3, (Dense(layer.name, layer.source, tuple(map(tuple, weights)), layer.bias),
                                *network.nodes[1:]), network.output)
        return interval_training(perturbed, samples, labels).loss

    finite_difference = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
    analytic = central.gradients['hidden'].weights[i][j]
    assert isclose(finite_difference, analytic, rel_tol=1e-5, abs_tol=1e-7)

    # A few SGD steps must reduce the robust batch loss.
    current = network
    losses = [central.loss]
    for _ in range(30):
        step = interval_training(current, samples, labels)
        current = sgd_step(current, step.gradients, 0.3)
        losses.append(interval_training(current, samples, labels).loss)
    assert losses[-1] < losses[0] * 0.9 and losses[5] < losses[0]

    return {
        'central_loss': central.loss,
        'distributed_loss': distributed.loss,
        'max_gradient_gap': max_gradient_gap,
        'finite_difference_gradient': finite_difference,
        'analytic_gradient': analytic,
        'endpoint_gradient_norms': endpoint_norms,
        'loss_before_training': losses[0],
        'loss_after_30_steps': losses[-1],
    }


WORKFLOWS = {work.__name__: work for work in (clipped_inputs, dense_enclosure, activation, residual,
    certified, concrete_witness, refinement, feature_clamp, coverage, radius, column_training)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
