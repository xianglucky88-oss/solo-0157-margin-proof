"""Tests for differentiable interval training and column-split endpoints.

Runs under the standard library runner::

    python3 -m unittest discover -s tests -v

and is also collected by pytest.  Only the standard library plus the
``marginproof`` package are used.
"""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marginproof import (  # noqa: E402
    Add, Box, ColumnEndpoint, ColumnPartition, Dense, Network, Relu,
    distributed_training, interval_training, partition_boxes, sgd_step)
from marginproof.propagation import propagate  # noqa: E402
from marginproof.training import cross_entropy, worst_case_logits  # noqa: E402


def make_mlp(width=3, classes=3, hidden=(4,), seed=7):
    rng = random.Random(seed)
    nodes = []
    prev, dim = 'input', width
    for k, size in enumerate(hidden):
        name = f'h{k}'
        weights = tuple(tuple(round(rng.uniform(-0.8, 0.8), 4) for _ in range(dim))
                        for _ in range(size))
        bias = tuple(round(rng.uniform(-0.3, 0.3), 4) for _ in range(size))
        nodes.append(Dense(name, prev, weights, bias))
        nodes.append(Relu(name + '_r', name))
        prev, dim = name + '_r', size
    weights = tuple(tuple(round(rng.uniform(-0.8, 0.8), 4) for _ in range(dim))
                    for _ in range(classes))
    bias = tuple(round(rng.uniform(-0.3, 0.3), 4) for _ in range(classes))
    nodes.append(Dense('logits', prev, weights, bias))
    return Network(width, tuple(nodes), 'logits')


def make_box(width, rng):
    lower = tuple(round(rng.uniform(-0.6, 0.2), 4) for _ in range(width))
    upper = tuple(round(lower[i] + rng.uniform(0.2, 0.9), 4) for i in range(width))
    return Box(lower, upper)


def exhaustive_max_ce(network, box, label):
    output = propagate(network, box).output
    best = -math.inf
    for mask in range(1 << len(output)):
        corner = tuple(output.upper[c] if (mask >> c) & 1 else output.lower[c]
                       for c in range(len(output)))
        best = max(best, cross_entropy(corner, label))
    return best


class WorstCornerTests(unittest.TestCase):
    def test_worst_corner_matches_exhaustive_enumeration(self):
        rng = random.Random(11)
        for trial in range(8):
            net = make_mlp(3, 3, (4,), seed=100 + trial)
            box = make_box(3, rng)
            label = rng.randrange(3)
            result = interval_training(net, [box], [label])
            expected = exhaustive_max_ce(net, box, label)
            self.assertAlmostEqual(result.loss, expected, places=12)
            corner = worst_case_logits(propagate(net, box).output, label)
            output = propagate(net, box).output
            for c in range(3):
                wanted = output.lower[c] if c == label else output.upper[c]
                self.assertEqual(corner[c], wanted)

    def test_batch_loss_is_mean(self):
        net = make_mlp(2, 2, (3,), seed=3)
        boxes = [Box((-0.2, 0.1), (0.3, 0.5)), Box((0.0, -0.4), (0.2, -0.1))]
        labels = [0, 1]
        result = interval_training(net, boxes, labels)
        individual = [interval_training(net, [b], [y]).loss for b, y in zip(boxes, labels)]
        self.assertAlmostEqual(result.loss, sum(individual) / 2, places=14)
        self.assertEqual(len(result.sample_losses), 2)


class GradientCheckTests(unittest.TestCase):
    def test_analytic_gradients_match_finite_differences(self):
        net = Network(3, (
            Dense('h', 'input',
                  ((0.6, -0.4, 0.2), (0.1, 0.7, -0.3), (-0.5, 0.2, 0.9), (0.3, -0.2, 0.5)),
                  (0.1, -0.2, 0.05, 0.15)),
            Relu('r', 'h'),
            Dense('logits', 'r',
                  ((0.5, -0.3, 0.2, -0.1), (0.2, 0.4, -0.5, 0.3), (-0.4, 0.1, 0.6, -0.2)),
                  (0.05, -0.1, 0.0))), 'logits')
        boxes = [Box((-0.2, 0.1, -0.3), (0.3, 0.5, 0.2)),
                 Box((0.0, -0.4, 0.1), (0.2, -0.1, 0.4)),
                 Box((-0.1, 0.0, -0.2), (0.4, 0.3, 0.1))]
        labels = [0, 2, 1]
        result = interval_training(net, boxes, labels)
        eps = 1e-6

        def loss_with(layer_name, weights=None, bias=None):
            layer = next(l for l in net.nodes if isinstance(l, Dense) and l.name == layer_name)
            new_layer = Dense(layer.name, layer.source,
                              layer.weights if weights is None else weights,
                              layer.bias if bias is None else bias)
            nodes = tuple(new_layer if isinstance(n, Dense) and n.name == layer_name else n
                          for n in net.nodes)
            return interval_training(Network(net.input_width, nodes, net.output), boxes, labels).loss

        worst = 0.0
        for layer in (l for l in net.nodes if isinstance(l, Dense)):
            grad = result.gradients[layer.name]
            for i, row in enumerate(layer.weights):
                for j in range(len(row)):
                    weights = [list(r) for r in layer.weights]
                    weights[i][j] += eps
                    plus = loss_with(layer.name, weights=tuple(map(tuple, weights)))
                    weights = [list(r) for r in layer.weights]
                    weights[i][j] -= eps
                    minus = loss_with(layer.name, weights=tuple(map(tuple, weights)))
                    fd = (plus - minus) / (2 * eps)
                    analytic = grad.weights[i][j]
                    worst = max(worst, abs(fd - analytic) / max(1.0, abs(fd), abs(analytic)))
                bias = list(layer.bias)
                bias[i] += eps
                plus = loss_with(layer.name, bias=tuple(bias))
                bias = list(layer.bias)
                bias[i] -= eps
                minus = loss_with(layer.name, bias=tuple(bias))
                fd = (plus - minus) / (2 * eps)
                analytic = grad.bias[i]
                worst = max(worst, abs(fd - analytic) / max(1.0, abs(fd), abs(analytic)))
        self.assertLess(worst, 1e-6)

    def test_sgd_step_reduces_loss(self):
        net = Network(2, (Dense('logits', 'input',
                                ((0.8, -0.6), (-0.4, 0.9), (0.2, 0.3)),
                                (0.1, -0.2, 0.0)),), 'logits')
        boxes = [Box((0.0, 0.0), (0.5, 0.5)), Box((-0.2, 0.1), (0.3, 0.6))]
        labels = [0, 1]
        first = interval_training(net, boxes, labels).loss
        current = net
        for _ in range(40):
            result = interval_training(current, boxes, labels)
            current = sgd_step(current, result.gradients, 0.5)
        last = interval_training(current, boxes, labels).loss
        self.assertLess(last, first * 0.8)


class DistributedEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.net = make_mlp(3, 3, (4,), seed=21)
        self.ids = ('a', 'b', 'c')
        self.boxes = [Box((-0.2, 0.1, -0.3), (0.3, 0.5, 0.2)),
                      Box((0.0, -0.4, 0.1), (0.2, -0.1, 0.4)),
                      Box((-0.1, 0.0, -0.2), (0.4, 0.3, 0.1))]
        self.labels = (0, 2, 1)
        self.label_map = dict(zip(self.ids, self.labels))
        self.central = interval_training(self.net, self.boxes, self.labels)

    def assertMatchesCentral(self, distributed):
        self.assertEqual(distributed.loss, self.central.loss)
        self.assertEqual(len(distributed.sample_losses), len(self.boxes))
        for name, grad in self.central.gradients.items():
            other = distributed.gradients[name]
            self.assertEqual(len(other.weights), len(grad.weights))
            for grow, orow in zip(grad.weights, other.weights):
                self.assertEqual(tuple(orow), tuple(grow))
            self.assertEqual(tuple(other.bias), tuple(grad.bias))
        for endpoint_grad in distributed.endpoint_gradients:
            for layer_name, slice_grad in endpoint_grad.weight_gradients.items():
                full = self.central.gradients[layer_name].weights
                for local_index, column in enumerate(endpoint_grad.columns):
                    for i, row in enumerate(slice_grad):
                        self.assertEqual(row[local_index], full[i][column])

    def test_partition_helper_two_groups(self):
        part = partition_boxes(3, self.boxes, groups=((0, 1), (2,)), ids=self.ids,
                               endpoint_names=('e0', 'e1'))
        dist = distributed_training(self.net, part, self.label_map, sample_ids=self.ids)
        self.assertMatchesCentral(dist)
        self.assertEqual({e.endpoint for e in dist.endpoint_gradients}, {'e0', 'e1'})

    def test_singleton_columns_and_cross_grouping(self):
        for groups in (((0,), (1,), (2,)), ((0, 2), (1,)), ((0, 1, 2),)):
            with self.subTest(groups=groups):
                part = partition_boxes(3, self.boxes, groups=groups, ids=self.ids)
                dist = distributed_training(self.net, part, self.label_map, sample_ids=self.ids)
                self.assertMatchesCentral(dist)

    def test_identity_alignment_with_shuffled_rows_and_columns(self):
        by_id = dict(zip(self.ids, self.boxes))
        order = ('c', 'a', 'b')
        columns = (2, 0)
        endpoint_a = ColumnEndpoint(
            'a', columns, order,
            tuple(tuple(by_id[s].lower[c] for c in columns) for s in order),
            tuple(tuple(by_id[s].upper[c] for c in columns) for s in order))
        endpoint_b = ColumnEndpoint(
            'b', (1,), self.ids,
            tuple((by_id[s].lower[1],) for s in self.ids),
            tuple((by_id[s].upper[1],) for s in self.ids))
        part = ColumnPartition(3, (endpoint_a, endpoint_b))
        # Sequence labels aligned to the explicit canonical order too.
        dist = distributed_training(self.net, part, [self.label_map[s] for s in self.ids],
                                    sample_ids=self.ids)
        self.assertMatchesCentral(dist)
        # Default order follows the first endpoint's stored identity order.
        default_dist = distributed_training(self.net, part,
                                            [self.label_map[s] for s in part.ids])
        self.assertAlmostEqual(default_dist.loss, self.central.loss, places=14)

    def test_endpoint_sequence_accepted(self):
        part = partition_boxes(3, self.boxes, groups=((0, 2), (1,)), ids=self.ids)
        dist = distributed_training(self.net, part.endpoints, self.label_map,
                                     sample_ids=self.ids)
        self.assertMatchesCentral(dist)

    def test_residual_dag(self):
        net = Network(2, (Dense('projection', 'input', ((1, 0), (0, -1)), (0, 0)),
                           Relu('gate', 'projection'),
                           Add('residual', 'input', 'gate')), 'residual')
        boxes = [Box((0, -1), (1, 1)), Box((-0.5, 0.2), (0.5, 0.9))]
        labels = [0, 1]
        central = interval_training(net, boxes, labels)
        part = partition_boxes(2, boxes, groups=((0,), (1,)), ids=('x', 'y'))
        dist = distributed_training(net, part, {'x': 0, 'y': 1})
        self.assertEqual(dist.loss, central.loss)
        for name, grad in central.gradients.items():
            self.assertEqual(dist.gradients[name].weights, grad.weights)
            self.assertEqual(dist.gradients[name].bias, grad.bias)

    def test_multiple_input_dense_branches(self):
        net = Network(2, (
            Dense('a', 'input', ((1.0, 0.0), (0.0, 1.0)), (0.0, 0.0)),
            Dense('b', 'input', ((0.5, 0.5), (-0.5, -0.5)), (0.1, 0.1)),
            Add('merge', 'a', 'b'),
            Dense('logits', 'merge', ((1.0, -1.0), (0.2, 0.8)), (0.0, 0.0)),
        ), 'logits')
        box = Box((0.0, 0.0), (1.0, 1.0))
        central = interval_training(net, [box], [0])
        ep0 = ColumnEndpoint('e0', (0,), ('s',), ((0.0,),), ((1.0,),))
        ep1 = ColumnEndpoint('e1', (1,), ('s',), ((0.0,),), ((1.0,),))
        dist = distributed_training(net, ColumnPartition(2, (ep0, ep1)), {'s': 0})
        self.assertEqual(dist.loss, central.loss)
        for name, grad in central.gradients.items():
            self.assertEqual(dist.gradients[name].weights, grad.weights)
            self.assertEqual(dist.gradients[name].bias, grad.bias)
        for endpoint_grad in dist.endpoint_gradients:
            self.assertEqual(set(endpoint_grad.weight_gradients), {'a', 'b'})
            for layer_name, slice_grad in endpoint_grad.weight_gradients.items():
                full = central.gradients[layer_name].weights
                for t, column in enumerate(endpoint_grad.columns):
                    for i, row in enumerate(slice_grad):
                        self.assertEqual(row[t], full[i][column])

    def test_network_without_input_dense(self):
        net = Network(2, (Relu('r', 'input'),
                          Dense('logits', 'r', ((1.0, -1.0), (-0.5, 0.5)), (0.1, -0.1))),
                      'logits')
        boxes = [Box((-0.5, 0.2), (0.8, 0.9)), Box((0.0, -1.0), (0.4, -0.2))]
        labels = [0, 1]
        central = interval_training(net, boxes, labels)
        part = partition_boxes(2, boxes, groups=((0,), (1,)), ids=('x', 'y'))
        dist = distributed_training(net, part, {'x': 0, 'y': 1})
        self.assertEqual(dist.loss, central.loss)
        self.assertEqual(dist.gradients['logits'].weights,
                         central.gradients['logits'].weights)
        self.assertTrue(all(not eg.weight_gradients for eg in dist.endpoint_gradients))

    def test_random_fuzz_partitions(self):
        rng = random.Random(99)
        for trial in range(12):
            width = rng.choice((2, 3, 4))
            classes = rng.choice((2, 3))
            net = make_mlp(width, classes, (rng.choice((2, 3)),), seed=500 + trial)
            count = rng.randint(1, 4)
            boxes = [make_box(width, rng) for _ in range(count)]
            labels = [rng.randrange(classes) for _ in range(count)]
            central = interval_training(net, boxes, labels)
            cols = list(range(width))
            rng.shuffle(cols)
            k = rng.randint(1, width)
            cuts = sorted(rng.sample(range(1, width), k - 1)) if k > 1 else []
            groups, start = [], 0
            for cut in cuts + [width]:
                groups.append(tuple(sorted(cols[start:cut])))
                start = cut
            ids = tuple(f's{i}' for i in range(count))
            part = partition_boxes(width, boxes, groups=groups, ids=ids)
            dist = distributed_training(net, part, dict(zip(ids, labels)), sample_ids=ids)
            self.assertEqual(dist.loss, central.loss, msg=f'trial {trial} loss')
            for name, grad in central.gradients.items():
                other = dist.gradients[name]
                self.assertEqual(other.weights, grad.weights, msg=f'trial {trial} {name}')
                self.assertEqual(other.bias, grad.bias, msg=f'trial {trial} bias {name}')


class ValidationTests(unittest.TestCase):
    def test_partition_rejects_bad_layouts(self):
        ep = ColumnEndpoint('e0', (0, 1), ('a',), ((0.0, 0.0),), ((1.0, 1.0),))
        with self.assertRaises(ValueError):
            ColumnPartition(2, (ep, ColumnEndpoint('e1', (1,), ('a',), ((0.0,),), ((1.0,),))))
        with self.assertRaises(ValueError):
            ColumnPartition(3, (ep,))
        with self.assertRaises(ValueError):
            ColumnPartition(2, (ep, ColumnEndpoint('e1', (1,), ('b',), ((0.0,),), ((1.0,),))))
        with self.assertRaises(ValueError):
            ColumnEndpoint('e', (0, 1), ('a',), ((0.0,),), ((1.0, 1.0),))
        with self.assertRaises(ValueError):
            ColumnPartition(1, (
                ColumnEndpoint('x', (0,), ('a',), ((0.0,),), ((1.0,),)),
                ColumnEndpoint('x', (0,), ('a',), ((0.0,),), ((1.0,),))))
        with self.assertRaises(KeyError):
            ColumnEndpoint('e', (0,), ('a',), ((0.0,),), ((1.0,),)).row('missing')

    def test_training_rejects_bad_batch(self):
        net = make_mlp(2, 2, (2,), seed=1)
        with self.assertRaises(ValueError):
            interval_training(net, [Box((0,), (1,))], [0])
        with self.assertRaises(ValueError):
            interval_training(net, [Box((0, 0), (1, 1))], [3])
        with self.assertRaises(ValueError):
            interval_training(net, [Box((0, 0), (1, 1))], [0, 1])

    def test_missing_identity(self):
        net = make_mlp(3, 3, (2,), seed=1)
        boxes = [Box((0, 0, 0), (1, 1, 1))]
        part = partition_boxes(3, boxes, groups=((0,), (1,), (2,)), ids=('a',))
        with self.assertRaises(KeyError):
            distributed_training(net, part, {'a': 0}, sample_ids=('ghost',))


if __name__ == '__main__':
    unittest.main(verbosity=2)
