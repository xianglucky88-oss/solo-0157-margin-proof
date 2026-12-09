"""Maximum-cross-entropy training over the existing interval score boxes.

For every sample the interval propagation of :mod:`marginproof.propagation`
produces a score box ``[lower, upper]``.  With true label ``y`` the cross
entropy ``-log softmax(z)_y`` is monotone in each logit coordinate:

* the true-class coordinate is maximised at its *lower* bound (the derivative
  ``softmax(z)_y - 1`` is non-positive);
* every competitor coordinate is maximised at its *upper* bound (the
  derivative ``softmax(z)_c`` is non-negative).

Hence the per-sample robust loss is the cross entropy at the single worst
corner ``z_y = lower[y]`` and ``z_c = upper[c]`` for ``c != y``.  The batch
loss is the arithmetic mean over samples.

Reverse-mode differentiation through the interval bound rules gives gradients
for every ``Dense`` weight and bias.  At ReLU kinks or zero weights the
selection is non-differentiable; the kernel follows the same convention as
the bound propagation (``x > 0`` passes the derivative, sign of the weight
selects the endpoint), so callers checking gradients should evaluate at
differentiable points.
"""
from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from types import MappingProxyType
from typing import Mapping, Sequence

from .box import Box
from .label import validate_label
from .layers import Add, Dense, Relu
from .network import Network
from .propagation import propagate


@dataclass(frozen=True, slots=True)
class ParameterGradients:
    """Gradients of one ``Dense`` layer, in the same nested-tuple layout."""

    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]

    def __getitem__(self, index):
        if index == 0:
            return self.weights
        if index == 1:
            return self.bias
        raise IndexError('ParameterGradients only exposes weights (0) and bias (1)')

    def __iter__(self):
        yield self.weights
        yield self.bias


@dataclass(frozen=True, slots=True)
class IntervalTrainingResult:
    """Batch loss, parameter gradients and the per-sample worst corners."""

    loss: float
    gradients: Mapping[str, ParameterGradients]
    sample_losses: tuple[float, ...]
    worst_logits: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]

    def __iter__(self):
        # Convenience: ``loss, gradients = result``.
        yield self.loss
        yield self.gradients


def cross_entropy(logits, label):
    """Stable cross entropy ``logsumexp(logits) - logits[label]``."""
    values = tuple(map(float, logits))
    validate_label(label, len(values))
    if not values or not all(map(isfinite, values)):
        raise ValueError('logits must be finite and nonempty')
    peak = max(values)
    total = fsum(exp(value - peak) for value in values)
    return peak + log(total) - values[label]


def worst_case_logits(output, label):
    """Return the score-box corner maximising cross entropy for ``label``."""
    validate_label(label, len(output))
    lower, upper = output.lower, output.upper
    return tuple(lower[c] if c == label else upper[c] for c in range(len(lower)))


def max_cross_entropy(output, label):
    """Maximum cross entropy allowed by an interval score box."""
    corner = worst_case_logits(output, label)
    return cross_entropy(corner, label)


def softmax_probabilities(logits):
    values = tuple(map(float, logits))
    peak = max(values)
    exponentials = tuple(exp(value - peak) for value in values)
    total = fsum(exponentials)
    return tuple(value / total for value in exponentials)


def _output_endpoint_gradients(output, label):
    """Gradient of the worst-case loss w.r.t. the score box endpoints.

    Returns ``(grad_lower, grad_upper)``.  Only the true-class lower bound and
    the competitor upper bounds participate in the worst corner.
    """
    corner = worst_case_logits(output, label)
    probabilities = softmax_probabilities(corner)
    width = len(corner)
    grad_lower = [0.0] * width
    grad_upper = [0.0] * width
    for c, probability in enumerate(probabilities):
        gradient = probability - (1.0 if c == label else 0.0)
        if c == label:
            grad_lower[c] = gradient
        else:
            grad_upper[c] = gradient
    return tuple(grad_lower), tuple(grad_upper)


def _zero_pair(width):
    return [0.0] * width, [0.0] * width


def backward_interval(network, values, grad_lower, grad_upper, *, stop_names=()):
    """Reverse-mode differentiation through interval bound execution.

    ``values`` maps every node name (including ``'input'``) to the ``Box``
    produced by interval propagation.  ``grad_lower``/``grad_upper`` are the
    upstream gradients at ``network.output`` for one sample.

    ``stop_names`` lists nodes whose upstream message should be captured but
    whose parameters must not be differentiated and whose source must not be
    propagated into (used by the column-split protocol at the front Dense).

    Returns ``(weight_grads, bias_grads, upstream)`` where the gradient maps
    hold per-sample, unnormalised contributions and ``upstream[name]`` is the
    ``(grad_lower, grad_upper)`` pair reaching each node.
    """
    stop = frozenset(stop_names)
    upstream = {name: _zero_pair(len(box.lower)) for name, box in values.items()}
    upstream[network.output] = (list(grad_lower), list(grad_upper))

    weight_grads = {
        layer.name: [[0.0 for _ in row] for row in layer.weights]
        for layer in network.nodes if isinstance(layer, Dense)
    }
    bias_grads = {layer.name: [0.0 for _ in layer.bias]
                  for layer in network.nodes if isinstance(layer, Dense)}

    for layer in reversed(network.nodes):
        name = layer.name
        grad_lo, grad_hi = upstream[name]
        if name in stop:
            continue

        if isinstance(layer, Relu):
            source_lo, source_hi = upstream[layer.source]
            source_box = values[layer.source]
            for i in range(len(grad_lo)):
                if source_box.lower[i] > 0.0:
                    source_lo[i] += grad_lo[i]
                if source_box.upper[i] > 0.0:
                    source_hi[i] += grad_hi[i]
            continue

        if isinstance(layer, Add):
            for source in (layer.left, layer.right):
                source_lo, source_hi = upstream[source]
                for i in range(len(grad_lo)):
                    source_lo[i] += grad_lo[i]
                    source_hi[i] += grad_hi[i]
            continue

        # Dense: the lower/upper affine bounds select one input endpoint per
        # weight entry according to the weight sign.
        source_box = values[layer.source]
        input_lower = source_box.lower
        input_upper = source_box.upper
        layer_weight_grads = weight_grads[name]
        layer_bias_grads = bias_grads[name]
        source_lo, source_hi = upstream[layer.source]

        for i, row in enumerate(layer.weights):
            layer_bias_grads[i] += grad_lo[i] + grad_hi[i]
            weight_row_grads = layer_weight_grads[i]
            for j, weight in enumerate(row):
                if weight >= 0.0:
                    selected_lower = input_lower[j]
                    selected_upper = input_upper[j]
                else:
                    selected_lower = input_upper[j]
                    selected_upper = input_lower[j]
                weight_row_grads[j] += grad_lo[i] * selected_lower + grad_hi[i] * selected_upper

            for j, weight in enumerate(row):
                if weight >= 0.0:
                    source_lo[j] += grad_lo[i] * weight
                    source_hi[j] += grad_hi[i] * weight
                else:
                    source_lo[j] += grad_hi[i] * weight
                    source_hi[j] += grad_lo[i] * weight

    return weight_grads, bias_grads, upstream


def _validate_batch(network, boxes, labels):
    if not isinstance(boxes, Sequence) or isinstance(boxes, (str, bytes)) or not boxes:
        raise ValueError('a nonempty sequence of input Boxes is required')
    boxes = tuple(boxes)
    labels = tuple(labels)
    if len(labels) != len(boxes):
        raise ValueError('boxes and labels must contain the same number of samples')
    for index, box in enumerate(boxes):
        if not isinstance(box, Box):
            raise ValueError(f'sample {index} is not a Box')
        if len(box) != network.input_width:
            raise ValueError(f'sample {index} box width differs from network input')
        validate_label(labels[index], network.classes)
    return boxes, labels


def interval_training(network: Network, boxes: Sequence[Box], labels: Sequence[int]) -> IntervalTrainingResult:
    """Compute the mean worst-case cross-entropy loss and full gradients.

    This is the centralised reference: every feature interval is present in
    ``boxes`` and every parameter of ``network`` receives a gradient.
    """
    boxes, labels = _validate_batch(network, boxes, labels)
    batch_size = len(boxes)

    accumulated_weights = {
        layer.name: [[0.0 for _ in row] for row in layer.weights]
        for layer in network.nodes if isinstance(layer, Dense)
    }
    accumulated_bias = {
        layer.name: [0.0 for _ in layer.bias]
        for layer in network.nodes if isinstance(layer, Dense)
    }
    sample_losses = []
    worst_logits = []

    for box, label in zip(boxes, labels):
        trace = propagate(network, box)
        output = trace.output
        corner = worst_case_logits(output, label)
        loss = cross_entropy(corner, label)
        sample_losses.append(loss)
        worst_logits.append(corner)

        grad_lower, grad_upper = _output_endpoint_gradients(output, label)
        weight_grads, bias_grads, _ = backward_interval(
            network, trace.boxes, grad_lower, grad_upper)

        for name, grad_rows in weight_grads.items():
            target = accumulated_weights[name]
            for i, row in enumerate(grad_rows):
                for j, value in enumerate(row):
                    target[i][j] += value
        for name, grad_vector in bias_grads.items():
            target = accumulated_bias[name]
            for i, value in enumerate(grad_vector):
                target[i] += value

    inverse = 1.0 / batch_size
    gradients = {}
    for layer in network.nodes:
        if not isinstance(layer, Dense):
            continue
        weights = tuple(tuple(value * inverse for value in row)
                        for row in accumulated_weights[layer.name])
        bias = tuple(value * inverse for value in accumulated_bias[layer.name])
        gradients[layer.name] = ParameterGradients(weights, bias)

    loss = fsum(sample_losses) * inverse
    return IntervalTrainingResult(
        loss=loss,
        gradients=MappingProxyType(gradients),
        sample_losses=tuple(sample_losses),
        worst_logits=tuple(worst_logits),
        labels=tuple(labels),
    )


def interval_loss(network: Network, boxes: Sequence[Box], labels: Sequence[int]) -> float:
    """Mean maximum cross entropy over the batch's score interval boxes."""
    return interval_training(network, boxes, labels).loss


def interval_gradients(network: Network, boxes: Sequence[Box], labels: Sequence[int]):
    """Return the :class:`ParameterGradients` mapping for the batch loss."""
    return interval_training(network, boxes, labels).gradients


def sgd_step(network: Network, gradients: Mapping[str, ParameterGradients],
             learning_rate: float) -> Network:
    """Return a new network after one vanilla SGD update using ``gradients``."""
    if not isfinite(learning_rate) or learning_rate < 0:
        raise ValueError('learning rate must be finite and nonnegative')
    updated = []
    for layer in network.nodes:
        if isinstance(layer, Dense) and layer.name in gradients:
            grad = gradients[layer.name]
            weights = tuple(
                tuple(weight - learning_rate * gradient
                      for weight, gradient in zip(row, grad.weights[i]))
                for i, row in enumerate(layer.weights)
            )
            bias = tuple(value - learning_rate * gradient
                         for value, gradient in zip(layer.bias, grad.bias))
            updated.append(Dense(layer.name, layer.source, weights, bias))
        else:
            updated.append(layer)
    return Network(network.input_width, tuple(updated), network.output)


def train_interval(network: Network, boxes: Sequence[Box], labels: Sequence[int],
                   *, steps: int = 20, learning_rate: float = 0.05):
    """Run repeated interval-training SGD steps; return ``(network, losses)``."""
    if type(steps) is not int or steps < 0:
        raise ValueError('steps must be a nonnegative integer')
    history = []
    current = network
    for _ in range(steps):
        result = interval_training(current, boxes, labels)
        history.append(result.loss)
        current = sgd_step(current, result.gradients, learning_rate)
    return current, tuple(history)


# Short aliases for the same public operations.
interval_cross_entropy = max_cross_entropy
max_cross_entropy_loss = max_cross_entropy
worst_case_interval_loss = max_cross_entropy
compute_interval_gradients = interval_gradients
interval_loss_and_gradients = interval_training
loss_and_gradients = interval_training
compute_loss_and_gradients = interval_training
training_step = sgd_step
IntervalLossResult = IntervalTrainingResult


class IntervalTrainer:
    """Small stateful SGD trainer driving :func:`interval_training`."""

    def __init__(self, network: Network, learning_rate: float = 0.05):
        if not isfinite(learning_rate) or learning_rate < 0:
            raise ValueError('learning rate must be finite and nonnegative')
        self.network = network
        self.learning_rate = learning_rate
        self.history: list[float] = []

    def evaluate(self, boxes: Sequence[Box], labels: Sequence[int]) -> IntervalTrainingResult:
        return interval_training(self.network, boxes, labels)

    def loss(self, boxes: Sequence[Box], labels: Sequence[int]) -> float:
        return interval_loss(self.network, boxes, labels)

    def gradients(self, boxes: Sequence[Box], labels: Sequence[int]):
        return interval_gradients(self.network, boxes, labels)

    def step(self, boxes: Sequence[Box], labels: Sequence[int]) -> IntervalTrainingResult:
        result = interval_training(self.network, boxes, labels)
        self.history.append(result.loss)
        self.network = sgd_step(self.network, result.gradients, self.learning_rate)
        return result

    def fit(self, boxes: Sequence[Box], labels: Sequence[int], *, steps: int = 20):
        if type(steps) is not int or steps < 0:
            raise ValueError('steps must be a nonnegative integer')
        for _ in range(steps):
            self.step(boxes, labels)
        return self.network, tuple(self.history)


IntervalGradientTrainer = IntervalTrainer
