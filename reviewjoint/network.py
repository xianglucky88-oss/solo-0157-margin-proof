"""Small dense ReLU classification network with exact reverse-mode gradients.

The parameter convention mirrors the workspace ``marginproof`` package:
``weights[out][in]`` nested tuples/lists and a per-output ``bias`` vector.
Hidden layers are Dense + ReLU; the final layer produces raw class logits
(softmax is applied by the objective).  Everything here is plain Python so the
whole training deliverable stays standard-library only.
"""

import random
from dataclasses import dataclass, field
from math import exp, log


@dataclass
class Layer:
    weights: list
    bias: list


@dataclass
class MLP:
    sizes: tuple
    layers: list = field(default_factory=list)

    def __post_init__(self):
        sizes = tuple(int(s) for s in self.sizes)
        if len(sizes) < 2 or any(s < 1 for s in sizes):
            raise ValueError('MLP sizes must be [input, hidden..., classes] with positive widths')
        if self.layers:
            if len(self.layers) != len(sizes) - 1:
                raise ValueError('one Layer is required per adjacent size pair')
            for li, layer in enumerate(self.layers):
                expected_out = sizes[li + 1]
                expected_in = sizes[li]
                if len(layer.weights) != expected_out or len(layer.bias) != expected_out:
                    raise ValueError(f'layer {li} output shape mismatch')
                if any(len(row) != expected_in for row in layer.weights):
                    raise ValueError(f'layer {li} input shape mismatch')
        else:
            self.layers = [
                Layer(weights=[[0.0] * sizes[li] for _ in range(sizes[li + 1])],
                      bias=[0.0] * sizes[li + 1])
                for li in range(len(sizes) - 1)
            ]


def init_mlp(sizes, seed=0, scale=None):
    """Deterministic Xavier/He-ish initialisation."""
    rng = random.Random(seed)
    sizes = tuple(sizes)
    layers = []
    for li in range(len(sizes) - 1):
        fan_in, fan_out = sizes[li], sizes[li + 1]
        if scale is None:
            std = (2.0 / fan_in) ** 0.5  # He normal scale for ReLU
        else:
            std = float(scale)
        weights = [[rng.gauss(0.0, std) for _ in range(fan_in)]
                   for _ in range(fan_out)]
        bias = [rng.gauss(0.0, std * 0.1) for _ in range(fan_out)]
        layers.append(Layer(weights=weights, bias=bias))
    return MLP(sizes=sizes, layers=layers)


def mlp_logits(mlp, x):
    """Forward a single feature row, returning the logit vector."""
    h = [float(v) for v in x]
    last = len(mlp.layers) - 1
    for li, layer in enumerate(mlp.layers):
        out = [layer.bias[o] + sum(layer.weights[o][i] * h[i]
                                  for i in range(len(h)))
               for o in range(len(layer.bias))]
        if li < last:
            h = [max(0.0, v) for v in out]
        else:
            h = out
    return h


def softmax_rows(logits_rows):
    """Numerically stable softmax for a batch of logit rows."""
    result = []
    for z in logits_rows:
        m = max(z)
        exps = [exp_safe(v - m) for v in z]
        total = sum(exps)
        result.append([e / total for e in exps])
    return result


def exp_safe(v):
    # v <= 0 after the max shift; clamp only the absurdly negative tail.
    if v < -700.0:
        return 0.0
    return exp(v)


def log_softmax_rows(logits_rows):
    result = []
    for z in logits_rows:
        m = max(z)
        denom = log(sum(exp(v - m) for v in z)) + m
        result.append([v - denom for v in z])
    return result


def mlp_forward_batch(mlp, x_rows):
    """Batched forward with the cache needed by :func:`mlp_backward`.

    Returns ``(logits_rows, cache)``.  ``cache['layers'][li]`` holds the input
    activation ``h_in``, the pre-activation ``pre`` and the ReLU mask (``None``
    for the final layer).
    """
    n = len(x_rows)
    h = [[float(v) for v in row] for row in x_rows]
    layer_cache = []
    last = len(mlp.layers) - 1
    for li, layer in enumerate(mlp.layers):
        h_in = [row[:] for row in h]
        pre = []
        for s in range(n):
            row = h_in[s]
            pre.append([
                layer.bias[o] + sum(layer.weights[o][i] * row[i]
                                    for i in range(len(row)))
                for o in range(len(layer.bias))
            ])
        if li < last:
            mask = [[1.0 if v > 0.0 else 0.0 for v in row] for row in pre]
            h = [[max(0.0, v) for v in row] for row in pre]
        else:
            mask = None
            h = pre
        layer_cache.append({'h_in': h_in, 'pre': pre, 'mask': mask})
    return h, {'layers': layer_cache}


def zero_layer_grads(mlp):
    """Fresh gradient tree with the same nested shape as the parameters.

    Returns one ``[d_weights (out x in), d_bias (out,)]`` pair per layer.
    """
    return [
        [
            [
                [0.0 for _ in range(len(layer.weights[0]))]
                for _ in range(len(layer.weights))
            ],
            [0.0] * len(layer.bias),
        ]
        for layer in mlp.layers
    ]


def mlp_backward(grads, mlp, cache, d_logits_rows):
    """Accumulate ``dL/dlogits`` rows into ``grads`` (in place).

    ``grads[li]`` is ``[d_weights (out x in), d_bias (out,)]``; gradients from
    several batches are accumulated by calling this repeatedly.
    """
    n = len(d_logits_rows)
    d_pre = [list(map(float, row)) for row in d_logits_rows]
    for li in range(len(mlp.layers) - 1, -1, -1):
        layer = mlp.layers[li]
        lc = cache['layers'][li]
        d_w = grads[li][0]
        d_b = grads[li][1]
        h_in = lc['h_in']
        fan_in = len(layer.weights[0])
        fan_out = len(layer.bias)
        for s in range(n):
            dy = d_pre[s]
            hi = h_in[s]
            for o in range(fan_out):
                dyo = dy[o]
                d_b[o] += dyo
                dw_row = d_w[o]
                for i in range(fan_in):
                    dw_row[i] += dyo * hi[i]
        if li > 0:
            d_h_in = [[0.0] * fan_in for _ in range(n)]
            weights = layer.weights
            for s in range(n):
                dy = d_pre[s]
                dh = d_h_in[s]
                for o in range(fan_out):
                    dyo = dy[o]
                    w_row = weights[o]
                    for i in range(fan_in):
                        dh[i] += w_row[i] * dyo
            mask = cache['layers'][li - 1]['mask']
            d_pre = [
                [d_h_in[s][o] * mask[s][o] for o in range(fan_in)]
                for s in range(n)
            ]


def mlp_vector(mlp):
    """Flatten all parameters in a fixed order (weights row-major then bias)."""
    vector = []
    for layer in mlp.layers:
        for row in layer.weights:
            vector.extend(row)
        vector.extend(layer.bias)
    return vector


def mlp_assign_vector(mlp, vector):
    """Write a flattened vector back into the network parameters."""
    idx = 0
    for layer in mlp.layers:
        for row in layer.weights:
            for i in range(len(row)):
                row[i] = float(vector[idx])
                idx += 1
        for o in range(len(layer.bias)):
            layer.bias[o] = float(vector[idx])
            idx += 1
    if idx != len(vector):
        raise ValueError('vector length does not match network parameters')


def flatten_gradients(grads):
    """Flatten a gradient tree in the same order as :func:`mlp_vector`."""
    vector = []
    for d_w, d_b in grads:
        for row in d_w:
            vector.extend(row)
        vector.extend(d_b)
    return vector


def mlp_predict(mlp, x):
    logits = mlp_logits(mlp, x)
    return max(range(len(logits)), key=lambda k: logits[k])


def mlp_accuracy(mlp, x_rows, y_rows):
    if not x_rows:
        return 0.0
    correct = sum(1 for x, y in zip(x_rows, y_rows) if mlp_predict(mlp, x) == y)
    return correct / len(x_rows)
