"""Adapter that runs the joint objective against the existing
``marginproof.Network`` (Dense / ReLU / Add DAG).

The core package is standalone; ``marginproof`` is imported lazily so the
training library can be used without the certification package.  Gradients are
computed by a small reverse pass over the same node graph and are returned per
Dense layer, aligned with its ``weights`` / ``bias``.
"""

from dataclasses import dataclass, replace
from math import sqrt

from .objective import objective_from_logits
from .prior import coerce_prior


@dataclass
class MarginLossResult:
    loss: float
    gradients: dict          # Dense node name -> (d_weights[out][in], d_bias[out])
    loss_review: float
    loss_gold: float
    mode: str
    reduction: str


def _margin_classes():
    from marginproof.layers import Add, Dense, Relu
    return Dense, Relu, Add


def _topo_order(network):
    Dense, Relu, Add = _margin_classes()
    nodes = {n.name: n for n in network.nodes}
    order = []
    visited = set()
    active = set()

    def visit(name):
        if name in visited:
            return
        if name in active:
            raise ValueError(f'cycle detected at node {name!r}')
        active.add(name)
        node = nodes.get(name)
        if node is None:
            # The implicit input tensor is not a executable graph node.
            active.discard(name)
            visited.add(name)
            return
        if isinstance(node, (Dense, Relu)):
            visit(node.source)
        elif isinstance(node, Add):
            visit(node.left)
            visit(node.right)
        active.discard(name)
        visited.add(name)
        order.append(name)

    for node in network.nodes:
        visit(node.name)
    return order


def graph_forward(network, x_rows):
    """Differentiable-forward the marginproof graph; returns logits + cache."""
    Dense, Relu, Add = _margin_classes()
    nodes = {n.name: n for n in network.nodes}
    order = _topo_order(network)
    acts = {'input': [[float(v) for v in row] for row in x_rows]}
    cache = {}
    for name in order:
        node = nodes[name]
        if isinstance(node, Dense):
            h = acts[node.source]
            w = node.weights
            b = node.bias
            pre = [
                [b[o] + sum(w[o][i] * row[i] for i in range(len(row)))
                 for o in range(len(b))]
                for row in h
            ]
            acts[name] = pre
            cache[name] = {'kind': 'dense', 'source': node.source,
                           'h_in': h, 'pre': pre, 'width': len(b)}
        elif isinstance(node, Relu):
            src = acts[node.source]
            pre = [[float(v) for v in row] for row in src]
            mask = [[1.0 if v > 0.0 else 0.0 for v in row] for row in pre]
            acts[name] = [[max(0.0, v) for v in row] for row in pre]
            cache[name] = {'kind': 'relu', 'source': node.source,
                           'mask': mask, 'width': len(pre[0])}
        elif isinstance(node, Add):
            left = acts[node.left]
            right = acts[node.right]
            if len(left) != len(right) or any(
                    len(a) != len(b) for a, b in zip(left, right)):
                raise ValueError(f'Add node {name!r} has mismatched shapes')
            out = [[left[s][o] + right[s][o] for o in range(len(left[s]))]
                   for s in range(len(left))]
            acts[name] = out
            cache[name] = {'kind': 'add', 'left': node.left,
                           'right': node.right, 'width': len(out[0])}
        else:  # pragma: no cover - guarded by marginproof itself
            raise ValueError(f'unsupported layer node {name!r}')
    return acts[network.output], cache, order


def _zero_graph_grads(network):
    Dense, _Relu, _Add = _margin_classes()
    grads = {}
    for node in network.nodes:
        if isinstance(node, Dense):
            grads[node.name] = (
                [[0.0] * len(node.weights[0]) for _ in node.weights],
                [0.0] * len(node.bias),
            )
    return grads


def graph_backward(network, cache, order, d_out, grads):
    """Accumulate ``dL/d output`` rows into the per-Dense gradient tree."""
    Dense, Relu, Add = _margin_classes()
    n = len(d_out)
    dact = {'input': [[0.0] * network.input_width for _ in range(n)]}
    for name, info in cache.items():
        dact[name] = [[0.0] * info['width'] for _ in range(n)]
    dact[network.output] = [list(map(float, row)) for row in d_out]

    nodes = {node.name: node for node in network.nodes}
    for name in reversed(order):
        info = cache[name]
        node = nodes[name]
        dy = dact[name]
        if isinstance(node, Dense):
            d_w, d_b = grads[name]
            h_in = info['h_in']
            w = node.weights
            fan_in = len(node.weights[0])
            fan_out = len(node.bias)
            for s in range(n):
                for o in range(fan_out):
                    dyo = dy[s][o]
                    d_b[o] += dyo
                    dw_row = d_w[o]
                    hi = h_in[s]
                    w_row = w[o]
                    for i in range(fan_in):
                        dw_row[i] += dyo * hi[i]
                        dact[info['source']][s][i] += w_row[i] * dyo
        elif isinstance(node, Relu):
            mask = info['mask']
            src = info['source']
            for s in range(n):
                for o in range(info['width']):
                    dact[src][s][o] += dy[s][o] * mask[s][o]
        elif isinstance(node, Add):
            for s in range(n):
                for o in range(info['width']):
                    dact[info['left']][s][o] += dy[s][o]
                    dact[info['right']][s][o] += dy[s][o]


def marginproof_joint_loss_and_gradients(network, data, prior,
                                         mode='mixture', reduction='sum'):
    """Loss and parameter gradients for a fixed ``marginproof.Network``."""
    if network.classes != data.k:
        raise ValueError(
            f'network classes={network.classes} but data classes={data.k}')
    resolved = coerce_prior(prior, data)

    rev_logits, rev_cache, order = graph_forward(network, data.review_x)
    if data.n_gold:
        gold_logits, gold_cache, _ = graph_forward(network, data.gold_x)
    else:
        gold_logits, gold_cache = [], None

    out = objective_from_logits(
        data, rev_logits, gold_logits, resolved, mode)
    loss = out.loss_review + out.loss_gold

    grads = _zero_graph_grads(network)
    if out.d_review:
        graph_backward(network, rev_cache, order, out.d_review, grads)
    if out.d_gold:
        graph_backward(network, gold_cache, order, out.d_gold, grads)

    if reduction == 'mean':
        factor = 1.0 / data.n_records
        loss *= factor
        for d_w, d_b in grads.values():
            for row in d_w:
                for i in range(len(row)):
                    row[i] *= factor
            for i in range(len(d_b)):
                d_b[i] *= factor

    return MarginLossResult(
        loss=loss, gradients=grads,
        loss_review=out.loss_review if reduction == 'sum'
        else out.loss_review / data.n_records,
        loss_gold=out.loss_gold if reduction == 'sum'
        else out.loss_gold / data.n_records,
        mode=mode, reduction=reduction)


def margin_network_vector(network):
    """Flatten all Dense parameters in node order (weights then bias)."""
    Dense, _R, _A = _margin_classes()
    vector = []
    for node in network.nodes:
        if isinstance(node, Dense):
            for row in node.weights:
                vector.extend(row)
            vector.extend(node.bias)
    return vector


def margin_network_with_vector(network, vector):
    """Return a new Network whose Dense parameters come from ``vector``."""
    Dense, _R, _A = _margin_classes()
    idx = 0
    new_nodes = []
    for node in network.nodes:
        if isinstance(node, Dense):
            weights = tuple(
                tuple(float(vector[idx + o * len(node.weights[0]) + i])
                      for i in range(len(node.weights[0])))
                for o in range(len(node.weights)))
            idx += len(node.weights) * len(node.weights[0])
            bias = tuple(float(vector[idx + o]) for o in range(len(node.bias)))
            idx += len(node.bias)
            new_nodes.append(replace(node, weights=weights, bias=bias))
        else:
            new_nodes.append(node)
    if idx != len(vector):
        raise ValueError('vector length does not match network parameters')
    return replace(network, nodes=tuple(new_nodes))


def margin_apply_sgd(network, gradients, lr):
    """Return a new network after one SGD step using the gradient tree."""
    Dense, _R, _A = _margin_classes()
    new_nodes = []
    for node in network.nodes:
        if isinstance(node, Dense) and node.name in gradients:
            d_w, d_b = gradients[node.name]
            weights = tuple(
                tuple(node.weights[o][i] - lr * d_w[o][i]
                      for i in range(len(node.weights[0])))
                for o in range(len(node.weights)))
            bias = tuple(node.bias[o] - lr * d_b[o]
                         for o in range(len(node.bias)))
            new_nodes.append(replace(node, weights=weights, bias=bias))
        else:
            new_nodes.append(node)
    return replace(network, nodes=tuple(new_nodes))


def _margin_adam_step(network, gradients, state, lr, t,
                     b1=0.9, b2=0.999, eps=1e-8):
    """One Adam update rebuilding the frozen marginproof network."""
    Dense, _R, _A = _margin_classes()
    bc1 = 1.0 - b1 ** t
    bc2 = 1.0 - b2 ** t
    new_nodes = []
    for node in network.nodes:
        if isinstance(node, Dense) and node.name in gradients:
            d_w, d_b = gradients[node.name]
            if node.name not in state:
                state[node.name] = (
                    [[0.0] * len(row) for row in d_w],
                    [[0.0] * len(row) for row in d_w],
                    [0.0] * len(d_b), [0.0] * len(d_b),
                )
            m_w, v_w, m_b, v_b = state[node.name]
            new_w = []
            for o, row in enumerate(node.weights):
                new_row = []
                for i, value in enumerate(row):
                    g = d_w[o][i]
                    m_w[o][i] = b1 * m_w[o][i] + (1 - b1) * g
                    v_w[o][i] = b2 * v_w[o][i] + (1 - b2) * g * g
                    m_hat = m_w[o][i] / bc1
                    v_hat = v_w[o][i] / bc2
                    new_row.append(value - lr * m_hat / (sqrt(v_hat) + eps))
                new_w.append(tuple(new_row))
            new_b = []
            for o, value in enumerate(node.bias):
                g = d_b[o]
                m_b[o] = b1 * m_b[o] + (1 - b1) * g
                v_b[o] = b2 * v_b[o] + (1 - b2) * g * g
                m_hat = m_b[o] / bc1
                v_hat = v_b[o] / bc2
                new_b.append(value - lr * m_hat / (sqrt(v_hat) + eps))
            new_nodes.append(replace(node, weights=tuple(new_w), bias=tuple(new_b)))
        else:
            new_nodes.append(node)
    return replace(network, nodes=tuple(new_nodes))


def margin_train(network, data, prior, steps=200, lr=0.02,
                 mode='mixture', reduction='mean', log_every=0,
                 optimizer='adam'):
    """Full-batch training loop for an existing marginproof network.

    ``optimizer='adam'`` (default) updates the frozen network via rebuilt
    Dense nodes; ``optimizer='sgd'`` uses :func:`margin_apply_sgd`.
    """
    losses = []
    adam_state = {}
    for step in range(steps):
        result = marginproof_joint_loss_and_gradients(
            network, data, prior, mode=mode, reduction=reduction)
        if optimizer == 'adam':
            network = _margin_adam_step(
                network, result.gradients, adam_state, lr, step + 1)
        elif optimizer == 'sgd':
            network = margin_apply_sgd(network, result.gradients, lr)
        else:
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        losses.append(result.loss)
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f'[margin epoch {step:4d}] loss={result.loss:.6f}')
    return network, losses
