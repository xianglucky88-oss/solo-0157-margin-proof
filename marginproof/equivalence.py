"""Equivalence-preserving margin analysis.

Two classifiers that differ only by an equivalent change of hidden-unit
measurement units (a positive diagonal rescaling of hidden activations with
the compensating parameter changes) or by an input-dependent common score
added to every class define the same class margins

    m_k(x) = z_label(x) - z_k(x).

The ordinary :func:`margin.output_margins` helper subtracts the two
independently propagated per-class logit boxes, which is the conservative
choice for the raw score intervals but can count a shared additive score
twice and lets magnitude-dependent floating-point slack move certification
decisions when the same network is re-expressed in different units.

This module evaluates the margin *expression* through the computation graph:

* a Dense readout combines the two class rows into one affine difference
  before interval propagation, so identical class rows (for example a
  replicated common-score branch) cancel exactly;
* an ``Add`` node distributes the class difference over its operands;
* ReLU and the input boundary fall back to endpoint subtraction on the
  already propagated boxes.

The returned intervals use the same outward rounding discipline as the rest
of the package and stay conservative.  When extreme unit scales make the
floating-point propagation overflow, :func:`exact_structural_margins` provides
an arbitrary-precision fallback whose endpoints are projected outward to
finite floats.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter

from .affine import affine_bounds
from .box import Box
from .label import validate_label
from .layers import Add, Dense, Relu
from .network import Network
from .numeric import add_bound
from .propagation import propagate


@dataclass(frozen=True, slots=True)
class MarginBounds:
    """Margin endpoint tuples; entries are floats on the fast path and
    exact :class:`~fractions.Fraction` values on the overflow fallback."""

    lower: tuple
    upper: tuple


def _layer_index(network):
    return {layer.name: layer for layer in network.nodes}


def _single_pair_box(network, trace, name, label, other, cache):
    """Return the length-one interval enclosing ``value[name][label] - value[name][other]``."""
    key = (name, label, other)
    cached = cache.get(key)
    if cached is not None:
        return cached

    boxes = trace.boxes
    if name == 'input':
        source = boxes['input']
        lower = add_bound(source.lower[label], -source.upper[other], -1)
        upper = add_bound(source.upper[label], -source.lower[other], 1)
        result = Box((lower,), (upper,))
    else:
        layer = _layer_index(network)[name]
        if isinstance(layer, Dense):
            row_label = layer.weights[label]
            row_other = layer.weights[other]
            difference = tuple(a - b for a, b in zip(row_label, row_other))
            intercept = layer.bias[label] - layer.bias[other]
            result = affine_bounds((difference,), (intercept,), boxes[layer.source])
        elif isinstance(layer, Relu):
            source = boxes[name]
            lower = add_bound(source.lower[label], -source.upper[other], -1)
            upper = add_bound(source.upper[label], -source.lower[other], 1)
            result = Box((lower,), (upper,))
        elif isinstance(layer, Add):
            left = _single_pair_box(network, trace, layer.left, label, other, cache)
            right = _single_pair_box(network, trace, layer.right, label, other, cache)
            lower = add_bound(left.lower[0], right.lower[0], -1)
            upper = add_bound(left.upper[0], right.upper[0], 1)
            result = Box((lower,), (upper,))
        else:  # pragma: no cover - dimensions() rejects unknown node types
            raise ValueError('unsupported graph node')

    cache[key] = result
    return result


def structural_margins(network, inputs, label, *, trace=None):
    """Inter-class margin intervals evaluated as graph-aware difference expressions.

    The coordinate order matches :func:`margin.output_margins`: one interval
    for every class ``other != label`` in ascending class index.
    """
    validate_label(label, network.classes)
    if trace is None:
        trace = propagate(network, inputs)
    cache = {}
    lowers, uppers = [], []
    for other in range(network.classes):
        if other == label:
            continue
        pair = _single_pair_box(network, trace, network.output, label, other, cache)
        lowers.append(pair.lower[0])
        uppers.append(pair.upper[0])
    return Box(tuple(lowers), tuple(uppers))


def network_margins(network, inputs, label, *, trace=None):
    """Public alias for :func:`structural_margins`."""
    return structural_margins(network, inputs, label, trace=trace)


# ---------------------------------------------------------------------------
# Arbitrary-precision fallback for scales that overflow float propagation
# ---------------------------------------------------------------------------

def _fraction_boxes(network, inputs):
    """Exact rational interval boxes for every graph node (no rounding slack)."""
    values = {'input': (tuple(Fraction(x) for x in inputs.lower),
                        tuple(Fraction(x) for x in inputs.upper))}

    def dense(layer, source):
        lo_src, hi_src = source
        lower, upper = [], []
        for row, intercept in zip(layer.weights, layer.bias):
            lo = hi = Fraction(intercept)
            for weight, a, b in zip(row, lo_src, hi_src):
                w = Fraction(weight)
                if w < 0:
                    a, b = b, a
                lo += w * a
                hi += w * b
            lower.append(lo)
            upper.append(hi)
        return (tuple(lower), tuple(upper))

    def relu(source):
        lo, hi = source
        return (tuple(max(Fraction(0), x) for x in lo),
                tuple(max(Fraction(0), x) for x in hi))

    def add(left, right):
        return (tuple(a + b for a, b in zip(left[0], right[0])),
                tuple(a + b for a, b in zip(left[1], right[1])))

    # Execute the same ordered graph walk as execution.execute, but keep the
    # per-node interval boxes as exact rational pairs.
    for layer in network.nodes:
        if isinstance(layer, Dense):
            values[layer.name] = dense(layer, values[layer.source])
        elif isinstance(layer, Relu):
            values[layer.name] = relu(values[layer.source])
        elif isinstance(layer, Add):
            values[layer.name] = add(values[layer.left], values[layer.right])
    return values


def _exact_pair(network, boxes, name, label, other, cache):
    key = (name, label, other)
    if key in cache:
        return cache[key]
    if name == 'input':
        lo, hi = boxes['input']
        result = (lo[label] - hi[other], hi[label] - lo[other])
    else:
        layer = _layer_index(network)[name]
        if isinstance(layer, Dense):
            lo_src, hi_src = boxes[layer.source]
            difference = tuple(Fraction(w_label) - Fraction(w_other)
                               for w_label, w_other in
                               zip(layer.weights[label], layer.weights[other]))
            lo = hi = Fraction(layer.bias[label]) - Fraction(layer.bias[other])
            for coefficient, a, b in zip(difference, lo_src, hi_src):
                if coefficient < 0:
                    a, b = b, a
                lo += coefficient * a
                hi += coefficient * b
            result = (lo, hi)
        elif isinstance(layer, Relu):
            lo, hi = boxes[name]
            result = (max(Fraction(0), lo[label]) - max(Fraction(0), hi[other]),
                      max(Fraction(0), hi[label]) - max(Fraction(0), lo[other]))
        elif isinstance(layer, Add):
            la = _exact_pair(network, boxes, layer.left, label, other, cache)
            ra = _exact_pair(network, boxes, layer.right, label, other, cache)
            result = (la[0] + ra[0], la[1] + ra[1])
        else:  # pragma: no cover
            raise ValueError('unsupported graph node')
    cache[key] = result
    return result


def _outward_float(exact, direction):
    try:
        value = float(exact)
    except OverflowError:
        raise ArithmeticError('margin is not representable as a finite float')
    if not isfinite(value):
        raise ArithmeticError('margin is not representable as a finite float')
    if direction < 0 and value > exact:
        value = nextafter(value, -inf)
    elif direction > 0 and value < exact:
        value = nextafter(value, inf)
    if not isfinite(value):
        raise ArithmeticError('interval arithmetic bound is not finite')
    return value


def reportable_bound(value):
    """Convert a leaf bound for :class:`Verdict` reporting.

    Float bounds pass through unchanged.  Exact rational bounds are projected
    outward (downward for a certificate lower bound) to a finite float when
    possible; when the magnitude exceeds float range the exact rational is
    retained so the conclusion still does not depend on an overflowing view.
    """
    if isinstance(value, Fraction):
        try:
            return _outward_float(value, -1)
        except ArithmeticError:
            return value
    return value


def exact_structural_margin_values(network, inputs, label):
    """Exact rational ``(lower, upper)`` tuples of the structural margins."""
    validate_label(label, network.classes)
    boxes = _fraction_boxes(network, inputs)
    cache = {}
    lowers, uppers = [], []
    for other in range(network.classes):
        if other == label:
            continue
        lo, hi = _exact_pair(network, boxes, network.output, label, other, cache)
        lowers.append(lo)
        uppers.append(hi)
    return tuple(lowers), tuple(uppers)


def exact_structural_margins(network, inputs, label):
    """Conservative float margin Box computed via exact rational propagation.

    Used by callers that want ordinary float intervals.  The rational interval
    extension is exact for the stored parameters; endpoints are then projected
    outward so the returned floats still enclose the margins.  Endpoints that
    exceed the finite float range raise :class:`ArithmeticError`; use
    :func:`exact_structural_margin_values` to keep the exact rationals.
    """
    lowers, uppers = exact_structural_margin_values(network, inputs, label)
    return Box(tuple(_outward_float(lo, -1) for lo in lowers),
               tuple(_outward_float(hi, 1) for hi in uppers))


def safe_network_margins(network, inputs, label):
    """Structural margins for certification, with an overflow-safe fallback.

    The fast path is the ordinary outward-rounded float engine and returns a
    :class:`Box`.  If extreme equivalent unit scales make float propagation
    overflow, the exact rational margins are returned in a
    :class:`MarginBounds`; the strict threshold comparison still works
    exactly against the rational required margin.
    """
    try:
        return structural_margins(network, inputs, label)
    except ArithmeticError:
        lowers, uppers = exact_structural_margin_values(network, inputs, label)
        return MarginBounds(lowers, uppers)


# ---------------------------------------------------------------------------
# Constructors for the two equivalent reparameterizations
# ---------------------------------------------------------------------------

def _positive_scales(scales, width):
    if scales is None:
        return (1.0,) * width
    values = tuple(map(float, scales))
    if len(values) != width or any(not isfinite(s) or s <= 0.0 for s in values):
        raise ValueError('unit scales must be finite positive values matching the unit width')
    return values


def rescale_units(network, scales, *, at=None):
    """Build an equivalent network with one hidden Dense layer measured in new units.

    ``scales[j]`` is the factor relating the old unit ``h_j`` to the new unit
    ``h'_j = scales[j] * h_j`` for the output coordinates of Dense node
    ``at`` (default: the first Dense node that is not the network output).

    The producing Dense row and bias are multiplied by the factors; every
    downstream Dense readout divides the corresponding source columns, so the
    classifier function is unchanged (up to floating-point evaluation order).
    Parameter-free ``Relu`` nodes transparently carry the positive rescaling
    (``ReLU(s h) = s ReLU(h)``); an ``Add`` node can only carry a rescaling
    when both operands share the same per-coordinate factors.
    """
    nodes = tuple(network.nodes)
    by_name = {layer.name: layer for layer in nodes}
    dense_names = [layer.name for layer in nodes if isinstance(layer, Dense)]
    if at is None:
        hidden = [name for name in dense_names if name != network.output]
        if not hidden:
            raise ValueError('network has no hidden Dense units to rescale')
        at = hidden[0]
    target = by_name.get(at)
    if target is None or not isinstance(target, Dense):
        raise ValueError('unit node must name a Dense layer: %s' % at)
    factors = _positive_scales(scales, len(target.bias))

    # gauge[name][j] is the factor r_j with which the rewritten network's
    # activation at node ``name`` differs from the original activation.
    # Dense output gauges are free parameter choices (default identity);
    # Relu inherits its source gauge; Add unifies its two operands.
    gauge = {'input': (1.0,) * network.input_width}
    gauge[at] = factors
    for layer in nodes:
        if layer.name in gauge:
            continue
        if isinstance(layer, Dense):
            gauge[layer.name] = (1.0,) * len(layer.bias)
        elif isinstance(layer, Relu):
            if layer.source not in gauge:
                raise ValueError('cannot resolve unit scale for ReLU node %s' % layer.name)
            gauge[layer.name] = gauge[layer.source]
        elif isinstance(layer, Add):
            left_g = gauge.get(layer.left)
            right_g = gauge.get(layer.right)
            if left_g is None or right_g is None:
                raise ValueError('cannot resolve unit scales for Add node %s' % layer.name)
            if left_g != right_g:
                raise ValueError(
                    'Add node %s combines branches with different unit scales; '
                    'rescale both branches or build the equivalent graph explicitly' % layer.name)
            gauge[layer.name] = left_g

    rewritten = []
    for layer in nodes:
        if isinstance(layer, Dense):
            out_g = gauge[layer.name]
            src_g = gauge[layer.source]
            rows = tuple(tuple(out_g[j] * w / src_g[k] for k, w in enumerate(row))
                         for j, row in enumerate(layer.weights))
            bias = tuple(out_g[j] * b for j, b in enumerate(layer.bias))
            rewritten.append(Dense(layer.name, layer.source, rows, bias))
        else:
            rewritten.append(layer)
    return Network(network.input_width, tuple(rewritten), network.output)


def add_common_score(network, scores, *, name='common_score', output='with_common_score'):
    """Return an equivalent network adding the same input-dependent score to every class.

    ``scores`` is either a single scalar slope (score = slope * sum of inputs)
    or a per-input-dimension sequence of slopes; the score is an affine
    function ``g(x) = intercept + sum slope_i x_i`` with ``intercept`` given
    separately.  Use :func:`add_common_constant` for a constant common score.
    The score node replicates the same row for every class and is combined
    with the current output through an :class:`Add`; all class margins are
    unchanged.
    """
    return _add_common(network, scores, 0.0, name=name, output=output)


def add_common_affine(network, slopes, intercept=0.0, *, name='common_score',
                      output='with_common_score'):
    """Add ``intercept + dot(slopes, x)`` identically to every output class."""
    return _add_common(network, slopes, float(intercept), name=name, output=output)


def add_common_constant(network, value, *, name='common_score', output='with_common_score'):
    """Add the same constant ``value`` to every output class."""
    return _add_common(network, (0.0,) * network.input_width, float(value),
                      name=name, output=output)


def _add_common(network, slopes, intercept, *, name, output):
    width = network.input_width
    if isinstance(slopes, (int, float)):
        slope_values = (float(slopes),) * width
    else:
        slope_values = tuple(map(float, slopes))
    if len(slope_values) != width or any(not isfinite(s) for s in slope_values):
        raise ValueError('common score slopes must match the input width and be finite')
    if not isfinite(intercept):
        raise ValueError('common score intercept must be finite')
    if name in {layer.name for layer in network.nodes} or output in {
            layer.name for layer in network.nodes} or output == network.output:
        raise ValueError('common score node names must be new and distinct')
    classes = network.classes
    common = Dense(name, 'input',
                   tuple(slope_values for _ in range(classes)),
                   tuple(intercept for _ in range(classes)))
    combined = Add(output, network.output, name)
    return Network(network.input_width, tuple(network.nodes) + (common, combined), output)


# Descriptive aliases for the two equivalent-reparameterization operations.
rescale_hidden_units = rescale_units
change_hidden_units = rescale_units
convert_units = rescale_units
add_common_scores = add_common_score
with_common_score = add_common_affine
canonical_margins = structural_margins

