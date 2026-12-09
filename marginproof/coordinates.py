"""Coordinate change between nominal inputs and offsets from the center.

A centered-coordinate analysis uses the network ``f_c`` defined by
``f_c(delta) = f(center + delta)``.  Rewriting the graph once, instead of
shifting points at every layer, keeps the exact (rational) execution
bit-for-bit consistent with the original network.
"""
from fractions import Fraction

from .layers import Add, Dense, Relu


def shift_network(network, center):
    """Return an equivalent network whose input is an offset from ``center``.

    An identity ``Dense`` carrying the center as its bias is inserted in
    front of the original graph; every node sourcing the raw input is
    rewired to that projection.
    """
    center = tuple(map(float, center))
    if len(center) != network.input_width:
        raise ValueError('input width differs from network input')
    width = len(center)
    projection = Dense('centered_input', 'input',
                       tuple((0.0,) * i + (1.0,) + (0.0,) * (width - i - 1)
                             for i in range(width)),
                       center)

    def rewire(layer):
        if isinstance(layer, Dense) and layer.source == 'input':
            return Dense(layer.name, 'centered_input', layer.weights, layer.bias)
        if isinstance(layer, Relu) and layer.source == 'input':
            return Relu(layer.name, 'centered_input')
        if isinstance(layer, Add):
            return Add(layer.name,
                       'centered_input' if layer.left == 'input' else layer.left,
                       'centered_input' if layer.right == 'input' else layer.right)
        return layer

    nodes = (projection,) + tuple(rewire(layer) for layer in network.nodes)
    return type(network)(network.input_width, nodes, network.output)


def to_offsets(point, center):
    """Exact offset of an input point relative to the nominal center."""
    return tuple(Fraction(x) - Fraction(c) for x, c in zip(point, center))
