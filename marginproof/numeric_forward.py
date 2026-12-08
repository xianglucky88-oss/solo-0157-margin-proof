from math import fsum, isfinite
from .execution import execute


def forward(network, point):
    point = tuple(map(float, point))
    if len(point) != network.input_width or not all(map(isfinite, point)):
        raise ValueError('input point dimension or value invalid')

    def dense(layer, values):
        return tuple(fsum((bias, *(w * x for w, x in zip(row, values))))
                     for row, bias in zip(layer.weights, layer.bias))

    return execute(network, point, dense=dense,
                   relu=lambda values: tuple(max(0.0, x) for x in values),
                   add=lambda a, b: tuple(x + y for x, y in zip(a, b)))[network.output]
