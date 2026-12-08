from fractions import Fraction
from .execution import execute


def exact_forward(network, point):
    def dense(layer, values):
        return tuple(Fraction(bias) + sum((Fraction(w) * x for w, x in zip(row, values)), Fraction(0))
                     for row, bias in zip(layer.weights, layer.bias))

    return execute(network, tuple(map(Fraction, point)), dense=dense,
                   relu=lambda values: tuple(max(Fraction(0), x) for x in values),
                   add=lambda a, b: tuple(x + y for x, y in zip(a, b)))[network.output]
