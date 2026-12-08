from math import isfinite


def finite_vector(values):
    values = tuple(map(float, values))
    if not values or not all(map(isfinite, values)):
        raise ValueError('a finite nonempty parameter vector is required')
    return values


def dense_parameters(weights, bias):
    rows = tuple(finite_vector(row) for row in weights)
    bias = finite_vector(bias)
    if len(rows) != len(bias) or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('dense weight and bias dimensions do not match')
    return rows, bias
