from math import isfinite, nextafter, inf


def directed(value, direction):
    if not isfinite(value):
        raise ArithmeticError('interval arithmetic overflowed')
    bound = nextafter(value, inf if direction > 0 else -inf)
    if not isfinite(bound):
        raise ArithmeticError('interval arithmetic bound is not finite')
    return bound


def add_bound(left, right, direction):
    return left if right == 0 else right if left == 0 else directed(left + right, direction)


def mul_bound(left, right, direction):
    return 0.0 if not left or not right else directed(left * right, direction)
