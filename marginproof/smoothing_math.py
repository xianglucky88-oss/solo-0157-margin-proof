"""Special functions for Gaussian smoothing certificates (standard library only).

All routines are deterministic: pure floating-point arithmetic with fixed
iteration counts, so identical inputs give identical outputs on every worker.
"""
from math import exp, lgamma, log, log1p

_BISECTIONS = 48
_EPSILON = 3.0e-14
_FLOOR = 1.0e-300


def beta_continued_fraction(a, b, x):
    """Lentz continued fraction for the regularized incomplete beta series."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FLOOR:
        d = _FLOOR
    d = 1.0 / d
    h = d
    for step in range(1, 201):
        m2 = 2 * step
        numerator = step * (b - step) * x / ((qam + m2) * (a + m2))
        d = 1.0 + numerator * d
        if abs(d) < _FLOOR:
            d = _FLOOR
        c = 1.0 + numerator / c
        if abs(c) < _FLOOR:
            c = _FLOOR
        d = 1.0 / d
        h *= d * c
        numerator = -(a + step) * (qab + step) * x / ((a + m2) * (qap + m2))
        d = 1.0 + numerator * d
        if abs(d) < _FLOOR:
            d = _FLOOR
        c = 1.0 + numerator / c
        if abs(c) < _FLOOR:
            c = _FLOOR
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPSILON:
            break
    return h


def regularized_beta(a, b, x):
    """Regularized incomplete beta I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    prefix = -lgamma(a) - lgamma(b) + lgamma(a + b) + a * log(x) + b * log1p(-x)
    factor = exp(prefix)
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * beta_continued_fraction(a, b, x) / a
    return 1.0 - factor * beta_continued_fraction(b, a, 1.0 - x) / b


def beta_quantile(probability, a, b):
    """Inverse of regularized_beta via fixed-count bisection."""
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0
    lower, upper = 0.0, 1.0
    for _ in range(_BISECTIONS):
        middle = (lower + upper) * 0.5
        if regularized_beta(a, b, middle) < probability:
            lower = middle
        else:
            upper = middle
    return (lower + upper) * 0.5


# Acklam's rational inverse standard-normal CDF constants.
_ACKLAM_A = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
             138.3577518672690, -30.66479806614716, 2.506628277459239)
_ACKLAM_B = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
             66.80131188771972, -13.28068155288572)
_ACKLAM_C = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
             -2.549732539343734, 4.374664141464968, 2.938163982698783)
_ACKLAM_D = (0.007784695709041462, 0.3224671290700398, 2.445134137142996,
             3.754408661907416)
_LOWER_TAIL = 0.02425
_UPPER_TAIL = 1.0 - _LOWER_TAIL


def normal_inverse_cdf(probability):
    """Inverse standard-normal CDF Phi^{-1}(p) for 0 < p < 1."""
    if probability < _LOWER_TAIL:
        q = (-2.0 * log(probability)) ** 0.5
        numerator = (((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q
                       + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q + _ACKLAM_C[5])
        denominator = ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q
                        + _ACKLAM_D[3]) * q + 1.0)
        return numerator / denominator
    if probability <= _UPPER_TAIL:
        q = probability - 0.5
        r = q * q
        numerator = (((((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r
                       + _ACKLAM_A[3]) * r + _ACKLAM_A[4]) * r + _ACKLAM_A[5]) * q
        denominator = (((((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r + _ACKLAM_B[2]) * r
                         + _ACKLAM_B[3]) * r + _ACKLAM_B[4]) * r + 1.0)
        return numerator / denominator
    q = (-2.0 * log(1.0 - probability)) ** 0.5
    numerator = (((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q
                   + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q + _ACKLAM_C[5])
    denominator = ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q
                    + _ACKLAM_D[3]) * q + 1.0)
    return -numerator / denominator


def normal_inverse_survival(probability):
    """Inverse standard-normal survival function Phi^{-1}(1 - p)."""
    return -normal_inverse_cdf(probability)
