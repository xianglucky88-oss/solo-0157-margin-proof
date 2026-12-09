"""Dirichlet prior and the integral of a categorical annotation probability.

Model fragment
--------------
For reviewer ``r`` and true class ``k`` the reviewer's annotation law is the
categorical vector ``q_{r,k} = P(Z = j | Y = k, R = r)`` over observed labels
``j``.  A *specified* Dirichlet prior is placed on that vector::

    q_{r,k} ~ Dirichlet(alpha_{r,k}),   alpha_{r,k, j} > 0.

Integrating the annotation probability (or, for a pooled batch of annotations
sharing the same ``q``, the multinomial likelihood) against this prior gives the
closed-form Dirichlet-multinomial evidence::

    integral Dir(q; alpha) * prod_j q_j^{c_j} dq
        = B(alpha + c) / B(alpha)
        = exp( dm_logevidence(c, alpha) )

where ``B(a) = prod_j Gamma(a_j) / Gamma(sum_j a_j)`` and ``c`` are the
(possibly soft, non-integer) annotation counts.

Only the Python standard library is used.
"""

from math import lgamma, log


def log_beta(alpha):
    """Log of the multivariate Beta function ``B(alpha)``."""
    total = sum(alpha)
    return sum(lgamma(float(a)) for a in alpha) - lgamma(float(total))


def digamma(x):
    """Digamma function ``psi(x) = d/dx log Gamma(x)``.

    Uses recurrence to move ``x`` into the asymptotic regime and then the
    Bernoulli expansion.  Accuracy is far beyond what finite-difference
    gradient checks require.
    """
    x = float(x)
    if x <= 0.0:
        raise ValueError('digamma requires a positive argument')
    shift = 0.0
    while x < 10.0:
        shift -= 1.0 / x
        x += 1.0
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    # psi(x) = log(x) - 1/(2x) - 1/(12 x^2) + 1/(120 x^4)
    #          - 1/(252 x^6) + 1/(240 x^8) - 1/(132 x^10) + ...
    return (shift + log(x) - 0.5 * inv_x
            - inv_x2 / 12.0
            + inv_x2 ** 2 / 120.0
            - inv_x2 ** 3 / 252.0
            + inv_x2 ** 4 / 240.0
            - inv_x2 ** 5 / 132.0)


def dirichlet_mean(alpha):
    """Prior mean ``E[q_j] = alpha_j / sum(alpha)`` (the single-trial integral)."""
    total = sum(float(a) for a in alpha)
    if total <= 0.0:
        raise ValueError('Dirichlet concentration must be positive')
    return tuple(float(a) / total for a in alpha)


def dm_logevidence(counts, alpha):
    """Log of ``B(alpha + counts) - log B(alpha)``, i.e. the integrated evidence.

    ``counts`` and ``alpha`` are equal-length positive(ish) vectors; counts may
    be zero or fractional (soft counts), alpha entries must be strictly
    positive.
    """
    counts = tuple(float(c) for c in counts)
    alpha = tuple(float(a) for a in alpha)
    if len(counts) != len(alpha):
        raise ValueError('counts and alpha must have the same length')
    if any(a <= 0.0 for a in alpha):
        raise ValueError('Dirichlet alpha entries must be strictly positive')
    if any(c < 0.0 for c in counts):
        raise ValueError('counts must be non-negative')
    shifted = tuple(a + c for a, c in zip(alpha, counts))
    return log_beta(shifted) - log_beta(alpha)


def dm_logevidence_grad_counts(counts, alpha):
    """Gradient of :func:`dm_logevidence` with respect to each count.

    ``d/d c_j [log B(alpha+c) - log B(alpha)] = psi(alpha_j+c_j) -
    psi(sum(alpha+c))``.
    """
    counts = tuple(float(c) for c in counts)
    alpha = tuple(float(a) for a in alpha)
    shifted = tuple(a + c for a, c in zip(alpha, counts))
    total_shifted = sum(shifted)
    psi_total = digamma(total_shifted)
    return tuple(digamma(a_c) - psi_total for a_c in shifted)


def rising_factorial(value, count):
    """``(value)_count = Gamma(value + count) / Gamma(value)`` for integer count."""
    result = 1.0
    for t in range(int(count)):
        result *= value + t
    return result
