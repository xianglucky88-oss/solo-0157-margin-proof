"""Gaussian randomized-smoothing certification rule (Cohen et al., 2019).

Given n noisy predictions in which the majority class collected k votes, the
one-sided Clopper-Pearson lower bound

    p_bar = Beta^{-1}(alpha; k, n - k + 1)

covers the true probability of the majority class with failure probability at
most alpha.  The certified L2 radius is sigma * Phi^{-1}(p_bar); abstaining
whenever p_bar <= 1/2 keeps every issued radius nonnegative.
"""
from dataclasses import dataclass
from math import isfinite

from .smoothing_math import beta_quantile, normal_inverse_cdf
from .verdict import Status


@dataclass(frozen=True, slots=True)
class SmoothingVerdict:
    """Result at one checkpoint; unknown means the sample stays undecided."""
    status: Status
    label: int | None
    samples: int
    alpha: float
    probability_lower_bound: float | None
    radius: float | None

    def certified(self):
        return self.status == Status.CERTIFIED


def clopper_pearson_lower(count, total, alpha):
    """One-sided CP lower confidence bound for a binomial success fraction."""
    if type(count) is not int or type(total) is not int or not 0 <= count <= total:
        raise ValueError('binomial counts must satisfy 0 <= count <= total')
    if not isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError('checkpoint alpha must be strictly between 0 and 1')
    if count == 0:
        return 0.0
    return beta_quantile(alpha, float(count), float(total - count + 1))


def smoothing_rule(counts, alpha, sigma):
    """Apply one deterministic certification check to accumulated votes."""
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError('Gaussian sigma must be finite and positive')
    if counts.total == 0:
        raise ValueError('cannot certify without any noise samples')
    label = counts.top_label()
    p_lower = clopper_pearson_lower(counts.votes[label], counts.total, alpha)
    if p_lower <= 0.5:
        return SmoothingVerdict(Status.UNKNOWN, None, counts.total, alpha, p_lower, None)
    radius = sigma * normal_inverse_cdf(p_lower)
    if radius <= 0.0:
        return SmoothingVerdict(Status.UNKNOWN, None, counts.total, alpha, p_lower, None)
    return SmoothingVerdict(Status.CERTIFIED, label, counts.total, alpha, p_lower, radius)
