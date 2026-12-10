"""Checkpoint scheduling with alpha-spending for repeated peeking.

The caller supplies one total inference budget and one risk limit for the whole
evaluation.  Every checkpoint spends a slice alpha_i of the risk; the slices
sum to the full limit, so a union bound keeps the probability of *any* false
report (wrong class or oversized radius) at or below the limit even when the
evidence is inspected after every checkpoint.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """A peeking opportunity after ``samples`` accumulated draws."""
    samples: int
    alpha: float


def _validate_budget(budget):
    if type(budget) is not int or budget < 1:
        raise ValueError('inference budget must be a positive integer')
    return budget


def _validate_risk(risk):
    if not isfinite(risk) or not 0.0 < risk < 1.0:
        raise ValueError('risk limit must be strictly between 0 and 1')
    return float(risk)


def _unique_sorted(samples):
    ordered = sorted(samples)
    if any(previous == current for previous, current in zip(ordered, ordered[1:])):
        raise ValueError('checkpoint sample counts must be distinct')
    return ordered


def smoothing_schedule(budget, risk, *, first=8, growth=2.0, weights=None):
    """Build checkpoints ending exactly at the total inference budget.

    Geometric spacing (``first``, ``first*growth``, ...) is the default because
    early stopping is cheapest on easy inputs.  ``weights`` overrides the risk
    allocation: positive numbers normalized to sum one, matched positionally
    to the checkpoints.  Without weights, risk is split uniformly.  The last
    checkpoint always sits at ``budget`` and the alphas sum exactly to ``risk``.
    """
    budget = _validate_budget(budget)
    risk = _validate_risk(risk)
    if type(first) is not int or first < 1:
        raise ValueError('first checkpoint must be a positive integer')
    if not isfinite(growth) or growth < 1.0:
        raise ValueError('growth factor must be at least 1')
    if weights is not None:
        weights = tuple(map(float, weights))
        if not weights or any(not isfinite(w) or w <= 0 for w in weights):
            raise ValueError('risk weights must be finite positive numbers')

    samples = [min(first, budget)]
    if growth == 1.0:
        step = first
        while samples[-1] + step <= budget:
            samples.append(samples[-1] + step)
    else:
        candidate = samples[-1]
        while candidate < budget:
            candidate = min(budget, int(round(candidate * growth)))
            if candidate > samples[-1]:
                samples.append(candidate)
    if samples[-1] != budget:
        samples.append(budget)
    samples = _unique_sorted(samples)

    if weights is None:
        normalized = (1.0,) * len(samples)
    else:
        if len(weights) != len(samples):
            raise ValueError('one risk weight per checkpoint is required')
        normalized = weights
    total_weight = sum(normalized)
    alphas = [risk * weight / total_weight for weight in normalized]
    drift = risk - sum(alphas)
    alphas[-1] += drift  # absorb rounding drift so the sum is exactly risk
    return tuple(Checkpoint(n, a) for n, a in zip(samples, alphas))


def explicit_schedule(sample_counts, risk, weights=None):
    """Build checkpoints from explicit cumulative sample counts."""
    risk = _validate_risk(risk)
    counts = _unique_sorted(sample_counts)
    if any(type(n) is not int or n < 1 for n in counts):
        raise ValueError('checkpoint sample counts must be positive integers')
    if weights is not None:
        weights = tuple(map(float, weights))
        if len(weights) != len(counts) or any(not isfinite(w) or w <= 0 for w in weights):
            raise ValueError('one finite positive risk weight per checkpoint is required')
    normalized = weights if weights is not None else (1.0,) * len(counts)
    total_weight = sum(normalized)
    alphas = [risk * weight / total_weight for weight in normalized]
    alphas[-1] += risk - sum(alphas)
    return tuple(Checkpoint(n, a) for n, a in zip(counts, alphas))
