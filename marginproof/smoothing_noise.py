"""Deterministic Gaussian noise streams and worker-side sampling.

Draw number i under ``seed`` always produces the same Gaussian vector, on any
worker, because every stream position is derived through the bijective
splitmix64 mixer rather than through mutable random-number-generator state.
Workers can therefore service disjoint index ranges independently and the
merged batch is exactly the ordered stream a centralized evaluator would use.
"""
from math import cos, log, sin, sqrt, tau

from .network import Network
from .numeric_forward import forward
from .smoothing_counts import SmoothingCounts

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_UNIT_DIVISOR = float(1 << 53)  # 2^-53 mapping for 53-bit integers


def _splitmix64(value):
    value = (value + _GOLDEN) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _unit_gaussian(index, seed):
    """Box-Muller pair selected by the parity of the mixed position."""
    position = _splitmix64((_splitmix64(index + seed * 0xD1B54A32D192ED03) & _MASK64))
    uniform1 = (position >> 11) / _UNIT_DIVISOR
    uniform2 = (_splitmix64(position) >> 11) / _UNIT_DIVISOR
    uniform1 = 0.5 if uniform1 == 0.0 else uniform1
    angle = tau * uniform2
    radius = sqrt(-2.0 * log(uniform1))
    if index & 1:
        return radius * sin(angle)
    return radius * cos(angle)


def noise_vector(index, center, sigma, seed):
    """Reproducible N(0, sigma^2) perturbation for draw ``index``."""
    return tuple(value + sigma * _unit_gaussian(index + dimension * 0x9E3779B1, seed)
                 for dimension, value in enumerate(center))


def draw_label(network, center, sigma, index, seed):
    """Base-classifier vote for one deterministic noisy copy of ``center``.

    Uses the floating-point forward pass: smoothing is a statistical procedure
    and the noisy inputs are transcendental values, so exact Fraction
    evaluation would not add rigor at a tractable cost.
    """
    if not isinstance(network, Network):
        raise ValueError('smoothing expects a marginproof Network')
    center = tuple(map(float, center))
    if len(center) != network.input_width:
        raise ValueError('input width differs from network input')
    logits = forward(network, noise_vector(index, center, sigma, seed))
    label = 0
    for candidate in range(1, len(logits)):
        if logits[candidate] > logits[label]:
            label = candidate
    return label


def draw_shard(network, center, sigma, start, stop, seed, *, classes):
    """Vote counts for the half-open range [start, stop) of the shared stream."""
    if type(start) is not int or type(stop) is not int or start < 0 or stop < start:
        raise ValueError('shard index range must be 0 <= start <= stop')
    labels = [draw_label(network, center, sigma, index, seed) for index in range(start, stop)]
    return SmoothingCounts.from_labels(labels, classes)
