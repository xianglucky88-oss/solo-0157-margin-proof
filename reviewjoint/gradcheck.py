"""Central finite-difference gradient checking for the delivered loss."""

from .network import flatten_gradients, mlp_assign_vector, mlp_vector
from .objective import joint_loss_and_gradients


def numerical_gradient_vector(mlp, data, prior, mode='mixture',
                              reduction='sum', eps=1e-6):
    """Central-difference gradient of the scalar loss over every parameter."""
    base = mlp_vector(mlp)
    grad = []
    for i in range(len(base)):
        plus = base[:]
        plus[i] += eps
        mlp_assign_vector(mlp, plus)
        loss_plus = joint_loss_and_gradients(
            data, mlp, prior, mode=mode, reduction=reduction).loss

        minus = base[:]
        minus[i] -= eps
        mlp_assign_vector(mlp, minus)
        loss_minus = joint_loss_and_gradients(
            data, mlp, prior, mode=mode, reduction=reduction).loss

        grad.append((loss_plus - loss_minus) / (2.0 * eps))
    mlp_assign_vector(mlp, base)
    return grad


def analytic_gradient_vector(result):
    return flatten_gradients(result.gradients)


def max_gradient_error(mlp, data, prior, mode='mixture', reduction='sum',
                      eps=1e-6):
    """Return ``(max_abs_error, max_rel_error, analytic, numerical)``."""
    result = joint_loss_and_gradients(
        data, mlp, prior, mode=mode, reduction=reduction)
    analytic = analytic_gradient_vector(result)
    numerical = numerical_gradient_vector(
        mlp, data, prior, mode=mode, reduction=reduction, eps=eps)
    max_abs = 0.0
    max_rel = 0.0
    for a, n in zip(analytic, numerical):
        err = abs(a - n)
        max_abs = max(max_abs, err)
        scale = max(abs(a), abs(n), 1e-12)
        max_rel = max(max_rel, err / scale)
    return max_abs, max_rel, analytic, numerical
