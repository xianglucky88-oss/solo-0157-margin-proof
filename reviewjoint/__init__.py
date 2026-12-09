"""Multi-station reviewer-label joint training with Dirichlet integration.

Public API
----------
Data:
    Station, ReviewConclusions, JointData, build_joint_data

Dirichlet integration:
    DirichletPrior, ResolvedPrior, coerce_prior, dirichlet_mean,
    dm_logevidence, dm_logevidence_grad_counts, digamma

Network and gradients:
    MLP, Layer, init_mlp, mlp_logits, mlp_forward_batch, mlp_backward,
    mlp_vector, mlp_assign_vector, flatten_gradients, mlp_accuracy

Objective and training:
    joint_loss_and_gradients, loss_only, LossResult, ObjectiveOutput,
    Trainer, SGD, Adam

Verification:
    numerical_gradient_vector, analytic_gradient_vector, max_gradient_error

Existing-network adapter (requires the sibling ``marginproof`` package):
    marginproof_joint_loss_and_gradients, margin_train,
    margin_network_vector, margin_network_with_vector, margin_apply_sgd

The core library uses only the Python standard library.
"""

from .data import (JointData, ReviewConclusions, Station, build_joint_data)
from .dirichlet import (digamma, dirichlet_mean, dm_logevidence,
                        dm_logevidence_grad_counts, log_beta,
                        rising_factorial)
from .gradcheck import (analytic_gradient_vector, max_gradient_error,
                        numerical_gradient_vector)
from .network import (MLP, Layer, flatten_gradients, init_mlp,
                       mlp_accuracy, mlp_assign_vector, mlp_backward,
                       mlp_forward_batch, mlp_logits, mlp_predict,
                       mlp_vector, softmax_rows)
from .objective import (LossResult, ObjectiveOutput, joint_loss_and_gradients,
                        loss_only)
from .prior import DirichletPrior, ResolvedPrior, coerce_prior
from .train import Adam, SGD, Trainer

__all__ = [
    # data
    'Station', 'ReviewConclusions', 'JointData', 'build_joint_data',
    # dirichlet
    'DirichletPrior', 'ResolvedPrior', 'coerce_prior', 'dirichlet_mean',
    'dm_logevidence', 'dm_logevidence_grad_counts', 'digamma', 'log_beta',
    'rising_factorial',
    # network
    'MLP', 'Layer', 'init_mlp', 'mlp_logits', 'mlp_forward_batch',
    'mlp_backward', 'mlp_vector', 'mlp_assign_vector', 'flatten_gradients',
    'mlp_accuracy', 'mlp_predict', 'softmax_rows',
    # objective / training
    'joint_loss_and_gradients', 'loss_only', 'LossResult', 'ObjectiveOutput',
    'Trainer', 'SGD', 'Adam',
    # gradcheck
    'numerical_gradient_vector', 'analytic_gradient_vector',
    'max_gradient_error',
    # marginproof adapter (lazy import of marginproof)
    'marginproof_joint_loss_and_gradients', 'margin_train',
    'margin_network_vector', 'margin_network_with_vector',
    'margin_apply_sgd',
]


def __getattr__(name):
    # Lazy re-export of the marginproof adapter so importing reviewjoint never
    # requires the sibling certification package.
    if name in ('marginproof_joint_loss_and_gradients', 'margin_train',
                'margin_network_vector', 'margin_network_with_vector',
                'margin_apply_sgd', 'MarginLossResult'):
        from . import margin_adapter
        return getattr(margin_adapter, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
