"""Alternate import path for differentiable interval training.

The canonical implementation lives in :mod:`marginproof.training`; this module
re-exports its public API together with the column-split entry points from
:mod:`marginproof.columns`.
"""
from .columns import (ColumnEndpoint, ColumnPartition, DistributedTrainingResult,
                       EndpointGradient, assemble_box, distributed_training,
                       partition_boxes, split_feature_columns)
from .training import (IntervalTrainingResult, IntervalTrainer,
                        ParameterGradients, cross_entropy, interval_gradients,
                        interval_loss, interval_training, max_cross_entropy,
                        sgd_step, train_interval, worst_case_logits)

__all__ = [
    'ColumnEndpoint', 'ColumnPartition', 'DistributedTrainingResult',
    'EndpointGradient', 'IntervalTrainingResult', 'IntervalTrainer',
    'ParameterGradients', 'assemble_box', 'cross_entropy',
    'distributed_training', 'interval_gradients', 'interval_loss',
    'interval_training', 'max_cross_entropy', 'partition_boxes',
    'sgd_step', 'split_feature_columns', 'train_interval',
    'worst_case_logits',
]
