"""Alternate import path for the distributed column-split training protocol.

Canonical implementation: :mod:`marginproof.columns` (with the centralised
differentiable objective in :mod:`marginproof.training`).
"""
from .columns import (ColumnEndpoint, ColumnPartition, ColumnShard,
                      DistributedTrainingResult, Endpoint, EndpointGradient,
                      CollectionEndpoint, ColumnCollection,
                      assemble_box, distributed_interval_training,
                      distributed_training, partition_boxes,
                      split_feature_columns)
from .training import (IntervalTrainingResult, ParameterGradients,
                        interval_training)

__all__ = [
    'CollectionEndpoint', 'ColumnCollection', 'ColumnEndpoint',
    'ColumnPartition', 'ColumnShard', 'DistributedTrainingResult', 'Endpoint',
    'EndpointGradient', 'IntervalTrainingResult', 'ParameterGradients',
    'assemble_box', 'distributed_interval_training', 'distributed_training',
    'interval_training', 'partition_boxes', 'split_feature_columns',
]
