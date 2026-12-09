"""Column-wise collection endpoints and distributed interval training.

Feature intervals are stored *by column* at collection endpoints.  Each
endpoint owns a disjoint set of canonical input columns and the corresponding
columns of the network's input-facing ``Dense`` weight matrix.  Samples are
aligned by stable sample identity, never by row position.

The protocol reproduces the centralised interval score box exactly: each
endpoint evaluates the outward-rounded affine terms of its own columns, the
coordinator replays those terms in canonical column order (the same
``add_bound``/``mul_bound`` sequence as :func:`marginproof.affine.affine_bounds`),
propagates the trunk and forms the mean maximum-cross-entropy loss.  Reverse
messages reach the front Dense layer; each endpoint then differentiates its
own weight columns locally.  Regrouping or reordering columns therefore leaves
the loss and every gradient identical to centralised training (up to the
same floating-point operation order, which the term replay preserves).
"""
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import dataclass
from math import fsum, isfinite
from types import MappingProxyType
from typing import Mapping

from .affine import affine_bounds
from .box import Box
from .label import validate_label
from .layers import Add, Dense, Relu
from .network import Network
from .numeric import add_bound, mul_bound
from .relu_bounds import relu_bounds
from .sum_bounds import sum_bounds
from .training import (ParameterGradients, _output_endpoint_gradients,
                       backward_interval, cross_entropy, worst_case_logits)


@dataclass(frozen=True, slots=True)
class ColumnEndpoint:
    """One collection end holding interval rows for its owned columns.

    ``columns`` are canonical input-column indices in the order in which the
    local ``lower``/``upper`` rows store them.  ``ids`` aligns row ``k`` of
    ``lower``/``upper`` with sample identity ``ids[k]``.
    """

    name: str
    columns: tuple[int, ...]
    ids: tuple[object, ...]
    lower: tuple[tuple[float, ...], ...]
    upper: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if type(self.name) is not str or not self.name:
            raise ValueError('endpoint name must be a nonempty string')
        columns = tuple(self.columns)
        if not columns or any(type(column) is not int for column in columns):
            raise ValueError('endpoint columns must be nonempty integer indices')
        if len(set(columns)) != len(columns):
            raise ValueError('endpoint columns must be unique')
        ids = tuple(self.ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('endpoint sample identities must be nonempty and unique')
        lower = tuple(tuple(map(float, row)) for row in self.lower)
        upper = tuple(tuple(map(float, row)) for row in self.upper)
        if len(lower) != len(ids) or len(upper) != len(ids):
            raise ValueError('endpoint interval rows must align with sample identities')
        width = len(columns)
        for index, (lo_row, hi_row) in enumerate(zip(lower, upper)):
            if len(lo_row) != width or len(hi_row) != width:
                raise ValueError('endpoint interval row width must match its columns')
            if any(not (a <= b) for a, b in zip(lo_row, hi_row)):
                raise ValueError('endpoint interval lower bound exceeds upper bound')
            if any(not (isfinite(a) and isfinite(b)) for a, b in zip(lo_row, hi_row)):
                raise ValueError('endpoint interval bounds must be finite')
        object.__setattr__(self, 'columns', columns)
        object.__setattr__(self, 'ids', ids)
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)

    @classmethod
    def from_records(cls, name, columns, records):
        """Build an endpoint from identity-keyed interval records.

        ``columns`` are the canonical column indices owned by the endpoint in
        local storage order; every record interval must have exactly
        ``len(columns)`` entries in that same order.  ``records`` is either a
        mapping ``sample_id -> Box`` (or ``(lower, upper)`` pair) or an
        iterable of ``(sample_id, Box)`` pairs.
        """
        columns = tuple(columns)
        if isinstance(records, MappingABC):
            items = tuple(records.items())
        else:
            items = tuple(records)
        ids, lower, upper = [], [], []
        for sample_id, interval in items:
            box = interval if isinstance(interval, Box) else Box(tuple(interval[0]), tuple(interval[1]))
            if len(box) != len(columns):
                raise ValueError('record interval width must match endpoint columns')
            ids.append(sample_id)
            lower.append(tuple(box.lower))
            upper.append(tuple(box.upper))
        return cls(name, columns, tuple(ids), tuple(lower), tuple(upper))

    def row_index(self):
        return {sample_id: index for index, sample_id in enumerate(self.ids)}

    def row(self, sample_id):
        try:
            index = self.ids.index(sample_id)
        except ValueError as error:
            raise KeyError(f'endpoint {self.name!r} has no sample {sample_id!r}') from error
        return self.lower[index], self.upper[index]


# Descriptive aliases for the same collection-end concept.
ColumnShard = ColumnEndpoint
Endpoint = ColumnEndpoint


@dataclass(frozen=True, slots=True)
class ColumnPartition:
    """A complete, disjoint column partition shared by several endpoints."""

    input_width: int
    endpoints: tuple[ColumnEndpoint, ...]

    def __post_init__(self):
        if type(self.input_width) is not int or self.input_width < 1:
            raise ValueError('input width must be a positive integer')
        endpoints = tuple(self.endpoints)
        if not endpoints or any(not isinstance(endpoint, ColumnEndpoint) for endpoint in endpoints):
            raise ValueError('a partition needs at least one ColumnEndpoint')
        endpoint_names = [endpoint.name for endpoint in endpoints]
        if len(set(endpoint_names)) != len(endpoint_names):
            raise ValueError('endpoint names must be unique within a partition')
        owners = {}
        identity_sets = []
        for endpoint in endpoints:
            for column in endpoint.columns:
                if column in owners:
                    raise ValueError(f'column {column} is held by multiple endpoints')
                if not 0 <= column < self.input_width:
                    raise ValueError(f'column {column} lies outside input width {self.input_width}')
                owners[column] = endpoint.name
            identity_sets.append(set(endpoint.ids))
        if set(owners) != set(range(self.input_width)):
            missing = sorted(set(range(self.input_width)) - set(owners))
            raise ValueError(f'column partition does not cover columns {missing}')
        common = identity_sets[0]
        for endpoint, identities in zip(endpoints[1:], identity_sets[1:]):
            if identities != common:
                raise ValueError(
                    f'endpoint {endpoint.name!r} sample identities do not match the partition')
        object.__setattr__(self, 'endpoints', endpoints)

    @property
    def ids(self):
        """Canonical batch order: the first endpoint's stored identity order."""
        return self.endpoints[0].ids

    def owner_map(self):
        return {column: (endpoint, local_index)
                for endpoint in self.endpoints
                for local_index, column in enumerate(endpoint.columns)}


@dataclass(frozen=True, slots=True)
class EndpointGradient:
    """Gradients that one endpoint computes for its owned parameter columns."""

    endpoint: str
    columns: tuple[int, ...]
    weight_gradients: Mapping[str, tuple[tuple[float, ...], ...]]


@dataclass(frozen=True, slots=True)
class DistributedTrainingResult:
    """Loss plus the assembled full gradients and per-endpoint gradient slices."""

    loss: float
    gradients: Mapping[str, ParameterGradients]
    endpoint_gradients: tuple[EndpointGradient, ...]
    sample_losses: tuple[float, ...]
    worst_logits: tuple[tuple[float, ...], ...]
    sample_ids: tuple[object, ...]

    def __iter__(self):
        # Convenience: ``loss, gradients = result``.
        yield self.loss
        yield self.gradients

    def endpoint_gradient(self, name):
        for result in self.endpoint_gradients:
            if result.endpoint == name:
                return result
        raise KeyError(f'no endpoint named {name!r}')


def partition_boxes(input_width, boxes, *, groups, ids=None, endpoint_names=None):
    """Split centralised ``Box`` rows into a :class:`ColumnPartition`.

    ``groups`` is a sequence of column tuples partitioning ``range(input_width)``
    (for example ``((0, 1), (2,))``) or a mapping ``endpoint_name -> columns``.
    This is a construction helper for tests and demos; production data stays
    inside :class:`ColumnEndpoint` records.
    """
    boxes = tuple(boxes)
    if ids is None:
        ids = tuple(range(len(boxes)))
    ids = tuple(ids)
    if len(ids) != len(boxes):
        raise ValueError('ids and boxes must align')
    if isinstance(groups, MappingABC):
        named_groups = tuple((name, tuple(columns)) for name, columns in groups.items())
    else:
        groups = tuple(tuple(columns) for columns in groups)
        names = endpoint_names or tuple(f'endpoint_{index}' for index in range(len(groups)))
        names = tuple(names)
        if len(names) != len(groups):
            raise ValueError('endpoint names and groups must have the same length')
        named_groups = tuple(zip(names, groups))
    endpoints = []
    for name, columns in named_groups:
        lower = tuple(tuple(box.lower[column] for column in columns) for box in boxes)
        upper = tuple(tuple(box.upper[column] for column in columns) for box in boxes)
        endpoints.append(ColumnEndpoint(name, columns, ids, lower, upper))
    return ColumnPartition(input_width, tuple(endpoints))


split_feature_columns = partition_boxes


def assemble_box(partition: ColumnPartition, sample_id):
    """Reassemble the canonical full-width interval ``Box`` for one identity."""
    owner = partition.owner_map()
    rows = {endpoint.name: endpoint.row(sample_id) for endpoint in partition.endpoints}
    lower, upper = [], []
    for column in range(partition.input_width):
        endpoint, local_index = owner[column]
        endpoint_lower, endpoint_upper = rows[endpoint.name]
        lower.append(endpoint_lower[local_index])
        upper.append(endpoint_upper[local_index])
    return Box(tuple(lower), tuple(upper))


def _resolve_batch(network, partition, labels, sample_ids):
    if sample_ids is None:
        sample_ids = partition.ids
    sample_ids = tuple(sample_ids)
    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError('sample_ids must be a nonempty sequence of unique identities')
    known = set(partition.ids)
    missing = [sample_id for sample_id in sample_ids if sample_id not in known]
    if missing:
        raise KeyError(f'sample identities absent from endpoints: {missing[:3]}')
    if isinstance(labels, MappingABC):
        try:
            resolved = tuple(labels[sample_id] for sample_id in sample_ids)
        except KeyError as error:
            raise KeyError('labels mapping must cover every sample identity') from error
    else:
        resolved = tuple(labels)
        if len(resolved) != len(sample_ids):
            raise ValueError('labels sequence must align with sample_ids')
    for label in resolved:
        validate_label(label, network.classes)
    return sample_ids, resolved


def _endpoint_column_terms(layer: Dense, endpoint: ColumnEndpoint,
                            row_lower, row_upper):
    """Outward-rounded affine terms of one endpoint's columns per output row."""
    terms_lower: dict[int, tuple[float, ...]] = {}
    terms_upper: dict[int, tuple[float, ...]] = {}
    for local_index, global_column in enumerate(endpoint.columns):
        feature_lower = row_lower[local_index]
        feature_upper = row_upper[local_index]
        column_lower = []
        column_upper = []
        for row in layer.weights:
            weight = row[global_column]
            selected_lower, selected_upper = (
                (feature_upper, feature_lower) if weight < 0.0
                else (feature_lower, feature_upper))
            column_lower.append(mul_bound(weight, selected_lower, -1))
            column_upper.append(mul_bound(weight, selected_upper, 1))
        terms_lower[global_column] = tuple(column_lower)
        terms_upper[global_column] = tuple(column_upper)
    return terms_lower, terms_upper


def _replay_front_box(layer: Dense, terms_lower, terms_upper) -> Box:
    """Replay ``affine_bounds`` accumulation in canonical column order."""
    lower = list(layer.bias)
    upper = list(layer.bias)
    for column in range(len(layer.weights[0])):
        column_lower = terms_lower[column]
        column_upper = terms_upper[column]
        for output_index in range(len(layer.bias)):
            lower[output_index] = add_bound(lower[output_index], column_lower[output_index], -1)
            upper[output_index] = add_bound(upper[output_index], column_upper[output_index], 1)
    return Box(tuple(lower), tuple(upper))


def distributed_training(network: Network, partition, labels, *, sample_ids=None) -> DistributedTrainingResult:
    """Run the column-split interval loss and return per-endpoint gradients.

    ``partition`` is a :class:`ColumnPartition` (or a sequence of
    :class:`ColumnEndpoint`s).  ``labels`` is an identity-keyed mapping or a
    sequence aligned with ``sample_ids`` (default: the partition's identity
    order).  The returned full ``gradients`` are laid out exactly as in
    :func:`marginproof.training.interval_training`, and each
    :class:`EndpointGradient` holds the owned weight-column slice.
    """
    if isinstance(partition, ColumnEndpoint):
        partition = ColumnPartition(network.input_width, (partition,))
    elif isinstance(partition, SequenceABC) and not isinstance(partition, (str, bytes)):
        if not partition or not all(isinstance(item, ColumnEndpoint) for item in partition):
            raise TypeError('partition must be a ColumnPartition or ColumnEndpoint sequence')
        partition = ColumnPartition(network.input_width, tuple(partition))
    elif not isinstance(partition, ColumnPartition):
        raise TypeError('partition must be a ColumnPartition or sequence of ColumnEndpoint')
    if partition.input_width != network.input_width:
        raise ValueError('partition width differs from network input width')

    sample_ids, resolved_labels = _resolve_batch(network, partition, labels, sample_ids)
    batch_size = len(sample_ids)
    inverse_batch = 1.0 / batch_size

    front_layers = tuple(layer for layer in network.nodes
                         if isinstance(layer, Dense) and layer.source == 'input')
    front_names = frozenset(layer.name for layer in front_layers)

    coordinator_weights = {
        layer.name: [[0.0 for _ in row] for row in layer.weights]
        for layer in network.nodes if isinstance(layer, Dense) and layer.name not in front_names
    }
    coordinator_bias = {
        layer.name: [0.0 for _ in layer.bias]
        for layer in network.nodes if isinstance(layer, Dense) and layer.name not in front_names
    }
    front_bias = {layer.name: [0.0 for _ in layer.bias] for layer in front_layers}
    front_messages = {layer.name: [] for layer in front_layers}

    sample_losses = []
    worst_logits = []
    endpoint_rows = {endpoint.name: endpoint.row_index() for endpoint in partition.endpoints}

    for sample_id, label in zip(sample_ids, resolved_labels):
        input_box = assemble_box(partition, sample_id)
        values = {'input': input_box}
        front_boxes = {}

        for front in front_layers:
            terms_lower: dict[int, tuple[float, ...]] = {}
            terms_upper: dict[int, tuple[float, ...]] = {}
            for endpoint in partition.endpoints:
                row_index = endpoint_rows[endpoint.name][sample_id]
                row_lower = endpoint.lower[row_index]
                row_upper = endpoint.upper[row_index]
                endpoint_lower, endpoint_upper = _endpoint_column_terms(
                    front, endpoint, row_lower, row_upper)
                terms_lower.update(endpoint_lower)
                terms_upper.update(endpoint_upper)
            front_boxes[front.name] = _replay_front_box(front, terms_lower, terms_upper)
        values.update(front_boxes)

        for layer in network.nodes:
            if layer.name in front_names:
                continue
            if isinstance(layer, Dense):
                values[layer.name] = affine_bounds(layer.weights, layer.bias, values[layer.source])
            elif isinstance(layer, Relu):
                values[layer.name] = relu_bounds(values[layer.source])
            elif isinstance(layer, Add):
                values[layer.name] = sum_bounds(values[layer.left], values[layer.right])

        output = values[network.output]
        corner = worst_case_logits(output, label)
        sample_losses.append(cross_entropy(corner, label))
        worst_logits.append(corner)
        grad_lower, grad_upper = _output_endpoint_gradients(output, label)

        weight_grads, bias_grads, upstream = backward_interval(
            network, values, grad_lower, grad_upper, stop_names=front_names)

        for name, rows in weight_grads.items():
            if name in front_names:
                message_lower, message_upper = upstream[name]
                front_messages[name].append((message_lower, message_upper))
                bias_target = front_bias[name]
                for i in range(len(bias_target)):
                    bias_target[i] += message_lower[i] + message_upper[i]
                continue
            target = coordinator_weights[name]
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    target[i][j] += value
        for name, vector in bias_grads.items():
            if name in front_names:
                continue
            target = coordinator_bias[name]
            for i, value in enumerate(vector):
                target[i] += value

    # Each endpoint differentiates its own weight-column slices from the
    # front-layer upstream messages returned by the coordinator trunk.
    endpoint_results = []
    assembled_front_weights = {
        layer.name: [[0.0 for _ in layer.weights[0]] for _ in layer.bias]
        for layer in front_layers
    }
    for endpoint in partition.endpoints:
        per_layer_gradients = {}
        for front in front_layers:
            slice_grads = [[0.0 for _ in endpoint.columns] for _ in front.bias]
            for sample_index, sample_id in enumerate(sample_ids):
                message_lower, message_upper = front_messages[front.name][sample_index]
                row_index = endpoint_rows[endpoint.name][sample_id]
                row_lower = endpoint.lower[row_index]
                row_upper = endpoint.upper[row_index]
                for local_index, global_column in enumerate(endpoint.columns):
                    feature_lower = row_lower[local_index]
                    feature_upper = row_upper[local_index]
                    for output_index, weight_row in enumerate(front.weights):
                        weight = weight_row[global_column]
                        if weight >= 0.0:
                            selected_lower = feature_lower
                            selected_upper = feature_upper
                        else:
                            selected_lower = feature_upper
                            selected_upper = feature_lower
                        slice_grads[output_index][local_index] += (
                            message_lower[output_index] * selected_lower
                            + message_upper[output_index] * selected_upper)
            gradient_rows = tuple(tuple(value * inverse_batch for value in row)
                                  for row in slice_grads)
            per_layer_gradients[front.name] = gradient_rows
            full_rows = assembled_front_weights[front.name]
            for local_index, global_column in enumerate(endpoint.columns):
                for output_index in range(len(front.bias)):
                    full_rows[output_index][global_column] = gradient_rows[output_index][local_index]
        endpoint_results.append(EndpointGradient(
            endpoint=endpoint.name,
            columns=endpoint.columns,
            weight_gradients=MappingProxyType(per_layer_gradients)))

    gradients = {}
    for layer in network.nodes:
        if not isinstance(layer, Dense):
            continue
        if layer.name in front_names:
            weights = tuple(tuple(row for row in full_row)
                            for full_row in assembled_front_weights[layer.name])
            bias = tuple(value * inverse_batch for value in front_bias[layer.name])
        else:
            weights = tuple(tuple(value * inverse_batch for value in row)
                            for row in coordinator_weights[layer.name])
            bias = tuple(value * inverse_batch for value in coordinator_bias[layer.name])
        gradients[layer.name] = ParameterGradients(weights, bias)

    loss = fsum(sample_losses) * inverse_batch
    return DistributedTrainingResult(
        loss=loss,
        gradients=MappingProxyType(gradients),
        endpoint_gradients=tuple(endpoint_results),
        sample_losses=tuple(sample_losses),
        worst_logits=tuple(worst_logits),
        sample_ids=sample_ids,
    )


distributed_interval_training = distributed_training
column_split_training = distributed_training
run_column_training = distributed_training

# Additional vocabulary aliases matching the collection-end terminology.
CollectionEndpoint = ColumnEndpoint
FeatureShard = ColumnEndpoint
ColumnCollection = ColumnPartition
FeatureColumns = ColumnPartition
distributed_interval_loss_and_gradients = distributed_training
column_partition_training = distributed_training
