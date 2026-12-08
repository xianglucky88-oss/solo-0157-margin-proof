from dataclasses import dataclass
from types import MappingProxyType
from .affine import affine_bounds
from .box import Box
from .execution import execute
from .layers import Relu
from .relu_bounds import activation_count, relu_bounds
from .sum_bounds import sum_bounds


@dataclass(frozen=True, slots=True)
class Trace:
    output: Box
    boxes: object
    activations: object


def propagate(network, inputs):
    if len(inputs) != network.input_width:
        raise ValueError('box width differs from network input')
    values = execute(network, inputs, dense=lambda layer, box: affine_bounds(layer.weights, layer.bias, box),
                     relu=relu_bounds, add=sum_bounds)
    counts = {node.name: activation_count(values[node.source]) for node in network.nodes if isinstance(node, Relu)}
    return Trace(values[network.output], MappingProxyType(values), MappingProxyType(counts))
