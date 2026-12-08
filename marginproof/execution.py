from .layers import Add, Dense, Relu


def execute(network, initial, *, dense, relu, add):
    values = {'input': initial}
    for layer in network.nodes:
        if isinstance(layer, Dense):
            values[layer.name] = dense(layer, values[layer.source])
        elif isinstance(layer, Relu):
            values[layer.name] = relu(values[layer.source])
        elif isinstance(layer, Add):
            values[layer.name] = add(values[layer.left], values[layer.right])
    return values
