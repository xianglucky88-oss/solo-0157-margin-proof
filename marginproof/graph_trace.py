from .layers import Add, Dense, Relu


def reachable_layers(network):
    scheduled = {network.output}
    reachable = []
    for layer in reversed(network.nodes):
        if layer.name not in scheduled:
            continue
        reachable.append(layer.name)
        if isinstance(layer, (Dense, Relu)):
            scheduled.add(layer.source)
        elif isinstance(layer, Add):
            scheduled.update((layer.left, layer.right))
    return tuple(reversed(reachable))
