from .layers import Add, Dense, Relu


def dimensions(input_width, nodes):
    ranks = {'input': input_width}
    for layer in nodes:
        if not isinstance(layer, (Dense, Relu, Add)) or not layer.name or layer.name in ranks:
            raise ValueError('unknown layer or duplicate node name')
        if isinstance(layer, Add):
            a, b = ranks.get(layer.left), ranks.get(layer.right)
            if a is None or a != b:
                raise ValueError('add sources must exist and have equal widths')
            ranks[layer.name] = a
        else:
            width = ranks.get(layer.source)
            if width is None or isinstance(layer, Dense) and len(layer.weights[0]) != width:
                raise ValueError('unknown source or dense width mismatch')
            ranks[layer.name] = len(layer.bias) if isinstance(layer, Dense) else width
    return ranks
