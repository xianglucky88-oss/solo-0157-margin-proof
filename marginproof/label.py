from .exact_forward import exact_forward


def validate_label(label, count):
    if type(label) is not int or not 0 <= label < count:
        raise ValueError('label outside output classes')


def classify(network, point):
    point = tuple(map(float, point))
    if len(point) != network.input_width:
        raise ValueError('input width differs from network input')
    values = exact_forward(network, point)
    return max(range(len(values)), key=values.__getitem__)
