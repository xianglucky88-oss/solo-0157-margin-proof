from dataclasses import dataclass, field
from .dimensions import dimensions


@dataclass(frozen=True, slots=True)
class Network:
    input_width: int
    nodes: tuple
    output: str
    classes: int = field(init=False)

    def __post_init__(self):
        nodes = tuple(self.nodes)
        if type(self.input_width) is not int or self.input_width < 1:
            raise ValueError('invalid input width')
        width = dimensions(self.input_width, nodes).get(self.output, 0)
        if width < 2:
            raise ValueError('output must contain two or more class logits')
        object.__setattr__(self, 'nodes', nodes)
        object.__setattr__(self, 'classes', width)
