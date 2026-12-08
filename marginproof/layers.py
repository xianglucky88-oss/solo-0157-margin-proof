from dataclasses import dataclass
from .parameters import dense_parameters


@dataclass(frozen=True, slots=True)
class Dense:
    name: str
    source: str
    weights: tuple
    bias: tuple

    def __post_init__(self):
        weights, bias = dense_parameters(self.weights, self.bias)
        object.__setattr__(self, 'weights', weights)
        object.__setattr__(self, 'bias', bias)


@dataclass(frozen=True, slots=True)
class Relu:
    name: str
    source: str


@dataclass(frozen=True, slots=True)
class Add:
    name: str
    left: str
    right: str
