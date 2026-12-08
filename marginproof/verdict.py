from dataclasses import dataclass
from enum import Enum
from .witness import Witness


class Status(str, Enum):
    CERTIFIED = 'certified'
    COUNTEREXAMPLE = 'counterexample'
    UNKNOWN = 'unknown'


@dataclass(frozen=True, slots=True)
class Verdict:
    status: Status
    label: int
    checked: int
    proved_leaves: int
    unresolved: int
    lower_bound: float | None
    witness: Witness | None = None
