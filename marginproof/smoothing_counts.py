"""Accumulated noise-vote counts and deterministic tally rules.

Counts are plain additive integers, which is what makes distributed merging
order-independent: the same batch of ordered draws yields identical totals no
matter how it is partitioned across workers or in what order reports arrive.
"""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SmoothingCounts:
    """Per-class votes over a prefix of the shared ordered sample batch."""
    votes: tuple[int, ...]
    total: int

    @classmethod
    def from_labels(cls, labels, classes):
        votes = [0] * classes
        total = 0
        for label in labels:
            if type(label) is not int or not 0 <= label < classes:
                raise ValueError('noise vote outside output classes')
            votes[label] += 1
            total += 1
        return cls(tuple(votes), total)

    @classmethod
    def zeros(cls, classes):
        if type(classes) is not int or classes < 2:
            raise ValueError('smoothing needs at least two output classes')
        return cls((0,) * classes, 0)

    def add(self, other):
        if len(self.votes) != len(other.votes):
            raise ValueError('count shards disagree on number of classes')
        votes = tuple(a + b for a, b in zip(self.votes, other.votes))
        return SmoothingCounts(votes, self.total + other.total)

    def top_label(self):
        """Majority label with the lowest index breaking ties deterministically."""
        best_label = 0
        for label in range(1, len(self.votes)):
            if self.votes[label] > self.votes[best_label]:
                best_label = label
        return best_label
