"""Worker reports and the order-independent smoothing aggregator.

Two report shapes reflect two deployment styles:

* :class:`LabelShard` - the ordered votes of one contiguous index range, used
  when one ordered sample batch is handed to different workers.  Individual
  votes travel with their positions, so the aggregator slices the prefix at
  every checkpoint boundary and reproduces a centralized run exactly,
  including early stopping at the earliest certifying checkpoint.
* :class:`CountShard` - a local histogram over one contiguous range, used when
  workers only return tallies and may report in any order.  A histogram cannot
  be split, so count-shard boundaries must line up with checkpoint sample
  counts; each worker can still own any disjoint union of such ranges.

All merging is by index interval, never by arrival position.  The verdict is a
deterministic function of the additive vote totals, so report order cannot
change the conclusion, and both shapes agree with the centralized rule at the
checkpoints they cover.
"""
from dataclasses import dataclass

from .smoothing_counts import SmoothingCounts
from .smoothing_rule import smoothing_rule
from .smoothing_schedule import Checkpoint
from .verdict import Status


@dataclass(frozen=True, slots=True)
class LabelShard:
    """Ordered labels covering the half-open range [start, stop)."""
    start: int
    stop: int
    labels: tuple[int, ...]

    def __post_init__(self):
        if type(self.start) is not int or type(self.stop) is not int:
            raise ValueError('shard bounds must be integers')
        if self.start < 0 or self.stop < self.start:
            raise ValueError('shard range must satisfy 0 <= start <= stop')
        if len(self.labels) != self.stop - self.start:
            raise ValueError('label shard length does not match index range')

    def prefix_counts(self, classes, cut):
        """Votes for [start, cut); requires cut to lie inside the shard."""
        if not self.start <= cut <= self.stop:
            raise ValueError('prefix cut lies outside the label shard')
        return SmoothingCounts.from_labels(self.labels[:cut - self.start], classes)

    def counts(self, classes):
        return SmoothingCounts.from_labels(self.labels, classes)


@dataclass(frozen=True, slots=True)
class CountShard:
    """Local vote histogram covering the half-open range [start, stop)."""
    start: int
    stop: int
    counts: SmoothingCounts

    def __post_init__(self):
        if type(self.start) is not int or type(self.stop) is not int:
            raise ValueError('shard bounds must be integers')
        if self.start < 0 or self.stop < self.start:
            raise ValueError('shard range must satisfy 0 <= start <= stop')
        if sum(self.counts.votes) != self.stop - self.start:
            raise ValueError('count shard total does not match index range')


@dataclass(slots=True)
class _Entry:
    """A stored shard; label shards remember their ordered votes."""
    start: int
    stop: int
    counts: SmoothingCounts
    labels: tuple[int, ...] | None


class SmoothingAggregator:
    """Merge worker reports and apply checkpoints as coverage advances."""

    def __init__(self, schedule, classes, sigma, *, expect_from=0):
        self._checkpoints = tuple(schedule)
        if not self._checkpoints:
            raise ValueError('smoothing schedule must contain checkpoints')
        if any(not isinstance(point, Checkpoint) for point in self._checkpoints):
            raise ValueError('schedule entries must be Checkpoint instances')
        if any(left.samples >= right.samples
               for left, right in zip(self._checkpoints, self._checkpoints[1:])):
            raise ValueError('checkpoint sample counts must be strictly increasing')
        if type(expect_from) is not int or expect_from < 0:
            raise ValueError('coverage start must be a nonnegative integer')
        if type(classes) is not int or classes < 2:
            raise ValueError('smoothing needs at least two output classes')
        if not sigma > 0:
            raise ValueError('Gaussian sigma must be finite and positive')
        self._classes = classes
        self._sigma = float(sigma)
        self._origin = expect_from
        self._entries: list[_Entry] = []
        self._consumed = expect_from
        self._prefix = SmoothingCounts.zeros(classes)
        self._closed_early = False
        self.verdicts: tuple = ()
        self.verdict = None

    @property
    def covered(self):
        """Highest index covered contiguously from the consumed frontier."""
        frontier = self._consumed
        for entry in self._entries:
            if entry.start != frontier:
                break
            frontier = entry.stop
        return frontier

    def _insert(self, start, stop, counts, labels):
        if start < self._origin:
            raise ValueError('shard starts before the expected coverage origin')
        if start < self._consumed:
            raise ValueError('worker reports overlap on already consumed indices')
        entry = _Entry(start, stop, counts, labels)
        for position, existing in enumerate(self._entries):
            if start < existing.start:
                if stop > existing.start:
                    raise ValueError('worker reports overlap on the same indices')
                self._entries.insert(position, entry)
                break
            if start < existing.stop:
                raise ValueError('worker reports overlap on the same indices')
        else:
            self._entries.append(entry)

    def add_labels(self, shard):
        if not isinstance(shard, LabelShard):
            raise ValueError('add_labels expects a LabelShard')
        self._insert(shard.start, shard.stop, shard.counts(self._classes), tuple(shard.labels))
        return self._evaluate()

    def add_counts(self, shard):
        if not isinstance(shard, CountShard):
            raise ValueError('add_counts expects a CountShard')
        if len(shard.counts.votes) != self._classes:
            raise ValueError('count shard disagrees on number of classes')
        self._insert(shard.start, shard.stop, shard.counts, None)
        return self._evaluate()

    def _evaluate(self):
        while self.verdict is None:
            index = len(self.verdicts)
            if index >= len(self._checkpoints):
                break
            checkpoint = self._checkpoints[index]
            if self.covered < checkpoint.samples:
                break
            self._consume_until(checkpoint.samples)
            outcome = smoothing_rule(self._prefix, checkpoint.alpha, self._sigma)
            self.verdicts = (*self.verdicts, outcome)
            if outcome.certified():
                self.verdict = outcome
        return self.verdict

    def _consume_until(self, target):
        """Fold covered vote totals into the running prefix up to ``target``."""
        while self._consumed < target:
            entry = self._entries[0]
            if entry.start != self._consumed:
                raise ValueError('checkpoint is not fully covered yet')
            if entry.labels is not None and entry.stop > target:
                # Ordered votes can be sliced exactly at the checkpoint.
                partial_labels = entry.labels[:target - entry.start]
                partial = SmoothingCounts.from_labels(partial_labels, self._classes)
                remainder = entry.labels[target - entry.start:]
                self._prefix = self._prefix.add(partial)
                self._entries[0] = _Entry(
                    target, entry.stop, SmoothingCounts.from_labels(remainder, self._classes),
                    tuple(remainder))
                self._consumed = target
            elif entry.stop == target:
                self._prefix = self._prefix.add(entry.counts)
                self._consumed = entry.stop
                self._entries.pop(0)
            elif entry.labels is not None:
                self._prefix = self._prefix.add(entry.counts)
                self._consumed = entry.stop
                self._entries.pop(0)
            else:
                raise ValueError(
                    'checkpoint falls inside a histogram shard; align CountShard '
                    'boundaries to checkpoints or use LabelShard')

    def stop(self):
        """Mark evaluation as ended before the full budget (e.g. certified)."""
        self._closed_early = True
        return self.finish()

    def finish(self):
        """Close evaluation; abstain if the budget is spent without a report."""
        if self.verdict is not None:
            return self.verdict
        final_samples = self._checkpoints[-1].samples
        if not self._closed_early and self._consumed < final_samples:
            raise ValueError('missing stream indices before the inference budget')
        self._evaluate()
        if self.verdict is None:
            last = self.verdicts[-1]
            self.verdict = type(last)(Status.UNKNOWN, None, last.samples, last.alpha,
                                      last.probability_lower_bound, None)
            self.verdicts = (*self.verdicts[:-1], self.verdict)
        return self.verdict
