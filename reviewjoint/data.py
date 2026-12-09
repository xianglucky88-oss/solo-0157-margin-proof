"""Multi-station record containers.

Each :class:`Station` keeps its **raw features** and the **annotations**
produced at that station.  A reviewer is identified by a hashable id that is
identical across stations; the same id therefore denotes the same reviewer and
the shared annotation law.

A :class:`ReviewConclusions` bundle holds the records whose true class is known
from a separate review conclusion (复核结论).  Those records enter the joint
likelihood as known classes (standard cross-entropy).
"""

from dataclasses import dataclass, field
from typing import Any, Sequence


def _finite_number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{what} must be a real number, got {type(value).__name__}')
    fv = float(value)
    if fv != fv or fv in (float('inf'), float('-inf')):
        raise ValueError(f'{what} must be finite')
    return fv


def _rows(values, name, min_width=1):
    rows = tuple(tuple(_finite_number(v, f'{name}[{r}][{c}]')
                       for c, v in enumerate(row))
                 for r, row in enumerate(values))
    if not rows:
        raise ValueError(f'{name} must contain at least one record')
    width = len(rows[0])
    if width < min_width:
        raise ValueError(f'{name} rows must have at least {min_width} feature')
    if any(len(row) != width for row in rows):
        raise ValueError(f'{name} rows must all have the same width')
    return rows, width


def _labels(values, name, k=None):
    labels = tuple()
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{name}[{i}] must be an integer class label')
        if value < 0:
            raise ValueError(f'{name}[{i}] must be non-negative')
        if k is not None and value >= k:
            raise ValueError(f'{name}[{i}] = {value} is outside 0..{k - 1}')
        labels += (value,)
    if not labels:
        raise ValueError(f'{name} must contain at least one label')
    return labels


@dataclass(frozen=True)
class Station:
    """Raw features and annotations retained at one station."""

    station_id: Any
    features: Sequence[Sequence[float]]
    labels: Sequence[int]
    reviewers: Sequence[Any] | Any = None
    reviewer: Any = None

    def __post_init__(self):
        features, width = _rows(self.features, f'station {self.station_id!r} features')
        labels = _labels(self.labels, f'station {self.station_id!r} labels')
        if len(features) != len(labels):
            raise ValueError(
                f'station {self.station_id!r}: {len(features)} feature rows but '
                f'{len(labels)} labels')
        reviewers = self._resolve_reviewers(len(labels))
        object.__setattr__(self, 'features', features)
        object.__setattr__(self, 'labels', labels)
        object.__setattr__(self, 'reviewers', reviewers)
        object.__setattr__(self, 'feature_width', width)

    def _resolve_reviewers(self, n):
        if self.reviewers is None and self.reviewer is None:
            return ('default-reviewer',) * n
        if self.reviewers is not None:
            if isinstance(self.reviewers, (str, bytes)) or not isinstance(
                    self.reviewers, Sequence):
                reviewers = (self.reviewers,) * n
            else:
                reviewers = tuple(self.reviewers)
                if len(reviewers) != n:
                    raise ValueError(
                        f'station {self.station_id!r}: {n} records but '
                        f'{len(reviewers)} reviewer ids')
            return reviewers
        return (self.reviewer,) * n


@dataclass(frozen=True)
class ReviewConclusions:
    """Records with a verified true class (复核结论)."""

    features: Sequence[Sequence[float]]
    labels: Sequence[int]

    def __post_init__(self):
        features, width = _rows(self.features, 'conclusion features')
        labels = _labels(self.labels, 'conclusion labels')
        if len(features) != len(labels):
            raise ValueError(
                f'conclusions: {len(features)} feature rows but {len(labels)} labels')
        object.__setattr__(self, 'features', features)
        object.__setattr__(self, 'labels', labels)
        object.__setattr__(self, 'feature_width', width)


@dataclass(frozen=True)
class JointData:
    """Flattened, validated view of all stations plus conclusion records.

    The original :class:`Station` objects are retained in ``stations`` so each
    station keeps its raw features and annotations; the flattened arrays are
    only the training-ready indexing.
    """

    k: int
    feature_width: int
    review_x: tuple
    review_annotation: tuple
    review_reviewer: tuple
    review_station: tuple
    reviewer_ids: tuple
    reviewer_index: dict
    gold_x: tuple
    gold_label: tuple
    stations: tuple
    conclusions: Any = None

    @property
    def n_review(self):
        return len(self.review_annotation)

    @property
    def n_gold(self):
        return len(self.gold_label)

    @property
    def n_records(self):
        return self.n_review + self.n_gold


def _infer_k(stations, conclusions, classes):
    max_label = -1
    for st in stations:
        max_label = max(max_label, max(st.labels))
    if conclusions is not None:
        max_label = max(max_label, max(conclusions.labels))
    if classes is None:
        if max_label < 0:
            raise ValueError('cannot infer the number of classes from empty labels')
        return max_label + 1
    if isinstance(classes, bool) or not isinstance(classes, int) or classes < 2:
        raise ValueError('classes must be an integer >= 2')
    if max_label >= classes:
        raise ValueError(f'label {max_label} is outside {classes} classes')
    return classes


def build_joint_data(stations, conclusions=None, classes=None):
    """Pool stations and review conclusions into a :class:`JointData`.

    Reviewer ids are mapped to indices in first-seen order while walking the
    stations in the given order; ids shared across stations get one index,
    which is what makes the annotation law shared across stations.
    """
    stations = tuple(stations)
    if not stations:
        raise ValueError('at least one station is required')
    if conclusions is not None and not isinstance(conclusions, ReviewConclusions):
        conclusions = ReviewConclusions(conclusions[0], conclusions[1])

    k = _infer_k(stations, conclusions, classes)
    width = stations[0].feature_width
    for st in stations:
        if st.feature_width != width:
            raise ValueError(
                f'station {st.station_id!r} has feature width '
                f'{st.feature_width}, expected {width}')
        for lab in st.labels:
            if lab >= k:
                raise ValueError(
                    f'station {st.station_id!r} label {lab} outside {k} classes')
    if conclusions is not None and conclusions.feature_width != width:
        raise ValueError(
            f'conclusion feature width {conclusions.feature_width} does not '
            f'match station width {width}')

    reviewer_ids = []
    reviewer_index = {}
    review_x = []
    review_annotation = []
    review_reviewer = []
    review_station = []
    for st in stations:
        for x, z, rid in zip(st.features, st.labels, st.reviewers):
            if rid not in reviewer_index:
                reviewer_index[rid] = len(reviewer_ids)
                reviewer_ids.append(rid)
            review_x.append(x)
            review_annotation.append(z)
            review_reviewer.append(rid)
            review_station.append(st.station_id)

    gold_x = tuple(conclusions.features) if conclusions is not None else ()
    gold_label = tuple(conclusions.labels) if conclusions is not None else ()

    return JointData(
        k=k,
        feature_width=width,
        review_x=tuple(review_x),
        review_annotation=tuple(review_annotation),
        review_reviewer=tuple(review_reviewer),
        review_station=tuple(review_station),
        reviewer_ids=tuple(reviewer_ids),
        reviewer_index=reviewer_index,
        gold_x=gold_x,
        gold_label=gold_label,
        stations=stations,
        conclusions=conclusions,
    )
