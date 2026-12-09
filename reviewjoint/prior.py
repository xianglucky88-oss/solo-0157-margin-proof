"""Specified Dirichlet priors over reviewer annotation-probability rows.

A prior is indexed by reviewer id and true class::

    alpha[reviewer][true_class][observed_label] = concentration (> 0)

The same reviewer id at different stations resolves to the same prior row and,
in the pooled objective, to the same shared annotation law.
"""

from dataclasses import dataclass, field
from typing import Any, Mapping


def _as_matrix(value, k, name):
    """Normalise a K x K nested sequence into a tuple of float tuples."""
    try:
        rows = tuple(tuple(float(v) for v in row) for row in value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a K x K matrix of numbers') from exc
    if len(rows) != k or any(len(row) != k for row in rows):
        raise ValueError(f'{name} must have shape ({k}, {k})')
    if any(a <= 0.0 for row in rows for a in row):
        raise ValueError(f'{name} entries must be strictly positive')
    return rows


@dataclass(frozen=True)
class DirichletPrior:
    """A specified Dirichlet prior.

    Two construction styles are supported:

    * :meth:`confusion` -- one shared ``K x K`` concentration matrix
      ``alpha[k][j]`` (true class k, observed label j) used for every
      reviewer;
    * :meth:`per_reviewer` -- an explicit mapping ``reviewer_id -> K x K``
      matrix, so each reviewer can have their own prior annotation law.

    Raw nested mappings are also accepted by :func:`coerce_prior`.
    """

    k: int
    matrices: Mapping[Any, tuple[tuple[float, ...], ...]] = field(default_factory=dict)
    shared: tuple[tuple[float, ...], ...] | None = None

    @classmethod
    def uniform(cls, k, concentration=1.0, reviewer_ids=()):
        """All entries equal to ``concentration`` (a symmetric Dirichlet)."""
        concentration = float(concentration)
        if concentration <= 0.0:
            raise ValueError('concentration must be positive')
        matrix = tuple((concentration,) * k for _ in range(k))
        ids = tuple(reviewer_ids)
        matrices = {rid: matrix for rid in ids} if ids else {}
        return cls(k=k, matrices=matrices, shared=matrix if not ids else None)

    @classmethod
    def confusion(cls, matrix, reviewer_ids=()):
        """Use one K x K confusion-shaped concentration matrix for all reviewers."""
        k = len(matrix) if not isinstance(matrix, int) else matrix
        rows = _as_matrix(matrix, k, 'alpha matrix')
        ids = tuple(reviewer_ids)
        matrices = {rid: rows for rid in ids} if ids else {}
        # If explicit reviewer ids are supplied and every one maps to the same
        # matrix, keep it as the shared fallback too.
        return cls(k=k, matrices=matrices, shared=rows)

    @classmethod
    def per_reviewer(cls, mapping, k=None):
        """Build from ``{reviewer_id: K x K alpha matrix}``."""
        if not isinstance(mapping, Mapping) or not mapping:
            raise ValueError('per_reviewer requires a non-empty mapping')
        matrices = {}
        inferred_k = k
        for rid, matrix in mapping.items():
            if inferred_k is None:
                inferred_k = len(matrix)
            matrices[rid] = _as_matrix(matrix, inferred_k, f'alpha[{rid!r}]')
        return cls(k=inferred_k, matrices=matrices, shared=None)

    def matrix_for(self, reviewer_id):
        if reviewer_id in self.matrices:
            return self.matrices[reviewer_id]
        if self.shared is not None:
            return self.shared
        raise KeyError(f'no Dirichlet prior specified for reviewer {reviewer_id!r}')


@dataclass(frozen=True)
class ResolvedPrior:
    """Prior aligned to a :class:`~reviewjoint.data.JointData` reviewer order."""

    k: int
    # alpha_by_index[reviewer_index][true_class][observed_label]
    alpha_by_index: tuple[tuple[tuple[float, ...], ...], ...]

    def row(self, reviewer_index, true_class):
        return self.alpha_by_index[reviewer_index][true_class]


def coerce_prior(prior, data):
    """Validate/normalise a prior against a :class:`JointData`."""
    k = data.k
    if isinstance(prior, DirichletPrior):
        resolved_k = prior.k
        if resolved_k != k:
            raise ValueError(f'prior has K={resolved_k} but data has K={k}')
        alpha = tuple(
            tuple(prior.matrix_for(rid)[tc] for tc in range(k))
            for rid in data.reviewer_ids
        )
        return ResolvedPrior(k=k, alpha_by_index=alpha)

    if isinstance(prior, Mapping):
        # {reviewer_id: K x K matrix}
        try:
            dp = DirichletPrior.per_reviewer(prior, k=k)
        except ValueError:
            # Maybe a single K x K matrix was passed as a mapping keyed by ints?
            raise
        alpha = tuple(
            tuple(dp.matrix_for(rid)[tc] for tc in range(k))
            for rid in data.reviewer_ids
        )
        return ResolvedPrior(k=k, alpha_by_index=alpha)

    # A bare K x K matrix is a shared prior for every reviewer.
    matrix = _as_matrix(prior, k, 'alpha')
    alpha = tuple(tuple(matrix[tc] for tc in range(k))
                  for _ in data.reviewer_ids)
    return ResolvedPrior(k=k, alpha_by_index=alpha)
