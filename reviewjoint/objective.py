"""Joint full-batch negative log-likelihood and gradients w.r.t. logits.

Generative model
----------------
* The network emits class probabilities ``p_{i,k} = softmax(z_i)_k`` that
  describe the **true class** ``Y_i`` of each artifact.
* A review-conclusion record (复核结论) has a *known* true class ``y*`` and
  contributes the ordinary cross-entropy ``-log p_{y*}(x)``.
* A reviewer-annotation record ``(x_i, r_i, a_i)`` carries the label
  ``a_i`` assigned by reviewer ``r_i``.  Conditional on true class ``k`` the
  reviewer's annotation law is the shared vector ``q_{r_i,k}`` (shared across
  every station where that reviewer works), with a specified Dirichlet prior
  ``q_{r,k} ~ Dirichlet(alpha_{r,k})``.

Three closed-form treatments of the Dirichlet integral are provided:

``mode="mixture"`` (default, scalable, exact single-trial integral)
    Each annotation probability is integrated under its Dirichlet prior mean
    ``m_{r,k,a} = alpha_{r,k,a} / sum_j alpha_{r,k,j}`` and the unknown true
    class is marginalised by the network::

        L_rev = -sum_i log( sum_k p_{i,k} * m_{r_i,k,a_i} )

``mode="soft_dm"`` (pooled shared-q Dirichlet-multinomial evidence)
    For every reviewer x true-class cell the batch's soft annotation counts
    ``c_{r,k,j} = sum_{i:r_i=r} p_{i,k} 1[a_i=j]`` are pooled across all
    stations and the shared ``q`` is integrated once::

        L_rev = -sum_{r,k} [ log B(alpha_{r,k}+c_{r,k}) - log B(alpha_{r,k}) ]

``mode="exact"`` (the literal full-batch marginal, tiny batches only)
    Enumerates every latent true-class assignment of the review records and
    sums the product of network class probabilities and the hard-count
    Dirichlet-multinomial evidence of the pooled cells.  Used as an oracle and
    for small verification cases.

The returned gradients are analytic and are checked against central finite
differences in :mod:`reviewjoint.gradcheck`.
"""

from dataclasses import dataclass
from math import exp as _exp, log as _log

from .dirichlet import dm_logevidence, dm_logevidence_grad_counts
from .network import (mlp_backward, mlp_forward_batch, softmax_rows,
                      zero_layer_grads)
from .prior import coerce_prior

MODES = ('mixture', 'soft_dm', 'exact')
MAX_EXACT_ASSIGNMENTS = 100_000


def logsumexp(values):
    values = list(values)
    m = max(values)
    return m + _log(sum(_exp(v - m) for v in values))


@dataclass
class ObjectiveOutput:
    loss_review: float
    loss_gold: float
    d_review: list          # dL/d logits for review rows (N_R x K)
    d_gold: list            # dL/d logits for gold rows (N_G x K)


@dataclass
class LossResult:
    """Scalar full-batch loss plus gradients aligned with the MLP parameters."""

    loss: float
    gradients: list
    loss_review: float
    loss_gold: float
    mode: str
    reduction: str
    n_records: int

    def __iter__(self):
        # Convenience: ``loss, grads = joint_loss_and_gradients(...)``.
        yield self.loss
        yield self.gradients


# ---------------------------------------------------------------------------
# Branch gradients w.r.t. logits
# ---------------------------------------------------------------------------

def _gold_branch(data, logits_gold):
    if data.n_gold == 0:
        return 0.0, []
    probs = softmax_rows(logits_gold)
    loss = 0.0
    d = []
    for s, y in enumerate(data.gold_label):
        p = probs[s]
        loss -= _log(p[y])
        d.append([p[k] - (1.0 if k == y else 0.0) for k in range(data.k)])
    return loss, d


def _review_mixture(data, probs, prior):
    """Per-record Dirichlet-mean mixture; returns (loss, dlogits)."""
    k = data.k
    loss = 0.0
    d = []
    for i, z in enumerate(data.review_annotation):
        ri = data.reviewer_index[data.review_reviewer[i]]
        p = probs[i]
        log_terms = []
        means = []
        for cls in range(k):
            alpha_row = prior.row(ri, cls)
            alpha_total = sum(alpha_row)
            m = alpha_row[z] / alpha_total
            means.append(m)
            log_terms.append(_log(p[cls]) + _log(m))
        loss -= logsumexp(log_terms)
        # Posterior weight w_{i,k} = p_k m_k / sum_l p_l m_l (stable softmax
        # of log p + log m).
        w = softmax_rows([log_terms])[0]
        d.append([p[cls] - w[cls] for cls in range(k)])
    return loss, d


def _review_soft_dm(data, probs, prior):
    """Pooled soft-count Dirichlet-multinomial evidence; returns (loss, dlogits)."""
    k = data.k
    n_review = data.n_review
    n_reviewers = len(data.reviewer_ids)

    # c[ri][cls][label] soft counts, and per-record cell gradient h[i][cls].
    counts = [[[0.0] * k for _ in range(k)] for _ in range(n_reviewers)]
    for i, z in enumerate(data.review_annotation):
        ri = data.reviewer_index[data.review_reviewer[i]]
        p = probs[i]
        for cls in range(k):
            counts[ri][cls][z] += p[cls]

    loss = 0.0
    cell_grad = [[[0.0] * k for _ in range(k)] for _ in range(n_reviewers)]
    for ri in range(n_reviewers):
        for cls in range(k):
            alpha_row = prior.row(ri, cls)
            c = counts[ri][cls]
            loss -= dm_logevidence(c, alpha_row)
            g = dm_logevidence_grad_counts(c, alpha_row)
            for j in range(k):
                cell_grad[ri][cls][j] = g[j]

    d = []
    for i, z in enumerate(data.review_annotation):
        ri = data.reviewer_index[data.review_reviewer[i]]
        p = probs[i]
        h = [cell_grad[ri][cls][z] for cls in range(k)]
        ph = sum(p[cls] * h[cls] for cls in range(k))
        # dL/dz_l = p_l * (sum_k p_k h_k - h_l), because dL/dp_k = -h_k.
        d.append([p[l] * (ph - h[l]) for l in range(k)])
    return loss, d


def _review_exact(data, probs, prior):
    """Exact enumeration of latent true-class assignments (tiny batches)."""
    from itertools import product

    k = data.k
    n = data.n_review
    if n == 0:
        return 0.0, []
    n_assign = k ** n
    if n_assign > MAX_EXACT_ASSIGNMENTS:
        raise ValueError(
            f'exact mode enumerates {n_assign} assignments; reduce the batch or '
            f'use mode="mixture" or mode="soft_dm"')

    reviewer_of = [data.reviewer_index[r] for r in data.review_reviewer]
    annotation = data.review_annotation
    n_reviewers = len(data.reviewer_ids)

    log_terms = []
    assignments = []
    for assignment in product(range(k), repeat=n):
        log_t = 0.0
        counts = [[[0] * k for _ in range(k)] for _ in range(n_reviewers)]
        for i, cls in enumerate(assignment):
            log_t += _log(max(probs[i][cls], 1e-300))
            counts[reviewer_of[i]][cls][annotation[i]] += 1
        for ri in range(n_reviewers):
            for cls in range(k):
                alpha_row = prior.row(ri, cls)
                c = counts[ri][cls]
                if any(c):
                    log_t += dm_logevidence(c, alpha_row)
        log_terms.append(log_t)
        assignments.append(assignment)

    log_m = logsumexp(log_terms)
    loss = -log_m

    # Posterior marginal P(Y_i = cls | batch) from assignment weights.
    marginals = [[0.0] * k for _ in range(n)]
    for log_t, assignment in zip(log_terms, assignments):
        q = _exp(log_t - log_m)
        for i, cls in enumerate(assignment):
            marginals[i][cls] += q
    d = []
    for i in range(n):
        p = probs[i]
        d.append([p[l] - marginals[i][l] for l in range(k)])
    return loss, d


def review_branch(data, logits_review, prior, mode):
    """Compute the review-record NLL and ``dL/d logits``."""
    if data.n_review == 0:
        return 0.0, []
    probs = softmax_rows(logits_review)
    if mode == 'mixture':
        return _review_mixture(data, probs, prior)
    if mode == 'soft_dm':
        return _review_soft_dm(data, probs, prior)
    if mode == 'exact':
        return _review_exact(data, probs, prior)
    raise ValueError(f'unknown mode {mode!r}; expected one of {MODES}')


def objective_from_logits(data, logits_review, logits_gold, prior, mode):
    """Run both record branches given network output logits."""
    loss_rev, d_rev = review_branch(data, logits_review, prior, mode)
    loss_gold, d_gold = _gold_branch(data, logits_gold)
    return ObjectiveOutput(loss_rev, loss_gold, d_rev, d_gold)


def _scale_grad_tree(grads, factor):
    for d_w, d_b in grads:
        for row in d_w:
            for i in range(len(row)):
                row[i] *= factor
        for i in range(len(d_b)):
            d_b[i] *= factor


def joint_loss_and_gradients(data, network, prior, mode='mixture',
                              reduction='sum'):
    """Compute the full-batch joint NLL and gradients w.r.t. MLP parameters.

    Parameters
    ----------
    data:
        A :class:`~reviewjoint.data.JointData` built from stations and
        conclusions.
    network:
        A :class:`~reviewjoint.network.MLP` whose output width equals
        ``data.k``.
    prior:
        A :class:`~reviewjoint.prior.DirichletPrior`, a ``{reviewer: KxK}``
        mapping, or a bare ``K x K`` shared concentration matrix.
    mode:
        ``'mixture'`` (default), ``'soft_dm'`` or ``'exact'``; see module
        docstring.
    reduction:
        ``'sum'`` returns the literal full-batch negative log-likelihood and
        matching gradients; ``'mean'`` divides loss and gradients by the
        total number of records.

    Returns
    -------
    LossResult
        Iterable as ``(loss, gradients)``; ``gradients`` mirrors
        ``network.layers`` as ``[[dW_out_in, db_out], ...]``.
    """
    if reduction not in ('sum', 'mean'):
        raise ValueError("reduction must be 'sum' or 'mean'")
    if len(network.sizes) < 2 or network.sizes[-1] != data.k:
        raise ValueError(
            f'network output width {network.sizes[-1]} != data classes {data.k}')
    resolved = coerce_prior(prior, data)

    rev_logits, rev_cache = mlp_forward_batch(network, data.review_x)
    if data.n_gold:
        gold_logits, gold_cache = mlp_forward_batch(network, data.gold_x)
    else:
        gold_logits, gold_cache = [], None

    out = objective_from_logits(data, rev_logits, gold_logits, resolved, mode)
    loss = out.loss_review + out.loss_gold

    grads = zero_layer_grads(network)
    if out.d_review:
        mlp_backward(grads, network, rev_cache, out.d_review)
    if out.d_gold:
        mlp_backward(grads, network, gold_cache, out.d_gold)

    if reduction == 'mean':
        factor = 1.0 / data.n_records
        loss *= factor
        _scale_grad_tree(grads, factor)

    return LossResult(
        loss=loss,
        gradients=grads,
        loss_review=out.loss_review if reduction == 'sum' else out.loss_review / data.n_records,
        loss_gold=out.loss_gold if reduction == 'sum' else out.loss_gold / data.n_records,
        mode=mode,
        reduction=reduction,
        n_records=data.n_records,
    )


def loss_only(data, network, prior, mode='mixture', reduction='sum'):
    """Convenience wrapper returning just the scalar loss."""
    return joint_loss_and_gradients(
        data, network, prior, mode=mode, reduction=reduction).loss
