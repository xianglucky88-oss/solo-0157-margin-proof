"""Runnable demonstration of multi-station reviewer joint training.

Mirrors the workspace ``example.py`` convention:

    python3 -B example_reviewjoint.py                # run every workflow
    python3 -B example_reviewjoint.py joint_training # run one workflow

The scenario follows the task brief: the same reviewers label artifacts at
several stations (reviewer ids are shared across stations), some artifacts
have review conclusions with known true classes, the network's softmax gives
the true-class probabilities, and each reviewer's annotation law is integrated
under a caller-specified Dirichlet prior.  The delivered quantities are the
full-batch joint negative log-likelihood and the gradients w.r.t. the network
parameters (verified here by central finite differences and by training).
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reviewjoint import (  # noqa: E402
    DirichletPrior, ReviewConclusions, Station, Trainer,
    build_joint_data, dm_logevidence, max_gradient_error,
    init_mlp, mlp_accuracy, joint_loss_and_gradients,
)

K = 3
D = 4
MEANS = ((1.8, 0.0, 0.0, 0.0),
         (-1.8, 0.0, 0.0, 0.0),
         (0.0, 1.8, 0.0, 0.0))
# True reviewer annotation laws Q[r][true_class][observed_label] (kept only to
# generate the synthetic world and to score held-out truth).
TRUE_Q = {
    'r1': ((0.85, 0.10, 0.05),
           (0.12, 0.82, 0.06),
           (0.05, 0.10, 0.85)),
    'r2': ((0.65, 0.25, 0.10),
           (0.20, 0.65, 0.15),
           (0.10, 0.25, 0.65)),
    'r3': ((0.75, 0.15, 0.10),
           (0.15, 0.75, 0.10),
           (0.10, 0.20, 0.70)),
}
# The *specified* Dirichlet priors alpha[r][k][j] (fixed during training).
PRIOR_ALPHA = {
    'r1': tuple(tuple(1.0 + 8.0 * v for v in row) for row in TRUE_Q['r1']),
    'r2': tuple(tuple(1.0 + 6.0 * v for v in row) for row in TRUE_Q['r2']),
    'r3': tuple(tuple(1.0 + 7.0 * v for v in row) for row in TRUE_Q['r3']),
}
STATION_REVIEWERS = (('r1', 'r2'), ('r1', 'r3'), ('r2', 'r3'))


def _sample_feature(rng, y, sigma=0.45):
    return tuple(MEANS[y][j] + rng.gauss(0.0, sigma) for j in range(D))


def build_scenario(seed=7, per_station=24, n_conclusions=18, n_held=240):
    """Build three stations with shared reviewers plus conclusion records."""
    rng = random.Random(seed)
    stations = []
    station_reviewer_map = {}
    review_truth = []
    for s, reviewer_pool in enumerate(STATION_REVIEWERS):
        sid = f'station-{s + 1}'
        xs, zs, rids, ys = [], [], [], []
        for _ in range(per_station):
            y = rng.randrange(K)
            rid = rng.choice(reviewer_pool)
            z = rng.choices(range(K), weights=TRUE_Q[rid][y])[0]
            xs.append(_sample_feature(rng, y))
            zs.append(z)
            rids.append(rid)
            ys.append(y)
        stations.append(Station(sid, xs, zs, reviewers=rids))
        station_reviewer_map[sid] = sorted(set(rids))
        review_truth.extend(ys)

    gx, gy = [], []
    for _ in range(n_conclusions):
        y = rng.randrange(K)
        gx.append(_sample_feature(rng, y))
        gy.append(y)
    conclusions = ReviewConclusions(gx, gy)

    held_y = [0] * (n_held // K) + [1] * (n_held // K) + [2] * (n_held // K)
    rng.shuffle(held_y)
    held_x = [_sample_feature(rng, y) for y in held_y]

    data = build_joint_data(stations, conclusions, classes=K)
    prior = DirichletPrior.per_reviewer(PRIOR_ALPHA, k=K)
    return {
        'data': data, 'prior': prior, 'stations': stations,
        'station_reviewer_map': station_reviewer_map,
        'held_x': held_x, 'held_y': held_y, 'review_truth': review_truth,
    }


def gradient_check():
    """Analytic gradients vs central finite differences for every mode."""
    # Tiny batch so the exact enumeration mode (K^N assignments) is tractable.
    scenario = build_scenario(seed=11, per_station=2, n_conclusions=2, n_held=6)
    data, prior = scenario['data'], scenario['prior']
    net = init_mlp((D, 6, K), seed=123)
    report = {}
    for mode in ('mixture', 'soft_dm', 'exact'):
        mae, mre, _, _ = max_gradient_error(net, data, prior, mode=mode, eps=1e-6)
        report[mode] = {'max_abs_grad_error': mae, 'max_rel_grad_error': mre}
    return report


def dirichlet_integration():
    """Show the closed-form Dirichlet-multinomial integral on a cell."""
    alpha = PRIOR_ALPHA['r1'][0]  # reviewer r1, true class 0
    counts = (12, 3, 1)           # pooled annotations across stations
    evidence = dm_logevidence(counts, alpha)
    mean = tuple(a / sum(alpha) for a in alpha)
    return {
        'reviewer': 'r1', 'true_class': 0,
        'dirichlet_alpha': list(alpha),
        'pooled_annotation_counts': list(counts),
        'prior_mean_annotation_probability': [round(v, 6) for v in mean],
        'integrated_log_evidence': evidence,
        'integrated_evidence': __import__('math').exp(evidence),
    }


def joint_training():
    """Train the network on the full joint batch and report the learning curve."""
    scenario = build_scenario()
    data, prior = scenario['data'], scenario['prior']
    trainer = Trainer(data, prior, sizes=(D, 12, K), seed=21,
                      mode='mixture', reduction='mean',
                      optimizer='adam', lr=0.03)
    acc_before = mlp_accuracy(trainer.network, scenario['held_x'], scenario['held_y'])
    first = trainer.evaluate()
    history = trainer.fit(epochs=250)
    acc_after = mlp_accuracy(trainer.network, scenario['held_x'], scenario['held_y'])
    final = trainer.evaluate()

    # Gradient sanity at the trained point (analytic vs finite differences).
    mae, mre, _, _ = max_gradient_error(
        trainer.network, data, prior, mode='mixture', eps=1e-6)

    return {
        'stations': [
            {'station_id': st.station_id,
             'records': len(st.labels),
             'reviewers': sorted(set(st.reviewers)),
             'raw_feature_width': st.feature_width}
            for st in scenario['stations']
        ],
        'shared_reviewers': list(data.reviewer_ids),
        'review_records': data.n_review,
        'conclusion_records': data.n_gold,
        'loss_before': first.loss,
        'loss_after': final.loss,
        'loss_review_after': final.loss_review,
        'loss_conclusion_after': final.loss_gold,
        'heldout_true_class_accuracy_before': acc_before,
        'heldout_true_class_accuracy_after': acc_after,
        'gradient_check_max_abs_error_at_trained_point': mae,
        'gradient_check_max_rel_error_at_trained_point': mre,
        'loss_curve': [round(v, 6) for v in history.losses[::25]],
    }


def pooled_dm_training():
    """Train with the pooled shared-q Dirichlet-multinomial objective."""
    scenario = build_scenario(seed=13, per_station=16, n_conclusions=12, n_held=120)
    data, prior = scenario['data'], scenario['prior']
    trainer = Trainer(data, prior, sizes=(D, 10, K), seed=31,
                      mode='soft_dm', reduction='mean',
                      optimizer='adam', lr=0.02)
    before = trainer.evaluate().loss
    trainer.fit(epochs=180)
    after = trainer.evaluate().loss
    acc = mlp_accuracy(trainer.network, scenario['held_x'], scenario['held_y'])
    return {'mode': 'soft_dm', 'loss_before': before, 'loss_after': after,
            'heldout_accuracy_after': acc}


def exact_batch_oracle():
    """Tiny batch: exact latent-assignment marginal and its gradient check."""
    from itertools import product
    from reviewjoint.network import mlp_forward_batch, softmax_rows
    import math

    stations = [
        Station('A', [(0.10, 0.20), (0.30, -0.10)],
                [0, 1], reviewers=['r1', 'r1']),
        Station('B', [(0.50, 0.00), (-0.40, 0.30)],
                [1, 0], reviewers=['r1', 'r2']),
    ]
    data = build_joint_data(stations, None, classes=2)
    prior = DirichletPrior.per_reviewer(
        {'r1': ((2.0, 1.0), (1.0, 2.0)),
         'r2': ((3.0, 1.0), (1.0, 3.0))}, k=2)
    net = init_mlp((2, 6, 2), seed=5)
    result = joint_loss_and_gradients(data, net, prior, mode='exact')
    mae, mre, _, _ = max_gradient_error(net, data, prior, mode='exact')

    # Independent oracle enumeration.
    logits, _ = mlp_forward_batch(net, data.review_x)
    probs = softmax_rows(logits)
    rindex = data.reviewer_index
    reviewers = [rindex[r] for r in data.review_reviewer]
    alpha_map = {'r1': ((2.0, 1.0), (1.0, 2.0)),
                 'r2': ((3.0, 1.0), (1.0, 3.0))}
    total = 0.0
    for assignment in product(range(2), repeat=data.n_review):
        term = 1.0
        counts = [[[0, 0] for _ in range(2)] for _ in data.reviewer_ids]
        for i, cls in enumerate(assignment):
            term *= probs[i][cls]
            counts[reviewers[i]][cls][data.review_annotation[i]] += 1
        for ri, rid in enumerate(data.reviewer_ids):
            for cls in range(2):
                c = counts[ri][cls]
                if sum(c):
                    from reviewjoint.dirichlet import dm_logevidence
                    term *= math.exp(dm_logevidence(c, alpha_map[rid][cls]))
        total += term
    oracle_loss = -math.log(total)
    return {'exact_loss': result.loss, 'oracle_loss': oracle_loss,
            'abs_difference': abs(result.loss - oracle_loss),
            'gradient_max_abs_error': mae,
            'assignments_enumerated': 2 ** data.n_review}


def margin_network():
    """Drive the workspace's existing marginproof.Network with the new loss."""
    from marginproof import Dense, Network, Relu, classify
    from reviewjoint import (margin_network_vector,
                            margin_network_with_vector,
                            marginproof_joint_loss_and_gradients, margin_train)

    rng = random.Random(41)
    means = ((1.7, 0.0), (-1.7, 0.0))

    def sample2(y):
        return (means[y][0] + rng.gauss(0, 0.4),
                means[y][1] + rng.gauss(0, 0.4))

    xs, zs = [], []
    for _ in range(24):
        y = rng.randrange(2)
        xs.append(sample2(y))
        zs.append(rng.choices((0, 1), weights=((0.9, 0.1), (0.15, 0.85))[y])[0])
    station = Station('margin-station', xs, zs, reviewers=['r1'] * len(xs))
    conclusions = ReviewConclusions(
        [sample2(y) for y in ([0] * 10 + [1] * 10)], [0] * 10 + [1] * 10)
    data = build_joint_data([station], conclusions, classes=2)
    prior = DirichletPrior.per_reviewer(
        {'r1': ((3.0, 1.0), (1.0, 3.0))}, k=2)

    net = Network(2, (
        Dense('h', 'input', ((0.5, -0.5), (0.3, 0.4)), (0.0, 0.0)),
        Relu('gate', 'h'),
        Dense('logits', 'gate', ((0.9, -0.9), (0.4, 0.6)), (0.0, 0.0)),
    ), 'logits')

    # Finite-difference check of the adapter gradients through the frozen graph.
    result = marginproof_joint_loss_and_gradients(net, data, prior)
    analytic = []
    for node in net.nodes:
        if hasattr(node, 'weights'):
            d_w, d_b = result.gradients[node.name]
            for row in d_w:
                analytic.extend(row)
            analytic.extend(d_b)
    v0 = margin_network_vector(net)
    fd = []
    eps = 1e-6
    for i in range(len(v0)):
        vp = v0[:]
        vp[i] += eps
        lp = marginproof_joint_loss_and_gradients(
            margin_network_with_vector(net, vp), data, prior).loss
        vm = v0[:]
        vm[i] -= eps
        lm = marginproof_joint_loss_and_gradients(
            margin_network_with_vector(net, vm), data, prior).loss
        fd.append((lp - lm) / (2 * eps))
    grad_error = max(abs(a - b) for a, b in zip(analytic, fd))

    held_y = [0] * 60 + [1] * 60
    held_x = [sample2(y) for y in held_y]
    acc_before = sum(classify(net, x) == y for x, y in zip(held_x, held_y)) / len(held_y)

    trained, losses = margin_train(net, data, prior, steps=160, lr=0.03,
                                   mode='mixture', reduction='mean')
    acc_after = sum(classify(trained, x) == y for x, y in zip(held_x, held_y)) / len(held_y)
    return {
        'network': 'marginproof.Network(Dense-ReLU-Dense)',
        'gradient_check_max_abs_error': grad_error,
        'loss_before': losses[0], 'loss_after': losses[-1],
        'heldout_accuracy_before': acc_before,
        'heldout_accuracy_after': acc_after,
    }


WORKFLOWS = {
    work.__name__: work for work in (
        gradient_check, dirichlet_integration, joint_training,
        pooled_dm_training, exact_batch_oracle, margin_network)
}


if __name__ == '__main__':
    selected = sys.argv[1:] or list(WORKFLOWS)
    unknown = [name for name in selected if name not in WORKFLOWS]
    if unknown:
        print(f'unknown workflow(s): {unknown}; available: {list(WORKFLOWS)}',
              file=sys.stderr)
        sys.exit(2)
    print(json.dumps({name: WORKFLOWS[name]() for name in selected},
                     ensure_ascii=False, indent=2, allow_nan=False))
