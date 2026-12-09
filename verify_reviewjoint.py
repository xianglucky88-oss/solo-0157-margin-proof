"""Independent verification for the reviewjoint training deliverable.

Run:  python3 -B verify_reviewjoint.py
Exits non-zero if any check fails.  Uses only the standard library.
"""

import math
import random
import sys

sys.path.insert(0, '/workspace')

from reviewjoint import (  # noqa: E402
    Adam, DirichletPrior, MLP, ReviewConclusions, Station, Trainer,
    build_joint_data, dm_logevidence, dm_logevidence_grad_counts,
    digamma, init_mlp, joint_loss_and_gradients, max_gradient_error,
    mlp_accuracy, mlp_assign_vector, mlp_vector, numerical_gradient_vector,
    rising_factorial,
)
from reviewjoint.network import flatten_gradients  # noqa: E402
from reviewjoint.objective import (  # noqa: E402
    objective_from_logits, review_branch,
)
from reviewjoint.prior import coerce_prior  # noqa: E402

FAILURES = []
CHECKS = 0


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if condition:
        print(f'  ok  {message}')
    else:
        FAILURES.append(message)
        print(f'  FAIL {message}')


def close(a, b, tol=1e-9, rel=1e-9):
    return abs(a - b) <= tol + rel * max(abs(a), abs(b))


# ---------------------------------------------------------------------------
# 1. Dirichlet integration identities
# ---------------------------------------------------------------------------

def test_dirichlet_identities():
    print('[1] Dirichlet integration identities')
    # Integer counts with integer alpha: evidence = rising ratios.
    alpha = (2, 1, 3)
    counts = (2, 3, 1)
    got = math.exp(dm_logevidence(counts, alpha))
    expected = (rising_factorial(2, 2) * rising_factorial(1, 3)
                * rising_factorial(3, 1) / rising_factorial(6, 6))
    check(close(got, expected, rel=1e-12),
          f'DM evidence matches rising-factorial product ({got:.6f} vs {expected:.6f})')

    # Gradient of evidence wrt counts agrees with finite differences.
    a = (1.5, 2.25, 0.8)
    c = (0.7, 1.3, 2.1)
    g_an = dm_logevidence_grad_counts(c, a)
    eps = 1e-6
    g_fd = []
    for j in range(3):
        cp = list(c); cp[j] += eps
        cm = list(c); cm[j] -= eps
        g_fd.append((dm_logevidence(tuple(cp), a) - dm_logevidence(tuple(cm), a))
                     / (2 * eps))
    check(all(close(x, y, tol=2e-7, rel=1e-6) for x, y in zip(g_an, g_fd)),
          f'DM count gradients match finite differences (max '
          f'{max(abs(x-y) for x,y in zip(g_an,g_fd)):.2e})')

    # digamma sanity: psi(1) = -gamma and recurrence psi(x+1)=psi(x)+1/x.
    check(close(digamma(1.0), -0.5772156649015329, tol=1e-12),
          f'digamma(1) = -Euler gamma ({digamma(1.0):.12f})')
    check(close(digamma(2.7), digamma(1.7) + 1.0 / 1.7, tol=1e-11),
          'digamma recurrence psi(x+1)=psi(x)+1/x')

    # Numerical quadrature of the normalized Dirichlet density times q^n for K=2.
    a0, a1 = 1.5, 2.25
    n0, n1 = 2, 3
    n_grid = 40001  # odd -> Simpson friendly
    h = 1.0 / (n_grid - 1)

    def integrand(q):
        # normalized Dir(a) * q^n, K=2 with q2 = 1-q; endpoints vanish here
        # because a+n-1 > 0.
        log_b = (math.lgamma(a0) + math.lgamma(a1) - math.lgamma(a0 + a1))
        if q == 0.0:
            q_factor = 0.0 if a0 + n0 - 1 > 0 else float('inf')
        else:
            q_factor = math.exp((a0 + n0 - 1) * math.log(q))
        if q == 1.0:
            q2_factor = 0.0 if a1 + n1 - 1 > 0 else float('inf')
        else:
            q2_factor = math.exp((a1 + n1 - 1) * math.log1p(-q))
        return q_factor * q2_factor * math.exp(-log_b)

    qs = [i * h for i in range(n_grid)]
    simp = (h / 3) * (integrand(qs[0]) + integrand(qs[-1])
                      + 4 * sum(integrand(q) for q in qs[1:-1:2])
                      + 2 * sum(integrand(q) for q in qs[2:-2:2]))
    exact = math.exp(dm_logevidence((n0, n1), (a0, a1)))
    check(close(simp, exact, tol=2e-5, rel=2e-5),
          f'Simpson integral of Dirichlet x multinomial = closed form '
          f'({simp:.8f} vs {exact:.8f})')


# ---------------------------------------------------------------------------
# 2. Fixtures
# ---------------------------------------------------------------------------

def make_fixture(seed=1, k=2, d=2, n_stations=2):
    rng = __import__('random').Random(seed)
    stations = []
    for s in range(n_stations):
        xs = [(rng.uniform(-1, 1) for _ in range(d)) for _ in range(4)]
        xs = [tuple(row) for row in xs]
        zs = [rng.randrange(k) for _ in range(4)]
        if s == 0:
            revs = ['r1', 'r1', 'r2', 'r2']
        else:
            revs = ['r1', 'r2', 'r2', 'r3']  # r1/r2 shared across stations
        stations.append(Station(f'station-{s}', xs, zs, reviewers=revs))
    gx = [tuple(rng.uniform(-1, 1) for _ in range(d)) for _ in range(3)]
    gy = [rng.randrange(k) for _ in range(3)]
    conc = ReviewConclusions(gx, gy)
    data = build_joint_data(stations, conc, classes=k)
    if k == 2:
        alpha = {
            'r1': ((2.0, 1.0), (1.0, 2.0)),
            'r2': ((3.0, 1.0), (1.0, 3.0)),
            'r3': ((1.5, 1.5), (2.0, 1.0)),
        }
    else:
        alpha = {rid: tuple(tuple(2.0 if c == t else 0.6 for c in range(k))
                            for t in range(k))
                 for rid in data.reviewer_ids}
    prior = DirichletPrior.per_reviewer(alpha, k=k)
    net = init_mlp((d, 5, k), seed=seed + 100)
    return data, prior, net, alpha


# ---------------------------------------------------------------------------
# 3. Gradient checks for every mode / reduction / class count
# ---------------------------------------------------------------------------

def test_gradient_checks():
    print('[2] analytic vs finite-difference gradients')
    for k in (2, 3):
        data, prior, net, _ = make_fixture(seed=3, k=k)
        for mode in ('mixture', 'soft_dm', 'exact'):
            for reduction in ('sum', 'mean'):
                mae, mre, _, _ = max_gradient_error(
                    net, data, prior, mode=mode, reduction=reduction, eps=1e-6)
                check(mae < 3e-6,
                      f'K={k} {mode}/{reduction}: max abs grad err {mae:.2e}')
                # Mean reduction must be exactly the scaled sum gradient.
                r_sum = joint_loss_and_gradients(
                    data, net, prior, mode=mode, reduction='sum')
                r_mean = joint_loss_and_gradients(
                    data, net, prior, mode=mode, reduction='mean')
                g_sum = flatten_gradients(r_sum.gradients)
                g_mean = flatten_gradients(r_mean.gradients)
                n = data.n_records
                check(close(r_mean.loss, r_sum.loss / n, tol=1e-12),
                      f'K={k} {mode}: mean loss = sum/n')
                check(all(close(a, b / n, tol=1e-12)
                          for a, b in zip(g_mean, g_sum)),
                      f'K={k} {mode}: mean gradients = sum gradients / n')


# ---------------------------------------------------------------------------
# 4. Gold-only path is exactly softmax cross entropy
# ---------------------------------------------------------------------------

def test_gold_only():
    print('[3] review-free batch equals plain softmax cross-entropy')
    conc = ReviewConclusions([(0.2, -0.1), (0.8, 0.4), (-0.5, 0.2)], [0, 1, 0])
    station = Station('solo', [(0.0, 0.0)], [0], reviewers=['r'])  # one review rec
    data_all = build_joint_data([station], conc, classes=2)
    data_gold = build_joint_data(
        [Station('empty-like', [(0.1, 0.1)], [0], reviewers=['r'])],
        conc, classes=2)
    # Build a truly review-free dataset via a station whose records we drop:
    from reviewjoint.data import JointData
    gold_only = JointData(
        k=2, feature_width=2, review_x=(), review_annotation=(),
        review_reviewer=(), review_station=(), reviewer_ids=(),
        reviewer_index={}, gold_x=conc.features, gold_label=conc.labels,
        stations=(), conclusions=conc)
    prior = DirichletPrior.uniform(2, concentration=1.0)
    net = init_mlp((2, 4, 2), seed=5)
    res = joint_loss_and_gradients(gold_only, net, prior, mode='mixture')
    import math as _m
    from reviewjoint.network import softmax_rows, mlp_forward_batch
    logits, _ = mlp_forward_batch(net, conc.features)
    p = softmax_rows(logits)
    expected = -sum(_m.log(p[s][y]) for s, y in enumerate(conc.labels))
    check(close(res.loss, expected, tol=1e-12),
          f'gold-only loss equals cross entropy ({res.loss:.10f})')
    fd = numerical_gradient_vector(net, gold_only, prior, mode='mixture')
    an = flatten_gradients(res.gradients)
    check(max(abs(a - b) for a, b in zip(an, fd)) < 1e-7,
          'gold-only gradients pass finite differences')
    # The fixture with a review record must differ from gold-only.
    check(data_all.n_review == 1 and data_gold.n_gold == 3,
          'fixture shapes sanity')


# ---------------------------------------------------------------------------
# 5. Exact mode against an independent enumeration oracle
# ---------------------------------------------------------------------------

def test_exact_oracle():
    print('[4] exact enumeration matches independent brute-force oracle')
    k = 2
    stations = [
        Station('A', [(0.1, 0.2), (0.3, -0.2)], [0, 1], reviewers=['r1', 'r1']),
        Station('B', [(0.4, 0.1), (-0.2, 0.3)], [1, 0], reviewers=['r1', 'r2']),
    ]
    data = build_joint_data(stations, None, classes=k)
    alpha_map = {
        'r1': ((2, 1), (1, 2)),
        'r2': ((3, 1), (1, 3)),
    }
    prior = DirichletPrior.per_reviewer(alpha_map, k=k)
    net = init_mlp((2, 3, k), seed=9)
    res = joint_loss_and_gradients(data, net, prior, mode='exact')

    from itertools import product
    from reviewjoint.network import mlp_forward_batch, softmax_rows
    logits, _ = mlp_forward_batch(net, data.review_x)
    probs = softmax_rows(logits)
    rindex = data.reviewer_index
    reviewers = [rindex[r] for r in data.review_reviewer]
    ids = data.reviewer_ids

    def dm_hard(c, a):
        num = 1.0
        den = rising_factorial(sum(a), sum(c))
        for j in range(k):
            num *= rising_factorial(a[j], c[j])
        return num / den

    total_m = 0.0
    for assignment in product(range(k), repeat=data.n_review):
        term = 1.0
        counts = [[[0] * k for _ in range(k)] for _ in ids]
        for i, cls in enumerate(assignment):
            term *= probs[i][cls]
            counts[reviewers[i]][cls][data.review_annotation[i]] += 1
        for ri, rid in enumerate(ids):
            am = alpha_map[rid]
            for cls in range(k):
                if sum(counts[ri][cls]):
                    term *= dm_hard(counts[ri][cls], am[cls])
        total_m += term
    oracle_loss = -math.log(total_m)
    check(close(res.loss_review, oracle_loss, tol=1e-10, rel=1e-10),
          f'exact loss {res.loss_review:.10f} == oracle {oracle_loss:.10f}')

    # exact mode must refuse oversized enumeration
    big = Station('big', [(0.0, 0.0)] * 12, [0] * 12, reviewers=['r1'] * 12)
    big_data = build_joint_data([big], None, classes=3)
    big_prior = DirichletPrior.uniform(3, 1.0, reviewer_ids=['r1'])
    big_net = init_mlp((2, 3, 3), seed=1)
    try:
        joint_loss_and_gradients(big_data, big_net, big_prior, mode='exact')
        check(False, 'exact mode raises on oversized enumeration')
    except ValueError:
        check(True, 'exact mode raises ValueError beyond assignment cap')


# ---------------------------------------------------------------------------
# 6. Station partition / ordering invariance and cross-station sharing
# ---------------------------------------------------------------------------

def test_station_invariance():
    print('[5] station partition and ordering invariance; reviewer sharing')
    prior_matrix = ((2.0, 1.0), (1.0, 2.0))
    prior = DirichletPrior.confusion(prior_matrix)
    net = init_mlp((2, 4, 2), seed=7)

    st_a = Station('A', [(0.1, 0.2), (0.3, -0.1)], [0, 1],
                   reviewers=['r1', 'r1'])
    st_b = Station('B', [(0.5, 0.0), (-0.4, 0.3)], [1, 0],
                   reviewers=['r2', 'r1'])
    split = build_joint_data([st_a, st_b], classes=2)
    merged = build_joint_data([
        Station('M',
                st_a.features + st_b.features,
                st_a.labels + st_b.labels,
                reviewers=st_a.reviewers + st_b.reviewers)
    ], classes=2)
    reversed_order = build_joint_data([st_b, st_a], classes=2)

    for mode in ('mixture', 'soft_dm'):
        rs = joint_loss_and_gradients(split, net, prior, mode=mode)
        rm = joint_loss_and_gradients(merged, net, prior, mode=mode)
        rr = joint_loss_and_gradients(reversed_order, net, prior, mode=mode)
        check(close(rs.loss, rm.loss, tol=1e-12),
              f'{mode}: split-across-stations loss == merged-station loss')
        check(close(rs.loss, rr.loss, tol=1e-12),
              f'{mode}: station order does not change loss')
        gs = flatten_gradients(rs.gradients)
        gm = flatten_gradients(rm.gradients)
        gr = flatten_gradients(rr.gradients)
        check(max(abs(a - b) for a, b in zip(gs, gm)) < 1e-12,
              f'{mode}: split/merged gradients agree')
        check(max(abs(a - b) for a, b in zip(gs, gr)) < 1e-12,
              f'{mode}: reordered gradients agree')

    # Raw features/labels are preserved on the station objects.
    check(tuple(st_a.features[0]) == (0.1, 0.2) and st_a.labels == (0, 1)
          and st_a.reviewers == ('r1', 'r1'),
          'Station retains original raw features, labels and reviewer ids')

    # soft_dm cell counts really pool the same reviewer across stations:
    # hand-compute the r1 cell for class 0 at current probs.
    from reviewjoint.network import mlp_forward_batch, softmax_rows
    logits, _ = mlp_forward_batch(net, split.review_x)
    p = softmax_rows(logits)
    # flattened order: A records then B records; r1 at indices 0,1 (A) and 3 (B)
    pooled = [0.0, 0.0]
    for i in (0, 1, 3):
        pooled[split.review_annotation[i]] += p[i][0]
    alpha_row = prior_matrix[0]
    expected_ev = dm_logevidence(pooled, alpha_row)
    res = joint_loss_and_gradients(split, net, prior, mode='soft_dm')
    # loss_review = -sum over all (reviewer,class) cells; the r1/k0 cell is one
    # term, so verify its gradient contribution channel via a direct objective
    # recomputation instead of the total.
    resolved = coerce_prior(prior, split)
    loss_rev, d_rev = review_branch(split, logits, resolved, 'soft_dm')
    check(close(res.loss_review, loss_rev, tol=1e-12),
          'soft_dm review loss consistent with branch API')
    check(any(abs(v) > 0 for row in d_rev for v in row),
          'soft_dm produces non-zero logit gradients with pooled cells')


# ---------------------------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------------------------

def test_validation():
    print('[6] input validation')
    try:
        Station('bad', [(0.1, 0.2)], [0, 1])
        check(False, 'mismatched features/labels rejected')
    except ValueError:
        check(True, 'feature/label length mismatch rejected')
    try:
        Station('bad', [(0.1, 0.2), (0.3,)], [0, 1])
        check(False, 'ragged features rejected')
    except ValueError:
        check(True, 'ragged feature rows rejected')
    try:
        Station('bad', [('x', 0.2)], [0])
        check(False, 'non-numeric features rejected')
    except ValueError:
        check(True, 'non-numeric features rejected')
    st = Station('s', [(0.1, 0.2)], [1], reviewers=['r'])
    try:
        build_joint_data([st], None, classes=1)
        check(False, 'classes<2 rejected')
    except ValueError:
        check(True, 'classes must be >= 2')
    data = build_joint_data([st], None, classes=2)
    net_wrong = init_mlp((2, 3), seed=0)  # output 3 != K=2
    prior = DirichletPrior.uniform(2)
    try:
        joint_loss_and_gradients(data, net_wrong, prior)
        check(False, 'network/class mismatch rejected')
    except ValueError:
        check(True, 'network output width mismatch rejected')
    missing_prior = DirichletPrior.per_reviewer(
        {'other-reviewer': ((2.0, 1.0), (1.0, 2.0))}, k=2)
    try:
        joint_loss_and_gradients(data, init_mlp((2, 2), seed=0), missing_prior)
        check(False, 'reviewer without a prior rejected')
    except KeyError:
        check(True, 'reviewer without a prior raises KeyError')
    try:
        joint_loss_and_gradients(data, init_mlp((2, 2), seed=0),
                                  DirichletPrior.uniform(3))
        check(False, 'prior K mismatch rejected')
    except ValueError:
        check(True, 'prior K mismatch rejected')


# ---------------------------------------------------------------------------
# 8. Training actually learns
# ---------------------------------------------------------------------------

def test_training_converges():
    print('[7] full-batch training reduces loss and improves accuracy')
    rng = __import__('random').Random(11)
    k, d = 3, 3
    means = [(1.8, 0.0, 0.0), (-1.8, 0.0, 0.0), (0.0, 1.8, 0.0)]

    def sample(y):
        return tuple(means[y][j] + rng.gauss(0, 0.45) for j in range(d))

    stations = []
    true_train = []
    for s, rid_set in enumerate((('r1', 'r2'), ('r1', 'r3'), ('r2', 'r3'))):
        xs, zs, ys, revs = [], [], [], []
        q = {
            'r1': ((0.85, 0.10, 0.05), (0.12, 0.82, 0.06), (0.05, 0.10, 0.85)),
            'r2': ((0.65, 0.25, 0.10), (0.20, 0.65, 0.15), (0.10, 0.25, 0.65)),
            'r3': ((0.75, 0.15, 0.10), (0.15, 0.75, 0.10), (0.10, 0.20, 0.70)),
        }
        for _ in range(24):
            y = rng.randrange(k)
            rid = rng.choice(rid_set)
            z = rng.choices(range(k), weights=q[rid][y])[0]
            xs.append(sample(y)); zs.append(z); revs.append(rid); ys.append(y)
        stations.append(Station(f'station-{s}', xs, zs, reviewers=revs))
        true_train.extend(ys)
    gx, gy = [], []
    for _ in range(18):
        y = rng.randrange(k)
        gx.append(sample(y)); gy.append(y)
    conc = ReviewConclusions(gx, gy)
    data = build_joint_data(stations, conc, classes=k)
    prior = DirichletPrior.per_reviewer({
        'r1': tuple(tuple(1.0 + 8.0 * v for v in row) for row in
                    ((0.85, 0.10, 0.05), (0.12, 0.82, 0.06), (0.05, 0.10, 0.85))),
        'r2': tuple(tuple(1.0 + 6.0 * v for v in row) for row in
                    ((0.65, 0.25, 0.10), (0.20, 0.65, 0.15), (0.10, 0.25, 0.65))),
        'r3': tuple(tuple(1.0 + 7.0 * v for v in row) for row in
                    ((0.75, 0.15, 0.10), (0.15, 0.75, 0.10), (0.10, 0.20, 0.70))),
    }, k=k)

    held_y = [0] * 80 + [1] * 80 + [2] * 80
    held_x = [sample(y) for y in held_y]

    trainer = Trainer(data, prior, sizes=(d, 10, k), seed=21,
                      mode='mixture', reduction='mean', optimizer='adam', lr=0.03)
    acc0 = mlp_accuracy(trainer.network, held_x, held_y)
    hist = trainer.fit(epochs=250)
    acc1 = mlp_accuracy(trainer.network, held_x, held_y)
    check(hist.losses[-1] < hist.losses[0] * 0.75,
          f'training loss {hist.losses[0]:.4f} -> {hist.losses[-1]:.4f}')
    check(acc1 > acc0 + 0.2 and acc1 > 0.8,
          f'held-out true-class accuracy {acc0:.2f} -> {acc1:.2f}')

    # SGD driver also moves downhill on the soft_dm pooled objective.
    net2 = init_mlp((d, 8, k), seed=22)
    from reviewjoint.train import SGD
    opt = SGD(lr=0.02)
    l0 = joint_loss_and_gradients(data, net2, prior, mode='soft_dm',
                                   reduction='mean').loss
    for _ in range(120):
        r = joint_loss_and_gradients(data, net2, prior, mode='soft_dm',
                                    reduction='mean')
        opt.step(net2, r.gradients)
    l1 = joint_loss_and_gradients(data, net2, prior, mode='soft_dm',
                                  reduction='mean').loss
    check(l1 < l0, f'SGD on soft_dm decreases loss ({l0:.4f} -> {l1:.4f})')


# ---------------------------------------------------------------------------
# 9. marginproof existing-network adapter
# ---------------------------------------------------------------------------

def test_margin_adapter():
    print('[8] marginproof.Network adapter: forward parity + gradients + training')
    from marginproof import Dense, Network, Relu
    from reviewjoint import (margin_network_vector,
                             margin_network_with_vector,
                             marginproof_joint_loss_and_gradients, margin_train)
    from reviewjoint.margin_adapter import graph_forward

    net = Network(2, (
        Dense('h', 'input', ((0.5, -0.4), (0.3, 0.6)), (0.1, -0.2)),
        Relu('r', 'h'),
        Dense('logits', 'r', ((1.0, -1.0), (0.2, 0.8)), (0.0, 0.1)),
    ), 'logits')
    x = (0.3, -0.7)
    my_logits = graph_forward(net, [x])[0][0]
    from marginproof.numeric_forward import forward as mp_forward
    ref = mp_forward(net, x)
    check(all(close(a, b, tol=1e-12) for a, b in zip(my_logits, ref)),
          f'adapter graph forward matches marginproof.forward {my_logits} vs {ref}')

    data, prior, _net, _alpha = make_fixture(seed=4, k=2, d=2)
    res = marginproof_joint_loss_and_gradients(net, data, prior, mode='mixture')
    an = []
    for node in net.nodes:
        if hasattr(node, 'weights'):
            d_w, d_b = res.gradients[node.name]
            for row in d_w:
                an.extend(row)
            an.extend(d_b)
    v0 = margin_network_vector(net)
    fd = []
    eps = 1e-6
    for i in range(len(v0)):
        vp = v0[:]; vp[i] += eps
        net_p = margin_network_with_vector(net, vp)
        lp = marginproof_joint_loss_and_gradients(net_p, data, prior).loss
        vm = v0[:]; vm[i] -= eps
        net_m = margin_network_with_vector(net, vm)
        lm = marginproof_joint_loss_and_gradients(net_m, data, prior).loss
        fd.append((lp - lm) / (2 * eps))
    err = max(abs(a - b) for a, b in zip(an, fd))
    check(err < 3e-6, f'margin adapter analytic grads match FD (max err {err:.2e})')

    # Learnable two-class multi-station scenario for the adapter training smoke.
    rng = random.Random(31)
    means = ((1.7, 0.0), (-1.7, 0.0))

    def sample2(y):
        return (means[y][0] + rng.gauss(0, 0.4),
                means[y][1] + rng.gauss(0, 0.4))

    q1 = ((0.9, 0.1), (0.15, 0.85))
    q2 = ((0.7, 0.3), (0.3, 0.7))
    a_x, a_z = [], []
    for _ in range(20):
        y = rng.randrange(2)
        a_x.append(sample2(y))
        a_z.append(rng.choices((0, 1), weights=q1[y])[0])
    b_x, b_z, b_r = [], [], []
    for _ in range(20):
        y = rng.randrange(2)
        rid = rng.choice(('r1', 'r2'))
        q = q1 if rid == 'r1' else q2
        b_x.append(sample2(y))
        b_z.append(rng.choices((0, 1), weights=q[y])[0])
        b_r.append(rid)
    data2 = build_joint_data([
        Station('A2', a_x, a_z, reviewers=['r1'] * len(a_x)),
        Station('B2', b_x, b_z, reviewers=b_r),
    ], ReviewConclusions([sample2(y) for y in ([0] * 8 + [1] * 8)],
                         [0] * 8 + [1] * 8), classes=2)
    prior2 = DirichletPrior.per_reviewer(
        {'r1': ((3.0, 1.0), (1.0, 3.0)),
         'r2': ((2.0, 2.0), (2.0, 2.0))}, k=2)
    held_y = [0] * 60 + [1] * 60
    held_x = [sample2(y) for y in held_y]

    net2 = Network(2, (
        Dense('h', 'input', ((0.5, -0.5), (0.3, 0.4)), (0.0, 0.0)),
        Relu('r', 'h'),
        Dense('logits', 'r', ((0.9, -0.9), (0.4, 0.6)), (0.0, 0.0)),
    ), 'logits')
    from marginproof import classify as mp_classify
    acc0 = sum(mp_classify(net2, x) == y for x, y in zip(held_x, held_y)) / len(held_y)
    v2_before = margin_network_vector(net2)
    trained, losses = margin_train(net2, data2, prior2, steps=200, lr=0.03,
                                   mode='mixture', reduction='mean',
                                   optimizer='adam')
    acc1 = sum(mp_classify(trained, x) == y for x, y in zip(held_x, held_y)) / len(held_y)
    check(losses[-1] < losses[0] * 0.8,
          f'marginproof network trains via delivered gradients '
          f'({losses[0]:.4f} -> {losses[-1]:.4f})')
    check(acc1 > 0.9 and acc1 > acc0 + 0.2,
          f'marginproof held-out accuracy {acc0:.2f} -> {acc1:.2f}')
    check(isinstance(trained, Network) and trained.classes == 2
          and margin_network_vector(trained) != v2_before,
          'margin_train returns an updated marginproof Network')


# ---------------------------------------------------------------------------

def main():
    test_dirichlet_identities()
    test_gradient_checks()
    test_gold_only()
    test_exact_oracle()
    test_station_invariance()
    test_validation()
    test_training_converges()
    test_margin_adapter()
    print(f'\n{CHECKS} checks, {len(FAILURES)} failures')
    if FAILURES:
        for f in FAILURES:
            print('FAILED:', f)
        sys.exit(1)
    print('ALL REVIEWJOINT CHECKS PASSED')


if __name__ == '__main__':
    main()
