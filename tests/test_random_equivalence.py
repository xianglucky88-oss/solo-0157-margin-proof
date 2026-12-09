"""Randomized differential test: original vs centered coordinates."""
import random

from marginproof import Add, Box, Dense, Network, Relu, classify, radius_search

random.seed(20261209)


def random_network(width):
    nodes = []
    kind = random.choice(('dense', 'relu', 'residual'))
    if kind == 'dense':
        layers = random.randint(1, 2)
        source = 'input'
        source_width = width
        for k in range(layers):
            n_out = random.randint(2, 3)
            weights = tuple(tuple(random.uniform(-2, 2) for _ in range(source_width))
                            for _ in range(n_out))
            bias = tuple(random.uniform(-1, 1) for _ in range(n_out))
            name = 'dense_%d' % k
            nodes.append(Dense(name, source, weights, bias))
            source, source_width = name, n_out
        output = source
    elif kind == 'relu':
        h = random.randint(2, 4)
        nodes.append(Dense('proj', 'input',
                           tuple(tuple(random.uniform(-2, 2) for _ in range(width))
                                 for _ in range(h)),
                           tuple(random.uniform(-1, 1) for _ in range(h))))
        nodes.append(Relu('gate', 'proj'))
        nodes.append(Dense('logits', 'gate',
                           tuple(tuple(random.uniform(-2, 2) for _ in range(h))
                                 for _ in range(2)),
                           tuple(random.uniform(-1, 1) for _ in range(2))))
        output = 'logits'
    else:
        nodes.append(Dense('proj', 'input',
                           tuple(tuple(random.uniform(-1.5, 1.5) for _ in range(width))
                                 for _ in range(width)),
                           tuple(random.uniform(-0.5, 0.5) for _ in range(width))))
        nodes.append(Relu('gate', 'proj'))
        nodes.append(Add('residual', 'input', 'gate'))
        nodes.append(Dense('logits', 'residual',
                           tuple(tuple(random.uniform(-1.5, 1.5) for _ in range(width))
                                 for _ in range(2)),
                           tuple(random.uniform(-0.5, 0.5) for _ in range(2))))
        output = 'logits'
    return Network(width, tuple(nodes), output)

def main():
    trials = 1000
    mismatches = 0
    witness_mismatches = 0
    for t in range(trials):
        width = random.choice((1, 2, 3))
        center = tuple(random.uniform(-2, 2) for _ in range(width))
        use_domain = random.random() < 0.6
        domain = None
        if use_domain:
            lower = tuple(c - random.uniform(0.1, 2.0) for c in center)
            upper = tuple(c + random.uniform(0.1, 2.0) for c in center)
            domain = Box(lower, upper)
        network = random_network(width)
        ceiling = random.uniform(0.05, 1.5)
        kwargs = dict(steps=random.randint(0, 6), max_boxes=random.randint(1, 5),
                      domain=domain)
        if random.random() < 0.5:
            kwargs['scales'] = tuple(random.choice((0.0, 0.5, 1.0, 2.0))
                                     for _ in range(width))
        try:
            original = radius_search(network, center, ceiling, **kwargs)
            centered = radius_search(network, center, ceiling,
                                     coordinates='centered', **kwargs)
        except ValueError:
            continue
        if (original.certified_radius != centered.certified_radius
                or original.search_ceiling != centered.search_ceiling):
            mismatches += 1
            print('RADIUS MISMATCH trial', t, original, centered)
            continue
        o_status = [(r, v.status.name) for r, v in original.evaluations]
        c_status = [(r, v.status.name) for r, v in centered.evaluations]
        if o_status != c_status:
            mismatches += 1
            print('STATUS MISMATCH trial', t, o_status, c_status)
            continue
        # Counterexample witnesses must be identical exact points; when a float
        # representative exists it must re-verify through classify().
        for (_, ov), (_, cv) in zip(original.evaluations, centered.evaluations):
            if ov.witness is not None or cv.witness is not None:
                if ov.witness is None or cv.witness is None \
                        or ov.witness.point != cv.witness.point \
                        or ov.witness.exact_margin != cv.witness.exact_margin \
                        or ov.witness.float_point != cv.witness.float_point:
                    witness_mismatches += 1
                    print('WITNESS MISMATCH trial', t)
                    continue
                w = cv.witness
                if w.float_point is not None and classify(network, w.float_point) != w.winner:
                    witness_mismatches += 1
                    print('FLOAT RE-VERIFY FAILED trial', t, w)
                if cv.witness.offset is None:
                    witness_mismatches += 1
                    print('MISSING OFFSET trial', t)
    print('trials: %d, radius/status mismatches: %d, witness mismatches: %d'
          % (trials, mismatches, witness_mismatches))
    return 1 if (mismatches or witness_mismatches) else 0


if __name__ == '__main__':
    raise SystemExit(main())
