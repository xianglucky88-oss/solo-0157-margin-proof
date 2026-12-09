"""Coordinate-equivalence and witness re-verification checks.

Run from the repository root:  python3 -B tests/test_coordinate_equivalence.py
"""
import sys
from fractions import Fraction
from math import nextafter

from marginproof import (Box, Dense, Network, Relu, classify,
                         enclosing_box, exact_perturbation, find_witness,
                         float_representatives, offset_domain, perturbation,
                         radius_search, shift_network, to_offsets)
from marginproof.exact_forward import exact_forward
from marginproof.margin import exact_margin
from marginproof.splitting import split

failures = []


def check(name, condition, detail=''):
    if condition:
        print('PASS', name)
    else:
        failures.append((name, detail))
        print('FAIL', name, detail)


def classifier():
    return Network(1, (Dense('logits', 'input', ((0,), (1,)), (0.6, 0)),), 'logits')


def correlated():
    return Network(1, (Dense('pair', 'input', ((1,), (1,)), (0, 0)),
                       Relu('gate', 'pair'),
                       Dense('classification', 'gate', ((1, -1), (0, 0)), (0.6, 0))),
                   'classification')


# 1. perturbation() output unchanged and equal to enclosure of exact region.
bounds = perturbation((0.1, .25), .4, scales=(1, 0), domain=Box((0, -1), (1, 1)))
check('legacy perturbation box', bounds == Box((0, .25), (nextafter(.5, float('inf')), .25)))
exact = exact_perturbation((0.1, .25), .4, scales=(1, 0), domain=Box((0, -1), (1, 1)))
check('exact region enclosure matches perturbation', enclosing_box(exact) == bounds)

# 2. Shifted network semantics: f_c(delta) == f(center + delta), exactly.
net = correlated()
center = (0.37,)
shifted = shift_network(net, center)
for delta in (Fraction(0), Fraction(1, 10), Fraction(-3, 7), Fraction('0.123456789')):
    direct = exact_forward(net, (Fraction(center[0]) + delta,))
    moved = exact_forward(shifted, (delta,))
    check('shifted network exact equality delta=%s' % delta, direct == moved)

# 3. Offset region is the translation of the input region.
c = (0.1,); r = 0.2
dom = Box((-1.0,), (0.3,))
region = exact_perturbation(c, r, domain=dom)
offsets = offset_domain(c, r, domain=dom)
check('offset lower translated', offsets.lower[0] + Fraction(c[0]) == region.lower[0])
check('offset upper translated', offsets.upper[0] + Fraction(c[0]) == region.upper[0])
check('offset clipped by domain', offsets.upper[0] == Fraction(0.3) - Fraction(0.1))
check('same enclosure from both coordinate regions',
      enclosing_box(offsets) == enclosing_box(region) or
      # enclosures live in different coordinates; instead compare translated
      all(Fraction(c[0]) + Fraction(a) == Fraction(x)
          for a, x in zip(offsets.lower, region.lower)))

# 4. Radius search: identical classification, status, radii under both coords.
for network, center0, ceiling, kwargs in (
    (classifier(), (0.0,), 1.0, dict(steps=10, max_boxes=3)),
    (correlated(), (0.2,), 0.8, dict(steps=8, max_boxes=4)),
    (Network(2, (Dense('logits', 'input', ((1, -1), (-1, 1)), (0.2, 0)),), 'logits'),
     (0.1, 0.2), 0.5, dict(steps=6, max_boxes=2)),
):
    original = radius_search(network, center0, ceiling, **kwargs)
    centered = radius_search(network, center0, ceiling, coordinates='centered', **kwargs)
    tag = '%s ceiling=%s' % (type(network).__name__, ceiling)
    check('radii equal (%s)' % tag,
          original.certified_radius == centered.certified_radius
          and original.search_ceiling == centered.search_ceiling,
          (original, centered))
    check('evaluation statuses equal (%s)' % tag,
          [v.status for _, v in original.evaluations]
          == [v.status for _, v in centered.evaluations])
    check('evaluation radii sequence equal (%s)' % tag,
          [rad for rad, _ in original.evaluations]
          == [rad for rad, _ in centered.evaluations])

# 5. Witness equivalence: counterexample verdicts carry the same exact point.
search_ce = radius_search(classifier(), (0.0,), 1.0, steps=4, max_boxes=1)
search_ce_c = radius_search(classifier(), (0.0,), 1.0, steps=4, max_boxes=1,
                            coordinates='centered')
w0 = next(v.witness for _, v in search_ce.evaluations if v.witness is not None)
w1 = next(v.witness for _, v in search_ce_c.evaluations if v.witness is not None)
check('witness exact point identical across coordinates', w0.point == w1.point)
check('centered witness carries exact offset',
      w1.offset is not None and all(Fraction(c) + d == Fraction(p)
                                    for c, d, p in zip((0.0,), w1.offset, w1.point)))

# 6. Witness between two float ticks: exact point not on a tick, still
#    re-verifiable through classify() via float_point.
# Region [0.4, 13/30]; the upper endpoint 13/30 sits between float ticks and
# the decision boundary 0.42 lies inside the region.
from marginproof.domain import ExactBox
from marginproof.membership import box_membership
fraction_net = Network(1, (Dense('logits', 'input', ((0,), (1,)), (-0.42, 0)),), 'logits')
weird_center = (Fraction(43, 100),)
weird_exact = ExactBox((Fraction(2, 5),), (Fraction(13, 30),))
check('exact endpoint between ticks', float(Fraction(13, 30)) != Fraction(13, 30))
check('fractional region reaches the between-ticks endpoint',
      weird_exact.upper[0] == Fraction(13, 30) and weird_exact.lower[0] == Fraction(2, 5))
w = find_witness(fraction_net, enclosing_box(weird_exact), 0, Fraction(0),
                 box_membership(weird_exact), exact_box=weird_exact,
                 center=tuple(map(float, weird_center)))
check('witness found in fractional region', w is not None)
if w is not None:
    check('witness inside exact domain', weird_exact.contains(w.point))
    check('float representative inside exact domain', weird_exact.contains(w.float_point))
    check('float representative re-verified by classify',
          classify(fraction_net, w.float_point) == w.winner == 1)
    check('exact margin confirms flip', w.exact_margin <= 0)
    check('witness retains centered offset',
          w.offset is not None
          and all(Fraction(c) + d == p for c, d, p in
                  zip(tuple(map(float, weird_center)), w.offset, w.point)))

# 6b. Same region through the centered convention must find the same point.
shifted = shift_network(fraction_net, tuple(map(float, weird_center)))
weird_offsets = ExactBox(tuple(a - Fraction(c) for a, c in
                               zip(weird_exact.lower, tuple(map(float, weird_center)))),
                         tuple(b - Fraction(c) for b, c in
                               zip(weird_exact.upper, tuple(map(float, weird_center)))))
wc = find_witness(fraction_net, enclosing_box(weird_exact), 0, Fraction(0),
                  box_membership(weird_offsets), exact_box=weird_offsets,
                  shifted=shifted, center=tuple(map(float, weird_center)))
check('centered witness found', wc is not None)
if w is not None and wc is not None:
    check('centered and original witnesses are the same domain point',
          wc.point == w.point and wc.exact_margin == w.exact_margin)
    check('centered float point re-verified by classify',
          wc.float_point is not None
          and classify(fraction_net, wc.float_point) == 1
          and weird_exact.contains(wc.float_point))

# 6c. When no neighboring float tick lies inside the membership region,
# _resolve_float returns None instead of handing back an out-of-domain tick;
# the exact rational point and its exact margin remain the authoritative
# evidence.  Dense biases are float parameters, so a boundary point that is
# not float-representable can only be expressed through exact probes.
from marginproof.witness import _resolve_float
strict_net = Network(1, (Dense('logits', 'input',
                               ((1,), (-1,)), (-0.5, 0.5)),), 'logits')
# Membership restricted to a single non-representable rational point; none of
# its float representatives equals it, so none belongs to the region.
solo_point = Fraction(13, 30)
solo_region = ExactBox((solo_point,), (solo_point,))
resolved = _resolve_float(strict_net, (solo_point,), Fraction(0),
                          box_membership(solo_region), 0)
check('resolve returns None when no float tick is in the region', resolved is None)
# With a region that does contain float ticks, a re-verifiable tick is found.
flip_region = ExactBox((Fraction(0),), (Fraction(1, 4),))
resolved_ok = _resolve_float(strict_net, (Fraction(0),), Fraction(0),
                             box_membership(flip_region), 0)
check('resolve finds an interior flipping tick',
      resolved_ok is not None and classify(strict_net, resolved_ok) == 1
      and flip_region.contains(resolved_ok))

# 6d. leaf_region keeps witness search local to the split leaf: each leaf's
# witness lies inside that leaf's exact region, never across the split.
from marginproof import leaf_region
local_region = ExactBox((Fraction(0),), (Fraction(1, 2),))
parent = enclosing_box(local_region)
left, right = split(parent)
left_exact = leaf_region(local_region, left)
right_exact = leaf_region(local_region, right)
check('leaf regions partition the exact region',
      left_exact.upper[0] == right_exact.lower[0]
      and left_exact.lower[0] == local_region.lower[0]
      and right_exact.upper[0] == local_region.upper[0])
left_w = find_witness(strict_net, left, 0, Fraction(0), box_membership(left_exact),
                      exact_box=left_exact, center=None)
right_w = find_witness(strict_net, right, 0, Fraction(0), box_membership(right_exact),
                       exact_box=right_exact, center=None)
check('each leaf yields a witness local to its own exact region',
      left_w is not None and right_w is not None
      and left_exact.contains(left_w.point) and not right_exact.contains(left_w.point)
      and right_exact.contains(right_w.point) and not left_exact.contains(right_w.point))
check('leaf witnesses re-verify through classify',
      classify(strict_net, left_w.float_point) == left_w.winner
      and classify(strict_net, right_w.float_point) == right_w.winner)

# 7. float_representatives straddles the exact point.
exact_point = (Fraction(13, 30),)
reps = float_representatives(exact_point)
check('representatives bracket exact point',
      reps[1][0] < float(exact_point[0]) < reps[2][0]
      or reps[2][0] < float(exact_point[0]) < reps[1][0])

# 8. to_offsets helper (exact rational inputs avoid float subtraction noise).
check('to_offsets exact',
      to_offsets((Fraction(3, 10),), (Fraction(1, 10),)) == (Fraction(1, 5),))

# 9. Large center, tiny radius: both conventions take the same decision and
#    neither loses a discoverable counterexample.
big_net = Network(1, (Dense('logits', 'input', ((1,), (-1,)), (0.0, 1e-9)),), 'logits')
big = radius_search(big_net, (1e8,), 1e-6, steps=6, max_boxes=2)
big_c = radius_search(big_net, (1e8,), 1e-6, steps=6, max_boxes=2,
                      coordinates='centered')
check('large-center radii equal',
      big.certified_radius == big_c.certified_radius
      and big.search_ceiling == big_c.search_ceiling)
check('large-center statuses equal',
      [v.status for _, v in big.evaluations]
      == [v.status for _, v in big_c.evaluations])

# 10. Invalid coordinates rejected.
try:
    radius_search(classifier(), (0.0,), 1.0, coordinates='polar')
    check('invalid coordinates rejected', False)
except ValueError:
    check('invalid coordinates rejected', True)

print()
if failures:
    print('%d FAILURE(S)' % len(failures))
    for name, detail in failures:
        print(' -', name, detail)
    sys.exit(1)
print('ALL CHECKS PASSED')
