import numpy as np, pytest
from embedlab.fusion_sensitivity import ranks, wrrf
from embedlab.ranking import order, rrf


def test_weighted_rrf_endpoints_and_equal_weight():
    r = np.random.default_rng(0)
    a, b = ({f"q{q}": {f"d{i}": float(r.random()) for i in r.choice(60, 30, replace=False)} for q in range(5)} for _ in "ab")
    ra, rb = ranks(a, 1000), ranks(b, 1000)
    eq, base = wrrf(ra, rb, .5, 60), rrf([b, a], 60, 1000)
    for q in a:
        assert {d: 2 * s for d, s in eq[q].items()} == pytest.approx(base[q])
        assert order(wrrf(ra, rb, 1.0, 60)[q])[:30] == order(a[q])
        assert order(wrrf(ra, rb, 0.0, 60)[q])[:30] == order(b[q])
