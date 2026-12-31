import numpy as np
from embedlab.p3 import P3, tag
from embedlab.p3_audit import ranks, spearman
from embedlab.p3_match import closest, overlap, smd, within


def test_tolerance_is_relative_to_the_target():
    assert within(np.array([79, 80, 120, 121]), 100, .2).tolist() == [False, True, True, False]


def test_closest_prefers_similarity_then_length():
    seen = np.array([100, 119, 100]); s = [np.array([.50, .50, .90])]
    assert closest(np.array([0, 1, 2]), s, [.5], seen, 100, [.1], 1.0) == 0      # same similarity: nearer length wins
    assert closest(np.array([1, 2]), s, [.5], seen, 100, [.1], 1.0) == 1         # 0.4 away in similarity costs more than 19% in length


def test_balance_measures():
    x = np.random.default_rng(0).normal(size=20000)
    assert abs(smd(x + 1, x) - 1) < .05 and overlap(x, x) == 1 and overlap(x, x + 100) == 0


def test_spearman_handles_ties():
    assert ranks(np.array([3, 1, 3])).tolist() == [2.5, 1, 2.5]
    assert spearman([1, 2, 2, 3], [10, 20, 20, 30]) == 1


def test_run_names_are_unique():
    t = [tag(m, "fiqa", a, s) for m in P3["models"] for a in P3["arms"] for s in P3["seeds"]]
    assert len(set(t)) == 24
