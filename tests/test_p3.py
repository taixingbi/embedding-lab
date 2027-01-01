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


def test_factorial_effects():
    from embedlab.p3_eval import EFFECTS, effect
    n = np.random.default_rng(0).normal(size=(3, 400)) * 1e-6
    Y = {"L1": n + .5, "L2": n + .4, "L3": n + .3, "L4": n + .1}      # length: -.1 and -.2; source: -.2 and -.3
    got = {e: round(effect(Y, w, n=200)["delta"], 3) for e, w in EFFECTS.items()}
    assert got == {"L2-L1": -.1, "L4-L3": -.2, "L3-L1": -.2, "L4-L2": -.3, "length": -.15, "source": -.25, "interaction": -.1}


def test_registered_h3_rule():
    from embedlab.p3_eval import decide
    iv = lambda d, h=.005: {"delta": d, "lo": d - h, "hi": d + h, "per_seed": [d] * 3}
    E = lambda a, b: {"L2-L1": iv(a), "L4-L3": iv(b), "L3-L1": iv(-.05), "length": iv((a + b) / 2)}
    both = lambda x, y: {"bge": x, "minilm": y}
    yes, half, none = E(-.03, -.03), E(-.03, 0), E(0, 0)
    assert decide(both(yes, yes), both(yes, yes), True)["H3"] == "GO"
    assert decide(both(yes, yes), both(yes, none), True)["H3"] == "CONDITIONAL GO"     # dev must agree
    assert decide(both(half, none), both(half, none), True)["H3"] == "CONDITIONAL GO"
    assert decide(both(none, none), both(none, none), True)["H3"] == "NO-GO"
    assert decide(both(yes, yes), both(yes, yes), False)["H3"] == "INCONCLUSIVE"
    assert decide({"bge": none}, {"bge": none}, True)["H3"] == "INCONCLUSIVE"          # one model is not enough for NO-GO


def test_registered_confirmation_rule():
    from embedlab.p3_eval import confirm
    iv = lambda d, h: {"delta": d, "lo": d - h, "hi": d + h, "per_seed": [d] * 3}; both = lambda x, y: {"bge": x, "minilm": y}
    yes, small, wide, none = iv(-.02, .008), iv(-.006, .003), iv(-.006, .009), iv(0, .005)
    r = lambda x, y, ok=True: confirm(both(x, y), ok)["length_effect"]
    assert r(yes, yes) == r(small, yes) == "CONFIRMED" and not confirm(both(small, yes), True)["at_least_meaningful_size"]["bge"]
    assert r(yes, wide) == "PARTLY CONFIRMED" and r(none, none) == "NOT CONFIRMED" and r(wide, none) == "INCONCLUSIVE"
    assert r(yes, yes, False) == "INCONCLUSIVE" and confirm({"minilm": yes}, True)["length_effect"] == "INCONCLUSIVE"
    mixed = yes | {"per_seed": [-.03, -.03, .001]}
    assert r(mixed, yes) == "PARTLY CONFIRMED"
