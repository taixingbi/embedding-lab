import json
import numpy as np, pytest
from embedlab.data import PROC, load_qrels
from embedlab.p4 import P4, passes, triples
from embedlab.p4_eval import EFFECTS, LOW, MID, PAIRS, contrast, decide
from embedlab.p4_match import balanced, low


def iv(d, h=.004, seeds=3): return {"delta": d, "lo": d - h, "hi": d + h, "per_seed": [d] * seeds}


OK = {"H2_length_ok": True, "H1_ok": True, "rows_ok": True, "risk_agrees": True, "steps": 384}


def case(pair, risk, harder=None, **k): return {"pairs": {p: iv(pair if p == "D4-D1" else 0, **k) for p in PAIRS}, "D5-D3": iv(risk, **k), "D4-D5": iv(pair if harder is None else harder, **k)}


def test_decisions():
    both = lambda a, b: decide({"bge": a, "minilm": b}, OK)
    assert both(case(-.03, -.02), case(-.03, -.02)) | {} and (both(case(-.03, -.02), case(-.03, -.02))["H1"], both(case(-.03, -.02), case(-.03, -.02))["H2"]) == ("GO", "GO")
    r = both(case(-.03, -.02), case(0, 0)); assert (r["H1"], r["H2"]) == ("CONDITIONAL GO", "CONDITIONAL GO")
    r = both(case(0, 0), case(0, 0)); assert (r["H1"], r["H2"]) == ("NO-GO", "NO-GO")
    assert both(case(-.03, 0), case(.03, 0))["H2"] == "CONDITIONAL GO"                       # opposite signs do not replicate
    r = both(case(0, 0, h=.03), case(0, 0, h=.03)); assert (r["H1"], r["H2"]) == ("INCONCLUSIVE", "INCONCLUSIVE")
    r = decide({"bge": case(-.03, -.02)}, OK); assert (r["H1"], r["H2"]) == ("CONDITIONAL GO", "CONDITIONAL GO")   # one model is never enough for GO
    r = decide({"bge": case(-.03, -.02, seeds=1), "minilm": case(-.03, -.02, seeds=1)}, OK); assert (r["H1"], r["H2"]) == ("INCONCLUSIVE", "INCONCLUSIVE")
    r = decide({m: case(-.03, -.02) for m in ("bge", "minilm")}, OK | {"H1_ok": False, "H2_length_ok": False}); assert (r["H1"], r["H2"]) == ("INCONCLUSIVE", "INCONCLUSIVE")

    r = decide({m: case(-.03, -.02) for m in ("bge", "minilm")}, OK | {"risk_agrees": False}); assert (r["H1"], r["H2"]) == ("CONDITIONAL GO", "GO")      # risk estimates that a second model does not share
    r = decide({m: case(0, 0) for m in ("bge", "minilm")}, OK | {"steps": 190}); assert (r["H1"], r["H2"]) == ("INCONCLUSIVE", "INCONCLUSIVE")        # short training cannot show absence

    assert both(case(-.03, 0, harder=0), case(-.03, 0, harder=0))["H2"] == "CONDITIONAL GO"      # difficulty effect that higher risk at lower difficulty matches


def test_balanced_pairs():
    r = np.random.default_rng(0); P = [[(("a", x), ("b", y)) for x in r.normal(0, 1, 4) for y in r.normal(.3, 1, 4)] for _ in range(400)]; g = lambda a, b: abs(a[1] - b[1]); f = lambda d: (d[1],)
    s = balanced(P, g, f); assert len(s) == 400 and abs(np.mean([b[1] - a[1] for a, b in s])) < .03


def test_passes():
    assert [passes(n) for n in (2500, 3000, 5750, 5760, 12000)] == [3, 2, 2, 1, 1]


def test_trend_is_a_slope():
    Y = {a: np.full((3, 50), .4 - .1 * MID[a]) for a in LOW}; assert contrast(Y, EFFECTS["trend"])["delta"] == pytest.approx(-.1)


def test_low_risk_rule():
    assert low(-5, -2) and not low(-2.5, -2) and not low(.5, 3)


@pytest.mark.skipif(not (PROC / triples("fiqa")).exists(), reason="matched rows not built")
def test_matched_rows():
    rows, train, dev = [json.loads(x) for x in open(PROC / triples("fiqa"))], load_qrels("fiqa", "train"), load_qrels("fiqa", "dev")
    for r in rows:
        assert all(a in r for a in P4["core"]) and r["qid"] not in dev and not {r[a] for a in P4["arms"] if a in r} & set(train[r["qid"]]) and r["D3"] != r["D5"]
