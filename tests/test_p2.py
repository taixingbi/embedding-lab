import torch
from types import SimpleNamespace
from embedlab import encoder
from embedlab.p2 import CELLS, P2, model_cfg, tag
from embedlab.p2_negatives import shuffled_shifts


def test_mean_pooling_ignores_padding_and_cls_is_default():
    h = torch.randn(2, 4, 3); mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    class M:
        def __call__(self, **b): return SimpleNamespace(last_hidden_state=h)
    m = M(); f = torch.nn.functional.normalize
    assert torch.allclose(encoder.embed(m, {"attention_mask": mask}), f(h[:, 0], dim=-1))
    m.pooling = "mean"
    assert torch.allclose(encoder.embed(m, {"attention_mask": mask})[0], f(h[0, :2].mean(0), dim=-1))


def test_pilot_reuse_is_limited_to_bge_fiqa_and_names_are_unique():
    assert tag("bge", "fiqa", "E3", "1e-5", 1) == "E2f/lr1e-5_s1"
    assert all(k.startswith("bge/fiqa/") for k in P2["reuse"])
    t = [tag(m, d, a, l, s) for m, d in CELLS for a in P2["arms"] for l in P2["lr_grid"] for s in P2["seeds"]]
    assert len(t) == len(set(t))
    assert model_cfg("bge")["rrf"] == model_cfg("minilm")["rrf"]


def test_rankmatched_control_keeps_shift_and_fallback_counts():
    cand = [[f"{i}_{k}" for k in range(8)] for i in range(200)] + [[]] * 5
    rows = [{"bm25": f"{i}_0", "random": f"r{i}", "bm25_filtered": f"r{i}" if i % 7 == 0 else f"{i}_{i % 4}"} for i in range(200)]
    rows += [{"bm25": "x", "random": f"q{i}", "bm25_filtered": f"q{i}"} for i in range(5)]
    neg = shuffled_shifts(rows, cand)
    count = lambda N: sorted(n.split("_")[1] if "_" in n else "rand" for n in N)
    assert count(neg) == count([r["bm25_filtered"] for r in rows])
    assert neg != [r["bm25_filtered"] for r in rows]


def test_learning_rate_choice_prefers_lower_rate_on_ties():
    from embedlab.p2_select import choose
    assert choose({"3e-6": .4, "1e-5": .4, "3e-5": .39}) == "3e-6"
    assert choose({"3e-6": .4, "1e-5": .5, "3e-5": .39}) == "1e-5"


def test_fused_metrics_match_pytrec_and_pilot_rrf():
    import numpy as np
    from embedlab.p2_eval import fused_metrics, mechanism
    from embedlab.ranking import METRICS, order, rrf, trec_metrics
    from embedlab.fusion_sensitivity import ranks, wrrf
    rng = np.random.default_rng(0); docs = [f"d{i}" for i in range(300)]
    mk = lambda: {"q": {d: float(s) for d, s in zip(rng.choice(docs, 150, replace=False), rng.random(150))}}
    for _ in range(20):
        D, B = mk(), mk(); rel = {"q": {d: int(rng.integers(1, 3)) for d in rng.choice(docs, 12, replace=False)}}
        rd, rb = ranks(D, 1000), ranks(B, 1000); F = fused_metrics(rd["q"], rb["q"], rel["q"], [0, .3, .5, 1])
        for i, run in enumerate((B, wrrf(rd, rb, .3, 60), rrf([B, D], 60, 1000), D)):
            assert np.allclose(F[i], [trec_metrics(rel, run)["q"][m] for m in METRICS], atol=1e-6)


def test_mechanism_partitions_relevant_documents():
    from embedlab.p2_eval import MECH, mechanism
    d, b = [f"a{i}" for i in range(20)], ["a1", "z1", "z2"] + [f"y{i}" for i in range(20)]
    m = dict(zip(MECH, mechanism(d, b, {"a1": 1, "a2": 1, "z1": 1, "missing": 1})))
    assert (m["rel_both@10"], m["rel_dense_only@10"], m["rel_bm25_only@10"], m["union_recall@10"]) == (.25, .25, .25, .75)
    assert m["recall@10|bm25_top50_found"] == .5 and m["recall@10|bm25_top50_missed"] == .5


def test_registered_decision_rules():
    from embedlab.p2_report import decide
    pos, neg, nil = {"lo": .01, "hi": .03}, {"lo": -.03, "hi": -.01}, {"lo": -.01, "hi": .01}
    S = ("dense", "equal_rrf", "tuned_rrf"); three = lambda a, b, c: dict(zip(S, (a, b, c)))
    def build(rev, e3e1, ctrl=pos):
        r = {}
        for c in ("bge/fiqa", "minilm/fiqa", "bge/nfcorpus", "minilm/nfcorpus"):
            C = {"E2-E1": three(neg, pos if c in rev else nil, neg), "E3-E2": three(pos, nil, nil), "E3-E1": three(e3e1, nil, nil), "E3-E2m": three(ctrl, nil, nil)}
            r[c] = {"contrasts": C, "interaction_E2-E1": {"equal_minus_tuned": pos if c in rev else nil}}
        return r, {"bge/fiqa@1e-5": r["bge/fiqa"]}
    d = decide(*build({"bge/fiqa", "minilm/fiqa", "bge/nfcorpus"}, pos)); assert (d["RQ1"], d["RQ2"], d["RQ3"]) == ("GO", "GO", "GO")
    d = decide(*build({"bge/fiqa", "minilm/fiqa"}, neg)); assert (d["RQ1"], d["RQ2"]) == ("NO-GO", "CONDITIONAL GO")   # no NFCorpus reversal; mitigation only
    assert decide(*build(set(), pos, nil))["RQ2"] == "CONDITIONAL GO"   # rank-matched control explains it
