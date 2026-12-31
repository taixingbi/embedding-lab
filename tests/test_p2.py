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
