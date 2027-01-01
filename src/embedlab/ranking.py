"""Ranking order, RRF, and metrics. Ties follow trec_eval: score desc, then doc id desc."""
import numpy as np
import pytrec_eval

METRICS = ("ndcg@10", "mrr@10", "recall@5", "recall@10", "recall@100")


def order(scores):
    return [d for d, _ in sorted(scores.items(), key=lambda x: (x[1], x[0]), reverse=True)]


def order32(scores):
    """The order trec_eval sees: it stores scores in single precision, so RRF sums that differ only by rounding are ties."""
    return order({d: float(np.float32(s)) for d, s in scores.items()})


def rrf(runs, k, depth):
    out = {}
    for q in runs[0]:
        s = {}
        for run in runs:
            for r, d in enumerate(order(run.get(q, {}))[:depth], 1):
                s[d] = s.get(d, 0.0) + 1.0 / (k + r)
        out[q] = s
    return out


def own_metrics(qrels, run):
    """Independent implementation, used to cross-check pytrec_eval."""
    out = {}
    for q, rel in qrels.items():
        top = order32(run.get(q, {}))[:100]
        g = [rel.get(d, 0) for d in top]
        disc = 1 / np.log2(np.arange(2, 12))
        ideal = sorted(rel.values(), reverse=True)[:10]
        rr = next((1 / (i + 1) for i, x in enumerate(g[:10]) if x > 0), 0.0)
        out[q] = {"ndcg@10": float(np.dot(g[:10], disc[:len(g[:10])]) / np.dot(ideal, disc[:len(ideal)])),
                  "mrr@10": rr, **{f"recall@{k}": sum(x > 0 for x in g[:k]) / len(rel) for k in (5, 10, 100)}}
    return out


def trec_metrics(qrels, run):
    """pytrec_eval is the evaluator BEIR itself wraps. Queries with no results score 0."""
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.5,10,100"})
    res = ev.evaluate({q: run.get(q) or {"__none__": 0.0} for q in qrels})
    cut = {q: {d: run[q][d] for d in order32(run.get(q, {}))[:10]}
           or {"__none__": 0.0} for q in qrels}
    rr = pytrec_eval.RelevanceEvaluator(qrels, {"recip_rank"}).evaluate(cut)
    return {q: {"ndcg@10": r["ndcg_cut_10"], "mrr@10": rr[q]["recip_rank"],
                **{f"recall@{k}": r[f"recall_{k}"] for k in (5, 10, 100)}} for q, r in res.items()}


def mean(per_query):
    return {m: float(np.mean([v[m] for v in per_query.values()])) for m in METRICS}


def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean of b-a with a 95% CI, resampling queries."""
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"delta": float(d.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975))}
