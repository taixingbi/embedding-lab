"""Phase 2 evaluation: weighted-RRF curves, mechanism metrics and paired intervals for every cell.

python -m embedlab.p2_eval dev            scores dev only (safe during training)
python -m embedlab.p2_eval final          picks fusion weights on dev, then scores test
"""
import json, sys
import numpy as np
from .data import *
from .encoder import search
from .evaluate import bm25_run
from .p2 import CELLS, OUT, P2, model_cfg, tag
from .ranking import METRICS, order, rrf, trec_metrics

W = P2["fusion"]["weights"]; FIX = W.index(P2["fusion"]["fixed"]); ARMS = ("frozen", *P2["arms"])
MECH = ("share_top10_in_bm25_top10", "share_top10_in_bm25_top50", "rel_both@10", "rel_dense_only@10", "rel_bm25_only@10", "union_recall@10", "union_recall@100",
        "recall@10|bm25_top50_found", "recall@10|bm25_top50_missed", "recall@100|bm25_top100_found", "recall@100|bm25_top100_missed")


def fused_metrics(dense, bm, rel, weights, k=60):
    """All metrics for one query at every weight. dense/bm: {doc: rank}. Ties (in single precision): doc id descending, as in trec_eval."""
    docs = sorted(dense.keys() | bm.keys(), reverse=True)
    rd = np.array([1 / (k + dense[d]) if d in dense else 0. for d in docs]); rb = np.array([1 / (k + bm[d]) if d in bm else 0. for d in docs])
    g = np.array([rel.get(d, 0) for d in docs]); w = np.array(weights)[:, None]
    # Weight 0/1 keep only that system's own documents, so zero-score padding never enters a ranking.
    s = w * rd + (1 - w) * rb
    top = np.argsort(-s.astype(np.float32), axis=1, kind="stable")[:, :100]; G = np.where(np.take_along_axis(s, top, 1) > 0, g[top], 0)
    if G.shape[1] < 100:
        G = np.pad(G, ((0, 0), (0, 100 - G.shape[1])))
    disc = 1 / np.log2(np.arange(2, 12)); ideal = sorted(rel.values(), reverse=True)[:10]; hit = G > 0
    rr = np.where(hit[:, :10].any(1), 1 / (hit[:, :10].argmax(1) + 1), 0.)
    return np.stack([G[:, :10] @ disc / np.dot(ideal, disc[:len(ideal)]), rr, *(hit[:, :n].sum(1) / len(rel) for n in (5, 10, 100))], 1)


def mechanism(dl, bl, rel):
    """One query. dl, bl: ranked doc lists. NaN where the conditioning set is empty."""
    d10, d100, b10, b50, b100, R = set(dl[:10]), set(dl[:100]), set(bl[:10]), set(bl[:50]), set(bl[:100]), set(rel)
    frac = lambda a, b: len(a & b) / len(b) if b else np.nan
    return [len(d10 & b10) / 10, len(d10 & b50) / 10, len(R & d10 & b10) / len(R), len(R & (d10 - b10)) / len(R), len(R & (b10 - d10)) / len(R),
            len(R & (d10 | b10)) / len(R), len(R & (d100 | b100)) / len(R), frac(d10, R & b50), frac(d10, R - b50), frac(d100, R & b100), frac(d100, R - b100)]


def run_scores(model, ds, t, split, qr, bm, check):
    """-> fused [weights, metrics, queries], mechanism [names, queries]."""
    z = np.load(RUNS / t / f"{ds}.npz"); qe, de = z["q"].astype(np.float32), z["d"].astype(np.float32)
    ids = {q: i for i, q in enumerate(load_queries(ds))}; qids = sorted(qr)
    dense = search(qe[[ids[q] for q in qids]], de, qids, list(load_corpus(ds)), 1000)
    F, M = [], []
    for q in qids:
        dl, bl = order(dense[q]), order(bm.get(q, {}))
        F.append(fused_metrics({d: i for i, d in enumerate(dl, 1)}, {d: i for i, d in enumerate(bl, 1)}, qr[q], W)); M.append(mechanism(dl, bl, qr[q]))
    F = np.array(F).transpose(1, 2, 0)
    if check:
        for w, run in ((1.0, dense), (0.5, rrf([bm, dense], 60, 1000)), (0.0, bm)):
            pq = trec_metrics(qr, run); ref = np.array([[pq[q][m] for q in qids] for m in METRICS])
            assert np.abs(ref - F[W.index(w)]).max() < 1e-5, f"pytrec_eval mismatch at w={w}"
    return F, np.array(M).T


def available(model, ds, lr):
    """{arm: [tags]} for arms whose embeddings exist."""
    out = {"frozen": [tag(model, ds, "frozen")]}
    for a in P2["arms"]:
        T = [tag(model, ds, a, lr[f"{model}/{ds}/{a}"], s) for s in P2["seeds"]]
        T = [t for t in T if (RUNS / t / f"{ds}.npz").exists()]
        if T:
            out[a] = T
    return out


def cell_scores(model, ds, split, arms, unlock=False):
    qr, bm = load_qrels(ds, split, unlock), bm25_run(ds, split, model_cfg(model), unlock)
    out = {}
    for a, T in arms.items():
        r = [run_scores(model, ds, t, split, qr, bm, check=True) for t in T]
        out[a] = np.array([x[0] for x in r]), np.array([x[1] for x in r])   # seeds first
    return sorted(qr), out


def ci(x, y, n=10000, seed=0):
    """Mean of y-x over paired [seeds, queries]; query interval, plus one that also resamples seeds. NaN queries are dropped."""
    k = min(len(x), len(y)); full = y.mean(0) - x.mean(0); ok = ~np.isnan(full); full = full[ok]
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(full), (n, len(full))); b = full[idx].mean(1)
    r = {"delta": float(full.mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975)), "n_queries": int(len(full))}
    if len(x) == len(y) and k > 1 or min(len(x), len(y)) == 1 and max(len(x), len(y)) > 1:
        K = max(len(x), len(y)); d = (y - x)[:, ok]            # a single frozen run broadcasts over seeds
        sb = np.array([d[rng.integers(0, K, K)][:, i].mean() for i in idx[:4000]])
        r |= {"seed_lo": float(np.quantile(sb, .025)), "seed_hi": float(np.quantile(sb, .975)), "per_seed": d.mean(1).round(4).tolist()}
    return r


PAIRS = [("frozen", a) for a in P2["arms"]] + [("E1", "E2"), ("E2", "E3"), ("E1", "E3"), ("E2m", "E3"), ("E2", "E2m"), ("E1", "E2m"), ("E3d", "E3"), ("E1", "E3d")]


def analyse(model, ds, lr, final, save=True):
    arms = available(model, ds, lr); qids, dev = cell_scores(model, ds, "dev", arms)
    curve = {a: F.mean(0)[:, 0].mean(1) for a, (F, _) in dev.items()}; best = {a: int(np.argmax(c)) for a, c in curve.items()}
    res = {"seeds": {a: len(T) for a, T in arms.items()}, "dev_curve": {a: c.round(4).tolist() for a, c in curve.items()}, "w_dev": {a: W[i] for a, i in best.items()}}
    # Leave-in-sample dev scores are for monitoring only; test uses the dev-chosen weight.
    qids, S = cell_scores(model, ds, "test", arms, unlock=True) if final else (qids, dev)
    sysw = lambda a: {"dense": -1, "equal_rrf": FIX, "tuned_rrf": best[a]}
    y = {(a, s): F[:, w, 0] for a, (F, _) in S.items() for s, w in sysw(a).items()}
    res["queries"] = len(qids)
    res["bm25"] = dict(zip(METRICS, S["frozen"][0][0, 0].mean(1).round(4).tolist()))
    res["table"] = {a: {s: dict(zip(METRICS, F[:, w].mean((0, 2)).round(4).tolist())) for s, w in sysw(a).items()} for a, (F, _) in S.items()}
    res["seed_ndcg"] = {a: {s: F[:, w, 0].mean(1).round(4).tolist() for s, w in sysw(a).items()} for a, (F, _) in S.items()}
    res["curve"] = {a: F.mean(0)[:, 0].mean(1).round(4).tolist() for a, (F, _) in S.items()}
    P = [(a, b) for a, b in PAIRS if a in S and b in S]
    res["contrasts"] = {f"{b}-{a}": {s: ci(y[a, s], y[b, s]) for s in ("dense", "equal_rrf", "tuned_rrf")} for a, b in P}
    if "E1" in S and "E2" in S:
        d = {s: y["E2", s] - y["E1", s] for s in ("dense", "equal_rrf", "tuned_rrf")}
        res["interaction_E2-E1"] = {"equal_minus_tuned": ci(d["tuned_rrf"], d["equal_rrf"]), "equal_minus_dense": ci(d["dense"], d["equal_rrf"])}
        res["difference_by_weight_E2-E1"] = [ci(S["E1"][0][:, i, 0], S["E2"][0][:, i, 0]) for i in range(len(W))]
    res["tuned_minus_dense"] = {a: ci(y[a, "dense"], y[a, "tuned_rrf"]) for a in S}
    res["mechanism"] = {a: dict(zip(MECH, np.nanmean(M.mean(0), 1).round(4).tolist())) for a, (_, M) in S.items()}
    res["mechanism_contrasts"] = {f"{b}-{a}": {m: ci(S[a][1][:, i], S[b][1][:, i]) for i, m in enumerate(MECH)} for a, b in P}
    if final and save:
        np.savez_compressed(OUT / f"per_query_{model}_{ds}.npz", qids=np.array(qids), **{f"{a}_{s}": v.astype(np.float32) for (a, s), v in y.items()})
    return res


def analyse_matched(model, ds, rate, final):
    """Every arm at one learning rate: DECISION_LOG items 29 and 38."""
    r = analyse(model, ds, {f"{model}/{ds}/{a}": rate for a in P2["arms"]}, final, save=False)
    return {k: r[k] for k in ("seeds", "w_dev", "table", "seed_ndcg", "contrasts", "interaction_E2-E1", "mechanism", "mechanism_contrasts", "curve") if k in r}


if __name__ == "__main__":
    final = sys.argv[1] == "final"; lr = json.loads((OUT / "selection.json").read_text())["lr"]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        main = {f"{m}/{d}": ex.submit(analyse, m, d, lr, final) for m, d in CELLS}
        matched = {f"{m}/{d}@{l}": ex.submit(analyse_matched, m, d, l, final) for m, d in CELLS for l in P2["lr_grid"]}
        out, mat = {k: f.result() for k, f in main.items()}, {k: f.result() for k, f in matched.items()}
    s = "test" if final else "dev"
    (OUT / f"results_{s}.json").write_text(json.dumps(out, indent=1)); (OUT / f"results_{s}_matched_rate.json").write_text(json.dumps(mat, indent=1))
    show = lambda c: " ".join(f"{k[:6]} {v['delta']:+.4f}[{v['lo']:+.3f},{v['hi']:+.3f}]" for k, v in c.items())
    for c, r in {**out, **mat}.items():
        print(c, r["seeds"], "w", r["w_dev"])
        if "@" not in c:
            for a, t in r["table"].items():
                print("  ", a, {s: v["ndcg@10"] for s, v in t.items()})
        for k in r["contrasts"]:
            if "@" not in c or "frozen" not in k:
                print("     ", k, show(r["contrasts"][k]))
