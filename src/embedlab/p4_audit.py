"""Phase 4B-4C: how hard are existing negatives, how often does the reranker suspect them, and can the two be told apart? Train labels only, cached scores only.

python -m embedlab.p4_audit DATASET
"""
import json, sys
import numpy as np
from .data import *
from .p3_audit import MAXLEN, dist, ranks, spearman
from .p4 import OUT, P4
from .p4_match import Space, lexical

B = P4["bands"]; EDGE = [(B[a][1] + B[b][0]) / 2 for a, b in zip(list(B)[:-1], list(B)[1:])]; NAMES = list(B)      # midpoints between bands give a full partition
band = lambda x: np.searchsorted(EDGE, x, side="right")


def auc(a, b):
    r = ranks(np.concatenate([a, b])); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def partial(x, y, z):
    """Spearman of x and y with z held fixed."""
    a, b, c = spearman(x, y), spearman(x, z), spearman(y, z); return (a - b * c) / np.sqrt((1 - b * b) * (1 - c * c))


def audit(ds):
    from .analyze import bm25s_tokens
    S = Space(ds); R = S.rows; J = json.loads((RUNS / "p2" / f"judge_{ds}.json").read_text()); qs = load_queries(ds); uq = sorted({r["qid"] for r in R}); top = lexical(ds, uq); text = {d: norm(t) for d, t in S.c.items()}
    rank = {q: {d: i for i, (d, _) in enumerate(sorted(h.items(), key=lambda x: -x[1]), 1)} for q, h in top.items()}
    class T: stop, stem = config()["bm25"]["stopwords"], __import__("Stemmer").Stemmer("english")
    fields = ["pos"] + [f for f in ("random", "bm25", "bm25_rankmatched", "bm25_filtered", "dense_matched") if f in R[0]]; ud = sorted({r[f] for r in R for f in fields}); tk = lambda x: list(map(set, bm25s_tokens(T, x))); qt, dt = dict(zip(uq, tk([qs[x] for x in uq]))), dict(zip(ud, tk([S.c[d] for d in ud])))
    P = np.array([J.get(f"{r['qid']}|{r['pos']}", np.nan) for r in R]); out = {"dataset": ds, "rows": len(R), "scale": {"random_mean": S.lo, "positive_mean": S.hi}, "band_edges": dict(zip([f"{a}|{b}" for a, b in zip(NAMES[:-1], NAMES[1:])], EDGE)), "negatives": {}}; X = {}
    for f in fields:
        j = np.array([S.di[r[f]] for r in R]); s = np.array([J.get(f"{r['qid']}|{r[f]}", np.nan) for r in R]); d = S.pairs(S.Q, j); rk = np.array([rank[r["qid"]].get(r[f], np.nan) for r in R]); bm = np.array([top[r["qid"]].get(r[f], 0.) for r in R]); ov = np.array([len(qt[r["qid"]] & dt[r[f]]) / max(1, len(qt[r["qid"]])) for r in R]); k = ~np.isnan(s) & ~np.isnan(P)
        X[f] = dict(d=d, s=s, k=k, seen=S.seen[j], full=S.full[j]); b = band(d)
        e = {"difficulty": dist(d), **{f"sim_{m}": dist(S.sim(m, S.Q, j)) for m in S.emb}, "bm25_score": dist(bm), "bm25_rank": dist(rk[~np.isnan(rk)]) if (~np.isnan(rk)).any() else None, "in_bm25_top1000": round(float((~np.isnan(rk)).mean()), 3), "query_terms_in_doc": dist(ov), "tokens_seen": dist(S.seen[j]), "tokens_full": dist(S.full[j]), "scored_rows": int(k.sum())}
        if k.any(): e["reranker"] = dist(s[k])
        if f != "pos":
            e |= {"share_by_band": {n: round(float((b == i).mean()), 3) for i, n in enumerate(NAMES)}, "known_positive": int(sum(r[f] in S.train[r["qid"]] or text[r[f]] in {text[p] for p in S.train[r["qid"]]} for r in R)), "at_least_as_similar_as_positive": round(float((d >= X["pos"]["d"]).mean()), 3)}
            if k.sum() > 50: e |= {"margin_below_positive": dist((P - s)[k]), "suspected_false_negative": round(float((s >= P)[k].mean()), 3), "suspected_by_band": {n: {"n": int((k & (b == i)).sum()), "rate": round(float((s >= P)[k & (b == i)].mean()), 3)} for i, n in enumerate(NAMES) if (k & (b == i)).sum() >= 30}}
        out["negatives"][f] = e
    p, r0, b0 = (X[f] for f in ("pos", "random", "bm25")); out["reranker_reliability"] = {"auc_positive_vs_random": round(auc(p["s"][p["k"]], r0["s"][r0["k"]]), 3), "auc_positive_vs_bm25": round(auc(p["s"][p["k"]], b0["s"][b0["k"]]), 3), "random_scored": int(r0["k"].sum()), "bm25_scored": int(b0["k"].sum()),
        "encoder_auc_positive_vs_random": {m: round(auc(S.sim(m, S.Q, S.pos), S.sim(m, S.Q, np.array([S.di[r["random"]] for r in R]))), 3) for m in S.emb}}
    # Every cached pair that is not a labelled positive: difficulty against risk
    minp = {}
    for r, x in zip(R, P):
        if x == x: minp[r["qid"]] = min(x, minp.get(r["qid"], np.inf))
    K = [(q, d, v) for (q, d), v in ((k.split("|"), v) for k, v in J.items()) if q in minp and d not in S.train[q]]; qi, j = np.array([S.qi[q] for q, *_ in K]), np.array([S.di[d] for _, d, _ in K]); d, v, m = S.pairs(qi, j), np.array([x for *_, x in K]), np.array([minp[q] for q, *_ in K]); hi, lo = v >= m, (v <= m - P4["risk"]["margin"]) & (v < 0); ln = np.log(S.seen[j])
    out["cached_pairs"] = {"n": len(K), "note": "pairs scored for earlier phases, so mostly BM25 candidates; compared with the query's lowest-scored labelled positive", "spearman_difficulty_reranker": round(spearman(d, v), 3), "same_at_fixed_length": round(partial(d, v, ln), 3), "spearman_difficulty_risk": round(spearman(d, hi.astype(float)), 3), "spearman_length_reranker": round(spearman(ln, v), 3),
        "encoder_agreement": round(spearman(S.sim("bge", qi, j), S.sim("minilm", qi, j)), 3), "encoder_reranker": {x: round(spearman(S.sim(x, qi, j), v), 3) for x in S.emb},
        "by_band": {n: {"n": int((k := band(d) == i).sum()), "high_risk": round(float(hi[k].mean()), 3), "low_risk": round(float(lo[k].mean()), 3), "prob_over_half": round(float((v[k] > 0).mean()), 3)} for i, n in enumerate(NAMES) if (band(d) == i).any()}}
    # What a filter that keeps only low-risk BM25 negatives would do to difficulty and length
    k = b0["k"]; acc = k & (b0["s"] < P); rej = k & ~acc; L = p["seen"]
    out["filter_on_bm25"] = {"rows": int(k.sum()), "rejected": round(float(rej.sum() / k.sum()), 3), "rejected_by_band": {n: round(float(rej[g].mean()), 3) for i, n in enumerate(NAMES) if (g := k & (band(b0["d"]) == i)).sum() >= 30}, **{t: {"difficulty_p50": round(float(np.median(b0["d"][g])), 3), "tokens_seen_p50": float(np.median(b0["seen"][g])), "length_ratio_to_positive_p50": round(float(np.median(b0["seen"][g] / L[g])), 3)} for t, g in (("before", k), ("accepted", acc), ("rejected", rej))}}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"audit_{ds}.json").write_text(json.dumps(out, indent=1))
    print("##", ds, out["reranker_reliability"]); print({x: y for x, y in out["cached_pairs"].items() if x != "note"}); print(out["filter_on_bm25"])
    for f, e in out["negatives"].items(): print(f, "diff50", e["difficulty"]["p50"], "bands", e.get("share_by_band"), "sfn", e.get("suspected_false_negative"), e.get("suspected_by_band"), "known", e.get("known_positive"), "scored", e["scored_rows"], "len", e["tokens_seen"]["p50"])


if __name__ == "__main__":
    audit(sys.argv[1])
