"""Phase 3C: build the four length-matched arms on one set of rows, and check their balance. Train labels only.

python -m embedlab.p3_match build | diagnose      (diagnose also scores a fixed sample with the reranker)
"""
import json, sys
import numpy as np
from .data import *
from .p2 import P2, rows_of as p2_rows, tag as p2_tag
from .p3 import OUT, P3, rows_of, triples
from .p3_audit import MAXLEN, dist, token_lengths, usable

M, ARMS = P3["matching"], tuple(P3["arms"])


def within(x, target, tol):
    return np.abs(x / target - 1) <= tol


def closest(cand, sims, ref, seen, target, scale, w):
    """Candidate nearest in both frozen similarities to `ref` and in visible length to `target`. Every term is in comparable units."""
    c = sum(np.abs(s[cand] - r) / k for s, r, k in zip(sims, ref, scale)) + w * np.abs(np.log(seen[cand] / target)) / np.log(1 + M["tolerance"])
    return int(cand[np.argmin(c)])


def load(ds):
    c = load_corpus(ds); ids = list(c); full, _ = token_lengths(list(c.values()))
    emb = [[np.load(RUNS / p2_tag(m, ds, "frozen") / f"{ds}.npz")[k].astype(np.float32) for k in "qd"] for m in P2["models"]]
    return c, ids, {d: i for i, d in enumerate(ids)}, {q: i for i, q in enumerate(load_queries(ds))}, full, np.minimum(full, MAXLEN), emb


def build(ds):
    from .p2_negatives import bm25_top
    c, ids, di, qi, full, seen, emb = load(ds); train, rows = load_qrels(ds, "train"), p2_rows(ds); ntext = {d: norm(t) for d, t in c.items()}
    ok = np.array([bool(ntext[d]) for d in ids]); top = bm25_top(ds, sorted({r["qid"] for r in rows}), M["bm25_depth"])
    rank = {q: {d: i for i, (d, _) in enumerate(sorted(h.items(), key=lambda x: -x[1]), 1)} for q, h in top.items()}
    hits = {q: np.array([di[d] for d in usable(top, q, train, ntext)], int) for q in top}
    rng = np.random.default_rng(M["seed"]); by_full = np.argsort(full, kind="stable"); sf = full[by_full]
    sample = rng.choice(len(ids), 2000, replace=False); scale = [float(np.std(q[rng.choice(len(q), 300)] @ d[sample].T)) for q, d in emb]

    def pool(target, qid):
        """Up to `random_pool` documents within 5% of the target in full length (20% if that leaves under 20)."""
        for tol in (.05, M["tolerance"]):
            a, b = np.searchsorted(sf, target * (1 - tol)), np.searchsorted(sf, target * (1 + tol), "right")
            if b - a >= 20:
                break
        x = by_full[a:b]; x = rng.choice(x, min(len(x), M["random_pool"]), replace=False); bad = {ntext[d] for d in train[qid]}
        return np.array([j for j in x if ok[j] and ids[j] not in train[qid] and ntext[ids[j]] not in bad], int)

    out, dropped, avail = [], [], []
    for i, r in enumerate(rows):
        p, h, l4 = di[r["pos"]], hits[r["qid"]], di[r["bm25"]]; sims = [d @ q[qi[r["qid"]]] for q, d in emb] if len(h) else []
        cand = h[within(seen[h], seen[p], M["tolerance"])] if len(h) else h; avail.append(len(cand))
        if not len(cand):
            dropped.append(i); continue
        l3 = closest(cand, sims, [s[l4] for s in sims], seen, seen[p], scale, M["length_weight"])
        b = pool(full[l4], r["qid"]); l2 = int(b[rng.integers(len(b))])
        a = pool(full[p], r["qid"]); a = np.append(a, l2) if within(full[l2], full[p], .05) else a
        l1 = closest(a, sims, [s[l2] for s in sims], seen, seen[p], scale, M["length_weight"])
        out.append({"row": i, "qid": r["qid"], "pos": r["pos"], "L1": ids[l1], "L2": ids[l2], "L3": ids[l3], "L4": ids[l4],
                    "L3_rank": rank[r["qid"]][ids[l3]], "L4_rank": rank[r["qid"]].get(ids[l4], r["bm25_rank"])})
    (PROC / triples(ds)).write_text("".join(json.dumps(x) + "\n" for x in out))
    kept, allq = {r["qid"] for r in out}, {r["qid"] for r in rows}; q = load_queries(ds); D = [rows[i] for i in dropped]
    desc = lambda R: {"rows": len(R), "positive_tokens": dist([full[di[r["pos"]]] for r in R]), "positive_tokens_seen": dist([seen[di[r["pos"]]] for r in R]),
                      "query_words": dist([len(q[r["qid"]].split()) for r in R]), "bm25_negative_tokens_seen": dist([seen[di[r["bm25"]]] for r in R]),
                      "positive_sim_bge": dist([float(emb[0][0][qi[r["qid"]]] @ emb[0][1][di[r["pos"]]]) for r in R])}
    rec = {"dataset": ds, "matching": M, "rows": len(rows), "kept_rows": len(out), "row_coverage": round(len(out) / len(rows), 4), "queries": len(allq), "kept_queries": len(kept),
           "query_coverage": round(len(kept) / len(allq), 4), "steps": len(out) // 32, "candidates_per_row": dist(avail), "kept": desc([rows[r["row"]] for r in out]), "dropped": desc(D) if D else None}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"matching_{ds}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


def smd(a, b):
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2))


def overlap(a, b, bins=30):
    """Shared area of two histograms: 1 = same distribution, 0 = no common support."""
    e = np.histogram_bin_edges(np.concatenate([a, b]), bins); h = [np.histogram(x, e)[0] / len(x) for x in (a, b)]
    return float(np.minimum(*h).sum())


def diagnose(ds, n=1500):
    from .p2_negatives import Judge
    c, ids, di, qi, full, seen, emb = load(ds); R, P = rows_of(ds), p2_rows(ds); train = load_qrels(ds, "train"); ntext = {d: norm(t) for d, t in c.items()}
    pick = np.random.default_rng(3).choice(len(R), min(n, len(R)), replace=False); J = Judge(ds)
    qv = np.array([qi[r["qid"]] for r in R])
    def feats(names):
        j = np.array([di[d] for d in names])
        return {"log_tokens_seen": np.log(seen[j]), "log_tokens_full": np.log(full[j]), **{f"sim_{m}": np.einsum("ij,ij->i", q[qv], d[j]) for m, (q, d) in zip(P2["models"], emb)},
                "reranker": J([(R[i]["qid"], names[i]) for i in pick])}
    # Reference rows: the original random and BM25 negatives on the same retained rows
    sets = {"pos": [r["pos"] for r in R], **{a: [r[a] for r in R] for a in ARMS}, "random_original": [P[r["row"]]["random"] for r in R]}
    F = {k: feats(v) for k, v in sets.items()}; F["L3"]["log_rank"], F["L4"]["log_rank"] = (np.log([r[f"{a}_rank"] for r in R]) for a in ("L3", "L4"))
    cmp = lambda a, b: {k: {"smd": round(smd(F[a][k], F[b][k]), 3), "overlap": round(overlap(F[a][k], F[b][k]), 3)} for k in F[a] if k in F[b]}
    arms = {}
    for a in sets:
        x = F[a]; j = np.array([di[d] for d in sets[a]]); pj = np.array([di[d] for d in sets["pos"]])
        arms[a] = {"tokens_seen": dist(seen[j]), "tokens_full": dist(full[j]), "ratio_seen": dist(seen[j] / seen[pj]), "truncated": round(float((full[j] > MAXLEN).mean()), 3), "distinct_docs": len(set(sets[a])),
                   **{f"sim_{m}": dist(x[f"sim_{m}"]) for m in P2["models"]}, "reranker": dist(x["reranker"]),
                   "suspected_false_negative": round(float((x["reranker"] >= F["pos"]["reranker"]).mean()), 3),
                   "known_positive": sum(d in train[r["qid"]] or ntext[d] in {ntext[p] for p in train[r["qid"]]} for r, d in zip(R, sets[a])) if a != "pos" else None}
    pairs = [("L2", "L1"), ("L4", "L3"), ("L3", "L1"), ("L4", "L2"), ("L1", "pos"), ("L3", "pos"), ("L2", "L4"), ("L4", "random_original"), ("L4", "pos"), ("random_original", "pos")]
    B = {f"{a}-{b}": cmp(a, b) for a, b in pairs}; k = "log_tokens_seen"; C = P3["contrast"]
    contrast = {"between": {p: B[p][k]["smd"] for p in ("L2-L1", "L4-L3")}, "to_target": {p: B[p][k]["smd"] for p in ("L1-pos", "L3-pos", "L2-L4")}}
    contrast["adequate"] = all(v >= C["min_between"] for v in contrast["between"].values()) and all(abs(v) <= C["max_to_target"] for v in contrast["to_target"].values())
    pr = {p: np.array([seen[di[r[p[0]]]] / seen[di[r[p[1]]]] for r in R]) for p in (("L2", "L1"), ("L4", "L3"))}
    same = {f"{a}={b}": round(float(np.mean([r[a] == r[b] for r in R])), 3) for a, b in (("L1", "L2"), ("L3", "L4"))}
    seen_ratio = {f"{a}/{b}": dist(v) | {"over_1.2": round(float((v > 1.2).mean()), 3)} for (a, b), v in pr.items()}
    rank = {a: dist([r[f"{a}_rank"] for r in R]) for a in ("L3", "L4")}
    rec = {"dataset": ds, "rows": len(R), "reranker_rows": len(pick), "contrast": contrast, "identical_documents": same, "within_row_length_ratio": seen_ratio, "bm25_rank": rank, "arms": arms, "balance": B}
    (OUT / f"balance_{ds}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("contrast", "identical_documents", "within_row_length_ratio", "bm25_rank")}, indent=1))
    for a, v in arms.items(): print(a, "seen", v["tokens_seen"], "full50", v["tokens_full"]["p50"], "bge", v["sim_bge"]["p50"], "mini", v["sim_minilm"]["p50"], "rr", v["reranker"]["p50"], "sfn", v["suspected_false_negative"], "distinct", v["distinct_docs"], "known", v["known_positive"])
    for p, v in B.items(): print(p, {k: tuple(x.values()) for k, x in v.items()})


if __name__ == "__main__":
    {"build": build, "diagnose": diagnose}[sys.argv[1]](sys.argv[2] if len(sys.argv) > 2 else P3["dataset"])
