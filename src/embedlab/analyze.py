"""Final test analysis: tables, paired CIs, lexical-behaviour analysis. Reads selections made on dev."""
import json, sys
from collections import defaultdict
import numpy as np
from .data import *
from .evaluate import bm25_run, embed_all, score
from .lexical import BM25
from .ranking import METRICS, mean, order, paired_bootstrap, trec_metrics

ARMS = ("E1", "E2", "E3", "E4")


def avg(pqs):
    return {q: {m: float(np.mean([p[q][m] for p in pqs])) for m in METRICS} for q in pqs[0]}


def load_pq(name, split, tag, mode):
    return json.loads((RESULTS / "per_query" / f"{name}.{split}.{tag.replace('/', '_')}.{mode}.json").read_text())


def jaccard10(a, b, qids):
    v = []
    for q in qids:
        x, y = set(order(a[q])[:10]), set(order(b[q])[:10])
        v.append(len(x & y) / max(1, len(x | y)))
    return float(np.mean(v))


def lexical_overlap(qrels, corpus, queries, cfg):
    """IDF-weighted share of query terms found in the best-matching relevant document."""
    bm = BM25(list(corpus), list(corpus.values()), cfg["bm25"])
    toks = lambda ts: bm25s_tokens(bm, ts)
    df = defaultdict(int)
    for t in toks(list(corpus.values())):
        for w in set(t):
            df[w] += 1
    N, out = len(corpus), {}
    for q, rel in qrels.items():
        qt = set(toks([queries[q]])[0])
        w = {t: np.log(1 + (N - df[t] + .5) / (df[t] + .5)) for t in qt}
        out[q] = max(sum(w[t] for t in qt & set(d)) for d in toks([corpus[r] for r in rel])) / max(1e-9, sum(w.values()))
    return out


def bm25s_tokens(bm, texts):
    import bm25s
    return bm25s.tokenize(texts, stopwords=bm.stop, stemmer=bm.stem, show_progress=False, return_ids=False)


def triplet_accuracy(tag, path, cfg):
    """Dev only: P(sim(q,pos) > sim(q,neg)) for BM25 top-50 non-relevant docs vs random docs."""
    qe, de = embed_all(path, "fiqa", RUNS / tag / "fiqa.npz", cfg)
    dids = {d: i for i, d in enumerate(load_corpus("fiqa"))}; qi = {q: i for i, q in enumerate(load_queries("fiqa"))}
    qr, bm, rng, h, r = load_qrels("fiqa", "dev"), bm25_run("fiqa", "dev", cfg), np.random.default_rng(3), [], []
    for q, rel in qr.items():
        neg = [d for d in order(bm[q])[:50] if d not in rel]
        s = de @ qe[qi[q]]; pos = np.array([s[dids[d]] for d in rel])[:, None]
        h.append((pos > np.array([s[dids[d]] for d in neg])[None]).mean())
        r.append((pos > s[rng.integers(0, len(de), 50)][None]).mean())
    return {"vs_bm25_neg": float(np.mean(h)), "vs_random_neg": float(np.mean(r))}


def main(arms):
    """arms: {arm: [tags]} chosen on dev."""
    cfg, out = config(), {"arms": arms, "table": {}, "seeds": {}, "contrasts": {}, "behaviour": {}}
    for n in ("fiqa", "nfcorpus"):
        bm, qr = bm25_run(n, "test", cfg, True), load_qrels(n, "test", True)
        pq = {("B0", "dense"): trec_metrics(qr, bm)}
        qids, runs = sorted(qr), {}
        r0, runs["B1"] = score("frozen", cfg["model"], n, "test", cfg, True, bm)
        for m in ("dense", "hybrid"):
            pq["frozen", m] = load_pq(n, "test", "frozen", m)
        jac = {"frozen": jaccard10(runs["B1"], bm, qids)}
        for a, tags in arms.items():
            js = []
            for t in tags:
                res, run = score(t, CKPT / t, n, "test", cfg, True, bm)
                out["seeds"].setdefault(n, {}).setdefault(a, []).append({m: res[m]["ndcg@10"] for m in res})
                js.append(jaccard10(run, bm, qids))
            jac[a] = float(np.mean(js))
            for m in ("dense", "hybrid"):
                pq[a, m] = avg([load_pq(n, "test", t, m) for t in tags])
        out["table"][n] = {"/".join(k): mean(v) for k, v in pq.items()}
        out["behaviour"][n] = {"jaccard10_with_bm25": jac}
        v = lambda k: np.array([pq[k][q]["ndcg@10"] for q in qids])
        C = {"B2-B1": (("frozen", "dense"), ("frozen", "hybrid"))}
        for m in ("dense", "hybrid"):
            for a in arms:
                C[f"{a}-frozen {m}"] = (("frozen", m), (a, m))
            for x, y in (("E1", "E2"), ("E3", "E4"), ("E3", "E1"), ("E4", "E2"), ("E2", "E2f"), ("E1", "E2f")):
                if x in arms and y in arms:
                    C[f"{y}-{x} {m}"] = ((x, m), (y, m))
        for a in arms:
            C[f"{a} hybrid-dense"] = ((a, "dense"), (a, "hybrid"))
        cc = {}
        for k, (x, y) in C.items():
            d = v(y) - v(x)
            cc[k] = paired_bootstrap(v(x), v(y)) | {"improved": int((d > 1e-6).sum()), "worse": int((d < -1e-6).sum())}
        for a in arms:  # does the dense gain survive fusion? difference of gains
            gd, gh = v((a, "dense")) - v(("frozen", "dense")), v((a, "hybrid")) - v(("frozen", "hybrid"))
            cc[f"{a} hybrid_gain-dense_gain"] = paired_bootstrap(gd, gh)
        out["contrasts"][n] = cc
        if n == "fiqa":
            ov = lexical_overlap(qr, load_corpus(n), load_queries(n), cfg)
            x = np.array([ov[q] for q in qids]); cut = np.quantile(x, [1 / 3, 2 / 3]); b = np.digitize(x, cut)
            out["behaviour"][n]["overlap_cuts"] = cut.tolist()
            out["behaviour"][n]["by_overlap_tercile"] = {name: {"n": int((b == i).sum()), "bm25": float(v(("B0", "dense"))[b == i].mean()),
                "frozen": float(v(("frozen", "dense"))[b == i].mean()),
                **{f"{a}-frozen": paired_bootstrap(v(("frozen", "dense"))[b == i], v((a, "dense"))[b == i]) for a in arms}}
                for i, name in enumerate(("low", "mid", "high"))}
            q = load_queries(n)
            out["behaviour"][n]["largest_changes"] = {}
            for a in arms:
                d = v((a, "dense")) - v(("frozen", "dense")); o = np.argsort(d)
                out["behaviour"][n]["largest_changes"][a] = {"regressions": [[qids[i], round(float(d[i]), 3)] for i in o[:8]],
                                                             "gains": [[qids[i], round(float(d[i]), 3)] for i in o[::-1][:8]]}
    out["behaviour"]["dev_triplet_accuracy"] = {"frozen": triplet_accuracy("frozen", cfg["model"], cfg)} | {
        a: {k: float(np.mean([z[k] for z in [triplet_accuracy(t, CKPT / t, cfg) for t in tags]])) for k in ("vs_bm25_neg", "vs_random_neg")}
        for a, tags in arms.items()}
    (RESULTS / "final_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(json.loads((RESULTS / "selection.json").read_text())["arms"])
