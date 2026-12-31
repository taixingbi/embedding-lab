"""Exploratory (after test was scored): do the arms demote long relevant documents, or the ones BM25 finds? Recall@10 over labelled test pairs.

python -m embedlab.p2_length MODEL DATASET. BGE/FiQA uses the matched 1e-5 runs (DECISION_LOG item 38)."""
import json, sys
import numpy as np
from .data import *
from .encoder import search
from .evaluate import bm25_run
from .p2 import OUT, model_cfg, tag
from .p2_eval import available
from .ranking import order

m, ds = sys.argv[1:3]
lr = json.loads((OUT / "selection.json").read_text())["lr"]
if (m, ds) == ("bge", "fiqa"):
    lr = {k: "1e-5" for k in lr}
qr, bm, c, Q = load_qrels(ds, "test", True), bm25_run(ds, "test", model_cfg(m), True), load_corpus(ds), {q: i for i, q in enumerate(load_queries(ds))}
qids = sorted(qr); pairs = [(q, d) for q in qids for d in qr[q]]; L = np.array([len(c[d].split()) for _, d in pairs]); med = np.median(L)
top = {q: set(order(bm.get(q, {}))[:50]) for q in qids}; found = np.array([d in top[q] for q, d in pairs]); pos = {q: i for i, q in enumerate(qids)}; own = np.array([pos[q] for q, _ in pairs])
hit, longdoc, out = {}, {}, {"median_words_relevant": float(med), "pairs": {}, "recall@10": {}, "median_words_of_top10": {}}
for a, T in available(m, ds, lr).items():
    h, w = [], []
    for t in T:
        z = np.load(RUNS / t / f"{ds}.npz"); r = search(z["q"].astype("f4")[[Q[q] for q in qids]], z["d"].astype("f4"), qids, list(c), 10)
        h.append([d in r[q] for q, d in pairs]); w.append(np.median([len(c[d].split()) for q in qids for d in r[q]]))
    hit[a] = np.mean(h, 0); out["median_words_of_top10"][a] = float(np.mean(w))
G = {f"{f}, {l}": (found == (f == "BM25 finds")) & ((L > med) == (l == "long")) for f in ("BM25 finds", "BM25 misses") for l in ("short", "long")}
rng = np.random.default_rng(0); boot = [np.bincount(rng.integers(0, len(qids), len(qids)), minlength=len(qids)) for _ in range(2000)]
for g, k in G.items():
    out["pairs"][g] = int(k.sum()); out["recall@10"][g] = {a: round(float(h[k].mean()), 3) for a, h in hit.items()}
    for x, y in (("E1", "E2"), ("E2", "E3"), ("E1", "E3"), ("E3d", "E3"), ("E1", "E3d")):
        if x not in hit or y not in hit:
            continue
        d = (hit[y] - hit[x])[k]; b = [np.average(d, weights=w[own[k]]) for w in boot]   # queries resampled
        out["recall@10"][g][f"{y}-{x}"] = [round(float(v), 3) for v in (d.mean(), *np.quantile(b, [.025, .975]))]
(OUT / f"length_check_{m}_{ds}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
