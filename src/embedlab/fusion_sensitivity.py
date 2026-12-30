"""Exploratory: weighted RRF, weight chosen on dev per arm, then scored on test."""
import json
import numpy as np
from .data import *
from .evaluate import bm25_run, embed_all
from .encoder import search
from .ranking import order, paired_bootstrap, trec_metrics

W = [round(x, 1) for x in np.arange(0, 1.01, .1)]


def ranks(run, depth):
    return {q: {d: i for i, d in enumerate(order(s)[:depth], 1)} for q, s in run.items()}


def wrrf(rd, rb, w, k):
    out = {}
    for q in rd:
        s = {d: w / (k + r) for d, r in rd[q].items()}
        for d, r in rb.get(q, {}).items():
            s[d] = s.get(d, 0) + (1 - w) / (k + r)
        out[q] = s
    return out


def curve(tag, path, split, cfg, bm_ranks, qr):
    qe, de = embed_all(path, "fiqa", RUNS / tag / "fiqa.npz", cfg)
    ids = {q: i for i, q in enumerate(load_queries("fiqa"))}; qids = sorted(qr)
    rd = ranks(search(qe[[ids[q] for q in qids]], de, qids, list(load_corpus("fiqa")), 1000), 1000)
    res = []
    for w in W:
        pq = trec_metrics(qr, wrrf(rd, bm_ranks, w, cfg["rrf"]["k"]))
        res.append([pq[q]["ndcg@10"] for q in qids])
    return np.array(res)


def main():
    cfg, sel = config(), json.loads((RESULTS / "selection.json").read_text())["arms"]
    arms, cur = {"frozen": ["frozen"], **sel}, {}
    for s in ("dev", "test"):
        qr = load_qrels("fiqa", s, unlock_test=True); rb = ranks(bm25_run("fiqa", s, cfg, True), 1000)
        for a, tags in arms.items():
            cur[a, s] = np.mean([curve(t, cfg["model"] if t == "frozen" else CKPT / t, s, cfg, rb, qr) for t in tags], 0)
    out = {"weights": W, "arms": {}}
    best = {a: int(cur[a, "dev"].mean(1).argmax()) for a in arms}
    for a in arms:
        t = cur[a, "test"]
        out["arms"][a] = {"dev_curve": cur[a, "dev"].mean(1).round(4).tolist(), "test_curve": t.mean(1).round(4).tolist(),
                          "w_dev": W[best[a]], "test_at_w_dev": float(t[best[a]].mean()),
                          "vs_own_dense": paired_bootstrap(t[-1], t[best[a]]),
                          "vs_frozen_tuned": paired_bootstrap(cur["frozen", "test"][best["frozen"]], t[best[a]])}
    for x, y in (("E1", "E2"), ("E3", "E4"), ("E2", "E2f"), ("E1", "E2f")):
        if x in arms and y in arms:
            out[f"{y}-{x}"] = paired_bootstrap(cur[x, "test"][best[x]], cur[y, "test"][best[y]])
    (RESULTS / "fusion_sensitivity.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
