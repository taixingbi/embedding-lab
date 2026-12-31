"""Post-hoc: are dense losses concentrated on test queries whose relevant docs served as training negatives?"""
import json
import numpy as np
from .analyze import avg, load_pq
from .data import *
from .evaluate import bm25_run
from .ranking import order, paired_bootstrap

if __name__ == "__main__":
    sel = json.loads((RESULTS / "selection.json").read_text())["arms"]
    qr = load_qrels("fiqa", "test", unlock_test=True); qids = sorted(qr)
    rows = [json.loads(x) for x in open(PROC / "train_triples.jsonl")]
    v = {a: np.array([avg([load_pq("fiqa", "test", t, "dense") for t in T])[q]["ndcg@10"] for q in qids]) for a, T in ({"frozen": ["frozen"]} | sel).items()}
    out = {}
    for a, key in (("E1", "random"), ("E2", "bm25"), ("E2f", "bm25_filtered")):
        neg = {r[key] for r in rows}; hit = np.array([any(d in neg for d in qr[q]) for q in qids])
        out[a] = {"n_used": int(hit.sum()), "used_as_negative": paired_bootstrap(v["frozen"][hit], v[a][hit]),
                  "never_used": paired_bootstrap(v["frozen"][~hit], v[a][~hit])}
    bm = bm25_run("fiqa", "test", config(), True)
    d = v["E2"] - v["frozen"]; rk = np.array([min([i for i, x in enumerate(order(bm[q]), 1) if x in qr[q]] or [9999]) for q in qids])
    out["E2_by_best_bm25_rank"] = {n: {"n": int(m.sum()), "delta": float(d[m].mean())} for n, m in
        (("1-10", rk <= 10), ("11-100", (rk > 10) & (rk <= 100)), (">100", rk > 100))}
    (RESULTS / "regressions.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
