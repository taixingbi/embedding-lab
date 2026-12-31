"""Dev-only: does a model demote BM25-retrieved documents, relevant ones included?"""
import argparse, json
import numpy as np
from .data import *
from .encoder import search
from .evaluate import bm25_run
from .ranking import order


def probe(tag, bm, qr, qids, ids, dids):
    z = np.load(RUNS / tag / "fiqa.npz"); q, d = z["q"].astype(np.float32), z["d"].astype(np.float32)
    run = search(q[[ids[x] for x in qids]], d, qids, dids, 1000)
    r = {"top10_docs_in_bm25_top50": [], "hit10_rel_in_bm25_top50": [], "hit10_rel_not_in_bm25_top50": []}
    for x in qids:
        b, top = set(order(bm[x])[:50]), order(run[x])[:10]
        r["top10_docs_in_bm25_top50"].append(np.mean([t in b for t in top]))
        for rel in qr[x]:
            r["hit10_rel_in_bm25_top50" if rel in b else "hit10_rel_not_in_bm25_top50"].append(rel in top)
    return {k: round(float(np.mean(v)), 4) for k, v in r.items()} | {
        "n_rel_in_bm25_top50": len(r["hit10_rel_in_bm25_top50"]), "n_rel_not_in": len(r["hit10_rel_not_in_bm25_top50"])}


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--tags", nargs="+"); a.add_argument("--out"); a = a.parse_args()
    cfg = config(); qr = load_qrels("fiqa", "dev"); qids = sorted(qr); bm = bm25_run("fiqa", "dev", cfg)
    ids = {q: i for i, q in enumerate(load_queries("fiqa"))}; dids = list(load_corpus("fiqa"))
    out = {t: probe(t, bm, qr, qids, ids, dids) for t in a.tags}
    print(json.dumps(out, indent=1))
    if a.out:
        (RESULTS / a.out).write_text(json.dumps(out, indent=1))
