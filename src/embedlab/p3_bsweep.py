"""Phase 3B addendum: does BM25's length normalisation (b) create the long negatives? FiQA train queries only."""
import json
import numpy as np
from .data import *
from .lexical import BM25
from .p2 import rows_of
from .p3 import OUT
from .p3_audit import MAXLEN, token_lengths, usable

ds = "fiqa"; c, q, train, rows = load_corpus(ds), load_queries(ds), load_qrels(ds, "train"), rows_of(ds); ntext = {d: norm(t) for d, t in c.items()}
ids = [d for d in c if ntext[d]]; full = dict(zip(ids, token_lengths([c[d] for d in ids])[0])); qids = sorted({r["qid"] for r in rows}); out = {}
for b in (0.0, .2, .4, .6, .75, .9, 1.0):
    top = BM25(ids, [c[d] for d in ids], config()["bm25"] | {"b": b}).search(qids, [q[x] for x in qids], 20); H = {x: usable(top, x, train, ntext) for x in qids}; seen, f = {}, []
    for r in rows:
        i = seen.get(r["qid"], 0); seen[r["qid"]] = i + 1; h = H[r["qid"]]
        if h: f.append((full[h[min(i, len(h) - 1)]], full[r["pos"]]))
    n, p = np.array(f, float).T; s = lambda x: np.minimum(x, MAXLEN)
    out[str(b)] = {"negative_tokens_p50": float(np.median(n)), "ratio_full_p50": round(float(np.median(n / p)), 2), "ratio_seen_p50": round(float(np.median(s(n) / s(p))), 2), "longer_than_positive": round(float((n > p).mean()), 3)}
    print(b, out[str(b)], flush=True)
(OUT / "bm25_b_sweep_fiqa.json").write_text(json.dumps(out, indent=1))
