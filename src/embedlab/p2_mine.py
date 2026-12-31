"""NFCorpus training pairs, using train labels only and the same negative rule as FiQA.

NFCorpus has 110k train judgments (up to 1,363 per query), so positives are capped per query and
the pairs subsampled to FiQA's count. That keeps steps equal and stops broad queries dominating.
"""
import hashlib, json
import numpy as np
from .data import *
from .lexical import BM25
from .p2 import OUT, P2, TRIPLES

if __name__ == "__main__":
    cfg, ds = config(), "nfcorpus"
    c, q, train = load_corpus(ds), load_queries(ds), load_qrels(ds, "train")
    nd = {d: norm(t) for d, t in c.items()}; ids = list(c)
    other = {norm(q[x]) for x in q if x not in train}      # dev/test query text only, no labels
    keep = [x for x in sorted(train) if norm(q[x]) not in other]
    top = BM25(ids, [c[d] for d in ids], cfg["bm25"]).search(keep, [q[x] for x in keep], cfg["negatives"]["bm25_depth"])
    rng, rows, nohit = np.random.default_rng(cfg["negatives"]["seed"]), [], 0
    for x in keep:
        rel = sorted(train[x]); bad = {nd[d] for d in rel}
        hard = [(r, d) for r, (d, _) in enumerate(sorted(top[x].items(), key=lambda z: -z[1]), 1) if d not in train[x] and nd[d] not in bad]
        pos = [rel[i] for i in rng.permutation(len(rel))[:P2["nfcorpus_max_pos_per_query"]]]
        for i, p in enumerate(pos):
            rn = ids[rng.integers(len(ids))]
            while rn in train[x] or nd[rn] in bad:
                rn = ids[rng.integers(len(ids))]
            r, h = hard[min(i, len(hard) - 1)] if hard else (0, rn)
            nohit += not hard
            rows.append({"qid": x, "pos": p, "random": rn, "bm25": h, "bm25_rank": r})
    n = len(rows)
    rows = [rows[i] for i in sorted(rng.permutation(n)[:P2["pairs"]])]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (PROC / TRIPLES[ds]).write_text(text)
    st = {"train_queries": len({r["qid"] for r in rows}), "dropped_text_in_dev_or_test": len(train) - len(keep), "pairs_before_subsample": n,
          "pairs": len(rows), "no_bm25_negative_random_used": nohit, "median_bm25_rank": float(np.median([r["bm25_rank"] for r in rows])),
          "distinct_bm25_pairs": len({(r["qid"], r["bm25"]) for r in rows}), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nfcorpus_mining.json").write_text(json.dumps(st, indent=1)); print(st)
