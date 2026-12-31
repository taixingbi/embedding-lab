"""Phase 4 preparation: ANTIQUE in BEIR layout with a held-out dev split, and unmatched training rows. Test labels are not downloaded or read.

python -m embedlab.p3_antique
"""
import json
import numpy as np
from .data import *
from .lexical import BM25
from .p2 import TRIPLES
from .p3 import OUT
from .p3_external import read
from .p3_audit import usable

DEV, SEED = 200, 41

if __name__ == "__main__":
    c, q, qr, lo = read("antique"); d = RAW / "antique"; c = {k: t for k, t in c.items() if norm(t)}
    test = dict(l.rstrip("\n").split("\t", 1) for l in open(d / "antique-test-queries.txt", encoding="utf-8") if "\t" in l)      # texts only, to drop duplicates
    rel = {x: {k: g - 1 for k, g in v.items() if g >= lo and k in c} for x, v in qr.items() if x in q}; rel = {x: v for x, v in rel.items() if v}
    rng = np.random.default_rng(SEED); dev = set(rng.choice(sorted(rel), DEV, replace=False).tolist()); held = {norm(t) for t in test.values()} | {norm(q[x]) for x in dev}
    train = [x for x in sorted(rel) if x not in dev and norm(q[x]) not in held]
    (d / "corpus.jsonl").write_text("".join(json.dumps({"_id": k, "text": t}) + "\n" for k, t in c.items())); (d / "queries.jsonl").write_text("".join(json.dumps({"_id": k, "text": t}) + "\n" for k, t in {**q, **test}.items()))
    (d / "qrels").mkdir(exist_ok=True)
    for s, L in (("train", train), ("dev", sorted(dev))):
        (d / f"qrels/{s}.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(f"{x}\t{k}\t{g}\n" for x in L for k, g in rel[x].items()))
    ids = list(c); ntext = {k: norm(t) for k, t in c.items()}; top = BM25(ids, list(c.values()), config()["bm25"]).search(train, [q[x] for x in train], 50); T = {x: rel[x] for x in train}; rows, none = [], 0
    for x in train:
        h, bad = usable(top, x, T, ntext), {ntext[k] for k in rel[x]}; rank = {k: i for i, (k, _) in enumerate(sorted(top[x].items(), key=lambda y: -y[1]), 1)}
        for i, p in enumerate(rel[x]):
            while True:
                r = ids[rng.integers(len(ids))]
                if r not in rel[x] and ntext[r] not in bad: break
            if not h: none += 1; continue
            b = h[min(i, len(h) - 1)]; rows.append({"qid": x, "pos": p, "random": r, "bm25": b, "bm25_rank": rank[b]})
    (PROC / TRIPLES["antique"]).write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = {"corpus": len(c), "train_queries": len(train), "dev_queries": len(dev), "dropped_duplicate_or_unlabelled_queries": len(q) - len(train) - len(dev), "rows": len(rows), "rows_without_bm25_hit": none, "seed": SEED}
    (OUT / "antique_mining.json").write_text(json.dumps(out, indent=1)); print(out)
