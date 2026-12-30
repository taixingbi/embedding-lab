"""Exploratory arm E2f: replace BM25 negatives that a cross-encoder scores at least as high as the positive."""
import json
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .audit_negatives import CACHE, JUDGE, rerank
from .data import *
from .lexical import BM25

if __name__ == "__main__":
    cfg = config(); c, q = load_corpus("fiqa"), load_queries("fiqa"); train = load_qrels("fiqa", "train")
    rows = [json.loads(x) for x in open(PROC / "train_triples.jsonl")]
    ids = [d for d in c if norm(c[d])]; qids = sorted({r["qid"] for r in rows}, key=int)
    top = BM25(ids, [c[d] for d in ids], cfg["bm25"]).search(qids, [q[x] for x in qids], cfg["negatives"]["bm25_depth"])
    local = next((CACHE / ("models--" + JUDGE.replace("/", "--")) / "snapshots").iterdir())
    tok = AutoTokenizer.from_pretrained(local)
    model = AutoModelForSequenceClassification.from_pretrained(local, dtype=torch.float16).to("mps").eval()
    cache = {}
    def scores(pairs):
        todo = sorted(set(pairs) - cache.keys())
        for i in range(0, len(todo), 2048):
            part = todo[i:i + 2048]
            cache.update(zip(part, rerank(tok, model, [(q[a], c[b]) for a, b in part])))
            print("scored", len(cache), flush=True)
        return np.array([cache[p] for p in pairs])
    pos = scores([(r["qid"], r["pos"]) for r in rows])
    cand = []
    for r in rows:
        bad = {norm(c[d]) for d in train[r["qid"]]}
        L = [d for d, _ in sorted(top[r["qid"]].items(), key=lambda x: -x[1]) if d not in train[r["qid"]] and norm(c[d]) not in bad]
        i = L.index(r["bm25"]); cand.append(L[i:] + L[:i][::-1])  # start from E2's negative, move down the ranking
    neg, open_ = [None] * len(rows), list(range(len(rows)))
    for depth in range(6):
        have = [i for i in open_ if depth < len(cand[i])]
        s = scores([(rows[i]["qid"], cand[i][depth]) for i in have])
        for i, x in zip(have, s):
            if x < pos[i]:
                neg[i] = cand[i][depth]
        open_ = [i for i in open_ if neg[i] is None]
        print("depth", depth, "unresolved", len(open_), flush=True)
    for i in open_:
        neg[i] = rows[i]["random"]  # rare: no acceptable BM25 hit near the original rank
    with open(PROC / "train_triples.jsonl", "w") as f:
        for r, n in zip(rows, neg):
            f.write(json.dumps(r | {"bm25_filtered": n}) + "\n")
    st = {"replaced": sum(r["bm25"] != n for r, n in zip(rows, neg)), "fallback_random": len(open_), "rows": len(rows)}
    (RESULTS / "filtered_negatives.json").write_text(json.dumps(st)); print(st)
