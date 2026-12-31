"""Phase 3F: which unexamined dataset can test the length hypothesis? Training labels only; no test file is read.

python -m embedlab.p3_external DATASET      (antique | scifact)
"""
import csv, json, sys
import numpy as np
from .data import *
from .lexical import BM25
from .p3 import OUT, P3
from .p3_audit import MAXLEN, dist, token_lengths
from .p3_match import overlap, smd


def read(name):
    """-> corpus, train queries, {qid: {doc: grade}}, minimum relevant grade."""
    if name == "antique":     # grades 1-4; the authors count 3 and 4 as relevant
        d = RAW / "antique"; tsv = lambda f: dict(l.rstrip("\n").split("\t", 1) for l in open(d / f, encoding="utf-8") if "\t" in l)
        qr = {}
        for l in open(d / "antique-train.qrel"):
            q, _, x, g = l.split(); qr.setdefault(q, {})[x] = int(g)
        return tsv("antique-collection.txt"), tsv("antique-train-queries.txt"), qr, 3
    d = RAW / f"{name}.dl" / name; L = lambda f: [json.loads(x) for x in open(d / f, encoding="utf-8")]
    qr = {}
    for r in csv.DictReader(open(d / "qrels/train.tsv"), delimiter="\t"):
        qr.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    return {x["_id"]: f"{x.get('title') or ''} {x['text']}".strip() for x in L("corpus.jsonl")}, {x["_id"]: x["text"] for x in L("queries.jsonl")}, qr, 1


def audit(name):
    c, q, qr, lo = read(name); c = {d: t for d, t in c.items() if norm(t)}; ids = list(c); di = {d: i for i, d in enumerate(ids)}
    full, _ = token_lengths(list(c.values())); seen = np.minimum(full, MAXLEN); depth, tol = P3["matching"]["bm25_depth"], P3["matching"]["tolerance"]
    qids = [x for x in qr if x in q]; top = BM25(ids, list(c.values()), config()["bm25"]).search(qids, [q[x] for x in qids], depth); rng = np.random.default_rng(0)
    P, B, R, avail, seen_judged, judged = [], [], [], [], [], {}
    for x in qids:
        rel = [d for d, g in qr[x].items() if g >= lo and d in di]; text = {norm(c[d]) for d in rel}
        h = [d for d, _ in sorted(top[x].items(), key=lambda y: -y[1]) if d not in rel and norm(c[d]) not in text]; hl = seen[[di[d] for d in h]] if h else np.array([])
        for d in h[:10]:
            judged[qr[x].get(d, "unjudged")] = judged.get(qr[x].get(d, "unjudged"), 0) + 1
        for i, p in enumerate(rel):
            avail.append(int((np.abs(hl / seen[di[p]] - 1) <= tol).sum()) if h else 0)
            if h:
                P.append(di[p]); B.append(di[h[min(i, len(h) - 1)]]); R.append(int(rng.integers(len(ids))))
    P, B, R, a = map(np.array, (P, B, R, avail)); lg = lambda x: np.log(x.astype(float)); s = lambda l, x: round(smd(lg(l[x]), lg(l[P])), 3); n = sum(judged.values())
    # Contrast the four-arm design would get: BM25 length against positive length on the rows that can be matched
    k = a[[i for i in range(len(a))]] > 0; k = k[:len(P)] if len(k) == len(P) else np.ones(len(P), bool)
    out = {"dataset": name, "corpus": len(ids), "train_queries": len(qids), "relevant_pairs": int(len(a)), "positive_tokens": dist(full[P]), "bm25_tokens": dist(full[B]), "random_tokens": dist(full[R]),
           "ratio_full": dist(full[B] / full[P]), "ratio_seen": dist(seen[B] / seen[P]), "truncated": {"positive": round(float((full[P] > MAXLEN).mean()), 3), "bm25": round(float((full[B] > MAXLEN).mean()), 3)},
           "smd_log_seen_vs_positive": {"bm25": s(seen, B), "random": s(seen, R)}, "matchable_rows_top50_20pct": round(float((a > 0).mean()), 3), "candidates_p50": float(np.median(a)),
           "expected_contrast_on_matchable_rows": round(smd(lg(seen[B[k]]), lg(seen[P[k]])), 3), "seen_overlap_bm25_positive": round(overlap(lg(seen[B]), lg(seen[P])), 3),
           "judgement_of_first10_bm25_negatives": {str(g): round(v / n, 3) for g, v in sorted(judged.items(), key=str)}}
    (OUT / f"external_{name}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    audit(sys.argv[1])
