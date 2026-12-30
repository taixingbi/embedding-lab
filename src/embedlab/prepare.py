"""Dataset audit and negative mining. Mining touches train labels only."""
import hashlib, json
from collections import Counter, defaultdict
import numpy as np
from .data import *
from .lexical import BM25


def pct(x):
    return {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95, 99)} | {"mean": float(np.mean(x)), "max": int(np.max(x))}


def audit(name, corpus, queries):
    # Unlocks test qrels for counting/overlap only; nothing here feeds training.
    qrels = {s: load_qrels(name, s, unlock_test=True) for s in ("train", "dev", "test")}
    ndoc, nq = {d: norm(t) for d, t in corpus.items()}, {q: norm(t) for q, t in queries.items()}
    groups = defaultdict(list)
    for d, t in ndoc.items():
        groups[t].append(d)
    used = {s: {x for r in q.values() for x in r} for s, q in qrels.items()}
    qtext = {s: {nq[q] for q in qrels[s]} for s in qrels}
    a = {"corpus": len(corpus), "queries_file": len(queries), "empty_docs": sum(not t for t in ndoc.values()),
         "duplicate_doc_groups": sum(len(g) > 1 for t, g in groups.items() if t),
         "duplicate_docs_extra": sum(len(g) - 1 for t, g in groups.items() if t),
         "duplicate_queries_extra": len(nq) - len(set(nq.values())),
         "doc_words": pct([len(t.split()) for t in corpus.values()]),
         "query_words": pct([len(t.split()) for t in queries.values()]), "splits": {}, "overlap": {}}
    for s, q in qrels.items():
        n = [len(r) for r in q.values()]
        a["splits"][s] = {"queries": len(q), "judgments": sum(n), "rel_per_query_mean": float(np.mean(n)),
                          "rel_per_query_max": max(n), "grades": dict(Counter(v for r in q.values() for v in r.values())),
                          "missing_docs": len(used[s] - corpus.keys())}
    for x, y in (("train", "dev"), ("train", "test"), ("dev", "test")):
        a["overlap"][f"{x}-{y}"] = {"query_ids": len(qrels[x].keys() & qrels[y].keys()),
                                    "query_texts": len(qtext[x] & qtext[y]), "relevant_docs": len(used[x] & used[y]),
                                    "relevant_doc_texts": len(({ndoc[d] for d in used[x] if d in ndoc} & {ndoc[d] for d in used[y] if d in ndoc}) - {""})}
    return a


def mine(corpus, queries, cfg):
    train = load_qrels("fiqa", "train")
    ndoc = {d: norm(t) for d, t in corpus.items()}
    ids = [d for d in corpus if ndoc[d]]
    bm = BM25(ids, [corpus[d] for d in ids], cfg["bm25"])
    qids = sorted(train, key=int)
    # Drop training queries whose text also appears among dev/test queries (query text only, no labels).
    other = {norm(queries[q]) for q in queries if q not in train}
    keep = [q for q in qids if norm(queries[q]) not in other]
    top = bm.search(keep, [queries[q] for q in keep], cfg["negatives"]["bm25_depth"])
    rng, rows, ranks, short = np.random.default_rng(cfg["negatives"]["seed"]), [], [], 0
    for q in keep:
        rel = [d for d in train[q] if ndoc.get(d)]
        reltext = {ndoc[d] for d in rel}
        hard = [(r, d) for r, (d, _) in enumerate(sorted(top[q].items(), key=lambda x: -x[1]), 1)
                if d not in train[q] and ndoc[d] not in reltext]
        for i, p in enumerate(rel):
            while True:
                rn = ids[rng.integers(len(ids))]
                if rn not in train[q] and ndoc[rn] not in reltext:
                    break
            # The i-th positive takes the i-th ranked surviving BM25 hit, so negatives are distinct per query.
            if hard:
                r, h = hard[min(i, len(hard) - 1)]
            else:
                r, h, short = 0, rn, short + 1
            ranks.append(r)
            rows.append({"qid": q, "pos": p, "random": rn, "bm25": h, "bm25_rank": r})
    PROC.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (PROC / "train_triples.jsonl").write_text(text)
    # Leakage audit: how many mined negatives happen to be relevant to a dev/test query (reported, not acted on).
    ev = {d for s in ("dev", "test") for r in load_qrels("fiqa", s, unlock_test=True).values() for d in r}
    return {"train_queries": len(keep), "dropped_duplicate_queries": len(qids) - len(keep), "triples": len(rows),
            "bm25_rank": pct(ranks), "fallback_to_random": short, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "bm25_negs_relevant_to_other_split_query": sum(r["bm25"] in ev for r in rows),
            "random_negs_relevant_to_other_split_query": sum(r["random"] in ev for r in rows)}


if __name__ == "__main__":
    cfg, out = config(), {}
    for n in ("fiqa", "nfcorpus"):
        c, q = load_corpus(n), load_queries(n)
        out[n] = audit(n, c, q)
        if n == "fiqa":
            out["mining"] = mine(c, q, cfg)
    (RESULTS / "dataset_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
