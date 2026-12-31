"""Encode a model, store embeddings, score dense + hybrid. Test scoring requires --test."""
import argparse, gzip, json, time
import numpy as np, torch
from .data import *
from .encoder import encode, load, search
from .lexical import BM25
from .ranking import mean, own_metrics, rrf, trec_metrics


def embed_all(path, name, out, cfg):
    """Corpus and all queries, cached as float16 .npz. No labels are involved."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        z = np.load(out)
        return z["q"].astype(np.float32), z["d"].astype(np.float32)
    c, q = load_corpus(name), load_queries(name)
    tok, model = load(path, torch.float16, cfg.get("pooling", "cls"))
    t = time.time()
    d = encode(tok, model, list(c.values()), cfg["eval_max_len"])
    qe = encode(tok, model, [cfg["query_prefix"] + x for x in q.values()], cfg["eval_max_len"])
    print(f"encoded {name} {len(d)}+{len(qe)} in {time.time()-t:.0f}s", flush=True)
    np.savez(out, q=qe.astype(np.float16), d=d.astype(np.float16))
    del model; torch.mps.empty_cache()
    return qe, d


def bm25_run(name, split, cfg, unlock=False):
    """BM25 run restricted to the split's queries; cached."""
    p = RUNS / "bm25" / f"{name}.{split}.json.gz"
    if p.exists():
        return json.loads(gzip.open(p, "rt").read())
    c, q, qr = load_corpus(name), load_queries(name), load_qrels(name, split, unlock)
    qids = sorted(qr)
    run = BM25(list(c), list(c.values()), cfg["bm25"]).search(qids, [q[x] for x in qids], cfg["rrf"]["depth"])
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as f:
        f.write(json.dumps(run))
    return run


def score(tag, path, name, split, cfg, unlock=False, bm=None, save=True):
    """Returns {dense, hybrid} means and writes per-query metrics."""
    qe, de = embed_all(path, name, RUNS / tag / f"{name}.npz", cfg)
    qr = load_qrels(name, split, unlock)
    ids = {q: i for i, q in enumerate(load_queries(name))}
    qids = sorted(qr)
    dense = search(qe[[ids[q] for q in qids]], de, qids, list(load_corpus(name)), cfg["rrf"]["depth"])
    bm = bm or bm25_run(name, split, cfg, unlock)
    hyb = rrf([bm, dense], cfg["rrf"]["k"], cfg["rrf"]["depth"])
    res = {}
    for m, run in (("dense", dense), ("hybrid", hyb)):
        pq = trec_metrics(qr, run)
        own = mean(own_metrics(qr, run))
        assert all(abs(own[k] - v) < 1e-6 for k, v in mean(pq).items()), "evaluator mismatch"
        res[m] = mean(pq)
        if save:
            p = RESULTS / "per_query" / f"{name}.{split}.{tag.replace('/', '_')}.{m}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({q: {k: round(x, 6) for k, x in v.items()} for q, v in pq.items()}))
    return res, dense


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--tags", nargs="+", required=True, help="'frozen' or checkpoint names under checkpoints/")
    a.add_argument("--datasets", nargs="+", default=["fiqa"]); a.add_argument("--test", action="store_true")
    a.add_argument("--out", required=True)
    a = a.parse_args(); cfg, out = config(), {}
    split = "test" if a.test else "dev"
    for n in a.datasets:
        bm = bm25_run(n, split, cfg, a.test)
        out[n] = {"bm25": mean(trec_metrics(load_qrels(n, split, a.test), bm))}
        for t in a.tags:
            path = cfg["model"] if t == "frozen" else CKPT / t
            out[n][t] = score(t, path, n, split, cfg, a.test, bm)[0]
            print(n, split, t, {m: round(v["ndcg@10"], 4) for m, v in out[n][t].items()}, flush=True)
    (RESULTS / a.out).write_text(json.dumps(out, indent=1))
