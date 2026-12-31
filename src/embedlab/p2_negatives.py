"""Phase 2 negatives: reranker filter (E3), and its two controls (E2m, E3d). Train labels only.

Usage: python -m embedlab.p2_negatives filter nfcorpus | rankmatched DATASET | densematched DATASET MODEL | select JOBFILE
"""
import json, os, sys, time
import numpy as np, torch
from .data import *
from .lexical import BM25
from .p2 import OUT, P2, TRIPLES, model_cfg, rows_of, tag

DEPTH = 6  # candidates tried per row, as in the pilot


CPU = os.environ.get("JUDGE_CPU") == "1"   # score on CPU while the GPU trains


def hand_over(ds):
    """A GPU job asks a CPU scorer for the same dataset to stop, waits for it, then continues from its cache."""
    pid, stop = RUNS / "p2" / f"judge_{ds}.pid", RUNS / "p2" / f"judge_{ds}.stop"
    if CPU:
        stop.unlink(missing_ok=True); pid.parent.mkdir(parents=True, exist_ok=True); pid.write_text(str(os.getpid())); return
    if pid.exists():
        stop.touch()
        while pid.exists():
            time.sleep(2)


class Judge:
    """bge-reranker-v2-m3 with an on-disk score cache. Scores are a model's opinion, not labels."""
    def __init__(self, ds):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from .audit_negatives import CACHE, JUDGE
        hand_over(ds); self.ds = ds
        local = next((CACHE / ("models--" + JUDGE.replace("/", "--")) / "snapshots").iterdir())
        self.tok = AutoTokenizer.from_pretrained(local)
        self.model = AutoModelForSequenceClassification.from_pretrained(local, dtype=torch.float32 if CPU else torch.float16).to("cpu" if CPU else "mps").eval()
        self.q, self.c, self.file = load_queries(ds), load_corpus(ds), RUNS / "p2" / f"judge_{ds}.json"
        self.cache = json.loads(self.file.read_text()) if self.file.exists() else {}

    def __call__(self, pairs):
        from .audit_negatives import rerank
        key = lambda p: f"{p[0]}|{p[1]}"
        todo = [p for p in sorted(set(pairs)) if key(p) not in self.cache]
        size = 256 if CPU else 2048
        for i in range(0, len(todo), size):
            part = todo[i:i + size]
            s = rerank(self.tok, self.model, [(self.q[a], self.c[b]) for a, b in part])
            self.cache.update({key(p): round(float(x), 4) for p, x in zip(part, s)})
            print("scored", i + len(part), "of", len(todo), flush=True)
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp"); tmp.write_text(json.dumps(self.cache)); tmp.replace(self.file)
            if CPU and (RUNS / "p2" / f"judge_{self.ds}.stop").exists():
                (RUNS / "p2" / f"judge_{self.ds}.pid").unlink(); print("handed over"); raise SystemExit
            if not CPU:
                torch.mps.empty_cache()
        return np.array([self.cache[key(p)] for p in pairs])


def bm25_top(ds, qids, k):
    c, q = load_corpus(ds), load_queries(ds); ids = [d for d in c if norm(c[d])]
    return BM25(ids, [c[d] for d in ids], config()["bm25"]).search(qids, [q[x] for x in qids], k)


def candidates(ds, rows):
    """Per row: surviving BM25 hits starting at E2's negative and moving down, then back up. Empty if BM25 gave none."""
    c, train = load_corpus(ds), load_qrels(ds, "train")
    top = bm25_top(ds, sorted({r["qid"] for r in rows}), config()["negatives"]["bm25_depth"])
    out = []
    for r in rows:
        bad = {norm(c[d]) for d in train[r["qid"]]}
        L = [d for d, _ in sorted(top[r["qid"]].items(), key=lambda x: -x[1]) if d not in train[r["qid"]] and norm(c[d]) not in bad]
        i = L.index(r["bm25"]) if r["bm25"] in L else None
        out.append(L[i:] + L[:i][::-1] if i is not None else [])
    return out


def shuffled_shifts(rows, cand, seed=29):
    """Give each row the list shift (or random fallback) that the filter gave to some other row."""
    has = [i for i, L in enumerate(cand) if L]
    shift = [cand[i].index(rows[i]["bm25_filtered"]) if rows[i]["bm25_filtered"] in cand[i] else None for i in has]
    perm = np.random.default_rng(seed).permutation(len(has)); neg = [r["random"] for r in rows]
    for i, j in zip(has, perm):
        if shift[j] is not None:
            neg[i] = cand[i][min(shift[j], len(cand[i]) - 1)]
    return neg


def save(ds, rows, field, neg, stats):
    tmp = PROC / (TRIPLES[ds] + ".tmp")
    with open(tmp, "w") as f:
        for r, n in zip(rows, neg):
            f.write(json.dumps(r | {field: n}) + "\n")
    tmp.replace(PROC / TRIPLES[ds])
    if CPU:
        (RUNS / "p2" / f"judge_{ds}.pid").unlink(missing_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"rows": len(rows), "differs_from_bm25": sum(r["bm25"] != n for r, n in zip(rows, neg)),
             "equals_random": sum(r["random"] == n for r, n in zip(rows, neg))} | stats
    (OUT / f"neg_{ds}_{field}.json").write_text(json.dumps(stats, indent=1)); print("DEV", field, ds, stats)


def filter_(ds):
    rows = rows_of(ds); cand, judge = candidates(ds, rows), Judge(ds)
    pos = judge([(r["qid"], r["pos"]) for r in rows]); neg, open_ = [None] * len(rows), list(range(len(rows)))
    for k in range(DEPTH):
        have = [i for i in open_ if k < len(cand[i])]
        for i, x in zip(have, judge([(rows[i]["qid"], cand[i][k]) for i in have])):
            if x < pos[i]:
                neg[i] = cand[i][k]
        open_ = [i for i in open_ if neg[i] is None]; print("depth", k, "unresolved", len(open_), flush=True)
    save(ds, rows, "bm25_filtered", [n or r["random"] for n, r in zip(neg, rows)], {"no_accepted_candidate": len(open_)})


def rankmatched(ds):
    rows = rows_of(ds); save(ds, rows, "bm25_rankmatched", shuffled_shifts(rows, candidates(ds, rows)), {})


def densematched(ds, model):
    """Closest frozen-encoder similarity to E3's negative among docs outside BM25's top 1000 that the reranker puts below the positive."""
    rows, c, train = rows_of(ds), load_corpus(ds), load_qrels(ds, "train")
    z = np.load(RUNS / tag(model, ds, "frozen") / f"{ds}.npz"); qe, de = z["q"].astype(np.float32), z["d"].astype(np.float32)
    dids = list(c); di, qi = {d: i for i, d in enumerate(dids)}, {q: i for i, q in enumerate(load_queries(ds))}
    top, judge = bm25_top(ds, sorted({r["qid"] for r in rows}), 1000), Judge(ds)
    pos = judge([(r["qid"], r["pos"]) for r in rows]); ntext = {d: norm(t) for d, t in c.items()}
    cand, target = [], []
    for r in rows:
        s = de @ qe[qi[r["qid"]]]; t = s[di[r["bm25_filtered"]]]; bad = {ntext[d] for d in train[r["qid"]]}
        o, L = np.argsort(np.abs(s - t)), []
        for j in o:
            d = dids[j]
            if d not in top[r["qid"]] and d not in train[r["qid"]] and ntext[d] and ntext[d] not in bad:
                L.append((d, float(s[j])))
                if len(L) == 3:
                    break
        cand.append(L); target.append(float(t))
    neg, sim, open_ = [None] * len(rows), [np.nan] * len(rows), list(range(len(rows)))
    for k in range(3):
        have = [i for i in open_ if k < len(cand[i])]
        for i, x in zip(have, judge([(rows[i]["qid"], cand[i][k][0]) for i in have])):
            if x < pos[i]:
                neg[i], sim[i] = cand[i][k]
        open_ = [i for i in open_ if neg[i] is None]; print("depth", k, "unresolved", len(open_), flush=True)
    d = np.array(sim) - np.array(target)
    save(ds, rows, "dense_matched", [n or r["random"] for n, r in zip(neg, rows)],
         {"no_accepted_candidate": len(open_), "matched_to": model, "abs_sim_gap_p50_p95": np.nanpercentile(np.abs(d), [50, 95]).round(4).tolist(),
          "mean_sim_gap": round(float(np.nanmean(d)), 4)})


def select_(jobfile):
    from .p2_select import jobs, select
    lr = select(); J = jobs(lr)
    with open(jobfile, "a") as f:
        f.write("".join(j + "\n" for j in J))
    print("DEV selected", lr, len(J), "jobs appended")


if __name__ == "__main__":
    {"select": select_, "audit": lambda ds: __import__("embedlab.p2_audit", fromlist=["audit"]).audit(ds), "filter": filter_, "rankmatched": rankmatched, "densematched": densematched}[sys.argv[1]](*sys.argv[2:])
