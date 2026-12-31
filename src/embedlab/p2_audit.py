"""Phase 2C negative audit on a fixed sample of training rows, plus a blinded annotation packet (local only: it contains dataset text)."""
import csv, json, sys
import numpy as np
from .data import *
from .p2 import OUT, P2, model_cfg, rows_of, tag
from .p2_negatives import Judge, bm25_top
from .analyze import bm25s_tokens

FIELDS = ("pos", "random", "bm25", "bm25_filtered", "bm25_rankmatched", "dense_matched")


def auc(p, n):
    o = np.argsort(np.concatenate([p, n]), kind="stable"); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def audit(ds, n=1000):
    allrows = rows_of(ds); c, q, train = load_corpus(ds), load_queries(ds), load_qrels(ds, "train")
    pick = np.random.default_rng(1).choice(len(allrows), n, replace=False); rows = [allrows[i] for i in pick]
    F = [f for f in FIELDS if f in rows[0]]; judge = Judge(ds)
    J = {f: judge([(r["qid"], r[f]) for r in rows]) for f in F}
    class T: stop, stem = config()["bm25"]["stopwords"], __import__("Stemmer").Stemmer("english")
    qt = [set(x) for x in bm25s_tokens(T, [q[r["qid"]] for r in rows])]
    dids, qi = {d: i for i, d in enumerate(c)}, {x: i for i, x in enumerate(q)}
    emb = {}
    for m in P2["models"]:
        z = np.load(RUNS / tag(m, ds, "frozen") / f"{ds}.npz"); emb[m] = z["q"].astype(np.float32), z["d"].astype(np.float32)
    out = {"dataset": ds, "n": n, "judge": "bge-reranker-v2-m3 (a model score, not ground truth)",
           "judge_auc_labelled_positive_vs_random": auc(J["pos"], J["random"]), "fields": {}}
    qn = {r["qid"]: {norm(c[d]) for d in train[r["qid"]]} for r in rows}
    for f in F:
        dt = [set(x) for x in bm25s_tokens(T, [c[r[f]] for r in rows])]
        p = 1 / (1 + np.exp(-J[f])); L = np.array([len(c[r[f]].split()) for r in rows])
        e = {"reranker_prob_median": float(np.median(p)), "reranker_prob_over_0.5": float((p > .5).mean()),
             "query_terms_in_doc": float(np.mean([len(a & b) / len(a) for a, b in zip(qt, dt) if a])),
             "words_p25_p50_p75": np.percentile(L, [25, 50, 75]).tolist()}
        for m, (qe, de) in emb.items():
            s = np.array([qe[qi[r["qid"]]] @ de[dids[r[f]]] for r in rows]); sp = np.array([qe[qi[r["qid"]]] @ de[dids[r["pos"]]] for r in rows])
            e[f"frozen_{m}"] = {"similarity_p10_p50_p90": np.percentile(s, [10, 50, 90]).round(3).tolist()} | ({} if f == "pos" else {"scores_at_least_positive": float((s >= sp).mean())})
        if f != "pos":
            e |= {"known_positive_contamination": float(np.mean([r[f] in train[r["qid"]] or norm(c[r[f]]) in qn[r["qid"]] for r in rows])),
                  "suspected_false_negative": float((J[f] >= J["pos"]).mean()), "distinct_docs_in_all_rows": len({r[f] for r in allrows}),
                  "same_as_random_arm": float(np.mean([r[f] == r["random"] for r in rows])) }
        out["fields"][f] = e
    # Retained candidates: how many of the first 10 usable BM25 hits does the filter accept? 150 distinct queries.
    seen, sub = set(), []
    for i, r in enumerate(rows):
        if r["qid"] not in seen and len(sub) < 150:
            seen.add(r["qid"]); sub.append(i)
    top = bm25_top(ds, sorted(seen), 50); keep = []
    for i in sub:
        r = rows[i]; L = [d for d, _ in sorted(top[r["qid"]].items(), key=lambda x: -x[1]) if d not in train[r["qid"]] and norm(c[d]) not in qn[r["qid"]]][:10]
        keep.append((len(L), int((judge([(r["qid"], d) for d in L]) < J["pos"][i]).sum()) if L else 0))
    k = np.array(keep); out["first10_bm25_hits"] = {"queries": len(k), "usable_mean": float(k[:, 0].mean()), "accepted_mean": float(k[:, 1].mean()), "queries_with_none_accepted": int((k[:, 1] == 0).sum())}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"negative_audit_{ds}.json").write_text(json.dumps(out, indent=1))
    packet(ds, rows, J, c, q); print("DEV audit", ds, {f: v.get("suspected_false_negative") for f, v in out["fields"].items()})


def packet(ds, rows, J, c, q, per=20):
    """Blinded items: labelled positives, random, reranker-suspected and reranker-accepted BM25 negatives, in shuffled order."""
    rng = np.random.default_rng(7); sus = J["bm25"] >= J["pos"]
    groups = {"positive": [(i, "pos") for i in range(len(rows))], "random": [(i, "random") for i in range(len(rows))],
              "bm25_suspected": [(i, "bm25") for i in np.where(sus)[0]], "bm25_accepted": [(i, "bm25") for i in np.where(~sus)[0]]}
    items = [(g, *L[j]) for g, L in groups.items() for j in rng.choice(len(L), min(per, len(L)), replace=False)]
    items = [items[j] for j in rng.permutation(len(items))]
    d = ROOT / "datasets/annotation"; d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{ds}_packet.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "query", "document", "relevance_0_1_2", "notes"])
        w.writerows([f"{ds}-{n:03d}", q[rows[i]["qid"]], c[rows[i][k]], "", ""] for n, (g, i, k) in enumerate(items))
    with open(d / f"{ds}_key_DO_NOT_OPEN_BEFORE_LABELLING.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "group", "qid", "doc", "reranker_logit", "positive_logit"])
        w.writerows([f"{ds}-{n:03d}", g, rows[i]["qid"], rows[i][k], J[k][i], J["pos"][i]] for n, (g, i, k) in enumerate(items))


if __name__ == "__main__":
    audit(sys.argv[1])
