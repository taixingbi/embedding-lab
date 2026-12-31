"""Phase 3B: what differs between positives and each kind of negative? Train split only, no training.

python -m embedlab.p3_audit DATASET | plot
Lengths, overlap and similarity use all training rows. Reranker scores use the 1,000 rows of the Phase 2 audit, which are fully cached.
"""
import json, sys
import numpy as np
from .analyze import bm25s_tokens
from .data import *
from .p2 import P2, model_cfg, rows_of, tag

OUT = RESULTS / "p3"
FIELDS = ("pos", "random", "bm25", "bm25_filtered")
MAXLEN = config()["train"]["max_doc_len"]      # includes [CLS] and [SEP]


def ranks(x):
    """Average ranks, so ties (lengths, overlap) are handled."""
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(n); return ((end - n + 1 + end) / 2)[inv]


def spearman(x, y):
    a, b = ranks(np.asarray(x)), ranks(np.asarray(y))
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def token_lengths(texts, model="bge"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_cfg(model)["model"])
    e = tok(texts, truncation=False, return_offsets_mapping=True, verbose=False)
    n = np.array([len(x) for x in e["input_ids"]])
    # character position where the training-time input ends
    cut = [len(t) if len(o) <= MAXLEN else o[MAXLEN - 2][1] for t, o in zip(texts, e["offset_mapping"])]
    return n, cut


def dist(x):
    return dict(zip(("p10", "p25", "p50", "p75", "p90"), np.percentile(x, [10, 25, 50, 75, 90]).round(3).tolist())) | {"mean": round(float(np.mean(x)), 3)}


def usable(top, qid, train, ntext):
    bad = {ntext[d] for d in train[qid]}
    return [d for d, _ in sorted(top[qid].items(), key=lambda x: -x[1]) if d not in train[qid] and ntext[d] not in bad]


def audit(ds):
    rows, c, q, train = rows_of(ds), load_corpus(ds), load_queries(ds), load_qrels(ds, "train")
    ids = list(c); di, qi = {d: i for i, d in enumerate(ids)}, {x: i for i, x in enumerate(q)}
    full, cut = token_lengths([c[d] for d in ids]); eff = np.minimum(full, MAXLEN)
    other, _ = token_lengths([c[d] for d in ids[:2000]], "minilm"); same_tok = bool((other == full[:2000]).all())
    class T: stop, stem = config()["bm25"]["stopwords"], __import__("Stemmer").Stemmer("english")
    uq = sorted({r["qid"] for r in rows}); qt = dict(zip(uq, map(set, bm25s_tokens(T, [q[x] for x in uq]))))
    ud = sorted({r[f] for r in rows for f in FIELDS}); dt = dict(zip(ud, map(set, bm25s_tokens(T, [c[d] for d in ud]))))
    dv = dict(zip(ud, map(set, bm25s_tokens(T, [c[d][:cut[di[d]]] for d in ud]))))
    emb = {m: [np.load(RUNS / tag(m, ds, "frozen") / f"{ds}.npz")[k].astype(np.float32) for k in "qd"] for m in P2["models"]}
    pick = np.random.default_rng(1).choice(len(rows), 1000, replace=False)
    cache = json.loads((RUNS / "p2" / f"judge_{ds}.json").read_text())
    ntext = {d: norm(t) for d, t in c.items()}
    X = {}
    for f in FIELDS:
        j = np.array([di[r[f]] for r in rows]); k = np.array([qi[r["qid"]] for r in rows])
        X[f] = {"tokens": full[j].astype(float), "tokens_seen": eff[j].astype(float),
                "query_terms_in_doc": np.array([len(qt[r["qid"]] & dt[r[f]]) / max(1, len(qt[r["qid"]])) for r in rows]),
                "query_terms_in_seen_part": np.array([len(qt[r["qid"]] & dv[r[f]]) / max(1, len(qt[r["qid"]])) for r in rows])}
        for m, (qe, de) in emb.items():
            X[f][f"sim_{m}"] = np.einsum("ij,ij->i", qe[k], de[j])
        X[f]["reranker_logit"] = np.array([cache[f"{rows[i]['qid']}|{rows[i][f]}"] for i in pick])
    P = X["pos"]
    out = {"dataset": ds, "rows": len(rows), "reranker_rows": len(pick), "max_doc_tokens_in_training": MAXLEN, "tokenizers_agree": same_tok,
           "reranker_note": "model score, not ground truth" + ("; barely separates positives from random here (AUC 0.667), so do not read as contamination" if ds == "nfcorpus" else ""),
           "corpus_tokens": dist(full), "fields": {}, "spearman": {}}
    for f in FIELDS:
        x = X[f]; e = {k: dist(v) for k, v in x.items()}
        e["truncated"] = float((x["tokens"] > MAXLEN).mean())
        if f != "pos":
            r, rs = x["tokens"] / P["tokens"], x["tokens_seen"] / P["tokens_seen"]
            e |= {"length_ratio_to_positive": dist(r), "length_ratio_to_positive_seen": dist(rs), "longer_than_positive": float((r > 1).mean()),
                  "longer_than_positive_seen": float((rs > 1).mean()), "log_ratio_mean": float(np.log(r).mean()),
                  "smd_log_tokens": float((np.log(x["tokens"]).mean() - np.log(P["tokens"]).mean()) / np.sqrt((np.log(x["tokens"]).var() + np.log(P["tokens"]).var()) / 2)),
                  "known_positive_contamination": float(np.mean([r_[f] in train[r_["qid"]] or ntext[r_[f]] in {ntext[d] for d in train[r_["qid"]]} for r_ in rows])),
                  "suspected_false_negative": float((x["reranker_logit"] >= P["reranker_logit"]).mean()),
                  "sim_at_least_positive": {m: float((x[f"sim_{m}"] >= P[f"sim_{m}"]).mean()) for m in emb},
                  "same_as_random": float(np.mean([r_[f] == r_["random"] for r_ in rows]))}
        out["fields"][f] = e
        K = list(x); out["spearman"][f] = {a: {b: round(spearman(*(x[z][pick] if len(x[z]) > 1000 and "reranker_logit" in (a, b) else x[z] for z in (a, b))), 3) for b in K} for a in K}
    # Do suspected false negatives differ in length? (BM25 negatives, reranked rows)
    s = X["bm25"]["reranker_logit"] >= P["reranker_logit"]; L = X["bm25"]["tokens"][pick]; r = L / P["tokens"][pick]
    out["bm25_suspected_vs_accepted"] = {n: {"n": int(k.sum()), "tokens_p50": float(np.median(L[k])), "ratio_p50": round(float(np.median(r[k])), 3)} for n, k in (("suspected", s), ("accepted", ~s))}
    # Could BM25 negatives be length-matched at all? Hits per row within a tolerance of the positive's length.
    from .p2_negatives import bm25_top
    deep = bm25_top(ds, uq, 1000); hits = {x: np.array([di[d] for d in usable(deep, x, train, ntext)], int) for x in uq}
    A = {}
    for depth in (50, 200, 1000):
        for name, tol in (("10pct", .10), ("20pct", .20)):
            for unit, l in (("full", full), ("seen", eff)):
                n = [int((np.abs(l[hits[r["qid"]][:depth]] / l[di[r["pos"]]] - 1) <= tol).sum()) for r in rows]
                A[f"top{depth}_{name}_{unit}"] = {"rows_with_match": round(float(np.mean(np.array(n) > 0)), 4), "matches_p50": float(np.median(n))}
    out["bm25_match_availability"] = A; out["rows_without_bm25_hit"] = int(sum(len(hits[r["qid"]]) == 0 for r in rows))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"negative_audit_{ds}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / f"lengths_{ds}.npz", **{f: X[f]["tokens"].astype(np.int32) for f in FIELDS})
    print("DONE", ds)


def plot():
    import matplotlib.pyplot as plt
    from .p2_plots import AXIS, COLOR, GRID, SOFT
    S = [("pos", "Labelled positive", "#191919"), ("random", "Random", COLOR["E1"]), ("bm25", "BM25", COLOR["E2"]), ("bm25_filtered", "Filtered BM25", COLOR["E3"])]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for a, ds, name in zip(ax, P2["datasets"], ("FiQA", "NFCorpus")):
        z = np.load(OUT / f"lengths_{ds}.npz"); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
        for f, lab, col in S:
            x = np.sort(z[f]); a.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, lw=2, ls="--" if f == "pos" else "-", label=lab)
        a.axvline(MAXLEN, color=AXIS, lw=1); a.text(MAXLEN * 1.05, .03, "training cut-off,\n256 tokens", color=SOFT, fontsize=9)
        a.set_xscale("log"); a.set_xlim(16, 2048); a.set_xticks([32, 64, 128, 256, 512, 1024], ["32", "64", "128", "256", "512", "1,024"]); a.minorticks_off()
        a.set_title(name, loc="left", fontsize=11, fontweight="medium"); a.set_xlabel("Document length, tokens (log scale)")
    ax[0].set_ylabel("Share of training rows at or below")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper left", bbox_to_anchor=(.06, .92), ncol=4, frameon=False, labelcolor=SOFT)
    fig.suptitle("Document length by role in training", x=.07, y=.985, ha="left", fontsize=13, fontweight="medium")
    fig.tight_layout(rect=(0, 0, 1, .87)); fig.savefig(ROOT / "reports/figures/p3_lengths.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    plot() if sys.argv[1] == "plot" else audit(sys.argv[1])
