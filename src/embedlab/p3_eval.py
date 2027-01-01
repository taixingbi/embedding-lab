"""Phase 3E: scores, factorial effects, length diagnostics and the registered H3 rule (DECISION_LOG items 57-58).

python -m embedlab.p3_eval dev|final      `final` also unlocks test
"""
import json, sys
import numpy as np
from .data import *
from .encoder import search
from .evaluate import bm25_run
from .p2 import P2, model_cfg, tag as p2_tag
from .p2_eval import FIX, ci, run_scores
from .p3 import OUT, P3, tag
from .p3_audit import ranks, token_lengths
from .ranking import METRICS

ARMS = tuple(P3["arms"]); TRAIN_CAP, EVAL_CAP = config()["train"]["max_doc_len"], config()["eval_max_len"]
# Each effect is a weighted sum of arms; weights apply to per-query scores of the same seed.
EFFECTS = {"L2-L1": {"L2": 1, "L1": -1}, "L4-L3": {"L4": 1, "L3": -1}, "L3-L1": {"L3": 1, "L1": -1}, "L4-L2": {"L4": 1, "L2": -1},
           "length": {"L2": .5, "L1": -.5, "L4": .5, "L3": -.5}, "source": {"L3": .5, "L1": -.5, "L4": .5, "L2": -.5}, "interaction": {"L4": 1, "L3": -1, "L2": -1, "L1": 1}}


def effect(Y, w, **k):
    """Y: {arm: [seeds, queries]}. Interval over queries, plus one that also resamples seeds."""
    n = min(len(Y[a]) for a in w); z = sum(v * Y[a][:n] for a, v in w.items()); return ci(np.zeros_like(z), z, **k)


def runs(model, ds):
    """{arm: [tags]}: the four arms, limited to seeds every arm has, then references from Phase 2 at the same learning rate."""
    has = lambda t: (RUNS / t / f"{ds}.npz").exists(); S = [s for s in P3["seeds"] if all(has(tag(model, ds, a, s)) for a in ARMS)]
    out = {a: [tag(model, ds, a, s) for s in S] for a in ARMS} if S else {}
    ref = {"frozen": [p2_tag(model, ds, "frozen")], **{a: [p2_tag(model, ds, a, P3["lr"], s) for s in P3["seeds"]] for a in ("E1", "E2")}} if ds in P2["datasets"] else {"frozen": [tag(model, ds, "frozen")]}
    return S, out | {a: [t for t in T if has(t)] for a, T in ref.items() if any(map(has, T))}


def pearson(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True); return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def length_scores(model, ds, t, qids, qr, frozen, L, bg):
    """Per labelled pair: rank and score of the relevant document. Per query: how scores relate to length."""
    z = np.load(RUNS / t / f"{ds}.npz"); ids = {q: i for i, q in enumerate(load_queries(ds))}; di = {d: i for i, d in enumerate(load_corpus(ds))}
    S = z["q"].astype(np.float32)[[ids[q] for q in qids]] @ z["d"].astype(np.float32).T
    rank = [1 + int((S[i] > S[i, di[d]]).sum()) for i, q in enumerate(qids) for d in qr[q]]; sc = [float((S[i, di[d]] - S[i, bg].mean()) / S[i, bg].std()) for i, q in enumerate(qids) for d in qr[q]]
    lg = np.log(L); r = np.stack([ranks(x) for x in S[:, bg]]); pref = pearson(r, np.broadcast_to(ranks(L[bg]), r.shape))
    top = np.argpartition(-S, 10, axis=1)[:, :10]; toplen = np.median(L[top], 1); slope = np.full(len(qids), np.nan)
    if frozen is not None:   # among the frozen model's top 200: does the score change depend on length once the frozen score is held fixed?
        for i in range(len(qids)):
            c = np.argpartition(-frozen[i], 200)[:200]; X = np.stack([np.ones(200), lg[c], frozen[i, c]], 1)
            slope[i] = np.linalg.lstsq(X, (S[i, c] - S[i, c].mean()) / S[i, c].std() - (frozen[i, c] - frozen[i, c].mean()) / frozen[i, c].std(), rcond=None)[0][1]
    return S, {"rank": np.array(rank), "score": np.array(sc), "pref": pref, "toplen": toplen, "slope": slope}


def groups(full):
    """Short/long at the median and at the training cut-off; fifths of original length."""
    m = np.median(full); q = np.quantile(full, [.2, .4, .6, .8]); f = np.searchsorted(q, full, side="right")
    return {"short (<= median)": full <= m, "long (> median)": full > m, "fits in training window": full <= TRAIN_CAP, "cut in training": full > TRAIN_CAP, **{f"fifth {i+1}": f == i for i in range(5)}}


def analyse(model, ds, split):
    unlock = split == "test"; qr, bm = load_qrels(ds, split, unlock), bm25_run(ds, split, model_cfg(model), unlock); qids = sorted(qr); seeds, T = runs(model, ds)
    F = {a: np.array([run_scores(model, ds, t, split, qr, bm, check=True)[0] for t in ts]) for a, ts in T.items()}      # seeds, weights, metrics, queries
    Y = {s: {a: f[:, w] for a, f in F.items()} for s, w in (("dense", -1), ("equal_rrf", FIX))}
    out = {"queries": len(qids), "seeds": seeds, "table": {s: {a: dict(zip(METRICS, y.mean((0, 2)).round(4).tolist())) | {"seed_ndcg@10": y[:, 0].mean(1).round(4).tolist()} for a, y in v.items()} for s, v in Y.items()}}
    out["effects"] = {s: {m: {e: effect({a: y[:, i] for a, y in Y[s].items()}, w) for e, w in EFFECTS.items()} for i, m in enumerate(METRICS)} for s in Y}
    out["vs_frozen"] = {a: ci(Y["dense"]["frozen"][:, 0], Y["dense"][a][:, 0]) for a in ARMS}
    # Length diagnostics
    c = load_corpus(ds); full = token_lengths(list(c.values()))[0].astype(float); di = {d: i for i, d in enumerate(c)}; bg = np.random.default_rng(0).choice(len(full), 5000, replace=False)
    pl = np.array([full[di[d]] for q in qids for d in qr[q]]); own = np.repeat(np.arange(len(qids)), [len(qr[q]) for q in qids]); G = groups(pl)
    fz, D0 = length_scores(model, ds, T["frozen"][0], qids, qr, None, full, bg); D = {"frozen": [D0]}
    for a in (*ARMS, *(x for x in ("E1", "E2") if x in T)):
        D[a] = [length_scores(model, ds, t, qids, qr, fz, full, bg)[1] for t in T[a]]
    n = len(qids); boot = np.stack([np.bincount(np.random.default_rng(i).integers(0, n, n), minlength=n) for i in range(2000)]).astype(float)
    def pair_ci(x, k):
        w = boot[:, own[k]]; b = (w @ x[k]) / w.sum(1); return {"delta": float(x[k].mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}
    def query_ci(x):
        b = boot @ x / n; return {"delta": float(x.mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}
    hit = {a: np.mean([d["rank"] <= 10 for d in v], 0) for a, v in D.items()}; hit100 = {a: np.mean([d["rank"] <= 100 for d in v], 0) for a, v in D.items()}
    lr = {a: np.mean([np.log2(d["rank"]) for d in v], 0) for a, v in D.items()}; sc = {a: np.mean([d["score"] for d in v], 0) for a, v in D.items()}
    comb = lambda X, w: sum(v * X[a] for a, v in w.items()); P = {}
    for g, k in G.items():
        P[g] = {"pairs": int(k.sum()), "median_tokens": float(np.median(pl[k])), "recall@10": {a: round(float(h[k].mean()), 4) for a, h in hit.items()}, "recall@100": {a: round(float(h[k].mean()), 4) for a, h in hit100.items()},
                "log2_rank_change_vs_frozen": {a: round(float((x[k] - lr["frozen"][k]).mean()), 3) for a, x in lr.items()}, "score_change_vs_frozen_sd": {a: round(float((x[k] - sc["frozen"][k]).mean()), 3) for a, x in sc.items()},
                "recall@10_effects": {e: pair_ci(comb(hit, w), k) for e, w in EFFECTS.items()}, "log2_rank_effects": {e: pair_ci(comb(lr, w), k) for e, w in EFFECTS.items()}}
    # Same query, one short and one long relevant document: query characteristics cancel
    lo, hi = G["short (<= median)"], G["long (> median)"]; both = [i for i in range(n) if lo[own == i].any() and hi[own == i].any()]
    gap = {a: np.array([h[(own == i) & hi].mean() - h[(own == i) & lo].mean() for i in both]) for a, h in hit.items()}; rng = np.random.default_rng(0); ix = rng.integers(0, len(both), (5000, len(both)))
    within = {"queries": len(both), "long_minus_short_recall@10": {a: round(float(g.mean()), 4) for a, g in gap.items()}, "effects": {}}
    for e, w in EFFECTS.items():
        x = comb(gap, w); b = x[ix].mean(1); within["effects"][e] = {"delta": float(x.mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}
    pq = {m: {a: np.mean([d[m] for d in v], 0) for a, v in D.items()} for m in ("pref", "toplen", "slope")}
    out["length"] = {"unit": f"original tokens; training sees {TRAIN_CAP}, evaluation {EVAL_CAP}", "groups": P, "within_query": within,
                     "score_length_correlation": {a: round(float(x.mean()), 4) for a, x in pq["pref"].items()}, "median_tokens_top10": {a: round(float(x.mean()), 1) for a, x in pq["toplen"].items()},
                     "score_change_slope_on_log_length": {a: round(float(x.mean()), 4) for a, x in pq["slope"].items() if a != "frozen"},
                     "effects": {m: {e: query_ci(comb(pq[m], w)) for e, w in EFFECTS.items()} for m in pq}}
    if unlock:
        np.savez_compressed(OUT / f"per_query_{model}_{ds}.npz", qids=np.array(qids), **{f"{a}_{s}": y[:, 0].astype(np.float32) for s, v in Y.items() for a, y in v.items()})
    return out


down = lambda c: c["hi"] < 0


def decide(test, dev, adequate):
    """test, dev: {model: {effect: interval}} on dense nDCG@10. Registered in items 57-58."""
    sup = {m: down(e["L2-L1"]) and down(e["L4-L3"]) and e["length"]["delta"] <= -P3["meaningful"] and all(x < 0 for x in e["length"].get("per_seed", [e["length"]["delta"]])) and down(dev[m]["length"]) for m, e in test.items()}
    if not adequate:
        h3 = "INCONCLUSIVE"
    elif len(sup) == len(P3["models"]) and all(sup.values()):
        h3 = "GO"
    elif len(sup) == len(P3["models"]) and all(e["length"]["lo"] > -P3["meaningful"] for e in test.values()):
        h3 = "NO-GO"
    else:
        h3 = "CONDITIONAL GO" if any(down(e[k]) for e in test.values() for k in ("L2-L1", "L4-L3")) else "INCONCLUSIVE"
    return {"supports_H3": sup, "contrast_adequate": adequate, "H3": h3, "source_effect_clear_at_matched_length": {m: down(e["L3-L1"]) for m, e in test.items()}}


def confirm(test, adequate):
    """Independent confirmation on a second dataset. test: {model: L2-L1 interval on dense nDCG@10}. Registered in items 71-75."""
    sup = {m: down(c) and all(x < 0 for x in c["per_seed"]) for m, c in test.items()}; every = len(test) == len(P3["models"])
    if not adequate or not every: r = "INCONCLUSIVE"
    elif all(sup.values()): r = "CONFIRMED"
    elif any(sup.values()): r = "PARTLY CONFIRMED"
    elif all(c["lo"] > -P3["meaningful"] for c in test.values()): r = "NOT CONFIRMED"
    else: r = "INCONCLUSIVE"
    return {"supports": sup, "contrast_adequate": adequate, "at_least_meaningful_size": {m: c["delta"] <= -P3["meaningful"] for m, c in test.items()}, "length_effect": r}


def pooled(model, ds, extra=None):
    """L2-L1 on dev and test queries together, and on test with another relevance file (sensitivity checks)."""
    out, D = {}, []
    for split in ("dev", "test"):
        qr, bm = load_qrels(ds, split, True), bm25_run(ds, split, model_cfg(model), True); Y = {a: np.array([run_scores(model, ds, tag(model, ds, a, s), split, qr, bm, check=False)[0][-1, 0] for s in P3["seeds"]]) for a in ("L1", "L2")}; D.append(Y)
    out["dev+test"] = effect({a: np.concatenate([d[a] for d in D], 1) for a in ("L1", "L2")}, EFFECTS["L2-L1"])
    if extra and (RAW / ds / "qrels" / f"{extra}.tsv").exists():
        qr = load_qrels(ds, extra, True); Y = {a: np.array([run_scores(model, ds, tag(model, ds, a, s), "test", qr, bm, check=False)[0][-1, 0] for s in P3["seeds"]]) for a in ("L1", "L2")}; out[extra] = effect(Y, EFFECTS["L2-L1"])
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    ds = sys.argv[2] if len(sys.argv) > 2 else P3["dataset"]; splits = ("dev", "test") if sys.argv[1] == "final" else ("dev",)
    M = [m for m in P3["models"] if runs(m, ds)[0]]
    with ProcessPoolExecutor(4) as ex:
        f = {(m, s): ex.submit(analyse, m, ds, s) for m in M for s in splits}; R = {f"{m}/{s}": x.result() for (m, s), x in f.items()}
    fmt = lambda c: f"{c['delta']:+.4f}[{c['lo']:+.4f},{c['hi']:+.4f}]"
    if "test" in splits:
        bal = json.loads((OUT / f"balance_{ds}.json").read_text())["contrast"]["adequate"]; E = lambda s: {m: R[f"{m}/{s}"]["effects"]["dense"]["ndcg@10"] for m in M}
        if ds == P3["dataset"]:
            R["decision"] = decide(E("test"), E("dev"), bal)
        else:
            C, c = json.loads((OUT / f"balance_{ds}.json").read_text())["contrast"], P3["contrast"]
            R["decision"] = confirm({m: e["L2-L1"] for m, e in E("test").items()}, C["between"]["L2-L1"] >= c["min_between"] and all(abs(C["to_target"][k]) <= c["max_to_target"] for k in ("L1-pos", "L2-L4")))
            R["sensitivity"] = {m: pooled(m, ds, "test_official") for m in M}; print(json.dumps(R["sensitivity"]))
        print(json.dumps(R["decision"]))
    (OUT / f"results_{ds}_{'final' if 'test' in splits else 'dev'}.json").write_text(json.dumps(R, indent=1))
    for k, r in R.items():
        if k in ("decision", "sensitivity"): continue
        print("\n##", k, r["queries"], "queries, seeds", r["seeds"])
        for s, t in r["table"].items(): print(s, {a: (v["ndcg@10"], v["seed_ndcg@10"]) for a, v in t.items()})
        for s in r["effects"]: print(s, "nDCG", {e: fmt(c) for e, c in r["effects"][s]["ndcg@10"].items()})
        L = r["length"]; print("corr", L["score_length_correlation"], "\ntop10", L["median_tokens_top10"], "\nslope", L["score_change_slope_on_log_length"], "\nwithin", L["within_query"]["long_minus_short_recall@10"], {e: fmt(c) for e, c in L["within_query"]["effects"].items()})
        for g, v in L["groups"].items(): print(g, v["pairs"], v["median_tokens"], v["recall@10"], {e: fmt(v["recall@10_effects"][e]) for e in ("L2-L1", "L4-L3", "L3-L1", "length")})
