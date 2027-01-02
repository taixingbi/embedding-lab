"""Phase 4E: scores, difficulty and risk contrasts, mechanism groups and the registered H1/H2 rules.

python -m embedlab.p4_eval dev|final [DATASET]      `final` also unlocks test
"""
import itertools, json, sys
import numpy as np
from .data import *
from .evaluate import bm25_run
from .p2 import P2, model_cfg
from .p2_eval import FIX, run_scores
from .p3_audit import token_lengths
from .p4 import OUT, P4, tag
from .ranking import METRICS

W = P2["fusion"]["weights"]; MID = {a: sum(P4["bands"][b]) / 2 for a, (b, _) in P4["arms"].items()}; LOW = ("D1", "D2", "D3", "D4"); PAIRS = [f"{b}-{a}" for a, b in itertools.combinations(LOW, 2)]
_x = np.array([MID[a] for a in LOW]); TREND = dict(zip(LOW, ((_x - _x.mean()) / ((_x - _x.mean()) ** 2).sum()).tolist()))   # least-squares slope per unit of difficulty
EFFECTS = {p: {p[:2]: 1, p[3:]: -1} for p in (*PAIRS, "D5-D3", "D4-D5")} | {"trend": TREND}
EXTRA = {"D6-D4": {"D6": 1, "D4": -1}, "D6-D5": {"D6": 1, "D5": -1}, "risk x difficulty": {"D6": 1, "D4": -1, "D5": -1, "D3": 1}}


def seeds_of(model, ds, arms):
    return [s for s in P4["seeds"] if all((RUNS / tag(model, ds, a, s) / f"{ds}.npz").exists() for a in arms)]


def boot(z, level=.95, n=10000):
    """z: [seeds, queries] differences. Interval over queries of the seed mean."""
    d = z.mean(0); rng = np.random.default_rng(0); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]); q = (1 - level) / 2
    return {"delta": float(d.mean()), "lo": float(np.quantile(b, q)), "hi": float(np.quantile(b, 1 - q)), "per_seed": z.mean(1).round(5).tolist()}


def contrast(Y, w, **k):
    return boot(sum(v * Y[a] for a, v in w.items()), **k)


def analyse(model, ds, split):
    un = split == "test"; qr, bm = load_qrels(ds, split, un), bm25_run(ds, split, model_cfg(model), un); qids = sorted(qr); core = P4["core"]; S = seeds_of(model, ds, core); S6 = [s for s in S if s in seeds_of(model, ds, ["D6"])]
    T = {"frozen": [tag(model, ds, "frozen")], **{a: [tag(model, ds, a, s) for s in S] for a in core}} | ({"D6": [tag(model, ds, "D6", s) for s in S6]} if S6 else {})
    F = {a: np.array([run_scores(model, ds, t, split, qr, bm, check=True)[0] for t in ts]) for a, ts in T.items()}     # seeds, weights, metrics, queries
    dq = load_qrels(ds, "dev"); db = bm25_run(ds, "dev", model_cfg(model)); Fd = F if not un else {a: np.array([run_scores(model, ds, t, "dev", dq, db, check=False)[0] for t in ts]) for a, ts in T.items()}
    wsel = {a: int(np.argmax(f[:, :, 0].mean((0, 2)).round(10))) for a, f in Fd.items()}     # first maximum = lower weight, as registered in Phase 2
    Y = {"dense": {a: f[:, -1] for a, f in F.items()}, "equal_rrf": {a: f[:, FIX] for a, f in F.items()}, "dev_selected_rrf": {a: f[:, wsel[a]] for a, f in F.items()}}
    eff = EFFECTS | (EXTRA if S6 else {})
    def table(v): return {a: dict(zip(METRICS, y.mean((0, 2)).round(4).tolist())) | {"seed_ndcg@10": y[:, 0].mean(1).round(4).tolist()} for a, y in v.items()}
    def effects(v, i, level=.95):
        o = {}
        for e, w in eff.items():
            keep = [S.index(s) for s in S6] if "D6" in w else range(len(S)); o[e] = contrast({a: (v[a][:, i] if a == "D6" else v[a][list(keep), i]) for a in w}, w, level=level)
        return o
    out = {"queries": len(qids), "seeds": S, "seeds_D6": S6, "selected_dense_weight": {a: W[i] for a, i in wsel.items()}, "table": {s: table(v) for s, v in Y.items()}, "effects": {s: {m: effects(v, i) for i, m in enumerate(METRICS)} for s, v in Y.items()},
           "pairs_corrected": {p: contrast({a: Y["dense"][a][:, 0] for a in LOW}, EFFECTS[p], level=1 - .05 / len(PAIRS)) for p in PAIRS}, "vs_frozen": {a: boot(y[:, 0] - Y["dense"]["frozen"][:, 0]) for a, y in Y["dense"].items() if a != "frozen"}}
    # Mechanism: recall@10 of each labelled document, by its length and by its own difficulty for the frozen encoders
    c = load_corpus(ds); di = {d: i for i, d in enumerate(c)}; ids = {q: i for i, q in enumerate(load_queries(ds))}; full, _ = token_lengths(list(c.values())); lab = [(q, d) for q in qids for d in qr[q]]; own = np.array([qids.index(q) for q, _ in lab]); pj = np.array([di[d] for _, d in lab]); pq = np.array([ids[q] for q, _ in lab])
    sc = json.loads((OUT / f"pool_{ds}.json").read_text())["scale"]; fz = {m: np.load(RUNS / tag(m, ds, "frozen") / f"{ds}.npz") for m in P2["models"]}
    diff = np.mean([(np.einsum("ij,ij->i", z["q"][pq].astype(np.float32), z["d"][pj].astype(np.float32)) - sc["random_mean"][m]) / (sc["positive_mean"][m] - sc["random_mean"][m]) for m, z in fz.items()], 0); hit = {}
    for a, ts in T.items():
        h = []
        for t in ts:
            z = np.load(RUNS / t / f"{ds}.npz"); X = z["q"].astype(np.float32)[[ids[q] for q in qids]] @ z["d"].astype(np.float32).T; h.append([(X[i] > X[i, j]).sum() < 10 for i, j in zip(own, pj)])
        hit[a] = np.array(h, float)
    n = len(qids); rs = np.stack([np.bincount(np.random.default_rng(i).integers(0, n, n), minlength=n) for i in range(2000)]).astype(float)
    def pci(x, k):
        w = rs[:, own[k]]; b = (w @ x[k]) / w.sum(1); return {"delta": float(x[k].mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}
    L = full[pj]; tl, td = np.quantile(L, [1 / 3, 2 / 3]), np.quantile(diff, [1 / 3, 2 / 3]); G = {f"length third {i+1}": np.searchsorted(tl, L, side="right") == i for i in range(3)} | {f"similarity third {i+1}": np.searchsorted(td, diff, side="right") == i for i in range(3)}
    out["groups"] = {g: {"pairs": int(k.sum()), "median_tokens": float(np.median(L[k])), "median_similarity": round(float(np.median(diff[k])), 3), "recall@10": {a: round(float(h[:, k].mean()), 4) for a, h in hit.items()}, "effects": {e: pci(sum(v * hit[a].mean(0) for a, v in EFFECTS[e].items()), k) for e in ("D4-D1", "D4-D3", "D5-D3", "trend")}} for g, k in G.items()}
    if un: np.savez_compressed(OUT / f"per_query_{model}_{ds}.npz", qids=np.array(qids), **{f"{a}_{s}": y[:, 0].astype(np.float32) for s, v in Y.items() for a, y in v.items()})
    return out


clear = lambda c: c["hi"] < 0 or c["lo"] > 0
same = lambda c: all(x < 0 for x in c["per_seed"]) or all(x > 0 for x in c["per_seed"])


def decide(R, gate):
    """R: {model: {"pairs": {pair: corrected interval}, "D5-D3": interval}} on dense test nDCG@10. Three seeds per model are required to count."""
    k = P4["meaningful"]; long = gate.get("steps", 0) >= P4["no_go_min_steps"]; full = {m: r for m, r in R.items() if len(r["D5-D3"]["per_seed"]) == len(P4["seeds"])}; every = len(full) == len(P4["models"])
    rel = {m: {p: int(np.sign(c["delta"])) for p, c in r["pairs"].items() if clear(c) and same(c) and abs(c["delta"]) >= k} for m, r in full.items()}
    shared = {p: s for p, s in next(iter(rel.values()), {}).items() if all(rel[m].get(p) == s for m in rel)}
    # item 109: the second cross-encoder sees risk rise with difficulty, so GO needs a pair free of that, or D4 (harder, lower risk) to differ the same way from D5 (easier, higher risk)
    both = every and any(p == "D2-D1" or all(clear(r["D4-D5"]) and same(r["D4-D5"]) and np.sign(r["D4-D5"]["delta"]) == s for r in full.values()) for p, s in shared.items())
    flat = every and all(-k < c["lo"] and c["hi"] < k for r in full.values() for c in r["pairs"].values())
    h2 = "INCONCLUSIVE" if not (gate["H2_length_ok"] and gate["rows_ok"]) else "GO" if both else "CONDITIONAL GO" if any(rel.values()) else "NO-GO" if flat and long else "INCONCLUSIVE"
    sup = {m: r["D5-D3"]["hi"] < 0 and same(r["D5-D3"]) for m, r in full.items()}
    h1 = "INCONCLUSIVE" if not (gate["H1_ok"] and gate["rows_ok"]) else "GO" if gate["risk_agrees"] and every and all(sup.values()) and any(r["D5-D3"]["delta"] <= -k for r in full.values()) else "CONDITIONAL GO" if any(sup.values()) else "NO-GO" if long and every and all(r["D5-D3"]["lo"] > -k for r in full.values()) else "INCONCLUSIVE"
    return {"H1": h1, "H2": h2, "H1_supports": sup, "H2_clear_pairs": rel, "models_with_three_seeds": list(full)}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    ds = sys.argv[2] if len(sys.argv) > 2 else P4["dataset"]; splits = ("dev", "test") if sys.argv[1] == "final" else ("dev",); M = [m for m in P4["models"] if seeds_of(m, ds, P4["core"])]
    with ProcessPoolExecutor(2) as ex:
        f = {(m, s): ex.submit(analyse, m, ds, s) for m in M for s in splits}; R = {f"{m}/{s}": x.result() for (m, s), x in f.items()}
    gate = json.loads((OUT / f"balance_{ds}.json").read_text())["gate"]; s = splits[-1]; D = decide({m: {"pairs": R[f"{m}/{s}"]["pairs_corrected"], **{e: R[f"{m}/{s}"]["effects"]["dense"]["ndcg@10"][e] for e in ("D5-D3", "D4-D5")}} for m in M}, gate)
    if s == "test": R["decision"] = D
    (OUT / f"results_{ds}_{'final' if s == 'test' else 'dev'}.json").write_text(json.dumps(R, indent=1)); print("rule applied to", s, json.dumps(D)); fmt = lambda c: f"{c['delta']:+.4f}[{c['lo']:+.4f},{c['hi']:+.4f}]"
    for k, r in R.items():
        if k == "decision": continue
        print("\n##", k, r["queries"], "queries, seeds", r["seeds"], "weights", r["selected_dense_weight"])
        for x, t in r["table"].items(): print(x, {a: (v["ndcg@10"], v["seed_ndcg@10"]) for a, v in t.items()})
        for x in r["effects"]: print(x, {e: fmt(c) for e, c in r["effects"][x]["ndcg@10"].items()})
        for m in ("recall@10", "recall@100", "mrr@10"): print("dense", m, {e: fmt(c) for e, c in r["effects"]["dense"][m].items()})
        print("corrected", {e: fmt(c) for e, c in r["pairs_corrected"].items()}); print("vs frozen", {a: fmt(c) for a, c in r["vs_frozen"].items()})
        for g, v in r["groups"].items(): print(g, v["pairs"], v["median_tokens"], v["median_similarity"], v["recall@10"], {e: fmt(c) for e, c in v["effects"].items()})
