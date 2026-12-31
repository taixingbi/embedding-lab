"""Registered decision rules (DECISION_LOG item 33) and report tables from saved results. python -m embedlab.p2_report dev|test"""
import csv, json, sys
from .data import RESULTS, ROOT
from .p2 import CELLS, OUT, P2

NEW = [f"{m}/{d}" for m, d in CELLS if (m, d) != ("bge", "fiqa")]
SYS, NAME = ("dense", "equal_rrf", "tuned_rrf"), {"dense": "Dense", "equal_rrf": "Equal RRF", "tuned_rrf": "Tuned RRF"}
up, down = lambda c: c is not None and c["lo"] > 0, lambda c: c is not None and c["hi"] < 0
fmt = lambda c: f"{c['delta']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"


def e3_view(res, mat):
    """BGE/FiQA compares E1, E2 and E3 at a matched 1e-5 (item 38); the other cells use selected rates."""
    return {**res, "bge/fiqa": mat["bge/fiqa@1e-5"]}


def decide(res, mat):
    e3 = e3_view(res, mat); cells = list(res); get = lambda R, c, k, s="dense": R[c]["contrasts"].get(k, {}).get(s)
    rev = {c: up(get(res, c, "E2-E1", "equal_rrf")) and down(get(res, c, "E2-E1", "tuned_rrf")) for c in cells}
    inter = {c: up(res[c]["interaction_E2-E1"]["equal_minus_tuned"]) for c in cells}
    n = [c for c in NEW if rev[c]]
    rq1 = "GO" if len(n) >= 2 and any("nfcorpus" in c for c in n) else "CONDITIONAL GO" if all(inter.values()) else "NO-GO"
    hurt = {c: down(get(res, c, "E2-E1")) for c in cells}
    fix = {c: up(get(e3, c, "E3-E2")) for c in cells}
    ctrl = {c: up(get(e3, c, "E3-E2m")) for c in cells if get(e3, c, "E3-E2m")}
    beat = {c: up(get(e3, c, "E3-E1")) for c in cells}
    F = [c for c in cells if fix[c]]; both = lambda L: {c.split("/")[1] for c in L} == {"fiqa", "nfcorpus"}
    ok = len(F) >= 3 and both(F) and bool(ctrl) and all(ctrl.values())
    rq2 = "NO-GO" if not F else "GO" if ok and any(beat.values()) else "CONDITIONAL GO"
    whole = lambda x, ds: all(v for c, v in x.items() if c.endswith(ds))
    part = any(whole(hurt, d) and whole(fix, d) for d in P2["datasets"]) or all(hurt.values()) or all(fix.values())
    rq3 = "GO" if all(hurt.values()) and all(fix.values()) else "CONDITIONAL GO" if part else "NO-GO"
    return {"strong_reversal": rev, "interaction": inter, "E2_dense_below_E1": hurt, "E3_dense_above_E2": fix, "E3_dense_above_E2m": ctrl,
            "E3_dense_above_E1": beat, "RQ1": rq1, "RQ2": rq2, "RQ3": rq3}


def table(head, rows):
    return "\n".join(["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *[[str(x) for x in r] for r in rows]]]) + "\n"


def tables(res, mat):
    e3, T = e3_view(res, mat), {}
    T["scores"] = table(["Cell", "Arm", "Seeds", "w (dev)", *NAME.values()], [
        [c, a, r["seeds"][a], r["w_dev"][a], *[f"{t[s]['ndcg@10']:.4f}" for s in SYS]] for c, r in res.items() for a, t in r["table"].items()])
    T["all_metrics"] = table(["Cell", "Arm", "System", "nDCG@10", "MRR@10", "R@5", "R@10", "R@100"], [
        [c, a, NAME[s], *[f"{x:.4f}" for x in m.values()]] for c, r in res.items() for a, t in r["table"].items() for s, m in t.items()])
    con = lambda R, keep: table(["Cell", "Contrast", *NAME.values()], [[c, k.replace("-", " − "), *[fmt(v[s]) for s in SYS]] for c, r in R.items() for k, v in r["contrasts"].items() if keep(k)])
    T["contrasts"] = con(res, lambda k: "frozen" not in k)
    T["contrasts_vs_frozen"] = con(res, lambda k: "frozen" in k)
    T["contrasts_e3_view"] = con(e3, lambda k: "E3" in k or "E2m" in k or k == "E2-E1")
    T["contrasts_matched_rate"] = con(mat, lambda k: "frozen" not in k)
    T["seed_intervals"] = table(["Cell", "Contrast", "System", "Per seed", "Query + seed interval"], [
        [c, k.replace("-", " − "), NAME[s], ", ".join(f"{x:+.4f}" for x in v["per_seed"]), f"[{v['seed_lo']:+.4f}, {v['seed_hi']:+.4f}]"]
        for c, r in e3.items() for k, V in r["contrasts"].items() if "frozen" not in k for s, v in V.items() if "per_seed" in v])
    T["interaction"] = table(["Cell", "Equal − tuned", "Equal − dense"], [[c, *[fmt(v) for v in r["interaction_E2-E1"].values()]] for c, r in res.items()])
    T["mechanism"] = table(["Cell", "Arm", *next(iter(res.values()))["mechanism"]["frozen"]], [[c, a, *[f"{x:.3f}" for x in m.values()]] for c, r in e3.items() for a, m in r["mechanism"].items()])
    ks = ["share_top10_in_bm25_top50", "union_recall@10", "rel_dense_only@10", "recall@10|bm25_top50_found", "recall@10|bm25_top50_missed"]
    T["mechanism_contrasts"] = table(["Cell", "Contrast", *ks], [[c, k.replace("-", " − "), *[fmt(v[m]) for m in ks]] for c, r in e3.items() for k, v in r["mechanism_contrasts"].items() if "frozen" not in k])
    T["weight_curve"] = table(["Cell", "Arm", *map(str, P2["fusion"]["weights"])], [[c, a, *[f"{x:.4f}" for x in v]] for c, r in res.items() for a, v in r["curve"].items()])
    return T


def hardware():
    R = [json.loads(p.read_text()) for p in sorted((RESULTS / "training").glob("p2_*.json"))]
    g = {}
    for p in sorted((RESULTS / "training").glob("p2_*.json")):
        r = json.loads(p.read_text()); k = "/".join(p.stem.split("_")[1:3]); g.setdefault(k, []).append(r)
    out = {"runs": len(R), "training_hours": round(sum(r["seconds"] for r in R) / 3600, 2), "by_cell": {k: {"runs": len(v), "minutes_mean": round(sum(r["seconds"] for r in v) / len(v) / 60, 1),
           "pairs_per_sec": round(sum(r["pairs_per_sec"] for r in v) / len(v), 1), "peak_mps_driver_gb": max(r["peak_mps_driver_gb"] for r in v), "peak_rss_gb": max(r["peak_rss_gb"] for r in v)} for k, v in g.items()}}
    m = [[float(x) for x in l] for l in csv.reader(open(ROOT / "logs/p2/monitor.csv")) if len(l) == 5 and all(l)]
    if m:
        t, gpu, sw, lev, free = zip(*m); s = sorted(gpu)
        out["monitor"] = {"samples": len(m), "hours": round((t[-1] - t[0]) / 3600, 2), "gpu_pct_mean": round(sum(gpu) / len(gpu), 1), "gpu_pct_median": s[len(s) // 2], "share_gpu_over_90": round(sum(x > 90 for x in gpu) / len(gpu), 3),
                          "swap_mb_start_end_max": [sw[0], sw[-1], max(sw)], "pressure_level_counts": {str(int(k)): lev.count(k) for k in set(lev)}, "free_memory_pct_min": min(free)}
    return out


if __name__ == "__main__":
    s = sys.argv[1]; res, mat = (json.loads((OUT / f"results_{s}{x}.json").read_text()) for x in ("", "_matched_rate"))
    d = decide(res, mat); (OUT / f"tables_{s}.md").write_text("\n".join(f"## {k}\n\n{v}" for k, v in tables(res, mat).items()))
    if s == "test":
        (OUT / "decisions.json").write_text(json.dumps(d, indent=1)); (OUT / "hardware.json").write_text(json.dumps(hardware(), indent=1))
    print(json.dumps(d, indent=1), json.dumps(hardware(), indent=1))
