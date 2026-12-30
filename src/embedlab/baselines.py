"""B0-B2 on dev and test, plus the train-split exposure probe for the frozen model."""
import json
from .data import *
from .evaluate import bm25_run, score
from .ranking import mean, trec_metrics

if __name__ == "__main__":
    cfg, out = config(), {}
    for n in ("fiqa", "nfcorpus"):
        for s in ("dev", "test") + (("train",) if n == "fiqa" else ()):
            bm = bm25_run(n, s, cfg, True)
            pq = trec_metrics(load_qrels(n, s, True), bm)
            if s != "train":
                (RESULTS / "per_query").mkdir(parents=True, exist_ok=True)
                (RESULTS / "per_query" / f"{n}.{s}.B0.json").write_text(json.dumps({q: {k: round(x, 6) for k, x in v.items()} for q, v in pq.items()}))
            r = score("frozen", cfg["model"], n, s, cfg, True, bm, save=s != "train")[0]
            out[f"{n}.{s}"] = {"B0_bm25": mean(pq), "B1_dense": r["dense"], "B2_hybrid": r["hybrid"]}
            print(n, s, {k: {m: round(x, 4) for m, x in v.items()} for k, v in out[f"{n}.{s}"].items()}, flush=True)
    (RESULTS / "baselines.json").write_text(json.dumps(out, indent=1))
