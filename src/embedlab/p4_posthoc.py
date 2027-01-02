"""Checks added after the Phase 4 test scores were seen: python -m embedlab.p4_posthoc [DATASET]. They do not enter any decision.

1. Difficulty of each arm on each encoder's own scale. The registered scale is the mean over both encoders.
2. Intervals that resample seeds as well as queries.
"""
import json, sys
import numpy as np
from .p4 import OUT, P4

ds = sys.argv[1] if len(sys.argv) > 1 else P4["dataset"]; arms = json.loads((OUT / f"balance_{ds}.json").read_text())["arms"]; sc = json.loads((OUT / f"pool_{ds}.json").read_text())["scale"]; out = {}
for m in P4["models"]:
    r, p = sc["random_mean"][m], sc["positive_mean"][m]; z = np.load(OUT / f"per_query_{m}_{ds}.npz"); rng = np.random.default_rng(1); ci = {}
    for st in ("dense", "equal_rrf"):
        for a, b in (("D4", "D1"), ("D4", "D3"), ("D4", "D5"), ("D5", "D3")):
            d = z[f"{a}_{st}"] - z[f"{b}_{st}"]; S, n = d.shape; x = [d[rng.integers(0, S, S)][:, rng.integers(0, n, n)].mean() for _ in range(5000)]
            ci[f"{st} {a}-{b}"] = {"delta": round(float(d.mean()), 4), "lo": round(float(np.quantile(x, .025)), 4), "hi": round(float(np.quantile(x, .975)), 4), "queries_worse": int((d.mean(0) < -1e-9).sum()), "queries_better": int((d.mean(0) > 1e-9).sum())}
    out[m] = {"own_scale_difficulty_mean": {a: round((v[f"sim_{m}"]["mean"] - r) / (p - r), 3) for a, v in arms.items()}, "seed_and_query_bootstrap": ci}
(OUT / f"posthoc_{ds}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
