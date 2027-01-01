"""Supplement for unfinished seed blocks: each dev effect on every seed its own arms have. python -m embedlab.p3_seeds [MODEL] [DATASET]"""
import json, sys
import numpy as np
from .data import *
from .evaluate import bm25_run
from .p2 import model_cfg
from .p2_eval import FIX, run_scores
from .p3 import OUT, P3, tag
from .p3_eval import ARMS, EFFECTS, effect

if __name__ == "__main__":
    m, ds = (sys.argv[1:] + ["bge", P3["dataset"]][len(sys.argv) - 1:])[:2]; qr, bm = load_qrels(ds, "dev"), bm25_run(ds, "dev", model_cfg(m))
    F = {a: {s: run_scores(m, ds, tag(m, ds, a, s), "dev", qr, bm, check=True)[0] for s in P3["seeds"] if (RUNS / tag(m, ds, a, s) / f"{ds}.npz").exists()} for a in ARMS}
    out = {}
    for e, w in EFFECTS.items():
        S = [s for s in P3["seeds"] if all(s in F[a] for a in w)]
        out[e] = {"seeds": S} | {n: effect({a: np.array([F[a][s][k, 0] for s in S]) for a in w}, w) for n, k in (("dense", -1), ("equal_rrf", FIX))}
        print(e, S, {n: [round(out[e][n][k], 4) for k in ("delta", "lo", "hi")] for n in ("dense", "equal_rrf")})
    (OUT / f"results_{ds}_dev_available_seeds.json").write_text(json.dumps({m: out}, indent=1))
