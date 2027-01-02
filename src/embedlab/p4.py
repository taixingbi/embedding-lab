"""Phase 4 shared pieces: names, and one train-then-score-dev job. python -m embedlab.p4 MODEL ARM SEED [DATASET]"""
import json, sys
import yaml
from .data import *
from .p2 import model_cfg, tag as p2_tag

P4 = yaml.safe_load((ROOT / "configs/p4.yaml").read_text()); OUT = RESULTS / "p4"
triples = lambda ds: f"p4_{ds}.jsonl"
rows_of = lambda ds: [json.loads(x) for x in open(PROC / triples(ds))]


def passes(n, batch=32):
    """Smallest number of passes over n rows that reaches the registered number of steps."""
    return -(-P4["passes"]["min_steps"] // max(1, n // batch))


def tag(model, ds, arm, seed=None):
    return p2_tag(model, ds, "frozen") if arm == "frozen" else f"p4/{model}/{ds}/{arm}_s{seed}"


if __name__ == "__main__":
    from .evaluate import score
    from .train import train
    m, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); ds = sys.argv[4] if len(sys.argv) > 4 else P4["dataset"]; cfg, t = model_cfg(m), tag(m, ds, arm, seed)
    if not (CKPT / t / "model.safetensors").exists():
        train(t, "full", arm, float(P4["lr"]), seed, passes(len(rows_of(ds))), None, cfg, dataset=ds, triples=triples(ds))
    r = score(t, CKPT / t, ds, "dev", cfg, save=False)[0]
    p = OUT / "dev" / f"{t.replace('/', '_')}.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(r, indent=1))
    print("DEV", t, {k: round(v["ndcg@10"], 4) for k, v in r.items()}, flush=True)
