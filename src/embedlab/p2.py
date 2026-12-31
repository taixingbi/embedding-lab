"""Phase 2 shared pieces: per-model config, run naming, and one train-then-score-dev job."""
import argparse, json
import yaml
from .data import *

P2 = yaml.safe_load((ROOT / "configs/p2.yaml").read_text())
OUT = RESULTS / "p2"
TRIPLES = {"fiqa": "train_triples.jsonl", "nfcorpus": "nfcorpus_triples.jsonl", "antique": "antique_triples.jsonl"}
CELLS = [(m, d) for d in P2["datasets"] for m in P2["models"]]


def model_cfg(model):
    """Pilot config with this model's path, pooling and query prefix."""
    m = P2["models"][model]
    path = m["path"]
    if "revision" in m:  # pinned local snapshot
        path = str(RUNS / "hf" / ("models--" + path.replace("/", "--")) / "snapshots" / m["revision"])
    return config() | {"model": path, "query_prefix": m["query_prefix"], "pooling": m["pooling"]}


def tag(model, ds, arm, lr=None, seed=None):
    """Checkpoint/run name; pilot runs that satisfy the protocol resolve to their original name."""
    if arm == "frozen":
        return "frozen" if model == "bge" else f"p2/{model}/frozen"
    key = f"{model}/{ds}/{arm}_lr{lr}"
    return f"{P2['reuse'][key]}_s{seed}" if key in P2["reuse"] else f"p2/{key}_s{seed}"


def path_of(model, t):
    return model_cfg(model)["model"] if t.endswith("frozen") else CKPT / t


def rows_of(ds):
    return [json.loads(x) for x in open(PROC / TRIPLES[ds])]


def dev_file(t):
    p = OUT / "dev" / f"{t.replace('/', '_')}.json"
    return p if p.exists() or t.startswith("p2/") else RESULTS / "dev" / f"{t.replace('/', '_')}.json"


def pruned(low, mid):
    """Skip the top rate when the lowest already beats the middle one on dev (assumes one peak; DECISION_LOG item 36)."""
    return low > mid


def score_dev(model, ds, t):
    from .evaluate import score
    r = score(t, path_of(model, t), ds, "dev", model_cfg(model))[0]
    p = OUT / "dev" / f"{t.replace('/', '_')}{'.' + ds if t.endswith('frozen') else ''}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({ds: {t: r}}, indent=1))
    print("DEV", ds, t, {m: round(v["ndcg@10"], 4) for m, v in r.items()}, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("model"); a.add_argument("dataset"); a.add_argument("arm"); a.add_argument("lr", nargs="?"); a.add_argument("seed", nargs="?", type=int)
    a = a.parse_args(); t = tag(a.model, a.dataset, a.arm, a.lr, a.seed)
    if a.seed == 0 and a.lr == P2["lr_grid"][2] and a.arm in ("E1", "E2"):
        from .p2_select import dev
        if pruned(*(dev(a.model, a.dataset, a.arm, l)["dense"]["ndcg@10"] for l in P2["lr_grid"][:2])):
            print("DEV", a.dataset, t, "skipped: lowest rate already beats the middle one"); raise SystemExit
    if a.arm != "frozen" and not (CKPT / t / "model.safetensors").exists():
        from .train import train
        train(t, "full", P2["arms"][a.arm], float(a.lr), a.seed, 1, None, model_cfg(a.model), dataset=a.dataset, triples=TRIPLES[a.dataset])
    score_dev(a.model, a.dataset, t)
