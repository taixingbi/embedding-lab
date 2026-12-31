"""Dev-only learning-rate selection for every cell; returns the remaining jobs in priority order."""
import json
from .p2 import CELLS, OUT, P2, dev_file, tag


def dev(model, ds, arm, lr, seed=0):
    t = tag(model, ds, arm, lr, seed)
    return json.loads(dev_file(t).read_text())[ds][t]


def choose(scores):
    """scores: {lr: dev ndcg}. Highest wins; ties go to the lower rate."""
    return max(sorted(scores, key=float), key=lambda l: scores[l])


def select():
    lr, grid = {}, {}
    for m, d in CELLS:
        for a in ("E1", "E2"):
            g = {l: {k: dev(m, d, a, l)[k]["ndcg@10"] for k in ("dense", "hybrid")} for l in P2["lr_grid"] if dev_file(tag(m, d, a, l, 0)).exists()}
            grid[f"{m}/{d}/{a}"] = g; lr[f"{m}/{d}/{a}"] = choose({l: v["dense"] for l, v in g.items()})
        for a in ("E3", "E2m", "E3d"):
            lr[f"{m}/{d}/{a}"] = lr[f"{m}/{d}/E2"]
    (OUT / "selection.json").write_text(json.dumps({"rule": P2["lr_rule"], "lr": lr, "grid": grid}, indent=1))
    return lr


def jobs(lr):
    need = lambda m, d, a: [f"{m} {d} {a} {lr[f'{m}/{d}/{a}']} {s}" for s in P2["seeds"] if not dev_file(tag(m, d, a, lr[f"{m}/{d}/{a}"], s)).exists()]
    order = [("minilm", "fiqa"), ("minilm", "nfcorpus"), ("bge", "nfcorpus"), ("bge", "fiqa")]
    core = [j for m, d in order for a in ("E1", "E2") for j in need(m, d, a)]
    prep = ["!filter nfcorpus", "!rankmatched fiqa", "!rankmatched nfcorpus", "!audit fiqa", "!audit nfcorpus"]
    e3 = [j for m, d in order for j in need(m, d, "E3")]
    ctl = [j for d in P2["datasets"] for j in need("minilm", d, "E2m")] + ["!densematched fiqa minilm", "!densematched nfcorpus minilm"] \
        + [j for d in P2["datasets"] for j in need("minilm", d, "E3d")] + ["!audit fiqa ", "!audit nfcorpus "]
    return core + prep + e3 + ctl


if __name__ == "__main__":
    for j in jobs(select()):
        print(j)
