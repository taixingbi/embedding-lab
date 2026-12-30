"""Pick each arm's learning rate by seed-0 dev dense nDCG@10; write selection.json and print the seed jobs."""
import json
from .data import *

GRID = {"E1": ("1e-5", "3e-5"), "E2": ("1e-5", "3e-5"), "E3": ("2e-4", "1e-3"), "E4": ("2e-4", "1e-3")}
if __name__ == "__main__":
    dev = lambda t: json.loads((RESULTS / "dev" / f"{t.replace('/', '_')}.json").read_text())["fiqa"][t]
    lr, table = {}, {}
    for a, lrs in GRID.items():
        table[a] = {l: {m: dev(f"{a}/lr{l}_s0")[m]["ndcg@10"] for m in ("dense", "hybrid")} for l in lrs}
        lr[a] = max(lrs, key=lambda l: table[a][l]["dense"])
    lr["E2f"] = lr["E2"]
    (RESULTS / "selection.json").write_text(json.dumps({"rule": "seed-0 dev dense ndcg@10", "lr": lr, "grid": table,
        "arms": {a: [f"{a}/lr{l}_s{s}" for s in (0, 1, 2)] for a, l in lr.items()}}, indent=1))
    for s in (1, 2):
        for a in GRID:
            print(f"{a}/lr{lr[a]}_s{s} {a} {lr[a]} {s}")
    for s in (0, 1, 2):
        print(f"E2f/lr{lr['E2f']}_s{s} E2f {lr['E2f']} {s}")
