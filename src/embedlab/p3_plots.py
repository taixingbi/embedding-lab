"""Phase 3 result figure: python -m embedlab.p3_plots [dev|final] [DATASET]"""
import json, sys
import matplotlib.pyplot as plt
from .p2_plots import AXIS, GRID, INK, SOFT
from .p3 import OUT, P3, ROOT

NAME = {"L2-L1": "Length: random negatives\n(L2 minus L1)", "L4-L3": "Length: BM25 negatives\n(L4 minus L3)", "L3-L1": "Source: positive's length\n(L3 minus L1)", "L4-L2": "Source: BM25 negative's length\n(L4 minus L2)"}

LABEL = {"fiqa": "FiQA", "antique": "ANTIQUE", "bge": "BGE", "minilm": "MiniLM"}


def figure(r, title, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"width_ratios": [1, 1.1]})
    for j, (s, lab, col) in enumerate((("dense", "Dense", "#257de0"), ("equal_rrf", "Equal-weight hybrid", "#f47230"))):
        for i, e in enumerate(NAME):
            d = r["effects"][s]["ndcg@10"][e]; y = -i - (j - .5) * .26
            a.plot([d["lo"], d["hi"]], [y, y], color=col, lw=2, solid_capstyle="round"); a.plot(d["delta"], y, "o", ms=8, color=col, mec="white", mew=1.5, label=None if i else lab)
    a.axvline(0, color=AXIS, lw=1); a.set_yticks([-i for i in range(4)], list(NAME.values())); a.set_xlabel("nDCG@10 difference"); a.set_title("Overall effect", loc="left", fontsize=11, fontweight="medium", pad=26)
    G = [r["length"]["groups"][f"fifth {i+1}"] for i in range(5)]
    for j, (e, lab, col) in enumerate((("L2-L1", "Random (L2 − L1)", "#8c8c8c"), ("L4-L3", "BM25 (L4 − L3)", "#00b894"))):
        for i, g in enumerate(G):
            d = g["recall@10_effects"][e]; x = i + (j - .5) * .22
            b.plot([x, x], [d["lo"], d["hi"]], color=col, lw=2, solid_capstyle="round"); b.plot(x, d["delta"], "o", ms=8, color=col, mec="white", mew=1.5, label=None if i else lab)
    b.axhline(0, color=AXIS, lw=1); b.set_xticks(range(5), [f"{g['median_tokens']:.0f}" for g in G]); b.set_xlabel("Median tokens of the relevant document, by fifth"); b.set_ylabel("Recall@10 difference")
    b.set_title("Length effect by document length", loc="left", fontsize=11, fontweight="medium", pad=26)
    for x, k in ((a, "x"), (b, "y")):
        x.grid(axis=k, color=GRID, lw=.8); x.set_axisbelow(True); x.spines["bottom"].set_visible(False); x.legend(loc="lower left", bbox_to_anchor=(-.01, .995), ncol=2, frameon=False, labelcolor=SOFT, handletextpad=.3, fontsize=9)
    fig.suptitle(title, x=.015, y=.985, ha="left", fontsize=13, fontweight="medium", color=INK)
    fig.tight_layout(rect=(0, 0, 1, .99)); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "dev"; ds = sys.argv[2] if len(sys.argv) > 2 else P3["dataset"]
    R = json.loads((OUT / f"results_{ds}_{kind}.json").read_text()); split = "test" if kind == "final" else "dev"
    for m in P3["models"]:
        if r := R.get(f"{m}/{split}"):
            figure(r, f"Effect of negative length and source ({LABEL.get(ds, ds)}, {LABEL.get(m, m)}, {split}, {len(r['seeds'])} seeds, 95% intervals over queries)", ROOT / f"reports/figures/p3_effects_{m}_{ds}_{split}.png")
