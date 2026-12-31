"""Phase 2 figures from results_test.json (or results_dev.json for a preview): python -m embedlab.p2_plots [dev]"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .p2 import OUT, P2, ROOT

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"frozen": "#8c8c8c", "E1": "#257de0", "E2": "#f47230", "E3": "#00b894"}
NAME = {"frozen": "Frozen", "E1": "Random negatives", "E2": "BM25 negatives", "E3": "Filtered BM25 negatives"}
CELL = {"bge/fiqa": "FiQA, BGE", "minilm/fiqa": "FiQA, MiniLM", "bge/nfcorpus": "NFCorpus, BGE", "minilm/nfcorpus": "NFCorpus, MiniLM"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.labelcolor": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "xtick.major.size": 0, "ytick.major.size": 0})


def curves(R, split, path):
    fig, ax = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for a, (c, r) in zip(ax.flat, R.items()):
        a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.axvline(.5, color=AXIS, lw=1)
        for arm in ("frozen", "E1", "E2", "E3"):
            if arm not in r["curve"]:
                continue
            y = r["curve"][arm]; i = P2["fusion"]["weights"].index(r["w_dev"][arm])
            a.plot(P2["fusion"]["weights"], y, color=COLOR[arm], lw=2, ls="--" if arm == "frozen" else "-", label=NAME[arm], zorder=3)
            a.plot([P2["fusion"]["weights"][i]], [y[i]], "o", ms=8, color=COLOR[arm], mec="white", mew=1.5, zorder=4)
        a.set_title(CELL[c], loc="left", fontsize=11, fontweight="medium"); a.set_xticks([0, .25, .5, .75, 1], ["BM25\nonly", "", "equal", "", "dense\nonly"])
    for a in ax[:, 0]:
        a.set_ylabel(f"nDCG@10, {split}")
    h, l = ax.flat[2].get_legend_handles_labels()   # a panel that has every arm
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(.065, .925), ncol=4, frameon=False, labelcolor=SOFT, handlelength=1.6)
    fig.suptitle("Ranking of training methods by fusion weight", x=.075, y=.985, ha="left", fontsize=13, fontweight="medium")
    fig.text(.075, .012, "Dots mark the weight chosen on dev. Vertical axes differ between panels. FiQA, BGE has no filtered run at its selected learning rate.", color=SOFT, fontsize=9)
    fig.tight_layout(rect=(.02, .03, 1, .9)); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


def forest(R, M, split, path):
    panels = [("E2-E1", "BM25 minus random negatives"), ("E3-E2", "Filtered minus unfiltered BM25"), ("E3-E1", "Filtered BM25 minus random")]
    S = [("dense", "Dense", "#257de0"), ("equal_rrf", "Equal-weight hybrid", "#f47230"), ("tuned_rrf", "Dev-tuned hybrid", "#00b894")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True, sharex=True)
    for a, (k, title) in zip(ax, panels):
        a.axvline(0, color=AXIS, lw=1); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True)
        for i, (c, r) in enumerate(R.items()):
            for j, (s, name, col) in enumerate(S):
                src = M if c == "bge/fiqa" and "E3" in k else r   # E3 exists only at the matched rate in this cell
                d = src["contrasts"].get(k, {}).get(s)
                if d:
                    y = -i - (j - 1) * .22
                    a.plot([d["lo"], d["hi"]], [y, y], color=col, lw=2, solid_capstyle="round"); a.plot(d["delta"], y, "o", ms=8, color=col, mec="white", mew=1.5, label=name if not i else None)
        a.set_title(title, loc="left", fontsize=11, fontweight="medium"); a.set_xlabel("nDCG@10 difference")
        a.set_yticks([-i for i in range(len(R))], [CELL[c] for c in R]); a.spines["bottom"].set_visible(False)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(.09, .925), ncol=3, frameon=False, labelcolor=SOFT, handletextpad=.3)
    fig.suptitle(f"Effect of negative type by retrieval system ({split}, 95% intervals over queries)", x=.1, y=.985, ha="left", fontsize=13, fontweight="medium")
    fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    split = "dev" if "dev" in sys.argv else "test"; R = json.loads((OUT / f"results_{split}.json").read_text())
    M = json.loads((OUT / f"results_{split}_matched_rate.json").read_text())["bge/fiqa@1e-5"]
    d = ROOT / ("runs/p2" if split == "dev" else "reports/figures"); d.mkdir(parents=True, exist_ok=True)
    curves(R, split, d / "p2_fusion_curves.png"); forest(R, M, split, d / "p2_effects.png")
