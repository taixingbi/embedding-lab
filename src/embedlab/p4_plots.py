"""Phase 4 figures: python -m embedlab.p4_plots audit | dev | final [DATASET]"""
import json, sys
import matplotlib.pyplot as plt
from .p2_plots import AXIS, GRID, INK, SOFT
from .p3_plots import LABEL
from .p4 import OUT, P4, ROOT

FIG = ROOT / "reports/figures"; BANDS = list(P4["bands"]); BAND = dict(zip(BANDS, ("Easy", "Medium", "Hard", "Very hard")))
CON = {"D2-D1": "Medium minus easy\n(D2 − D1)", "D3-D1": "Hard minus easy\n(D3 − D1)", "D4-D1": "Very hard minus easy\n(D4 − D1)", "D4-D3": "Very hard minus hard\n(D4 − D3)", "D5-D3": "Higher minus low risk, hard\n(D5 − D3)"}
ARM = {"D1": "Easy", "D2": "Medium", "D3": "Hard", "D4": "Very\nhard", "D5": "Hard,\nhigher risk"}


def finish(fig, ax, title, path, ncol=2):
    for x, k in ax:
        x.grid(axis=k, color=GRID, lw=.8); x.set_axisbelow(True); x.spines["bottom"].set_visible(False)
        x.legend(loc="lower left", bbox_to_anchor=(-.01, .995), ncol=ncol, frameon=False, labelcolor=SOFT, handletextpad=.6, fontsize=9)
    fig.suptitle(title, x=.015, y=.985, ha="left", fontsize=13, fontweight="medium", color=INK); fig.tight_layout(rect=(0, 0, 1, .99)); fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


def audit():
    fig, a = plt.subplots(figsize=(7.2, 4.4))
    for (ds, lab, col) in (("fiqa", "FiQA", "#257de0"), ("antique", "ANTIQUE", "#f47230"), ("nfcorpus", "NFCorpus (reranker unreliable)", "#8c8c8c")):
        y = [json.loads((OUT / f"audit_{ds}.json").read_text())["cached_pairs"]["by_band"][b]["high_risk"] * 100 for b in BANDS]; a.plot(range(4), y, "-o", color=col, lw=2, ms=8, mec="white", mew=1.5, label=lab)
        a.annotate(f"{y[3]:.0f}%", (3, y[3]), textcoords="offset points", xytext=(10, 0), va="center", fontsize=9, color=SOFT)
    a.set_xticks(range(4), BAND.values()); a.set_ylim(0, 108); a.set_xlim(-.2, 3.35); a.set_ylabel("Scored at or above the labelled positive (%)"); a.set_xlabel("Difficulty of the candidate for the frozen encoders")
    finish(fig, [(a, "y")], "Harder candidates look more like missed positives", FIG / "p4_risk_by_difficulty.png", 3)


def results(r, title, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1, 1.05]})
    for j, (s, lab, col) in enumerate((("dense", "Dense", "#257de0"), ("equal_rrf", "Equal-weight hybrid", "#f47230"))):
        for i, e in enumerate(CON):
            d = r["effects"][s]["ndcg@10"][e]; y = -i - (j - .5) * .26
            a.plot([d["lo"], d["hi"]], [y, y], color=col, lw=2, solid_capstyle="round"); a.plot(d["delta"], y, "o", ms=8, color=col, mec="white", mew=1.5, label=None if i else lab)
    a.axvline(0, color=AXIS, lw=1); a.xaxis.set_major_locator(plt.MaxNLocator(5)); a.set_yticks([-i for i in range(len(CON))], list(CON.values())); a.set_xlabel("nDCG@10 difference, 95% interval"); a.set_title("Contrasts", loc="left", fontsize=11, fontweight="medium", pad=26)
    T = r["table"]["dense"]
    for i, k in enumerate(ARM):
        for s in T[k]["seed_ndcg@10"]: b.plot(i, s, "o", ms=6, color="#257de0", alpha=.35, mec="none", label=None)
        b.plot(i, T[k]["ndcg@10"], "_", ms=26, mew=2.5, color="#257de0", label=None if i else "Mean (dots: seeds)")
    b.axhline(T["frozen"]["ndcg@10"], color="#8c8c8c", lw=1.5, ls="--", label="Frozen model"); b.set_xticks(range(5), ARM.values()); b.set_ylabel("Dense nDCG@10"); b.set_title("Scores by negative type", loc="left", fontsize=11, fontweight="medium", pad=26)
    finish(fig, [(a, "x"), (b, "y")], title, path)


if __name__ == "__main__":
    kind = sys.argv[1]; ds = sys.argv[2] if len(sys.argv) > 2 else P4["dataset"]
    if kind == "audit": audit(); sys.exit()
    split = "test" if kind == "final" else "dev"; R = json.loads((OUT / f"results_{ds}_{kind}.json").read_text())
    for m in P4["models"]:
        if r := R.get(f"{m}/{split}"): results(r, f"Negative difficulty and estimated risk ({LABEL[ds]}, {LABEL[m]}, {split}, {len(r['seeds'])} seeds)", FIG / f"p4_effects_{m}_{ds}_{split}.png")
