# Phase 4 false-negative analysis (automatic)

**Automatic models suspect about 43% of BM25 negatives on FiQA and ANTIQUE, and the share rises steeply with difficulty. They rank obvious cases well, but disagree where it matters most: among hard negatives.**
These are model opinions. No person has checked a negative, so nothing here is a measured false-negative rate.

"Flagged" means scored at or above the labelled positive of the same query.

## Sources compared

| Source | Role | Trained on |
|---|---|---|
| Official judgments | Excludes known positives | Human labels, incomplete |
| `bge-reranker-v2-m3` | Main risk estimate | Broad multilingual data |
| `ms-marco-MiniLM-L6-v2` | Independent check | MS MARCO |
| BGE-small and MiniLM, frozen | Difficulty | Retrieval data |

## Findings

**1. No known positives among the negatives.** All arms of all phases contain none, including exact text copies in Phase 4.

**2. Suspected rates**

| Dataset | Random | BM25 | BM25 after filtering |
|---|---|---|---|
| FiQA | 3% | 43% | 3% |
| ANTIQUE | 3% | 42% | not built |
| NFCorpus | 33% | 75% | 4% |

**3. Harder means more suspected** (FiQA, BM25 negatives)

| | Easy | Medium | Hard | Very hard |
|---|---|---|---|---|
| Flagged | 22% | 27% | 35% | 54% |

**4. Filtering also removes difficulty and length.** On FiQA the filter rejects 22% of easy BM25 negatives but 54% of very hard ones. What it accepts is easier (median difficulty 0.84 against 0.92 before) and shorter relative to the positive (1.08 against 1.17). **So an improvement after filtering does not show that false negatives were the cause.**

**5. Independent models agree only in part** (2,629 matched FiQA rows)

| | D1 easy | D2 medium | D3 hard, low | D4 very hard, low | D5 hard, higher |
|---|---|---|---|---|---|
| Flagged by the main reranker | 0% | 0% | 0% | 0% | 100% |
| Flagged by the second model | 0.2% | 2% | 34% | 45% | 63% |
| Agreement on the score margin (Spearman) | 0.57 | 0.54 | 0.39 | 0.35 | 0.26 |

Over all arms the agreement is 0.71, but most of that comes from telling easy from hard. Inside an arm it falls as difficulty rises.

## How far can the reranker be trusted?

AUC is the chance that a labelled positive scores above a negative; 0.5 is guessing.

| Dataset | Positive vs random | Positive vs BM25 | Use |
|---|---|---|---|
| FiQA | 0.98 | 0.56 | Comparisons between groups, with caution |
| ANTIQUE | 0.98 | 0.57 | Comparisons between groups, with caution |
| NFCorpus | 0.68 | **0.28** | **Descriptive only** |

- **The low value against BM25 has two possible causes**: many unlabelled BM25 documents really are relevant, or the reranker rewards shared words. Without human labels we cannot tell them apart.
- **On NFCorpus the reranker prefers BM25 negatives to the labelled positives.** Its labels come from links between web articles and medical papers, which a text-matching model does not see well. No risk estimate is used for training there.

## What this means for H1

- D5 is riskier than D3 according to both models, so comparing them is meaningful.
- "Higher risk" is still one model's judgment that a document fits the query well. It could mean "unlabelled positive" or "more confusing for a stronger model".
- Human labels on D3 and D5 pairs would settle this. They are deferred until the full draft of Paper 1 exists.

Numbers: `experiments/p4/audit_*.json` and `agreement_fiqa.json`.
