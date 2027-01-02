# Phase 4 matching diagnostics

**All five arms share the same 2,629 queries and positives and match in visible length. The risk comparison (D5 against D3) is also matched in difficulty. The difficulty comparison is not fully clean: a second model sees risk rise along with difficulty.**
All of this was fixed before any Phase 4 retrieval score existed.

## Arms (medians)

| Arm | Difficulty / estimated risk | Difficulty | Visible tokens | Reranker score | Below positive by | Query words found | In BM25 top 1,000 |
|---|---|---|---|---|---|---|---|
| Positive | | 0.91 | 210 | −3.5 | | 40% | 59% |
| D1 | Easy / low | 0.01 | 206 | −10.9 | 7.0 | 10% | 1% |
| D2 | Medium / low | 0.39 | 211 | −9.6 | 5.9 | 17% | 4% |
| D3 | Hard / low | 0.76 | 213 | −6.1 | 2.3 | 56% | 89% |
| D4 | Very hard / low | 1.01 | 209 | −5.9 | 2.0 | 40% | 62% |
| D5 | Hard / higher | 0.76 | 212 | −2.4 | −0.8 | 57% | 94% |

Difficulty: 0 is a random document, 1 an average labelled positive. No arm contains a labelled positive or an exact copy of one.

## Gate

| Requirement | Limit | Result | |
|---|---|---|---|
| Rows | at least 2,500 | 2,629 | Pass |
| Visible length, largest standardised difference between two arms | 0.10 | 0.042 | Pass |
| Difficulty, D5 − D3 | 0.10 | 0.008 | Pass |
| Second cross-encoder: D5 riskier than D3 | gap of at least 0.20 | 0.29 | Pass |

**The gate first failed.** Pairing D3 and D5 row by row left D5 slightly harder (0.22). The pairs were then chosen so that group means match as well. The limits stayed the same, and no retrieval result was used (`DECISION_LOG.md` item 108).

## What is balanced in each comparison

Standardised differences. Values near 0 mean balanced; beyond about 0.1 they do not.

| Comparison | Visible length | Full length | Difficulty | BGE similarity | MiniLM similarity | Reranker score | BM25 score | Query words |
|---|---|---|---|---|---|---|---|---|
| **D5 − D3** (risk) | −0.00 | −0.17 | 0.01 | 0.01 | −0.01 | **1.98** | 0.13 | 0.07 |
| D2 − D1 | 0.04 | 0.07 | **5.58** | 2.14 | 2.48 | 0.91 | 0.20 | 0.44 |
| D3 − D2 | 0.00 | 0.15 | **6.95** | 2.46 | 2.31 | 1.89 | 2.59 | 1.95 |
| D4 − D3 | −0.01 | −0.13 | **4.63** | 0.95 | 2.68 | 0.16 | −0.60 | −0.57 |
| D4 − D1 | 0.03 | 0.09 | **13.99** | 5.59 | 7.19 | 3.21 | 1.49 | 1.71 |

- **D5 − D3 is the cleanest comparison.** It differs in reranker score and in little else.
- **D4 − D3 is the cleanest difficulty comparison** by the first reranker (0.16), but D4 shares fewer words with the query.
- **D3 − D2 changes several things at once.** Hard negatives mostly come from BM25's list, medium ones do not.

## Estimated risk according to two models

Share of negatives scored at or above the labelled positive:

| Model | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|
| `bge-reranker-v2-m3`, used to build the arms | 0% | 0% | 0% | 0% | 100% |
| `ms-marco-MiniLM-L6-v2`, used only as a check | 0.2% | 2% | 34% | 45% | 63% |

**"Low risk" for D3 and D4 therefore rests on one model.** For this reason the H2 rule was tightened before training: GO also needs D4 to differ from D5 in the same direction, because D4 is harder but less risky according to both models (item 109).

## Coverage

| Step | Rows |
|---|---|
| FiQA training rows | 14,131 |
| With candidates of the right length in all four bands | 12,230 |
| With a positive score in the range used (−7.5 to 2), and scored | 9,270 |
| **With every arm filled** | **2,629** (19%), from 1,775 of 5,498 queries |

- **Main reason for dropping a row:** no hard candidate scored at or above the positive. Most of the rest had no low-risk hard or very hard candidate.
- **Nothing was substituted.** A row without a suitable candidate was left out of all arms.
- **Selection.** The kept rows have typical-length positives (median 210 tokens against 176) with lower reranker scores (−3.5 against −1.9). Results apply to such rows, not to FiQA as a whole.

## Changes before training

| Change | Why | Log |
|---|---|---|
| More hard and very hard candidates; only mid-range positives | About 2,400 rows were expected otherwise | item 96 |
| Three passes over the data, 246 steps | One pass would give 82 steps, against 384 in Phase 3 | items 97, 110 |
| Reserve rows with positives just outside the range | Yield was close to the minimum | item 107 |
| Group-balanced D3–D5 pairs | The gate failed | item 108 |
| Stricter H2 rule | The second model disagrees about D3 and D4 | item 109 |

Numbers: `experiments/p4/matching_fiqa.json`, `balance_fiqa.json`, `agreement_fiqa.json`.
