# Phase 3 negative sampling audit

**On FiQA, BM25 negatives differ from random ones in length, lexical overlap, similarity and suspected relevance all at once. On NFCorpus, lengths are already balanced.**
Training data only: train labels, 14,131 rows per dataset, no model trained. These are associations, not causes.

Reranker columns use the 1,000 rows sampled in Phase 2. A reranker score is a model's opinion, not a human judgment.

## Length

![Document length by role in training](figures/p3_lengths.png)

| Dataset | Document | Median tokens | Median tokens seen in training | Cut at 256 tokens | Median ratio to positive | Median ratio, seen tokens | Longer than positive |
|---|---|---|---|---|---|---|---|
| FiQA | Labelled positive | 176 | 176 | 32% | – | – | – |
| FiQA | Random | 121 | 121 | 20% | 0.75 | 0.83 | 40% |
| FiQA | BM25 | 335 | 256 | 65% | **1.88** | **1.26** | 73% |
| FiQA | Filtered BM25 | 338 | 256 | 63% | 1.83 | 1.17 | 71% |
| NFCorpus | Labelled positive | 356 | 256 | 80% | – | – | – |
| NFCorpus | Random | 356 | 256 | 79% | 1.00 | 1.00 | 50% |
| NFCorpus | BM25 | 371 | 256 | 83% | 1.04 | 1.00 | 54% |
| NFCorpus | Filtered BM25 | 361 | 256 | 80% | 1.02 | 1.00 | 51% |

- **Truncation shrinks the FiQA gap but does not remove it.** The model sees at most 256 tokens, so the length signal available in training is 1.26 to 1, not 1.88 to 1.
- **The two baselines sit on opposite sides of the positive.** Random negatives are *shorter* than FiQA positives and BM25 negatives are longer, so neither is length-neutral.
- **NFCorpus cannot test the length hypothesis**, because there is almost no length gap to remove. It does show that a small BM25 penalty (−0.016 to −0.018 in Phase 2) exists without one.

## Overlap, similarity and suspected relevance

| Dataset | Document | Query terms in document | Query terms in seen part | Median similarity, BGE | Median similarity, MiniLM | Suspected false negative | Labelled positive used as negative |
|---|---|---|---|---|---|---|---|
| FiQA | Labelled positive | 0.45 | 0.43 | 0.73 | 0.42 | – | – |
| FiQA | Random | 0.10 | 0.09 | 0.52 | 0.10 | 1.6% | 0 |
| FiQA | BM25 | 0.73 | 0.63 | 0.70 | 0.41 | 43.3% | 0 |
| FiQA | Filtered BM25 | 0.62 | 0.50 | 0.67 | 0.35 | 1.3% | 0 |
| NFCorpus | Labelled positive | 0.19 | 0.18 | 0.61 | 0.13 | – | – |
| NFCorpus | Random | 0.05 | 0.04 | 0.55 | 0.06 | *32.1%* | 0 |
| NFCorpus | BM25 | 0.65 | 0.57 | 0.65 | 0.23 | *72.4%* | 0 |
| NFCorpus | Filtered BM25 | 0.31 | 0.23 | 0.58 | 0.11 | *24.9%* | 0 |

*Italic: not usable as contamination estimates.* On NFCorpus the reranker barely separates labelled positives from random documents (AUC 0.667, against 0.982 on FiQA).

## Correlations among BM25 negatives (Spearman)

| Pair | FiQA | NFCorpus |
|---|---|---|
| Length and query terms in document | +0.30 | +0.11 |
| Length and query terms in seen part | −0.25 | −0.10 |
| Length and similarity, BGE | −0.04 | +0.05 |
| Length and similarity, MiniLM | −0.13 | −0.02 |
| Length and reranker score | −0.19 | +0.07 |
| Similarity (BGE) and reranker score | +0.72 | +0.55 |
| Query terms in seen part and reranker score | +0.43 | +0.68 |

- **Within FiQA's BM25 negatives, length is only weakly related to difficulty and suspected relevance.** Suspected false negatives have a median of 297 tokens and accepted ones 358. Length can therefore be varied without strongly moving the other two.
- **Difficulty and suspected relevance are tightly linked** (0.72). Separating H1 from H2 will be much harder than separating H3 from both.
- Full matrices for every document type are in `experiments/p3/negative_audit_{fiqa,nfcorpus}.json`.

## Can BM25 negatives be matched to the positive's length?

Share of all rows with at least one usable BM25 hit within the tolerance of the positive's length:

| Search depth | FiQA, ±10% | FiQA, ±20% | FiQA, ±20% of seen tokens | NFCorpus, ±20% |
|---|---|---|---|---|
| Top 50 | 80% | 87% | 87% | 85% |
| Top 200 | 92% | 94% | 94% | 86% |
| Top 1,000 | 97% | 98% | 98% | 87% |

Depth buys coverage at a cost: lower-ranked hits are easier negatives, so a length-matched arm that searches deep would also change difficulty. NFCorpus has 955 rows with no usable BM25 hit at any depth.

## Reproduce

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m embedlab.p3_audit fiqa        # and nfcorpus; under a minute each, needs the Phase 2 caches
.venv/bin/python -m embedlab.p3_audit plot
```

## Addendum: the length gap depends on one BM25 setting

BM25's `b` parameter controls how strongly long documents are penalised. We inherited `b=0.4`, the usual Anserini value. Remining the same FiQA training rows at other values:

| b | Median negative, tokens | Ratio to positive | Ratio, visible tokens | Longer than positive |
|---|---|---|---|---|
| 0.0 | 838 | 4.83 | 1.42 | 93% |
| 0.2 | 466 | 2.65 | 1.36 | 83% |
| **0.4 (ours)** | **334** | **1.87** | **1.25** | **73%** |
| 0.6 | 251 | 1.42 | 1.12 | 63% |
| 0.75 | 196 | 1.13 | 1.00 | 54% |
| 0.9 | 154 | 0.89 | 1.00 | 46% |
| 1.0 | 131 | 0.77 | 0.86 | 40% |

**"BM25 negatives are longer" is a property of our setting, not of BM25.** At `b=0.75`, another common default, the gap almost disappears. No model has been trained on negatives mined at another `b`, so the effect on retrieval is unknown.
Any Phase 1 or 2 conclusion about "BM25 negatives" applies to `b=0.4`. Data: `experiments/p3/bm25_b_sweep_fiqa.json` (`python -m embedlab.p3_bsweep`).
