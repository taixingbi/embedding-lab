# Phase 2 negative audit

**The reranker is a usable judge on FiQA and a poor one on NFCorpus.** Its filter therefore means different things in the two datasets, and NFCorpus results say little about false negatives.

A reranker score is not ground truth. A *suspected* false negative is a negative that `bge-reranker-v2-m3` scores at least as high as the row's labelled positive.
Sample: 1,000 training rows per dataset, fixed seed, train labels only. Data: `experiments/p2/negative_audit_{fiqa,nfcorpus}.json`.
Command: `python -m embedlab.p2_negatives audit fiqa` (or `nfcorpus`).

## Arms

- **Random:** a random corpus document, never a labelled positive.
- **BM25:** a hit from the top BM25 results, never a labelled positive.
- **Filtered:** starting from the BM25 negative, the first of up to six candidates scoring below the positive. If none does, the random negative is used.
- **Rank-matched control (E2m):** the filter's moves down the list and its random fallbacks, dealt to other rows without looking at reranker scores.

## FiQA

| Negative | Suspected false negative | Reranker prob. > 0.5 | Query terms in document | Median words | At or above positive, frozen BGE | Same, frozen MiniLM | Same as random arm |
|---|---|---|---|---|---|---|---|
| Labelled positive | – | 35.6% | 0.47 | 143 | – | – | – |
| Random | 1.6% | 0.0% | 0.10 | 90 | 2.0% | 5.1% | 100% |
| BM25 | 43.3% | 22.2% | 0.74 | 264 | 33.9% | 47.9% | 0% |
| Filtered | 1.3% | 8.0% | 0.63 | 263 | 12.7% | 28.6% | 15.8% |
| Rank-matched control | 36.1% | 17.7% | 0.61 | 227 | 27.0% | 40.4% | 16.1% |

The judge separates labelled positives from random documents well (AUC 0.982).

## NFCorpus

| Negative | Suspected false negative | Reranker prob. > 0.5 | Query terms in document | Median words | At or above positive, frozen BGE | Same, frozen MiniLM | Same as random arm |
|---|---|---|---|---|---|---|---|
| Labelled positive | – | 5.7% | 0.18 | 233 | – | – | – |
| Random | **32.1%** | 0.3% | 0.05 | 236 | 28.6% | 33.8% | 100% |
| BM25 | 72.4% | 14.8% | 0.65 | 251 | 66.7% | 68.8% | 7.4% |
| Filtered | 24.9% | 1.4% | 0.30 | 245 | 37.0% | 42.7% | **54.9%** |
| Rank-matched control | 52.7% | 6.0% | 0.34 | 248 | 48.6% | 50.9% | 53.0% |

- The judge barely separates labelled positives from random documents (AUC 0.667), and it "suspects" 32% of random negatives. The 72% for BM25 is therefore **not** an estimate of contamination.
- A likely reason is the labels. A labelled positive contains only 18% of its query's terms and has a median reranker probability below 0.001. NFCorpus labels link consumer-health
  queries to research abstracts, often indirectly. We did not check this by hand.
- The filter found no acceptable candidate in 7,604 of 14,131 rows (54%), so over half of the filtered arm is the random arm.

## Other checks

| | FiQA | NFCorpus |
|---|---|---|
| Labelled positives used as negatives, by id or duplicate text | 0 of 1,000 in every arm | 0 of 1,000 in every arm |
| Usable among the first 10 BM25 hits, mean over 150 queries | 10.0 | 8.3 |
| Of those, accepted by the filter | 6.3 | 1.7 |
| Queries with none accepted | 18 of 150 | 81 of 150 |
| Distinct negatives in all 14,131 rows: random / BM25 / filtered | 12,572 / 8,565 / 8,497 | 3,559 / 3,259 / 3,433 |

## What the filter changes besides suspected false negatives

In FiQA it also makes negatives easier: similarity to the query falls in both frozen encoders, and 16% of rows become random. A gain from filtering could come from either change.
The rank-matched control removes part of this confound. It shares the list shifts and the random share, yet keeps most suspected false negatives (36.1%).
It is still somewhat harder than the filtered arm, so it does not remove the difficulty confound completely.

BM25 negatives are also much longer than FiQA positives (264 against 143 words). Length is a third difference that no arm controls.

## Manual annotation

No human labels exist yet. A blinded packet of about 80 items per dataset (labelled positive, random, suspected and accepted BM25 negatives, shuffled) was generated locally.
It contains dataset text, so it is not published. The instructions are in [docs/ANNOTATION_GUIDE.md](../docs/ANNOTATION_GUIDE.md), and the audit command above regenerates it.
**NFCorpus should be labelled first**, because the judge is least reliable there.
