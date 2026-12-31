# Phase 2 mechanism analysis (RQ2)

**Why do BM25 negatives hurt dense retrieval?** On FiQA the best-supported answer is one we did not plan for: **document length**. BM25 negatives are about twice as long as the relevant documents, and the
trained models push long documents down, whether or not BM25 finds them. False negatives probably contribute. Lexical avoidance is not established.

**Decision for RQ2: CONDITIONAL GO.** The length finding comes from an analysis added after test was scored. Treat it as a hypothesis to test next, not a result.

## Evidence for each explanation

| Explanation | For | Against or unresolved |
|---|---|---|
| **H1: false negatives** | Filtering helps dense retrieval in all four cells. On FiQA/MiniLM it beats a control that ignores reranker scores: +0.018 [+0.014, +0.022] | The control alone gives +0.013 of the +0.030 gain. Most of the loss remains after filtering (−0.073). No human labels. On NFCorpus the judge is unreliable and filtering does not clearly beat the control: +0.004 [−0.002, +0.009], one control seed |
| **H2: lexical avoidance** | Reranker-accepted BM25 negatives do far more damage than equally similar negatives from outside BM25's results: −0.061 [−0.073, −0.049] | That gap disappears on short documents, so the comparison is confounded by length |
| **H3: length bias** (post hoc) | The loss falls on long relevant documents, in and out of BM25's reach; models retrieve much shorter documents; the penalty is small on NFCorpus, where lengths match | Found after seeing test. No arm controls length. Two datasets cannot establish a trend |

## Negatives compared, FiQA

| Negative | Suspected false negative | Query terms in document | Median words | Similarity to query, frozen MiniLM | MiniLM dense nDCG@10 after training |
|---|---|---|---|---|---|
| Labelled positive | – | 0.47 | 143 | 0.43 | – |
| Random | 1.6% | 0.10 | 90 | 0.10 | 0.2501 |
| E3d: matched similarity, outside BM25 | 0.1% | 0.17 | 101 | 0.35 | 0.2375 |
| Filtered BM25 | 1.3% | 0.63 | 263 | 0.35 | 0.1768 |
| E2m: score-blind control | 36.1% | 0.61 | 227 | 0.38 | 0.1592 |
| BM25 | 43.3% | 0.74 | 264 | 0.41 | 0.1467 |

First five columns: 1,000 sampled rows. Frozen MiniLM scores 0.2304. E3d and filtered negatives have the same median similarity and almost the same share of random fallbacks (15% and 16%),
so difficulty *as this encoder sees it* does not explain the 0.061 gap. They still differ in lexical overlap, in length, and in reranker score (median probability 0.0001 against 0.008).

## The length check

Each labelled test pair is grouped by whether BM25 ranks the document in its top 50 and by length (split at the median, 139.5 words). Values are the share of relevant documents in the dense top 10.
Intervals resample queries.

| FiQA group | Pairs | MiniLM: random | MiniLM: BM25 | Difference | MiniLM: filtered − E3d | BGE: random | BGE: BM25 | Difference |
|---|---|---|---|---|---|---|---|---|
| BM25 finds it, short | 253 | 0.652 | 0.581 | −0.071 [−0.112, −0.028] | **+0.009 [−0.022, +0.040]** | 0.806 | 0.779 | −0.028 [−0.059, +0.001] |
| BM25 finds it, **long** | 448 | 0.438 | 0.142 | **−0.296 [−0.335, −0.256]** | **−0.199 [−0.234, −0.164]** | 0.695 | 0.510 | **−0.185 [−0.220, −0.151]** |
| BM25 misses it, short | 600 | 0.132 | 0.132 | 0.000 [−0.016, +0.015] | +0.018 [+0.007, +0.030] | 0.236 | 0.272 | +0.036 [+0.018, +0.054] |
| BM25 misses it, **long** | 405 | 0.079 | 0.016 | **−0.063 [−0.086, −0.041]** | −0.041 [−0.062, −0.023] | 0.216 | 0.159 | **−0.057 [−0.083, −0.032]** |

- **Among long documents the relative loss is about the same either way.** MiniLM loses 68% of those BM25 finds and 80% of those it misses; BGE loses 27% and 26%. Lexical avoidance predicts a much larger loss for documents BM25 finds.
- **About 90% of MiniLM's lost hits are long documents.**
- **Retrieved documents get shorter.** Median words in the MiniLM top 10: 102 with random negatives, 59 with BM25 negatives, 67 filtered, 108 for E3d. For BGE: 122, 74 and 88 (filtered).
- **Filtering does not fix length.** Filtered negatives are as long as unfiltered ones, which fits the large remaining loss.
- **NFCorpus fits the same story.** Training positives and BM25 negatives have similar lengths there (235 and 247 words), and the penalty is small: −0.016 (BGE) and −0.018 (MiniLM). NFCorpus also differs in many other ways.
- **Something other than length may remain.** Short documents that BM25 finds still lose 0.071 with MiniLM. That is the pattern H1 and H2 both predict.

Data: `experiments/p2/length_check_*.json`. BGE/FiQA uses the matched 1e-5 runs.

## Is reduced overlap useful complementarity or lost capability?

**Mostly lost capability.** BM25-negative models overlap less with BM25, but they do not find more of what BM25 misses.

| Dataset, model | Dense top 10 also in BM25 top 50: random → BM25 | Relevant found by either system's top 10, change | Recall@10 of relevant documents BM25 finds, change | Same, documents BM25 misses |
|---|---|---|---|---|
| FiQA, BGE (1e-5) | 38% → 23% | −0.025 [−0.039, −0.013] | −0.133 [−0.160, −0.107] | −0.007 [−0.025, +0.012] |
| FiQA, MiniLM | 31% → 16% | −0.040 [−0.054, −0.028] | −0.235 [−0.271, −0.199] | −0.033 [−0.051, −0.017] |
| NFCorpus, BGE | 48% → 45% | −0.003 [−0.009, +0.004] | −0.029 [−0.050, −0.008] | −0.001 [−0.006, +0.005] |
| NFCorpus, MiniLM | 40% → 36% | −0.000 [−0.002, +0.002] | −0.042 [−0.062, −0.023] | +0.001 [−0.001, +0.003] |

The one real gain is BGE on *short* FiQA documents that BM25 misses (+0.036). It is outweighed by the loss on long ones.
In the BGE/FiQA hybrid, BM25 supplies the documents the dense model lost, which hides the damage at equal weights.

## Correction to the pilot

The pilot read lower recall on BM25-found documents as a sign of lexical avoidance. BM25-found relevant documents in FiQA are more often long (64%, against 40% of the rest), so that measure mixes lexical
overlap with length. It should not be used as evidence for lexical avoidance without a length control.

## Literature

Dense retrievers are already known to prefer short documents ([Fayyaz et al., 2025](https://arxiv.org/abs/2503.05037)), and similarity function and training length range are known to matter
([BEIR, as discussed in GTR](https://arxiv.org/abs/2112.07899); [Length is a Curse and a Blessing](https://arxiv.org/abs/2310.16193)). Two quick searches found no study of BM25 negatives *causing* such a bias
through a length gap. We read only search summaries of these papers. That is far too little to claim novelty.
