# Phase 4 difficulty audit: how hard are the negatives, and how risky?

**Difficulty and estimated false-negative risk rise together, but not perfectly. On FiQA enough candidates exist at every difficulty level to separate them by matching; on NFCorpus the risk estimates are not usable.**
Everything here uses training data and frozen models. No human has checked a label.

## How difficulty is measured

Difficulty is the similarity to the query, averaged over the two frozen encoders and scaled on training rows: 0 is a random document, 1 is an average labelled positive.

| Band | Easy | Medium | Hard | Very hard |
|---|---|---|---|---|
| Range used for training arms | −0.15 to 0.15 | 0.30 to 0.50 | 0.65 to 0.85 | 0.95 to 1.25 |

Gaps between bands keep the arms distinct. For the audit tables below, every candidate goes to a band, with edges at 0.225, 0.575 and 0.90.

"Flagged" means that the reranker (`bge-reranker-v2-m3`) scores a candidate at or above the labelled positive. It marks a *suspected* false negative.

## Negatives used so far

Medians. "Seen" length is cut at 256 tokens, as in training.

| Dataset | Negatives | Difficulty | Reranker score | Below positive by | Query words found | Seen tokens | Full tokens | BM25 rank | Flagged |
|---|---|---|---|---|---|---|---|---|---|
| FiQA | Labelled positive | 1.01 | −1.9 | | 44% | 176 | 176 | 31 | |
| | Random | −0.02 | −11.0 | 6.1 | 0% | 121 | 121 | rarely listed | 3% |
| | BM25 | 0.93 | −2.6 | 0.7 | 73% | 256 | 335 | 2 | **43%** |
| | BM25, reranker-filtered | 0.74 | −8.0 | 3.2 | 67% | 256 | 338 | 3 | 3% |
| ANTIQUE | Labelled positive | 0.99 | −3.1 | | 20% | 39 | 39 | 30 | |
| | Random | −0.01 | −11.0 | 7.6 | 0% | 34 | 34 | rarely listed | 3% |
| | BM25 | 1.03 | −4.2 | 1.1 | 57% | 70 | 70 | 6 | **42%** |
| NFCorpus | Labelled positive | 0.81 | −7.1 | | 0% | 256 | 356 | 39 | |
| | Random | −0.05 | −8.5 | 1.2 | 0% | 256 | 356 | 387 | 33% |
| | BM25 | 1.77 | −4.2 | −2.5 | 67% | 256 | 371 | 5 | 75% |

BM25 ranks are medians among the documents that BM25 lists in its top 1,000. No arm contains a labelled positive.

**BM25 negatives are not one kind of negative.** On FiQA 53% are very hard, 31% hard, 13% medium and 4% easy. On ANTIQUE 61% are very hard.

## Risk by difficulty

Share of candidates flagged, from all pairs scored in earlier phases. These are mostly BM25 candidates, so they are not a random sample of documents.

| Dataset | Pairs | Easy | Medium | Hard | Very hard | Correlation of difficulty with reranker score |
|---|---|---|---|---|---|---|
| FiQA | 22,607 | 6% | 15% | 29% | 52% | 0.80 |
| ANTIQUE | 7,142 | 4% | 16% | 38% | 63% | 0.80 |
| NFCorpus | 20,925 | 85% | 90% | 93% | 97% | 0.47 |

![Share of candidates flagged, by difficulty](figures/p4_risk_by_difficulty.png)

- **Common support exists on FiQA and ANTIQUE.** In FiQA's very hard band, 40% of the pairs are still low risk, and 29% of the hard band is higher risk. That overlap is what matching uses.
- **Length does not create the link.** At fixed length the FiQA correlation is the same (0.81).
- **NFCorpus has no usable common support.** The reranker flags 85% of even the easy candidates.

## Candidates available on FiQA

Unlabelled documents within 20% of the positive's visible length, per training row:

| Band | Median | 10th percentile | Rows with at least one |
|---|---|---|---|
| Easy | 4,623 | 2,557 | 100% |
| Medium | 1,358 | 207 | 99.8% |
| Hard | 161 | 10 | 98.2% |
| Very hard | 13 | 1 | 90.1% |

87% of the 14,131 rows have candidates in all four bands. Far fewer also have both risk levels in the hard band, so the rows that can be used are limited by risk, not by length. The final count is in [P4_MATCHING_DIAGNOSTICS.md](P4_MATCHING_DIAGNOSTICS.md).

## What this cannot identify

1. **Difficulty and relevance are not independent concepts.** A document close to the query is more likely to answer it. Matching on an estimated risk reduces this link; it cannot remove it.
2. **Risk and difficulty come from related models.** The reranker agrees with the encoders (0.83 with BGE and 0.70 with MiniLM on FiQA). "Higher risk at equal difficulty" can also mean "harder for a stronger model".
3. **The labelled positives are themselves mixed.** On FiQA a tenth of them score below −7.0 with the reranker.
4. **Matched rows are a selection.** Only rows with a positive in the middle of the reranker's range can supply both risk levels.

Numbers: `experiments/p4/audit_{fiqa,antique,nfcorpus}.json` and `pool_fiqa.json`. Command: `python -m embedlab.p4_audit fiqa`.
