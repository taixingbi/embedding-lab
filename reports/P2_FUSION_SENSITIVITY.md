# Phase 2 fusion sensitivity (RQ1)

**The reversal did not replicate.** BM25 negatives overtake random negatives under equal-weight fusion only for BGE on FiQA. In the other three cells random negatives are ahead, or not clearly different, at every weight.
**Decision: NO-GO** under the rule fixed before training.

nDCG@10 on test. Weighted RRF is `w/(60+dense rank) + (1−w)/(60+BM25 rank)`, so w = 1 is dense only. Intervals are 95% paired bootstraps over queries.

## The registered test

BM25 minus random negatives:

| Dataset, model | Dense | Equal weights | Dev-tuned weights | Equal minus tuned | Reversal? |
|---|---|---|---|---|---|
| FiQA, BGE | −0.055 [−0.067, −0.044] | **+0.014 [+0.005, +0.022]** | −0.020 [−0.029, −0.011] | +0.034 [+0.023, +0.044] | Yes (this is the pilot cell) |
| FiQA, MiniLM | −0.103 [−0.120, −0.088] | −0.034 [−0.045, −0.023] | −0.025 [−0.035, −0.016] | −0.008 [−0.014, −0.002] | No |
| NFCorpus, BGE | −0.016 [−0.025, −0.008] | −0.006 [−0.012, +0.001] | −0.007 [−0.016, +0.002] | +0.001 [−0.006, +0.009] | No |
| NFCorpus, MiniLM | −0.018 [−0.026, −0.009] | −0.006 [−0.012, −0.002] | −0.002 [−0.006, +0.002] | −0.005 [−0.008, −0.001] | No |

A GO needed a reversal in two new cells, one of them NFCorpus. None of the three new cells has one. A CONDITIONAL GO needed a clear positive "equal minus tuned" difference in all four; only one has it.

FiQA/BGE uses one seed of BM25 negatives at the selected rate (3e-6). With three seeds of both arms at 1e-5 the reversal is the same: +0.021 [+0.012, +0.030] at equal weights, −0.015 [−0.024, −0.006] tuned.
It also appears at 3e-5. In the other three cells no learning rate gives a clear equal-weight advantage to BM25 negatives (`experiments/p2/tables_test.md`, `contrasts_matched_rate`).

## Full weight curves (exploratory)

![nDCG@10 by fusion weight for each cell](figures/p2_fusion_curves.png)

BM25 minus random by weight. An asterisk means the interval excludes zero, without correction for looking at 11 weights. These are test scores and were not used to choose anything.

| Dataset, model | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| FiQA, BGE | +.004 | +.002 | +.005 | +.008* | +.014* | +.006 | −.006 | −.020* | −.034* | −.055* |
| FiQA, MiniLM | −.005 | −.009* | −.015* | −.021* | −.034* | −.052* | −.071* | −.089* | −.100* | −.103* |
| NFCorpus, BGE | −.001 | −.001 | −.002 | −.002 | −.006 | −.010* | −.009* | −.008 | −.013* | −.016* |
| NFCorpus, MiniLM | −.002 | −.002 | −.002 | −.005 | −.006* | −.012* | −.009* | −.012* | −.015* | −.018* |

## What fusion does do

- **It hides the damage.** In every cell the gap between arms is much smaller after fusion than in dense retrieval. Dense minus equal-weight gaps differ clearly in all four cells. This is expected: every curve
  starts at the same BM25 score.
- **Tuned fusion never clearly prefers BM25 negatives.** Random negatives are clearly better in both FiQA cells and not clearly different on NFCorpus.
- **The best weight follows dense strength.** Dev chose 0.7–0.9 for BGE on FiQA, where dense retrieval is far ahead of BM25 (0.41 against 0.24), and 0.3–0.5 for MiniLM.

## Why only that cell? (hypothesis, not tested)

For BGE on FiQA, equal weights give BM25 too much influence. BM25-negative training makes the dense list overlap less with BM25, which seems to offset that. In the other cells, equal weights are already near the best setting, so
there is nothing to offset and the weaker dense model simply loses. One positive cell cannot confirm this.

## Limits

- Weights were tuned on the same dev queries used to choose learning rates.
- NFCorpus has only 323 test queries, so a small reversal there could be missed. At the selected rates its equal-weight intervals exclude an advantage above about 0.001.
- Only RRF was tested, not score-based fusion.
