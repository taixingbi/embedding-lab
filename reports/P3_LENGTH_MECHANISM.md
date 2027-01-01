# Phase 3 length mechanism (FiQA dev, BGE)

**Training with negatives longer than positives makes BGE score long documents lower. Short relevant documents gain and long ones lose more.** This appears with random negatives too, where lexical overlap and difficulty are balanced.
Everything here is dev, one model and two seeds. Test is sealed until all runs finish ([P3_RESULTS.md](P3_RESULTS.md)). Arms: L1 and L2 use random negatives, L3 and L4 BM25 negatives; L2 and L4 have the longer ones.

## Who gains and who loses

Recall@10 by length of the relevant document (1,238 labelled pairs):

| Relevant document | Pairs | Frozen | L1 | L2 | L3 | L4 | Length effect |
|---|---|---|---|---|---|---|---|
| Short (at most the median) | 619 | 0.383 | 0.418 | 0.432 | 0.410 | 0.427 | **+0.016** [+0.007, +0.026] |
| Long (above the median) | 619 | 0.481 | 0.481 | 0.453 | 0.469 | 0.390 | **−0.053** [−0.065, −0.042] |
| Up to 256 tokens | 834 | 0.423 | 0.450 | 0.456 | 0.441 | 0.440 | +0.003 [−0.006, +0.011] |
| Over 256 tokens, cut in training | 404 | 0.451 | 0.448 | 0.416 | 0.437 | 0.344 | **−0.063** [−0.078, −0.048] |

Length effect = mean of L2 − L1 and L4 − L3, with 95% intervals over queries. The median is in original tokens.

- **The pattern is graded.** From the shortest to the longest fifth, the effect is +0.026, +0.015, −0.010, −0.058 and −0.066. With random negatives alone the loss peaks in the fourth fifth (−0.052) and is smaller in the longest (−0.016).
- **At matched length, BM25 negatives show no such tilt.** L3 − L1 is −0.008 on short and −0.011 on long documents, neither clear.

## Three checks on the explanation

| Check | Frozen | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| Correlation of score with document length, 5,000 random documents | +0.22 | +0.08 | −0.01 | +0.09 | −0.02 |
| Median tokens of the ten retrieved documents | 187 | 166 | 142 | 157 | 116 |
| Score change per unit of log length, frozen score held fixed | – | −0.17 | −0.40 | −0.23 | −0.61 |
| Recall@10, long minus short, *within the same query* | +0.101 | +0.066 | +0.034 | +0.058 | −0.045 |

1. **Preference shifts away from length.** Longer negatives lower the score–length correlation by 0.10. BM25 source alone leaves it unchanged (0.00).
2. **It is not explained by initial relevance.** Among the frozen model's top 200, longer documents lose score even when the frozen score is held fixed.
3. **It is not explained by query type.** Within queries that have both a short and a long relevant document, the length effect is −0.067 [−0.086, −0.049].

Every fine-tuned arm moves away from long documents, including L1 and L3, where lengths match. In-batch negatives or training itself may contribute; we did not test this.

## Original or visible length?

Training cuts documents at 256 tokens and evaluation at 512, and arms were matched on **visible** length.

- **The loss sits in documents over 256 tokens.** Below that there is no clear overall effect, because the shortest gain and the rest lose slightly.
- L2 and L4 negatives have a median of 256 visible tokens, so the model mostly learns to push down documents that *fill the window*. Cut documents may also lack a natural ending.
- **We cannot tell length from truncation here.** ANTIQUE can help, because only 3% of its positives are cut ([P3_EXTERNAL_DATASET_AUDIT.md](P3_EXTERNAL_DATASET_AUDIT.md)).

## What this supports

- **Supported, provisionally:** in this setting, a length gap in the training pairs causes a shift against long documents. L1 and L2 were built to differ only in length, and measured similarity and reranker scores are balanced.
- **Not supported:** that length is the *primary* cause of BM25 damage. With random negatives, length alone costs 0.010, and BM25 negatives still cost 0.014 at matched length.
- **Partly confounded:** the larger shift in L4 − L3, since those arms also differ in BM25 rank and suspected false negatives.

## Reproduce

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m embedlab.p3_eval dev    # "length" section of experiments/p3/results_fiqa_dev.json
```
