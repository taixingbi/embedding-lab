# Failure analysis

FiQA test, dense nDCG@10, against the frozen model. Query ids only, because of the data licence. This analysis used test labels after all
training and selection were complete, and nothing was changed as a result.

## How many queries moved

| Arm | Improved | Worse | Unchanged |
|---|---|---|---|
| E1 full, random | 169 | 111 | 368 |
| E2 full, BM25 | 117 | 231 | 300 |
| E3 LoRA, random | 175 | 143 | 330 |
| E4 LoRA, BM25 | 120 | 254 | 274 |

## E2 loses where BM25 was already right

| Best BM25 rank of a relevant document | Queries | Mean change |
|---|---|---|
| 1–10 | 311 | −0.086 |
| 11–100 | 175 | −0.051 |
| Beyond 100 | 162 | +0.013 |

The same shows by lexical overlap between query and relevant document: −0.017 (CI includes zero) in the lowest third, −0.075 in the middle, −0.064 in the highest.
E1's changes are small in every third.

## Relevant documents used as training negatives

A document relevant to a test query can be mined as a negative for a training query. We kept these, since removing them needs test labels.

| Arm | Queries with a relevant doc used as a negative | Change for them | Change for the rest |
|---|---|---|---|
| E1 | 280 | +0.011 | +0.007 |
| E2 | 366 | **−0.076** | −0.021 |
| E2f | 331 | −0.036 | +0.005 (CI includes zero) |

Losses concentrate on these queries. This is not clean causal evidence: such documents are also the ones BM25 retrieves easily, which is where E2 loses anyway.
E2 still loses on the remaining queries (CI −0.041 to −0.002). Any FiQA study that mines from the full corpus has this issue.

## Largest regressions

- E2: queries 10558 (−1.00), 18 (−0.88), 9556 (−0.79), 1832 (−0.78), 2316 (−0.71). Several name a specific entity or term, where word matching is useful evidence.
  This is an impression from reading a few cases, not a measured category.
- E1: queries 10558 (−0.60), 3837 (−0.57), 2968 (−0.44). Query 10558 is the largest loss in both arms.

## Label quality

- The author of this analysis (an AI model) read the first 420 characters of 30 BM25 negatives. About 5 appeared to answer the query and about 7 more did so in part.
- The cross-encoder audit gives 43% scored at least as high as the positive, and 54% for BM25's top hit.
- Neither is a human annotation. The reranker comes from the same organisation as the encoder and gave the labelled positives a median probability of only 0.19,
  so its absolute scores are weak evidence on this data.

## Operational problems

- The reranker audit failed twice (model not cached, expired login) and was rerun from a local copy.
- One mechanism-probe run failed on a shell quoting error and was rerun.
