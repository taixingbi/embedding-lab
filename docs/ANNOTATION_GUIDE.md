# Blinded annotation guide

Purpose: check whether negatives that the reranker calls suspicious really are relevant, and whether the ones it accepts really are not.

`python -m embedlab.p2_negatives audit DATASET` writes two local files under `datasets/annotation/`. They contain dataset text, so they are not in git.

- `DATASET_packet.csv`: 80 shuffled query–document pairs, 20 from each of four hidden groups (labelled positives, random negatives,
  BM25 negatives the reranker suspects, BM25 negatives it accepts).
- `DATASET_key_DO_NOT_OPEN_BEFORE_LABELLING.csv`: the group behind each item.

## How to label

Fill `relevance_0_1_2` from the query and document alone:

| Label | Meaning |
|---|---|
| 2 | Answers the query, or is directly about it |
| 1 | Partly useful, or related but not an answer |
| 0 | Not useful for this query |

Label every item, in order, before opening the key. Two annotators working separately let you report agreement. Budget about 60–90 minutes per dataset.

## What to compute

- **False negatives among suspects:** share of `bm25_suspected` labelled 2 (and 1 or 2).
- **Missed false negatives:** share of `bm25_accepted` labelled 2. If this is high, filtering cannot separate the two explanations.
- **Label noise:** share of `positive` labelled 0.

With 20 items per group, a share near 50% has a 95% interval of roughly ±22 points. Treat the result as a sanity check, not an estimate.
