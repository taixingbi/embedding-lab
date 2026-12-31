# Dataset audit

Source: official BEIR archives (md5 `17918ed2…` for FiQA, `a89dba18…` for NFCorpus). Raw numbers: `experiments/dataset_audit.json`.

## Licence and use

- **FiQA.** The original challenge site says the QA training and test data are "available only for non-commercial use".
  BEIR's Hugging Face copy is tagged CC BY-SA 4.0, and `mteb/fiqa` is tagged "unknown". BEIR states that it does not vouch for
  dataset licences. We follow the stricter original terms: research use only, with no data or weights in this public repository.
- **NFCorpus.** Tagged CC BY-SA 4.0 on BEIR's copy; the original terms are not reported. Treated the same way.

## FiQA contents

| Split | Queries | Judgments | Relevant docs per query (mean / max) |
|---|---|---|---|
| train | 5,500 | 14,166 | 2.58 / 23 |
| dev | 500 | 1,238 | 2.48 / 20 |
| test | 648 | 1,706 | 2.63 / 15 |

- Corpus: 57,638 documents, 38 of them empty. 2 surplus exact duplicates after normalisation.
- Document length in words: median 90, mean 133, 95th percentile 368, maximum 2,973.
- Query length in words: median 10, 95th percentile 19.
- Judgments are binary and come from forum answers. Other answers that would satisfy a query are unlabelled.

## Contamination

**Between official splits: none of consequence.** No query id or normalised query text is shared. No relevant document is shared by id;
one text is shared between train and dev.

**In the base model: likely, for the training split.** BGE's published training collection (`cfli/bge-full-data`) contains a FiQA subset.
We compared it with BEIR directly (`experiments/bge_collection_overlap.json`):

| Split | Queries in BGE's collection |
|---|---|
| train | 5,500 of 5,500 |
| dev | 0 of 500 |
| test | 0 of 648 |

The collection was published after `bge-small-en-v1.5`, and the model card does not list training datasets, so this does not prove that this
checkpoint was trained on it. It is a reason to treat the frozen model as
possibly already adapted to FiQA, rather than as a zero-shot baseline.

We looked for behavioural evidence by comparing dense nDCG@10 on train and dev queries (`experiments/exposure.json`): frozen 0.413 and 0.410, E1 0.430 and 0.424.
**The probe is inconclusive.** E1 certainly trained on the train split and its gap is only 0.006, so a gap of 0.003 cannot rule exposure in or out.

## Training examples

14,131 (query, positive, random negative, BM25 negative) rows from all 5,500 train queries. Known positives of the query and exact copies of them
are excluded as negatives. Rows with an empty positive are dropped (35 judgments). Median BM25 rank of the hard negative is 2.

Negatives that are relevant to some dev or test query: 1,649 BM25 (11.7%) and 721 random (5.1%). They were kept, because removing them
would require evaluation labels.

## False negatives among hard negatives

`bge-reranker-v2-m3` scored 1,000 sampled rows (`experiments/false_negative_audit.json`):

| Negative type | Scored at least as high as the labelled positive |
|---|---|
| Random | 1.6% |
| BM25 | 43.3% |
| BM25, rank 1 only | 54.2% |

This suggests many BM25 negatives are unlabelled relevant answers. The scores come from a model, not from human judgment; see `FAILURE_ANALYSIS.md`.
