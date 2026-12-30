# Research questions

Written before any training run (2026-12-30). Results are in `reports/PILOT_RESULTS.md`.

| ID | Question | Comparison (FiQA test, nDCG@10) |
|---|---|---|
| RQ1 | Does contrastive fine-tuning improve the dense retriever? | trained dense − B1 |
| RQ2 | Does any gain survive fixed BM25+RRF fusion? | trained hybrid − B2, and its size relative to RQ1 |
| RQ3 | Do BM25 hard negatives beat random negatives? | E2 − E1, E4 − E3, dense and hybrid |
| RQ4 | Full fine-tuning or LoRA? | E1 − E3, E2 − E4 |
| RQ5 | Do BM25 negatives teach semantic discrimination or change lexical matching? | overlap with BM25 rankings; gains by lexical-overlap bucket; dev triplet accuracy |
| RQ6 | Does finance training help or harm healthcare retrieval zero-shot? | trained − frozen on NFCorpus |

RQ6 is **cross-domain transfer** (finance-trained model applied to healthcare). It says nothing about
**method generalisation** (training the same method on healthcare data), which this pilot does not test.

## Hypotheses

- H1: fine-tuning gains over B1 are small. The frozen model may already have been trained on FiQA (see the dataset audit).
- H2: the hybrid gain is smaller than the dense gain.
- H3: BM25 negatives reduce agreement between the dense and BM25 rankings. Direction of the effect on nDCG is not predicted,
  because prior work conflicts and the negatives contain unlabelled relevant answers.
