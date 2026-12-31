# Next phase

## Recommended next experiment

**Question:** does the choice of negatives reverse in value with the fusion weight, and does that hold beyond FiQA and BGE?

A 2 × 2 × 2 design with three seeds:

| Factor | Levels |
|---|---|
| Domain | FiQA; NFCorpus, trained on its own training split (method generalisation) |
| Base model | BGE-small; a small encoder whose documented training data excludes both datasets |
| Negatives | random; BM25 |

- **Co-primary outcomes, fixed in advance:** dense alone, equal-weight RRF, and dev-tuned weighted RRF.
- **Add one strong baseline:** listwise distillation from a cross-encoder. Tamber et al. (2025) report 40.6 → 44.8 with it on FiQA for a BGE model, well above our gain.
- **Extend the learning-rate grid downwards** (full: 3e-6; LoRA: 5e-5), since every arm chose the lower edge.
- **Separate the test-document confound:** mine from a corpus with a random subset of documents withheld, chosen without labels, and compare affected and unaffected queries.

**Cost:** a FiQA run took 13–16 minutes here, including dev scoring. The 24 core runs would take about 6 hours at that rate, before tuning and the distillation baseline.
NFCorpus has about 110,000 training pairs, so its runs must be capped at the same number of steps.

## Conditions for continuing

1. The sign of (BM25 − random) differs between equal-weight and tuned fusion in both domains, with confidence intervals excluding zero.
2. It also holds for the base model without known exposure.
3. A systematic literature search finds no prior report of it.

If condition 1 fails on NFCorpus, stop this line: the effect would be specific to FiQA. Do not start legal work before condition 1 is met.

## Benchmark suitability for later phases

Licences were read from the dataset host or repository on 2026-12-30.

| Benchmark | Domain | Licence found | Protocol | Fit |
|---|---|---|---|---|
| BEIR NFCorpus | health/nutrition | CC BY-SA 4.0 on BEIR's copy; original terms not reported | BEIR; train/dev/test splits; graded; ~38 relevant docs per query | **Use.** Small and has a training split, so it supports both transfer and method replication. Its queries are short titles, unlike FiQA questions. 4 train query texts recur in test and need removing before training |
| BEIR TREC-COVID | biomedical | CC BY-SA 4.0 on BEIR's copy; BEIR's paper cites a dataset licence agreement | BEIR; 50 test topics, no training split | Transfer evaluation only; 50 queries give wide intervals |
| LegalBench-RAG | contracts, privacy | Code MIT; data built from ContractNLI, CUAD, MAUD and PrivacyQA, each with its own terms | Character-span precision/recall, not document qrels | Needs a fixed chunking rule and span-to-chunk labels. The paper reports 6,858 queries; no official training split found |
| MLEB sets (`isaacus/*`) | legal | Varies by set: several CC BY 4.0, some CC BY-NC(-SA) | Retrieval sets; format not checked in this pilot | **Preferred legal starting point**, pending a format check |
| Legal RAG Bench | criminal law | CC BY-NC-SA 4.0 | 100 questions, 4,876 passages | Small; evaluation only |
| FinanceBench | company filings | CC BY-NC 4.0 (open sample) | 150 open questions with evidence pages, answer-oriented | Secondary finance test. Needs PDF parsing and page-level labels; 150 queries give wide intervals |

None of the evaluation-only sets can test method generalisation, which needs in-domain training data.
