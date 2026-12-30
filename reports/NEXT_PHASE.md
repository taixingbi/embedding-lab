# Next phase

NEXT_PLACEHOLDER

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
