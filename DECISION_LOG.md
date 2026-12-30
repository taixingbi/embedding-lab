# Decision log

## 2026-12-30, before training

1. **Metrics.** nDCG@10 is primary. pytrec_eval (the library BEIR wraps) is authoritative; an independent implementation must agree to 1e-6 on every run.
2. **BM25.** k1=0.9, b=0.4, Lucene variant, English stopwords and stemmer. These are the usual Anserini/BEIR values, not tuned.
3. **Fusion.** RRF with k=60 and depth 1000. Not tuned.
4. **Dense.** BGE query instruction on queries, none on documents; CLS pooling; 512 tokens at evaluation.
5. **Test labels are locked in code** (`load_qrels` raises unless unlocked). The unlocked uses are the audit, the frozen baselines and one final evaluation.
6. **Training data.** All 5,500 official train queries, one row per (query, positive) pair. The i-th positive of a query gets its i-th surviving BM25 hit. Known positives and exact text duplicates of them are excluded as negatives.
7. **Negatives relevant to other splits' queries are kept.** Removing them would use dev/test labels. Their count is reported.
8. **Loss.** InfoNCE over 32 positives + 32 explicit negatives, temperature 0.02, with a query's other known positives masked. The "random" arm therefore also has an explicit negative, so both arms score 64 candidates.
9. **Tuning.** Two learning rates per arm, seed 0, one epoch, full training set, selected on full-corpus dev dense nDCG@10. Full: 1e-5, 3e-5. LoRA: 2e-4, 1e-3. Every arm gets the same budget.
10. **Replication.** Seeds 1 and 2 at the selected learning rate. Seed-0 runs are reused. All seeds are reported.
11. **Inference.** Per-query metrics are averaged over seeds, then bootstrapped over queries (10,000 resamples, 95% CI). Seed spread is reported separately.
12. **No test-set selection.** All four arms are reported on test. If one arm must be named, dev decides.
13. **Optional diagnostic.** If BM25 negatives underperform random ones, a filtered-negative arm may be run to test the false-negative explanation. It would be exploratory.
14. **Data and weights stay out of git.** The remote is public and FiQA's original licence is not stated.
