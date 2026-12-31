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

## 2026-12-30, after the 1,000-query stability runs, before full-data results and before any trained model was scored on test

Seen so far on dev (nDCG@10): frozen dense 0.410 and hybrid 0.371; E1-1k 0.418 and 0.379; E2-1k 0.381 and 0.397.

15. **Step cost.** Document batches are encoded in length-sorted chunks of 16. A test confirms the embeddings are unchanged. E1-1k ran before this change, and all full-data runs use it.
16. **Added, exploratory: fusion-weight sensitivity.** Fixed RRF already loses to dense alone for the frozen model, so a hybrid gain could reflect the fusion setting. Weighted RRF, `w/(60+r_dense) + (1-w)/(60+r_bm25)`, w in {0, 0.1, …, 1}, with w chosen on dev per arm. The fixed-RRF result remains the primary one.
17. **Added, exploratory: filtered negatives (E2f).** Same as E2, but the negative is the highest-ranked BM25 hit that `bge-reranker-v2-m3` scores below the positive. Triggered by item 13 if E2 dense < E1 dense on full-data dev. Uses E2's selected learning rate. It tests whether false negatives explain the difference.
18. **Tooling failures.** The reranker audit first failed because the model was not cached and then because of an expired Hugging Face login. It was rerun from a local copy, and no result was affected.

## 2026-12-30, after all training, before the final test evaluation

19. **Learning rates.** The dev rule chose the lower grid value for every arm (full 1e-5, LoRA 2e-4). The optimum may lie below the grid. The grid was not extended.
20. **E2f composition.** The filter replaced 6,280 of 14,131 negatives: 4,110 with another BM25 hit and 2,170 (15%) with a random document because no acceptable hit was found within six candidates. The random share is a confound.
21. **Final evaluation.** All five arms, three seeds each, are scored on FiQA test and NFCorpus test in one pass. E2f contrasts were added to the analysis before the run.

## 2026-12-30, after the final test evaluation

22. **Post-hoc analysis.** `regressions.py` was written after seeing test results. It is descriptive and changed no model or setting.
23. **Exposure probe judged inconclusive.** A model known to have trained on the split shows almost the same train/dev gap as the frozen one.
24. **Research decision: CONDITIONAL GO.** The BM25-negative hybrid gain under fixed RRF reverses when fusion weights are tuned, so it is not reported as an improvement.
