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

# Phase 2

## 2026-12-30 22:50, registered before any Phase 2 training result

Naming: in Phase 2, E3 means **filtered BM25 negatives** (the pilot's E2f). The pilot's E3/E4 were LoRA arms and are not used here.

25. **Second model: `sentence-transformers/msmarco-MiniLM-L6-cos-v5`** (22.7M parameters, mean pooling, no prefix). Its card names MS MARCO as its only fine-tuning data, on top of a MiniLM language model. No disclosed FiQA or NFCorpus training. This is documentation, not proof: MS MARCO and pretraining text are web-derived. Rejected: E5-small-v2 (card defers to the paper's web-mined pairs; v2 changes undocumented), all-MiniLM-L6-v2 (trained on Stack Exchange and Reddit, FiQA's likely sources), Arctic-embed-s (proprietary data), Contriever (110M, too slow for the matrix).
26. **BGE and NFCorpus.** BGE's published collection lists FiQA but has no NFCorpus subset.
27. **NFCorpus training pairs.** Own train split. 8 queries dropped because their text appears in dev/test. At most 7 random positives per query, subsampled to 14,131 pairs so that all cells take 441 steps. 1,029 rows have no usable BM25 hit and use the random negative in every arm.
28. **Training settings** are the pilot's, unchanged, so 9 pilot runs are reused (E1, E2, E2f at 1e-5, three seeds) if 1e-5 is still selected.
29. **Learning rate.** {3e-6, 1e-5, 3e-5} for E1 and E2 in every cell, seed 0, highest dev dense nDCG@10. E3 and controls take E2's rate. A comparison at matched rates is reported as a sensitivity check.
30. **Fusion.** Formula, grid and rule are in `configs/p2.yaml`. Co-primary systems: dense, equal weights (w=0.5), dev-tuned w.
31. **Inference.** Per-query scores averaged over seeds, 10,000 query resamples. A second interval also resamples seeds. Cells are reported separately: two models on the same test queries are not independent.
32. **Controls for RQ2.**
    - *E2m*: same shifts down the BM25 list and same number of random fallbacks as E3, assigned blindly. If E3 beats E2m, filtering helps beyond giving easier or more random negatives.
    - *E3d*: reranker-accepted negatives from outside BM25's top 1000, matched to E3 on frozen-encoder similarity. If E3 is worse than E3d and demotes BM25-retrieved relevant documents more, that supports lexical avoidance (H2).
33. **Decision rules, per cell, on test nDCG@10.** "Clear" means the 95% query interval excludes zero.
    - *Strong reversal*: E2−E1 clearly positive at w=0.5 and clearly negative at tuned w. *Interaction*: (E2−E1 at w=0.5) − (E2−E1 tuned) clearly positive.
    - **RQ1** GO: strong reversal in at least two new cells, one of them NFCorpus. CONDITIONAL: interaction in all cells but fewer reversals. Otherwise NO-GO.
    - **RQ2** GO: E3−E2 dense clearly positive in at least three cells covering both datasets, *and* E3−E2m clearly positive where run. If E3 never clearly beats E1, the result is mitigation only, so at most CONDITIONAL.
    - **RQ3** GO: E2−E1 dense clearly negative and E3−E2 dense clearly positive in both datasets with both models. CONDITIONAL if only one dataset or one of the two effects replicates.
34. **Order of work.** E1/E2 everywhere, then E3, then controls. No new job starts after 05:25; hard stop 06:44.
35. **Literature found before training** already shows that fusion settings can reorder retrievers and that filtered negatives can still trail random ones. RQ1 is therefore narrowed to negative type as the cause, and RQ2 to separating H1 from H2.

## 2026-12-30 23:08, deviation during calibration

36. **Pruned grid.** Runs are slower than budgeted. If 3e-6 beats 1e-5 on dev for an arm, that arm's 3e-5 run is skipped. This assumes dev quality has a single peak in learning rate. Only MiniLM/FiQA at 1e-5 had been scored when this was decided.

## 2026-12-31 02:05, after learning-rate selection on dev, before any Phase 2 test score

37. **Selected rates** (`experiments/p2/selection.json`): E1 3e-5 except BGE/FiQA (1e-5). E2 1e-5 except MiniLM/NFCorpus (3e-5) and BGE/FiQA (3e-6). No run was skipped by item 36.
38. **BGE/FiQA.** E2's rate moved to 3e-6, so its pilot runs at 1e-5 no longer meet the selection rule. To save time, E3 is *not* retrained at 3e-6: E1, E2 and E3 all have three pilot seeds at a matched 1e-5, and the RQ2 comparison in this cell uses those. The RQ1 comparison is reported both at selected rates and at matched 1e-5. Extra seeds for E2 at 3e-6 run last.
39. **Scheduling.** The NFCorpus reranker filter runs on CPU while the GPU trains. The filtering rule and text length are unchanged. MiniLM/FiQA E2m moves ahead of NFCorpus E3 because it needs no reranking. E3d runs only if time allows.

## 2026-12-31 03:15, before any Phase 2 test score

40. **Reordered again.** NFCorpus E3 now runs before MiniLM/FiQA E2m, reversing part of item 39, because E3 has the higher priority and not everything fits. The reranker filter and both negative audits run on CPU beside training.
41. **Decision rules are code.** `src/embedlab/p2_report.py` applies item 33 to the results file. It was written and tested on dev before test was scored.
    Two gaps in item 33 are closed here. RQ2 is NO-GO only if filtering clearly helps in no cell, and CONDITIONAL in every other case short of GO. "One of the two effects replicates" (RQ3) means it is clear in all four cells.
42. **Order and start limit changed again.** The reranker rejects about 73% of NFCorpus BM25 negatives that have a candidate, so filtering needs more scoring than planned. MiniLM/FiQA E2m runs first after all, which gives the CPU scorer 22 more minutes. New jobs may start until 05:45 instead of 05:25. The hard stop is unchanged.
43. **NFCorpus filter outcome.** 7,604 of 14,131 rows (54%) had no accepted candidate in six tries and use the random negative. NFCorpus E3 is therefore closer to a mixture of random and BM25 negatives than FiQA E3 is. This was known before any NFCorpus E3 run or test score.
44. **E3d before the NFCorpus E2m control.** Only about three short runs fit after E3. MiniLM/FiQA E3d is chosen because it is the only arm that separates lexical overlap from difficulty. The NFCorpus E2m runs come after it, if time allows. Jobs may start until about 05:50.

## 2026-12-31 04:50, before any Phase 2 test score

45. **Test is scored when the last E3 run ends, and again once E3d finishes.** The second scoring only adds the E3d rows. Learning rates, fusion weights and decision rules are already fixed, so the first look cannot influence a choice. Jobs may start until 06:00.

## 2026-12-31 06:05, after test was scored

46. **Exploratory length check** (`src/embedlab/p2_length.py`). BM25 negatives in FiQA are about twice as long as positives, and E3d does not match on length. The check splits labelled test pairs by length and by whether BM25 finds the document. It was added *after* seeing test scores, uses test labels, and changes no registered decision. It does change how E3d is interpreted.
47. **NFCorpus E2m** has at most one seed. It is included in the tables if it finishes; the RQ2 rule then counts it, as registered ("where run").

# Phase 3

## 2026-12-31 08:23, registered before any Phase 3 training

48. **Previous results verified.** All 17 tests pass, and the Phase 2 tables and decisions regenerate identically from saved per-run outputs. Reusable: all E1, E2 and E3 checkpoints, frozen embeddings, BM25 runs and reranker score caches.
49. **Three competing hypotheses, which may coexist.**
    - *H1, false negatives*: BM25 negatives include unlabelled relevant documents.
    - *H2, semantic difficulty*: even irrelevant negatives can be too hard for this model, loss or recipe.
    - *H3, length bias*: a length gap between positives and negatives teaches the model that length signals relevance.
    Phase 2 used "H2" for lexical avoidance. From here on H2 means difficulty.
50. **H3 came from FiQA test results.** FiQA develops the mechanism and cannot independently confirm H3. NFCorpus cannot either: its lengths are already balanced.
51. **Design: negative source (random, BM25) × length (matched to the positive, matched to the original BM25 negative).** L1 random/positive, L2 random/BM25, L3 BM25/positive, L4 BM25/BM25.
    Primary metric: dense nDCG@10, 95% paired query bootstrap, "clear" = interval excludes zero.
    - *Length effect* = mean of (L2−L1) and (L4−L3). *Source effect* = mean of (L3−L1) and (L4−L2). *Interaction* = (L4−L3) − (L2−L1).
    - **H3 predicts** a clearly negative length effect, with L2 clearly below L1: no lexical overlap is involved there.
    - **H1 and H2 predict** a clearly negative source effect at matched length (L3 below L1). This design cannot tell H1 from H2.
    - **Against H3**: no clear length effect while L3 stays clearly below L1.
52. **Not yet fixed, and to be registered before training**: matching tolerance, search depth, treatment of rows without a match, learning rate, seeds and go/no-go thresholds.
53. **No human annotation in this phase**, by instruction. It is deferred until a full manuscript draft exists.

## 2026-12-31 17:58, new time limit and settings, before any matched data was built

54. **The first 8-hour limit (08:21 to 16:21) expired** while the second half of the spec was awaited. A new 6-hour limit was approved and starts now.
55. **Matching.** Length means tokens after truncation at 256. Tolerance is 20% of the target. BM25 candidates come from the original top 50. A row (query and positive) with no BM25 hit within tolerance of its positive is dropped from all four arms; a query is dropped when all its rows are.
    - *L4*: the original BM25 negative. *L3*: the hit within tolerance of the positive's length that is closest to L4 in frozen BGE and MiniLM similarity and to the positive in length.
    - *L2*: a random document as long as L4. *L1*: a random document as long as the positive, closest to L2 in similarity among up to 64 drawn.
    - L3 may equal L4, and L1 may equal L2, when the original already fits. Those rows carry no contrast and their share is reported.
    - The reranker is used for diagnostics only, on a fixed sample. It does not select negatives.
56. **Training.** FiQA, BGE then MiniLM, seeds 0–2, learning rate 1e-5 for every arm, everything else as in Phase 2. Runs go in blocks of four arms per seed, so an early stop leaves complete comparisons.
57. **Contrast check.** Adequate means a standardised difference in log visible tokens of at least 0.5 for L2 against L1 and for L4 against L3, and at most 0.1 in size between each arm and its length target. If not adequate, H3 is *inconclusive*.
58. **H3 rule**, on test dense nDCG@10, with the comparisons of item 51. Dev is reported beside it: dev was not used to form H3 or, in this phase, to choose anything. A length effect of 0.01 is the smallest counted as meaningful.
    - *A model supports H3* if L2−L1 and L4−L3 are both clearly negative, the length effect is at most −0.01 and negative in every seed, and it is also clearly negative on dev.
    - **GO** (to independent confirmation): both models support H3. **NO-GO**: in both models the interval of the length effect lies above −0.01. **CONDITIONAL GO**: otherwise, if either comparison is clearly negative in either model. **INCONCLUSIVE**: anything else.
59. **H1 and H2** cannot rise above CONDITIONAL GO here, because this design does not separate them.

## 2026-12-31 23:05, at the end of the Phase 3 window, before any Phase 3 test score

60. **Training stopped at 11 of 24 runs.** The queue starts no job after 22:48, and runs had slowed from about 13 to between 22 and 60 minutes. BGE L4 seed 2 and all of MiniLM are missing. Test is *not* scored: the plan scores it once, after all runs, and scoring now would let test results influence whether and how the rest is run.
61. **Decisions at this point.** H3 is *inconclusive* because its rule cannot be applied without test and MiniLM. H1 and H2 are *conditional*, provisionally, on dev evidence. Items 51 to 59 stay in force unchanged.
62. **Dev was watched during training**, and dev effects are reported before the runs are complete. No setting, arm or job order was changed because of them. The three-seed versions of L2−L1 and L3−L1 are supplementary; the main tables use seeds with all four arms.
63. **No confirmation run on ANTIQUE.** Time did not allow it. Data preparation is done and test labels have not been downloaded.

## 2027-01-01 09:00, all 24 Phase 3 runs finished, before any Phase 3 test score

64. **Training is complete.** The 13 missing runs finished between 07:23 and 09:00 with unchanged settings, and all 24 pass `embedlab.p3_validate`. The scoring code, the H3 rule (items 57 and 58) and the configuration are unchanged since registration. Test is scored once, next.
65. **The slowdown of 31 December came from another project using the same GPU**, not from the experiment. It affected speed only.

## 2027-01-01 09:03, after test was scored once

66. **H3: GO**, by the rule of item 58 as coded before training. Both models support it on test and dev.
67. **Limits stated with the decision.** The clean comparison, L2−L1, is −0.009 for BGE, smaller than the 0.01 of item 58; the rule applies that threshold to the average with L4−L3, which is partly confounded. FiQA test also suggested H3 in Phase 2. GO therefore means "proceed to independent confirmation" and nothing more.
68. **H1 and H2: CONDITIONAL GO.** L3−L1 is clearly negative on test in both models, but on dev only for BGE. The design does not separate the two.
69. **Supplementary two- and three-seed dev files of items 60 to 62 were removed**, because the final file now covers all three seeds. They remain in the git history.
70. **ANTIQUE is not started.** It waits for a research review, by instruction.

# Phase 4: independent confirmation on ANTIQUE

## 2027-01-01 09:41, registered before any matched data, embedding or score on ANTIQUE

71. **Approved after review: L2−L1 is the primary comparison.** It differs only in length. L4−L3, L3−L1, L4−L2, the average length and source effects and the interaction are secondary. The H3 rule of item 58 stays with FiQA.
72. **Design.** The four arms, both models, three seeds, learning rate 1e-5 and every other setting as on FiQA (`configs/p3.yaml`). MiniLM runs first, in blocks of four arms per seed. Matching rules of item 55 are unchanged. Dev is 200 queries held out from train before mining.
73. **Gate before training.** L2−L1 needs a standardised length difference of at least 0.5, with L1 within 0.1 of the positives and L2 within 0.1 of L4. If this fails, nothing is trained and the result goes back for review. A shortfall in L4−L3 alone does not stop the experiment; it is reported.
74. **Primary metric and result.** Dense nDCG@10 on ANTIQUE test, paired bootstrap over queries. A model *supports* the length effect if the 95% interval of L2−L1 lies below zero and all three seeds are negative.
    - **CONFIRMED**: both models support it. **PARTLY CONFIRMED**: one does. **NOT CONFIRMED**: neither does, and both intervals lie above −0.01. **INCONCLUSIVE**: anything else, or the gate fails.
    - Whether each estimate reaches −0.01 is reported separately. A confirmed effect can still be too small to matter.
75. **Power is limited.** ANTIQUE has 200 test queries against 648 for FiQA. With FiQA's variance the interval would be about ±0.008 (BGE) and ±0.010 (MiniLM). If the effects were as large as on FiQA, BGE would show a clear result only about 63% of the time. So a result short of CONFIRMED is not evidence against the effect unless it is NOT CONFIRMED.
76. **Registered checks that cannot change the result**: L2−L1 on dev and test together (400 queries); test with the official relevance mapping; recall@10 by length of the relevant document; documents under 256 tokens only.
77. **Relevance.** Grades 3 and 4 count as relevant, with gains 2 and 3, as in train and dev. The dataset's readme recommends gain = grade − 1 for nDCG, which also rewards grade 2. That version is the check in item 76.
78. **Test labels** are downloaded by `embedlab.p3_antique_test`, which refuses to run until all 24 runs are validated. Test is scored once.
79. **Exposure.** ANTIQUE comes from Yahoo! Answers. BGE's paper describes 200 million English pairs without listing their sources, so exposure is possible and unresolved. MiniLM discloses only MS MARCO.
80. **Gate of item 73: passed, narrowly (2027-01-01 11:45, before any training).** Standardised difference in log visible tokens: L2−L1 0.502 (limit 0.5), L1−positive −0.001, L2−L4 −0.002. L4−L3 is 0.508, L3−positive −0.003. Median visible tokens: positive, L1 and L3 46; L2 70; L4 71. No arm contains a known positive.
81. **Matching coverage on ANTIQUE.** 15,510 of 18,269 rows (84.9%) and 2,222 of 2,226 train queries are kept, giving 484 steps per run. The dropped rows have very short positives (median 10 tokens against 46 in the kept rows), because no BM25 top-50 document is within 20% of their length. The result therefore does not cover very short answers. L1 and L2 are the same document in 3.5% of rows, L3 and L4 in 13.2%.
82. **Frozen dev scores (dense nDCG@10):** BGE 0.352, MiniLM 0.218. The similarity and reranker balance of the arms is not computed yet; it needs the GPU and will be reported, but it is not part of the gate.
83. **Arm balance on ANTIQUE, apart from length.** L2−L1: frozen similarity within 0.01 standard deviations, reranker score +0.085. L4−L3: similarity +0.08 and +0.04, reranker +0.237, and L4 ranks higher in BM25. So L4−L3 is not a pure length comparison; it is secondary.
84. **Tie handling fixed in the evaluation code (2027-01-01 15:53, dev only, test still locked).** The scoring of MiniLM L2 seed 1 stopped at the self-check that compares our metrics with pytrec_eval. Two documents had the same hybrid score apart from float64 rounding; pytrec_eval stores single precision and breaks the tie by document id, and our code did not. Our code now does the same (`ranking.py`, `p2_eval.py`, one new test). The run was scored from its saved embeddings, without retraining. Dense scores and the equal-weight hybrid do not change in any of the 24 FiQA test runs. In a sample of Phase 2 runs, means at other fusion weights change by at most 0.0015. The published Phase 2 tables were not recomputed.
85. **The GPU is shared with another project from 15:46**, with one planned pause between the MiniLM and BGE blocks. This changes run time, not settings.
86. **Interruption (2027-01-01 18:16).** The Mac restarted after a hardware watchdog reset (macOS panic report; no cause given). Thirteen runs were finished and their files load correctly. BGE L2 seed 0 stopped early in training (last logged step 100 of 484) and is run again from the start with the same seed; no partial result is used. Nothing else is repeated and no setting changes.

## 2027-01-01 22:17, ANTIQUE test scored once

87. **Result of item 74: CONFIRMED.** L2−L1 on test is −0.0089 [−0.0121, −0.0056] for BGE and −0.0269 [−0.0330, −0.0214] for MiniLM; all seeds are negative in both. All 24 runs passed validation before the test labels were downloaded.
88. **Size.** MiniLM reaches −0.01, BGE does not. The checks of item 76 agree in sign, and all their intervals exclude zero. H3 stays GO. Length is not called the primary cause.
89. **Source effect at matched length (L3−L1) is clear only for BGE on ANTIQUE.** For MiniLM it is −0.013 [−0.030, +0.003] on test and positive on dev.

# Phase 4: difficulty against false-negative risk

## 2027-01-01 22:22, registered before any Phase 4 reranker scoring, matched row or training run

90. **Naming.** Items 71–89 call the ANTIQUE experiment "Phase 4". By instruction that name now belongs to this experiment, and ANTIQUE is the confirmation step of Phase 3. Earlier text is left as written.
91. **Question.** At matched visible length, does dense retrieval lose quality because negatives are difficult (H2), because they are likely to be unlabelled positives (H1), or both?
92. **What is known before this experiment.**
    - *Confirmed*: BM25 negatives lower dense nDCG@10 against random ones; longer random negatives do so on two datasets and two models (items 66 and 87).
    - *Exploratory*: reranker filtering recovers part of the loss, but it also removes the hardest and longest negatives. BM25 negatives at matched length hurt clearly except for MiniLM on ANTIQUE.
    - *Hypotheses, not yet tested apart from each other*: H1 and H2. No human has checked any negative.
93. **Difficulty** is the mean over both frozen encoders of (similarity − mean similarity to random documents) / (mean similarity to labelled positives − the same), on training rows. 0 is a random document, 1 an average labelled positive. Bands: easy −0.15 to 0.15, medium 0.30 to 0.50, hard 0.65 to 0.85, very hard 0.95 to 1.25. They come from training data and frozen scores only.
94. **Estimated risk** comes from `bge-reranker-v2-m3`. *Low*: logit at least 1 below the row's positive, and below 0. *Higher*: at or above the positive. This is a model's opinion, not a label. Labelled positives and exact copies of them are excluded from every arm.
95. **Arms, FiQA.** D1 easy/low, D2 medium/low, D3 hard/low, D4 very hard/low, D5 hard/higher. Every negative is within 20% of its positive's visible length (cut at 256 tokens). All arms use the same queries, positives, order, seeds, steps, batch, learning rate (1e-5) and loss. A row that cannot fill all five arms is dropped; nothing is substituted. D6, very hard/higher, is exploratory and runs only if time remains.
96. **Adjusted before registration, because too few rows could fill all arms.** An estimate from cached scores gave about 2,400 usable rows with 5 hard candidates each. So there are now up to 12 hard and 8 very hard candidates per row, scored in steps until the row is complete, and only rows whose positive has a reranker score between −6 and 1 are used. The result therefore covers positives in the middle of the reranker's range.
97. **Training length.** One pass over about 3,000 rows gives only about 90 steps, against 384 in Phase 3. The number of passes is the smallest that reaches 180 steps, equal for all arms. **This differs from the single pass of Phases 1 to 3.** With fewer than 300 steps, a missing effect counts as INCONCLUSIVE, never NO-GO.
98. **Gate before training.** At least 2,500 rows. Standardised difference in log visible length at most 0.1 between any two arms. Difficulty of D5 and D3 within 0.1. If the length or D5–D3 condition fails, the hypothesis that needs it is INCONCLUSIVE.
99. **H2 rule, dense nDCG@10 on test.** A pair among D1 to D4 is *clear* in a model if its interval, Bonferroni-corrected for six pairs, excludes zero, all three seeds agree in sign, and the difference is at least 0.01. **GO**: the same pair and sign in both models. **CONDITIONAL GO**: a clear pair in only one model, or no shared one. **NO-GO**: all corrected intervals within ±0.01 in both models, subject to item 97. **INCONCLUSIVE**: anything else. An optimal difficulty is claimed only if a middle arm is clearly better than both D1 and D4.
100. **H1 rule, dense nDCG@10 on test.** D5−D3 *supports* H1 in a model if its 95% interval is below zero and all three seeds are negative. **GO**: both models support it, at least one by 0.01 or more, and a second, independently trained cross-encoder agrees that D5 is riskier (share at or above the positive at least 0.20 higher than in D3). **CONDITIONAL GO**: support in one model, or support with disagreeing risk estimates or smaller effects. **NO-GO**: both intervals above −0.01, subject to item 97. **INCONCLUSIVE**: anything else.
101. **Three seeds are needed** for a model to count. One model alone can give at most CONDITIONAL GO.
102. **Order of runs.** BGE seed 0 for all arms, then BGE seeds 1 and 2, then MiniLM seed by seed. Dev is used for checks only. Test is scored once, after validation.
103. **FiQA test is not independent evidence.** It was examined in Phases 1 to 3.
104. **What this design cannot show.** Risk is estimated by one reranker that barely separates labelled positives from BM25 negatives on FiQA (AUC 0.56). A higher reranker score can also mean "harder for a stronger model". Within "low risk", estimated risk may still rise from D1 to D4; that imbalance will be reported. No result here is human-verified causal identification.
105. **Secondary.** Recall@10, recall@100, MRR@10, equal-weight hybrid, and the hybrid weight selected on dev by the Phase 2 rule. Also recall by length and similarity of the relevant document.
106. **Time limit.** Eight hours from 2027-01-01 22:18. The GPU is lent to another project until 23:45.
107. **Change before training (23:52, yield seen, no outcome seen).** In the first 500 scored rows, 33% could fill every arm. That would give about 2,500 of the 7,472 planned rows, too close to the minimum in item 98. All planned rows are now scored (limit 75 more minutes instead of 65 in total). If they give fewer than 2,700 complete rows, rows with a positive score from −7.5 to −6 or from 1 to 2 are added in random order until that number or the time limit is reached. The minimum itself, the arms and the rules do not change.

## 2027-01-02 01:03, matched rows built; changes made in code before the first run started, no outcome seen

108. **The gate of item 98 failed at first and passes after better pairing.** Choosing each row's closest D3–D5 pair left D5 slightly harder (standardised difference 0.22, limit 0.10) and more similar for BGE (0.53). The pairs are now chosen so that the group means also match on difficulty, each encoder's similarity, visible length and BM25 score. The differences are now 0.008 (difficulty), 0.013 and −0.007 (BGE and MiniLM similarity) and −0.001 (length). The limits did not change, and the choice uses no retrieval result.
109. **Stricter H2 rule.** A second cross-encoder puts 0.2% of D1, 2% of D2, 34% of D3, 45% of D4 and 63% of D5 at or above the positive. So D3 and D4 are "low risk" only according to the first reranker, and by the second one risk rises with difficulty. H2 is therefore GO only if, in addition to item 99, the shared clear pair is D2−D1, or D4−D5 is clear with the same sign in both models: D4 is harder than D5 but less risky according to both rerankers. Otherwise it is at most CONDITIONAL GO.
110. **Final data.** 2,629 rows and 1,775 of 5,498 train queries. The reserve of item 107 was used. Three passes, 246 steps per run, so a missing effect counts as INCONCLUSIVE (item 97). The second cross-encoder agrees that D5 is riskier than D3 (gap 0.29, needed 0.20). No labelled positive is in any arm. 15 runs per model; no run starts after 05:30.

## 2027-01-02 04:36, Phase 4 test scored once

111. **H2: CONDITIONAL GO.** In MiniLM, D4 is clearly below D1, D2 and D3 (−0.021, −0.017, −0.022; corrected intervals exclude zero, all seeds agree). BGE has no clear pair. D4−D5 is also clear in MiniLM only, so item 109 is not met either.
112. **H1: INCONCLUSIVE.** D5−D3 is −0.0015 [−0.0051, +0.0022] for BGE and −0.0023 [−0.0066, +0.0019] for MiniLM; one seed is positive in each. Both intervals lie above −0.01, but with 246 steps item 97 rules out NO-GO.
113. **H3 stays GO**, from ANTIQUE (items 87–88). Phase 4 does not change it.
114. **No optimal difficulty is claimed.** D3 is not clearly better than D1 in either model.
115. **D6 was not run.** Only 2,109 of the 2,629 rows have such a negative, so it would not share the rows of the other arms. The interaction of difficulty and risk remains untested.
116. **Found after scoring: the shared difficulty scale hides a difference between models.** On its own scale D4 is 0.89 for BGE and 1.17 for MiniLM. The missing effect in BGE may reflect easier negatives. The decisions above follow the registered scale and do not change.
117. **No deviation during training.** All 30 runs finished and passed validation before test was scored. After scoring, one contrast (D4−D3) was added to the figures, and `p4_posthoc.py` was added; neither enters a decision.
