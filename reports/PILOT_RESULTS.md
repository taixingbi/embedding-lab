# Pilot results: finance embedding adaptation

> **Later correction (Phase 2):** the "lexical avoidance" reading below is confounded with document length and should not be relied on. See [P2_MECHANISM_ANALYSIS.md](P2_MECHANISM_ANALYSIS.md). The numbers are unchanged.

2026-12-30. FiQA, `BAAI/bge-small-en-v1.5`, Mac mini M4 32 GB. **Decision: CONDITIONAL GO.**

## Conclusion

1. **Fine-tuning with random negatives helps a little.** Dense nDCG@10 on test rises from 0.403 to 0.411 (+0.009, 95% CI 0.000 to 0.017).
2. **BM25 hard negatives damage the dense retriever.** It falls to 0.351 (−0.052, CI −0.067 to −0.038). LoRA behaves the same way.
3. **Under the fixed equal-weight RRF, BM25 negatives look best**: hybrid 0.397 against 0.376 for random negatives and 0.367 frozen.
4. **That advantage comes from the fusion setting.** With one fusion weight per arm chosen on dev, random negatives give 0.422, the frozen model 0.412
   and BM25 negatives 0.407. No BM25-negative system beats a random-negative system once fusion is tuned.
5. The best gain available over a well-fused frozen model is about one point (+0.010, CI 0.001 to 0.019).

The study does not support "hard negatives improve finance retrieval". What may be worth pursuing is the interaction
between negative choice and fusion weight, which can reverse the ranking of training methods.

## Main table (FiQA test, 648 queries; trained arms are means of 3 seeds)

| ID | System | nDCG@10 | MRR@10 | R@5 | R@10 | R@100 |
|---|---|---|---|---|---|---|
| B0 | BM25 | 0.2385 | 0.2990 | 0.2349 | 0.3000 | 0.5382 |
| B1 | Frozen dense | 0.4027 | 0.4875 | 0.3821 | 0.4634 | 0.6955 |
| B2 | Frozen hybrid | 0.3674 | 0.4382 | 0.3608 | 0.4464 | 0.6964 |
| E1 | Full, random: dense | **0.4113** | 0.4931 | 0.4005 | 0.4740 | 0.7245 |
| E1 | Full, random: hybrid | 0.3764 | 0.4453 | 0.3750 | 0.4603 | 0.7133 |
| E2 | Full, BM25: dense | 0.3508 | 0.4300 | 0.3420 | 0.4097 | 0.6797 |
| E2 | Full, BM25: hybrid | 0.3970 | 0.4679 | 0.3906 | 0.4774 | 0.7202 |
| E3 | LoRA, random: dense | 0.4108 | 0.4912 | 0.3981 | 0.4749 | 0.7268 |
| E3 | LoRA, random: hybrid | 0.3808 | 0.4475 | 0.3760 | 0.4668 | 0.7161 |
| E4 | LoRA, BM25: dense | 0.3446 | 0.4176 | 0.3287 | 0.4125 | 0.6766 |
| E4 | LoRA, BM25: hybrid | 0.3999 | 0.4712 | 0.3920 | 0.4776 | 0.7220 |
| E2f* | Full, filtered BM25: dense | 0.3871 | 0.4640 | 0.3770 | 0.4498 | 0.7125 |
| E2f* | Full, filtered BM25: hybrid | 0.3916 | 0.4625 | 0.3902 | 0.4743 | 0.7176 |

Hybrid means the fixed RRF (k=60, equal weights). *Exploratory arm, added after the 1,000-query pilot.
Seeds agree closely: the largest nDCG@10 range within any arm is 0.005.

**Validation.** Frozen dense reproduces the model card's figure (0.4034), and BM25 is close to a published Anserini figure (0.2361).
An independent metric implementation matched pytrec_eval to 1e-6 on every scored run.

## Paired comparisons (nDCG@10 difference, 95% CI over queries)

| Question | Comparison | Dense | Fixed-RRF hybrid |
|---|---|---|---|
| RQ1–2 | E1 − frozen | +0.009 [0.000, 0.017] | +0.009 [0.002, 0.016] |
| | E2 − frozen | **−0.052** [−0.067, −0.038] | **+0.030** [0.019, 0.040] |
| | E3 − frozen | +0.008 [−0.001, 0.018] | +0.013 [0.006, 0.021] |
| | E4 − frozen | **−0.058** [−0.074, −0.043] | **+0.033** [0.021, 0.044] |
| RQ3 | E2 − E1 (full) | **−0.061** [−0.073, −0.048] | **+0.021** [0.012, 0.030] |
| | E4 − E3 (LoRA) | **−0.066** [−0.079, −0.054] | **+0.019** [0.010, 0.029] |
| RQ4 | E1 − E3 (random) | +0.001 [−0.004, 0.005] | −0.004 [−0.008, −0.001] |
| | E2 − E4 (BM25) | +0.006 [0.001, 0.012] | −0.003 [−0.008, 0.002] |

The intervals resample queries after averaging seeds, so they do not include training variance. They are not corrected for multiple comparisons,
which matters for effects near zero such as E1's dense gain.

**Does the gain survive fusion (RQ2)?** For random negatives, yes: the hybrid gain equals the dense gain. But fixed RRF costs these models more than
training adds: E1's hybrid is 0.035 below E1 dense. The best fixed-protocol system is dense retrieval alone.

## Fusion-weight sensitivity (exploratory)

Weighted RRF; the dense weight was chosen on dev for each arm.

| Arm | Dense weight | Test nDCG@10 | vs frozen, also tuned |
|---|---|---|---|
| Frozen | 0.8 | 0.4121 | – |
| E1 full, random | 0.9 | 0.4222 | +0.010 [0.001, 0.019] |
| E3 LoRA, random | 0.9 | **0.4224** | +0.010 [0.000, 0.021] |
| E2f full, filtered BM25 | 0.8 | 0.4172 | +0.005 [−0.005, 0.016] |
| E2 full, BM25 | 0.6 | 0.4069 | −0.005 [−0.016, 0.006] |
| E4 LoRA, BM25 | 0.7 | 0.3996 | −0.013 [−0.026, 0.001] |

E2 − E1 changes from +0.021 with equal weights to **−0.015** [−0.024, −0.006] with tuned weights. E4 − E3 changes from +0.019 to **−0.023** [−0.032, −0.014].

## What BM25 negatives teach (RQ5)

They teach the model to avoid documents BM25 retrieves, relevant or not (dev, three-seed means):

| | Frozen | E1 | E2 | E2f |
|---|---|---|---|---|
| Dense top 10 also in BM25's top 50 | 37.5% | 35.6% | **20.4%** | 27.5% |
| Relevant docs BM25 finds: share in dense top 10 | 74.4% | 74.6% | **61.5%** | 69.5% |
| Relevant docs BM25 misses: share in dense top 10 | 21.0% | 24.4% | 24.4% | 25.4% |
| Prefers the relevant doc over a BM25 negative | 80.5% | 83.7% | **87.6%** | 86.2% |

E2 becomes better at the task it was trained on (last row) while overall ranking gets worse. It finds no more of what BM25 misses than E1 does.
This is lexical avoidance, not lexical copying, and not improved semantic discrimination. It suits an equal-weight fusion because BM25 restores
the documents the dense model gave up. That last step is our interpretation; the numbers above are measured.

**Are false negatives the cause? Partly.** A cross-encoder scored 43% of BM25 negatives at least as high as the labelled positive (1.6% for random).
Filtering them recovered 60% of the dense loss relative to E1 (+0.036 of 0.061), but E2f stays below E1 (−0.024, CI −0.032 to −0.016).
15% of E2f's negatives had to fall back to random documents, so some of the recovery may come from that.

## Healthcare: cross-domain transfer only (RQ6)

NFCorpus test, 323 queries, no healthcare training. **This is transfer of the finance model, not evidence that the method generalises.**

| | Frozen | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| Dense | 0.3428 | 0.3456 | 0.3342 | 0.3432 | 0.3338 |
| vs frozen | – | +0.003 [−0.002, 0.008] | −0.009 [−0.016, −0.002] | +0.000 [−0.006, 0.007] | −0.009 [−0.017, −0.001] |
| Fixed-RRF hybrid | 0.3617 | 0.3626 | 0.3635 | 0.3630 | 0.3645 |

Random-negative training caused no detectable forgetting. BM25-negative training caused a small loss. LoRA was not measurably safer than full fine-tuning.
No hybrid changed detectably.

## Training cost (441 steps, batch 32, one epoch, 14,131 pairs)

| Arm | Trainable parameters | Seconds per run | Pairs/s | Peak MPS driver memory | Checkpoint |
|---|---|---|---|---|---|
| E1 | 33.2 M | 578–586 | 24 | 15.4 GB | 133 MB |
| E2 | 33.2 M | 686–687 | 21 | 15.3 GB | 133 MB |
| E3 | 1.33 M | 623–650 | 22 | 15.9 GB | 5.3 MB |
| E4 | 1.33 M | 737–739 | 19 | 15.3 GB | 5.3 MB |

- LoRA saved storage only, not time or memory.
- MPS was used throughout. CPU fallback was disabled, so an unsupported operation would have raised an error; none did.
- Swap in use was 6.3 GB before the pilot and peaked at about 9.7 GB during it. Other applications were open.
- torch 2.16.0, transformers 5.27.1, peft 0.22.0, Python 3.11.

## Limitations

1. **The base model may have seen the training data.** All 5,500 FiQA train queries are in BGE's published training collection. This may explain the small
   gains. Our exposure probe could not settle it (see the dataset audit).
2. **Learning rates sit at the grid edge.** Every arm chose the lower of two values. A lower rate might reduce E2's loss.
3. **One dataset, one 33M-parameter model, one epoch, one explicit negative per query.** FiQA's labels are sparse.
4. **Test documents are in the mining corpus**, and BM25 negatives include many of them. See the failure analysis.
5. The fusion-weight and E2f analyses are exploratory.

## Decision: CONDITIONAL GO

- **NO-GO** on the claim that conventional fine-tuning or BM25 hard negatives substantially improve this retriever. The gain is about one point and the methods are not new.
- **Conditional go** on one narrower question: do negative-sampling conclusions reverse with the fusion setting, across domains and base models?
  The effect here is large and consistent over seeds and both training methods, but it rests on one dataset. Conditions are in `NEXT_PHASE.md`.
