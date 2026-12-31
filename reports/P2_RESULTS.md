# Phase 2 results

Overnight run of 2026-12-30/31 on a Mac mini (32 GB, MPS). FiQA and NFCorpus, two small encoders, one training recipe.

| Question | Decision | Basis |
|---|---|---|
| RQ1: does fusion reverse the ranking of negative types? | **NO-GO** | The reversal appears only in the pilot cell (BGE on FiQA). None of three new cells shows it |
| RQ2: do false negatives explain the damage from BM25 negatives? | **CONDITIONAL GO** | Filtering helps in all four cells and beats its score-blind control on FiQA/MiniLM (not on NFCorpus/MiniLM), but it never clearly beats random negatives, and a post hoc check points to document length as a larger cause |
| RQ3: does it replicate across datasets and models? | **GO, with a caveat** | BM25 negatives hurt and filtering helps dense retrieval in all four cells. On NFCorpus the filter's judge is unreliable, so its gain there is not evidence about false negatives |

The rules were fixed before training (`DECISION_LOG.md`, item 33) and are applied by `src/embedlab/p2_report.py`. "Clear" means a 95% paired query interval excludes zero.

**The most useful finding was not planned.** On FiQA, BM25 negatives are about twice as long as relevant documents, and training on them makes the model push *long* relevant documents down, whether or not
BM25 finds them. This was found after test was scored and no arm controls for length, so it is a hypothesis for the next phase. Details: [P2_MECHANISM_ANALYSIS.md](P2_MECHANISM_ANALYSIS.md).

## Setup

| Arm | Explicit negative |
|---|---|
| Frozen | No training |
| E1 random | Random document |
| E2 BM25 | A top BM25 hit that is not a labelled positive |
| E3 filtered | First of up to six BM25 hits that a reranker scores below the labelled positive, otherwise the random negative |
| E2m control | The filter's list shifts and random fallbacks, dealt to other rows without using scores |
| E3d control | A negative as close to the query as E3's in the frozen encoder, accepted by the reranker, but outside BM25's top 1,000 |

- **Models:** BGE = `BAAI/bge-small-en-v1.5`; MiniLM = `sentence-transformers/msmarco-MiniLM-L6-cos-v5`.
- **Training:** full fine-tuning, 14,131 pairs, 441 steps, InfoNCE with in-batch negatives. Identical across arms except for the explicit negative and the learning rate, which is selected on dev for E1 and E2. E3 and the controls use E2's rate.
- **Test queries:** FiQA 648, NFCorpus 323. NFCorpus models were trained on NFCorpus's own train split; nothing here is zero-shot transfer from finance.

## Scores

Test nDCG@10, mean over seeds. BM25 alone scores 0.2385 on FiQA and 0.3177 on NFCorpus.

| Dataset, model | Negatives | Seeds | Dense | Equal-weight hybrid | Tuned hybrid | Dev-chosen dense weight |
|---|---|---|---|---|---|---|
| FiQA, BGE, selected rates | Frozen | – | 0.4027 | 0.3674 | 0.4121 | 0.8 |
| FiQA, BGE, selected rates | Random | 3 | 0.4113 | 0.3764 | 0.4222 | 0.9 |
| FiQA, BGE, selected rates | BM25 | 1 | 0.3563 | 0.3900 | 0.4022 | 0.7 |
| FiQA, BGE, all at 1e-5 | Frozen | – | 0.4027 | 0.3674 | 0.4121 | 0.8 |
| FiQA, BGE, all at 1e-5 | Random | 3 | 0.4113 | 0.3764 | 0.4222 | 0.9 |
| FiQA, BGE, all at 1e-5 | BM25 | 3 | 0.3508 | 0.3970 | 0.4069 | 0.6 |
| FiQA, BGE, all at 1e-5 | Filtered BM25 | 3 | 0.3871 | 0.3916 | 0.4174 | 0.8 |
| FiQA, MiniLM | Frozen | – | 0.2304 | 0.2925 | 0.2921 | 0.4 |
| FiQA, MiniLM | Random | 3 | 0.2501 | 0.3152 | 0.3152 | 0.5 |
| FiQA, MiniLM | BM25 | 3 | 0.1467 | 0.2817 | 0.2898 | 0.4 |
| FiQA, MiniLM | Filtered BM25 | 3 | 0.1768 | 0.2949 | 0.2998 | 0.4 |
| FiQA, MiniLM | E2m control | 3 | 0.1592 | 0.2878 | 0.2962 | 0.4 |
| FiQA, MiniLM | E3d control | 3 | 0.2375 | 0.3079 | 0.3061 | 0.4 |
| NFCorpus, BGE | Frozen | – | 0.3428 | 0.3617 | 0.3568 | 0.8 |
| NFCorpus, BGE | Random | 3 | 0.3608 | 0.3725 | 0.3698 | 0.8 |
| NFCorpus, BGE | BM25 | 3 | 0.3447 | 0.3669 | 0.3628 | 0.6 |
| NFCorpus, BGE | Filtered BM25 | 3 | 0.3543 | 0.3687 | 0.3631 | 0.9 |
| NFCorpus, MiniLM | Frozen | – | 0.2549 | 0.3272 | 0.3320 | 0.3 |
| NFCorpus, MiniLM | Random | 3 | 0.2672 | 0.3349 | 0.3360 | 0.3 |
| NFCorpus, MiniLM | BM25 | 3 | 0.2494 | 0.3285 | 0.3341 | 0.3 |
| NFCorpus, MiniLM | Filtered BM25 | 3 | 0.2667 | 0.3338 | 0.3372 | 0.3 |
| NFCorpus, MiniLM | E2m control | 1 | 0.2632 | 0.3333 | 0.3368 | 0.3 |

*FiQA/BGE is shown twice because its E3 runs come from the pilot, at 1e-5. Compare arms only within a block.*

![Differences between arms with 95% intervals](figures/p2_effects.png)

## Differences in dense retrieval

| Dataset, model | BM25 − random | Filtered − BM25 | Filtered − random | Share of loss recovered |
|---|---|---|---|---|
| FiQA, BGE (matched 1e-5) | −0.060 [−0.073, −0.048] | +0.036 [+0.028, +0.045] | −0.024 [−0.032, −0.016] | 60% |
| FiQA, MiniLM | −0.103 [−0.120, −0.088] | +0.030 [+0.024, +0.036] | −0.073 [−0.087, −0.061] | 29% |
| NFCorpus, BGE | −0.016 [−0.025, −0.008] | +0.010 [+0.005, +0.015] | −0.007 [−0.013, +0.001] | 60% |
| NFCorpus, MiniLM | −0.018 [−0.026, −0.009] | +0.017 [+0.011, +0.024] | −0.001 [−0.005, +0.004] | 97% |

- **All 12 seed-level differences agree in sign** for BM25 − random, and all 12 for filtered − BM25. Resampling seeds as well as queries does not change any of these conclusions. Seeds share the same test queries, so they are not extra datasets.
- **The two learning rates differ in some rows.** At matched rates, BM25 negatives are still clearly worse in dense retrieval in all four cells, at all three rates.
- **NFCorpus recovery is mostly substitution:** 54% of its filtered negatives *are* the random negatives.

Hybrid differences and weight curves are in [P2_FUSION_SENSITIVITY.md](P2_FUSION_SENSITIVITY.md). Mechanism evidence is in [P2_MECHANISM_ANALYSIS.md](P2_MECHANISM_ANALYSIS.md).

## Is fine-tuning worth it?

| Dataset, model | Random negatives − frozen, dense | Same, tuned hybrid |
|---|---|---|
| FiQA, BGE | +0.009 [+0.000, +0.017] | +0.010 [+0.001, +0.019] |
| FiQA, MiniLM | +0.020 [+0.005, +0.034] | +0.023 [+0.013, +0.034] |
| NFCorpus, BGE | +0.018 [+0.004, +0.032] | +0.013 [−0.001, +0.027] |
| NFCorpus, MiniLM | +0.012 [−0.004, +0.028] | +0.004 [−0.003, +0.012] |

Random negatives never hurt, and the gains are modest. **BM25 negatives made dense retrieval clearly worse than no training at all in both FiQA cells.** They did not differ clearly from no training on NFCorpus.

## Completed, reused and missing runs

48 runs were trained in this phase and 11 were reused from the pilot (BGE/FiQA: E1 and E2 at 1e-5 and 3e-5, E3 at 1e-5).

| Work | Status |
|---|---|
| Learning-rate grid for E1 and E2: 3 rates, all four cells, seed 0 | Complete |
| E1, 3 seeds | Complete in all four cells |
| E2, 3 seeds | Complete, except BGE/FiQA at its selected 3e-6 (1 seed). Three seeds exist there at 1e-5 |
| E3, 3 seeds | Complete in all four cells. BGE/FiQA is at 1e-5, not at E2's selected 3e-6 |
| E2m control | MiniLM/FiQA 3 seeds, MiniLM/NFCorpus 1 seed. Not run for BGE |
| E3d control | MiniLM/FiQA 3 seeds only |
| Human annotation | Not started |

Commands for the planned runs that did not fit:

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m embedlab.p2 minilm nfcorpus E2m 3e-5 1
.venv/bin/python -m embedlab.p2 minilm nfcorpus E2m 3e-5 2
.venv/bin/python -m embedlab.p2 bge fiqa E2 3e-6 1
.venv/bin/python -m embedlab.p2 bge fiqa E2 3e-6 2
.venv/bin/python -m embedlab.p2_eval final 7 && .venv/bin/python -m embedlab.p2_report test
```

They need about 45 minutes in total. They cannot change RQ1 or raise RQ2 above CONDITIONAL. RQ3 would change only if the large FiQA/BGE dense loss disappeared with more seeds.

## Hardware

| | BGE, FiQA | BGE, NFCorpus | MiniLM, FiQA | MiniLM, NFCorpus |
|---|---|---|---|---|
| New runs | 2 | 13 | 19 | 14 |
| Minutes per run, training only | 10.6 | 12.5 | 5.6 | 6.5 |
| Pairs per second | 22.4 | 18.9 | 42.4 | 36.0 |
| Peak MPS memory (driver) | 15.3 GB | 14.2 GB | 9.8 GB | 7.6 GB |

- **Time:** first job 22:51, last training run finished 06:05; about 7.5 hours including reports. Training itself took 6.4 hours.
- **GPU:** 98% mean utilisation over 876 samples at 30-second intervals, 99% median.
- **Memory:** pressure was normal in 857 samples and at warning level in 19. Free memory never fell below 22%.
- **Swap:** 9.2 GB was already in use at the start; it grew by 1.0 GB.
- **CPU fallback:** disabled (`PYTORCH_ENABLE_MPS_FALLBACK=0`), so an unsupported operation would have stopped the run. None did. Reranker scoring ran on the CPU by choice.

## Limitations

- **Four cells, two datasets, two small encoders (23M and 33M parameters), one loss and temperature, one BM25 negative per row.** The size of the BM25 penalty depends on this recipe.
- **BGE has probably seen FiQA.** BGE's published training collection contains FiQA's train queries. MiniLM discloses no such exposure, though disclosure may be incomplete.
- **Many intervals, no multiple-comparison correction.** The registered decisions rest on a few of them; treat the rest as descriptive.
- **Dev data does double duty:** learning rate and fusion weight are both chosen on it.
- **Schedule changes** during the night (order, start limit, matched-rate comparison for FiQA/BGE) are listed in `DECISION_LOG.md`, items 36–47. None used test scores except item 46, the exploratory length check.
- **No arm controls document length**, which may drive much of the FiQA effect.
- **No human labels.** Every statement about false negatives relies on one reranker.

## Reproduce

```bash
export HF_HUB_OFFLINE=1                                   # once both encoders and the reranker are cached
.venv/bin/python -m embedlab.p2_mine                      # NFCorpus training pairs
experiments/p2_queue.sh experiments/p2/jobs.txt           # every job in order: data preparation, then training
.venv/bin/python -m embedlab.p2_negatives audit fiqa      # and nfcorpus
.venv/bin/python -m embedlab.p2_eval final 7              # test scoring, about 1.5 minutes
.venv/bin/python -m embedlab.p2_report test && .venv/bin/python -m embedlab.p2_plots
.venv/bin/python -m embedlab.p2_length minilm fiqa        # exploratory length check; any model and dataset
```

All metrics (MRR@10, Recall@5/10/100), contrasts and curves: `experiments/p2/tables_test.md` and `results_test.json`. Per-query scores: `experiments/p2/per_query_*.npz`.
