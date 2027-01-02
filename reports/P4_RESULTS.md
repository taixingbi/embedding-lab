# Phase 4 results: negative difficulty against estimated false-negative risk

**At matched length, very hard negatives clearly lowered dense nDCG@10 for MiniLM (−0.02) but not for BGE. Raising the estimated false-negative risk at equal difficulty had no clear effect in either model.**

| Hypothesis | Decision | Reason |
|---|---|---|
| H1, false negatives | **INCONCLUSIVE** | No clear effect, but training was too short to count as evidence of none, and risk is only a model's estimate |
| H2, semantic difficulty | **CONDITIONAL GO** | Clear, larger than 0.01 and the same in all seeds, but in one model only |
| H3, length | **GO, unchanged** | Confirmed on ANTIQUE before this experiment ([P3_ANTIQUE_RESULTS.md](P3_ANTIQUE_RESULTS.md)) |

The rules were registered before training (`DECISION_LOG.md` items 90–110). All 30 runs passed validation, and test was scored once.
**FiQA test is not independent evidence**: it was already used in Phases 1 to 3. No person has checked a negative.

## Design

Five arms share the same 2,629 queries and positives. Each negative is within 20% of its positive's visible length. Three seeds, 246 steps, two models.

| Arm | Difficulty (0 random, 1 average positive) | Estimated risk |
|---|---|---|
| D1 | Easy, 0.01 | Low |
| D2 | Medium, 0.39 | Low |
| D3 | Hard, 0.76 | Low |
| D4 | Very hard, 1.01 | Low |
| D5 | Hard, 0.76 | Higher: the reranker scores it at or above the positive |

Balance and coverage: [P4_MATCHING_DIAGNOSTICS.md](P4_MATCHING_DIAGNOSTICS.md).

## Test scores

Means over three seeds, 648 queries.

| Model | Arm | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Equal hybrid nDCG@10 | Dev-selected hybrid nDCG@10 |
|---|---|---|---|---|---|---|---|
| BGE | Frozen | 0.403 | 0.463 | 0.696 | 0.488 | 0.367 | 0.412 |
| | D1 | 0.406 | 0.470 | 0.721 | 0.489 | 0.377 | 0.418 |
| | D2 | 0.405 | 0.470 | 0.720 | 0.487 | 0.376 | 0.414 |
| | D3 | 0.407 | 0.472 | 0.720 | 0.488 | 0.381 | 0.419 |
| | D4 | 0.405 | 0.472 | 0.724 | 0.483 | 0.386 | 0.421 |
| | D5 | 0.405 | 0.466 | 0.718 | 0.489 | 0.379 | 0.417 |
| MiniLM | Frozen | 0.230 | 0.289 | 0.494 | 0.280 | 0.293 | 0.292 |
| | D1 | 0.216 | 0.291 | 0.534 | 0.265 | 0.302 | 0.303 |
| | D2 | 0.213 | 0.284 | 0.537 | 0.259 | 0.300 | 0.303 |
| | D3 | 0.217 | 0.291 | 0.526 | 0.263 | 0.306 | 0.306 |
| | **D4** | **0.195** | 0.265 | 0.515 | 0.242 | 0.297 | 0.294 |
| | D5 | 0.215 | 0.291 | 0.530 | 0.259 | 0.305 | 0.305 |

**No arm clearly beats the frozen model on dense nDCG@10.** For MiniLM every arm is clearly below it (−0.013 to −0.035). For BGE all are within 0.004 of it.

## Difficulty (H2), dense nDCG@10

Intervals are corrected for six comparisons. Bold means clear by the registered rule.

| Comparison | BGE | MiniLM |
|---|---|---|
| D2 − D1, medium − easy | −0.002 [−0.006, +0.003] | −0.004 [−0.008, +0.001] |
| D3 − D1, hard − easy | +0.000 [−0.004, +0.004] | +0.001 [−0.005, +0.008] |
| D4 − D1, very hard − easy | −0.001 [−0.008, +0.006] | **−0.021** [−0.032, −0.011] |
| D3 − D2, hard − medium | +0.002 [−0.003, +0.007] | +0.005 [−0.001, +0.011] |
| D4 − D2, very hard − medium | +0.000 [−0.007, +0.007] | **−0.017** [−0.028, −0.007] |
| D4 − D3, very hard − hard | −0.002 [−0.007, +0.004] | **−0.022** [−0.033, −0.012] |

- **The MiniLM loss appears only at the hardest level.** From easy to hard there is no clear change.
- **Estimated risk is an unlikely explanation for it.** D4 also scores below D5 (−0.020 [−0.028, −0.012], 95% interval), although two rerankers rate D5 as riskier. Both rerankers could still be wrong about D4.
- **No optimal difficulty is claimed.** D3 has the highest mean in both models, but it is not clearly better than D1.
- **BGE was not tested at the same difficulty.** On each model's own scale, D4 is 1.17 for MiniLM and 0.89 for BGE. This was noticed after scoring; see [P4_MECHANISM_ANALYSIS.md](P4_MECHANISM_ANALYSIS.md).

## Estimated risk (H1), dense nDCG@10

| | BGE | MiniLM |
|---|---|---|
| D5 − D3, 95% interval | −0.001 [−0.005, +0.002] | −0.002 [−0.007, +0.002] |
| By seed | −0.001, +0.001, −0.005 | −0.002, +0.000, −0.005 |
| Supports H1 | No | No |

- **Any loss here is probably below 0.01**: both intervals stay above that. With 300 or more steps the registered rule would have given NO-GO. With 246 it gives INCONCLUSIVE.
- **One secondary sign points towards H1.** BGE's recall@10 is lower in D5 on test (−0.006 [−0.011, −0.001]) and on dev (−0.009 [−0.017, −0.003]). It was not the registered measure, was not corrected for multiple comparisons, and does not appear in MiniLM.
- **Interaction not tested.** That needs very hard, higher-risk negatives (D6). Only 2,109 of the 2,629 rows have one, so D6 was not trained.

## Hybrid search (secondary, uncorrected 95% intervals)

| nDCG@10 | BGE, equal weights | MiniLM, equal weights | BGE, dev-selected | MiniLM, dev-selected |
|---|---|---|---|---|
| D4 − D1 | **+0.009** [+0.005, +0.013] | −0.005 [−0.011, +0.001] | +0.003 [−0.002, +0.009] | **−0.009** [−0.016, −0.003] |
| D4 − D3 | **+0.005** [+0.002, +0.009] | **−0.008** [−0.015, −0.002] | +0.002 [−0.003, +0.007] | **−0.012** [−0.019, −0.006] |
| D5 − D3 | −0.001 [−0.004, +0.002] | −0.000 [−0.004, +0.003] | −0.002 [−0.006, +0.001] | −0.000 [−0.004, +0.003] |

Bold means the interval excludes zero. **For BGE, harder negatives slightly help the equal-weight hybrid**, in all seeds and on dev too. The gain over easy negatives is under 0.01 and is not clear with the dev-selected weight.

![Effects for BGE](figures/p4_effects_bge_fiqa_test.png)

![Effects for MiniLM](figures/p4_effects_minilm_fiqa_test.png)

## Uncertainty and limits

1. **Seeds.** Resampling seeds as well as queries gives the same picture: MiniLM D4 − D3 is −0.022 [−0.031, −0.014]. Three seeds are few.
2. **One dataset, two small models.** Dev agrees with test on the MiniLM effect (D4 − D3: −0.015).
3. **Selected rows.** Only 19% of training rows could fill every arm. Their positives score lower with the reranker than usual.
4. **Short training.** 246 steps in three passes, against 384 in one pass in Phase 3. Scores are not comparable between phases.
5. **Remaining confounds.** D3 and D4 differ in shared query words (56% and 40%). A second reranker flags more of D4 than of D3 (45% and 34%).
6. **Not human-verified causal identification.** "Risk" is a reranker's opinion.

## Runs and hardware

| | |
|---|---|
| Runs | 30 of 30 finished, 0 failures, 0 validation problems |
| Training time per run | BGE 6.1 minutes, MiniLM 3.0 |
| Whole queue, including encoding and dev scoring | 01:02 to 04:33 |
| Peak GPU memory | 16.3 GB (BGE), 9.9 GB (MiniLM) |
| Memory pressure, swap | Normal throughout; at most 171 MB and not growing |

## Reproduce

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m embedlab.p4_match pool
.venv/bin/python -m embedlab.p4_match score fiqa 75       # time limit in minutes; a slower machine scores fewer rows
for s in build second diagnose; do .venv/bin/python -m embedlab.p4_match $s; done
bash experiments/p4_queue.sh experiments/p4/jobs.txt      # 30 runs, about 3.5 hours; finished runs are skipped
.venv/bin/python -m embedlab.p4_validate fiqa             # must report 0 problems
.venv/bin/python -m embedlab.p4_eval final fiqa           # about 3 minutes, CPU
.venv/bin/python -m embedlab.p4_posthoc fiqa              # checks added after scoring
.venv/bin/python -m embedlab.p4_plots final fiqa
```

Machine-readable, in `experiments/p4/`: `results_fiqa_final.json`, `posthoc_fiqa.json`, `validation_fiqa.json`, `per_query_*_fiqa.npz`, `dev/`. Training logs: `experiments/training/p4_*.json`.
