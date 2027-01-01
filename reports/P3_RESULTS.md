# Phase 3 results: negative source against document length (FiQA)

**Negatives longer than the positives lower dense nDCG@10 in both models, so the length hypothesis (H3) passes its registered rule: GO to independent confirmation.**
This is not yet a confirmed finding, because H3 was formed on this same dataset. Length is also not the only cause: BM25 negatives still hurt when lengths match.

All 24 runs are complete and validated. Test was scored once, after the last run.

## Design

| Arm | Negative | Length of the negative |
|---|---|---|
| L1 | Random | Same as the positive |
| L2 | Random | Same as the BM25 negative |
| L3 | BM25 | Same as the positive |
| L4 | BM25, original | Its own, usually longer than the positive |

Two models (BGE-small, MiniLM), three seeds, 12,305 training rows, 384 steps, learning rate 1e-5 for every run. Matching and balance: [P3_MATCHING_DIAGNOSTICS.md](P3_MATCHING_DIAGNOSTICS.md).

## Test scores

Means over three seeds, 648 queries. "Equal hybrid" is BM25 and dense with equal weights.

| Model | Arm | nDCG@10 | By seed | Recall@10 | Recall@100 | MRR@10 | Equal hybrid nDCG@10 |
|---|---|---|---|---|---|---|---|
| BGE | Frozen | 0.403 | | 0.463 | 0.696 | 0.488 | 0.367 |
| | L1 | **0.408** | 0.408, 0.407, 0.410 | 0.473 | 0.722 | 0.488 | 0.376 |
| | L2 | 0.399 | 0.400, 0.397, 0.399 | 0.465 | 0.717 | 0.475 | 0.384 |
| | L3 | 0.392 | 0.392, 0.392, 0.392 | 0.452 | 0.716 | 0.472 | 0.394 |
| | L4 | 0.359 | 0.359, 0.358, 0.360 | 0.419 | 0.690 | 0.437 | **0.397** |
| MiniLM | Frozen | **0.230** | | 0.289 | 0.494 | 0.280 | 0.293 |
| | L1 | 0.224 | 0.223, 0.223, 0.227 | 0.296 | 0.546 | 0.274 | **0.308** |
| | L2 | 0.202 | 0.205, 0.200, 0.200 | 0.264 | 0.522 | 0.252 | 0.300 |
| | L3 | 0.213 | 0.214, 0.213, 0.211 | 0.279 | 0.518 | 0.265 | 0.308 |
| | L4 | 0.166 | 0.163, 0.167, 0.168 | 0.215 | 0.454 | 0.220 | 0.287 |

**No arm clearly beats the frozen model on dense nDCG@10.** L1 is +0.006 [−0.003, +0.014] for BGE and −0.006 [−0.019, +0.007] for MiniLM. L3 and L4 are clearly worse in both, and so is L2 for MiniLM. The experiment explains damage; it does not show a training gain.

## Effects on dense nDCG@10

Differences with 95% intervals over queries. Bold means the interval excludes zero. Intervals are not corrected for multiple comparisons.

| Comparison | BGE, test | BGE, dev | MiniLM, test | MiniLM, dev |
|---|---|---|---|---|
| L2 − L1: length, random negatives | **−0.009** [−0.014, −0.005] | **−0.011** | **−0.022** [−0.028, −0.017] | **−0.017** |
| L4 − L3: length, BM25 negatives | **−0.033** [−0.041, −0.025] | **−0.036** | **−0.047** [−0.057, −0.037] | **−0.047** |
| **Length effect** (mean of these) | **−0.021** [−0.027, −0.016] | **−0.024** | **−0.035** [−0.042, −0.028] | **−0.032** |
| L3 − L1: source, positive's length | **−0.016** [−0.024, −0.008] | **−0.014** | **−0.011** [−0.019, −0.004] | +0.001 |
| L4 − L2: source, BM25's length | **−0.040** [−0.050, −0.030] | **−0.039** | **−0.036** [−0.045, −0.027] | **−0.028** |
| **Source effect** (mean of these) | **−0.028** [−0.036, −0.020] | **−0.026** | **−0.024** [−0.031, −0.017] | **−0.014** |
| **Interaction** | **−0.024** [−0.031, −0.016] | **−0.025** | **−0.024** [−0.033, −0.016] | **−0.030** |

![Effects for BGE on test](figures/p3_effects_bge_fiqa_test.png)

![Effects for MiniLM on test](figures/p3_effects_minilm_fiqa_test.png)

- **Both factors hurt, and they amplify each other.** Extra length costs more when the negatives come from BM25.
- **Seeds agree.** All seven effects have the same sign in all three seeds of both models. Intervals that also resample seeds still exclude zero.
- **Recall@10 and MRR@10 tell the same story.** The length effect is −0.021 and −0.024 for BGE, and −0.048 and −0.033 for MiniLM. Recall@100 also falls (−0.016 and −0.044).

## Decision on H3

| Registered requirement (`DECISION_LOG.md` items 57–58) | BGE | MiniLM |
|---|---|---|
| Length contrast at least 0.5 in both pairs | 0.56, 0.54 | same data |
| L2 − L1 clearly negative on test | Yes | Yes |
| L4 − L3 clearly negative on test | Yes | Yes |
| Length effect at most −0.01, negative in every seed | −0.021 | −0.035 |
| Length effect clearly negative on dev | Yes | Yes |
| **Supports H3** | **Yes** | **Yes** |

**H3: GO.** The code applied the rule as registered.

**Read the size with care.** L2 − L1 is the clean test of length, and for BGE it is −0.009, just under the 0.01 we had called meaningful. The average passes because of L4 − L3, which is partly confounded (below). For MiniLM the clean comparison alone is −0.022.

## For and against length as the explanation

| For | Against, or limiting |
|---|---|
| Random negatives alone show it, with similarity and reranker scores balanced | The clean effect is small for BGE |
| Both models, all seeds, dev and test | One dataset, and the one H3 came from |
| Losses fall on long relevant documents ([P3_LENGTH_MECHANISM.md](P3_LENGTH_MECHANISM.md)) | BM25 negatives hurt at matched length too |
| | Under equal-weight fusion it disappears or reverses for BGE |

**How much of the damage is length?** The L1-to-L4 drop is −0.049 for BGE and −0.058 for MiniLM. Length accounts for 19% and 38% of it if changed first (through L2), and 67% and 80% if changed last (through L3). The factors interact, so no single share is correct, and length should not be called the primary cause.

## H1 and H2

| Hypothesis | Evidence | Decision |
|---|---|---|
| H1, false negatives | BM25 negatives hurt at matched length (test, both models). A reranker suspects 35–43% of them, against 1–2% of random ones | **CONDITIONAL GO** |
| H2, semantic difficulty | The same comparison. BM25 negatives are also far more similar to the query | **CONDITIONAL GO** |

**This experiment cannot tell H1 from H2.** The two go together in BM25 negatives, no human has checked the labels, and lexical overlap differs as well. On dev the matched-length effect is absent for MiniLM (+0.001), so this evidence is less consistent than that for length.

## Equal-weight hybrid (secondary)

| Effect, test nDCG@10 | BGE | MiniLM |
|---|---|---|
| Length | **+0.006** [+0.002, +0.010] | **−0.015** [−0.020, −0.010] |
| Source | **+0.015** [+0.009, +0.021] | **−0.007** [−0.013, −0.001] |

The models disagree: for BGE, the negatives that hurt dense retrieval help the hybrid slightly. The case for length-aware sampling therefore rests on dense retrieval only.

## Remaining confounds

1. **BM25 rank and false negatives in L4 − L3.** L3's negatives rank lower (median 12 against 2) and are less often suspected false negatives (35% against 43%).
2. **Semantic difficulty in every source comparison.** Random and BM25 negatives barely overlap in similarity, so they could not be matched.
3. **Truncation.** Training cuts at 256 tokens, and the longer negatives mostly fill that window. Length and being cut off are not separated.
4. **Selection.** Rows without a length match were dropped (13%). They have very short positives, where the original gap was largest.
5. **Reused test set.** FiQA test was examined in Phase 2 and suggested H3. It supports the mechanism but does not confirm it independently.
6. **One BM25 setting.** The length gap exists at `b=0.4` and nearly disappears at `b=0.75` ([P3_NEGATIVE_AUDIT.md](P3_NEGATIVE_AUDIT.md)).

## Time

Eleven runs finished on 2026-12-31 and thirteen on 2027-01-01 between 07:23 and 09:00. Details and the cause of the earlier slowdown: [P3_HARDWARE_DIAGNOSTICS.md](P3_HARDWARE_DIAGNOSTICS.md).

## Reproduce

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m embedlab.p3_match build && .venv/bin/python -m embedlab.p3_match diagnose
bash experiments/p3_queue.sh experiments/p3/jobs.txt      # 24 runs, about 4 hours with the GPU to itself
.venv/bin/python -m embedlab.p3_validate                  # must report 0 problems
.venv/bin/python -m embedlab.p3_eval final                # about 2 minutes, CPU
.venv/bin/python -m embedlab.p3_plots final
```

Machine-readable, in `experiments/p3/`: `results_fiqa_final.json` (all numbers here, dev and test), `per_query_*_fiqa.npz`, `validation_fiqa.json`, `dev/`. Training logs: `experiments/training/p3_*.json`.
