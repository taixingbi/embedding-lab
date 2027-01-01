# Phase 3 results: negative source against document length (FiQA)

**Phase 3 is incomplete: 11 of 24 training runs finished, all with BGE, and test has not been scored.** The registered decision on the length hypothesis (H3) therefore cannot be made yet.
On dev, making negatives longer than positives clearly lowers BGE's dense nDCG@10, both for random and for BM25 negatives.

## What ran

| Model | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| BGE | L1 L2 L3 L4 | L1 L2 L3 L4 | L1 L2 L3; **L4 missing** |
| MiniLM | none | none | none |

- Arms: L1 random negative as long as the positive; L2 random negative as long as the BM25 negative; L3 BM25 negative as long as the positive; L4 the original BM25 negative. Matching is described in [P3_MATCHING_DIAGNOSTICS.md](P3_MATCHING_DIAGNOSTICS.md).
- Every run: 12,305 rows, 384 steps, learning rate 1e-5, batch 32, one explicit negative.
- **Test stays sealed.** The plan scores it once, after all runs (`DECISION_LOG.md` item 60). All numbers below are dev: 500 queries, one dataset, one model.

## Dense and hybrid scores

Mean nDCG@10 over seeds 0 and 1, which have all four arms. "Equal hybrid" is BM25 and dense with equal weights.

| Arm | Dense | Dense, by seed (0, 1, 2) | Recall@10 | Recall@100 | MRR@10 | Equal hybrid |
|---|---|---|---|---|---|---|
| Frozen BGE | 0.410 | | | | | 0.371 |
| L1 random, positive's length | **0.421** | 0.424, 0.418, 0.421 | 0.496 | 0.740 | 0.499 | 0.382 |
| L2 random, BM25's length | 0.411 | 0.410, 0.411, 0.407 | 0.485 | 0.736 | 0.486 | 0.386 |
| L3 BM25, positive's length | 0.407 | 0.407, 0.407, 0.408 | 0.474 | 0.739 | 0.486 | 0.402 |
| L4 BM25, original | 0.370 | 0.371, 0.369, – | 0.441 | 0.704 | 0.443 | **0.403** |

Recall and MRR use every finished seed (three for L1 to L3, two for L4).

## Effects

![Effects of negative length and source on dev](figures/p3_effects_bge_fiqa_dev.png)

Differences in nDCG@10 with 95% intervals over queries, seeds 0 and 1:

| Comparison | Dense | Equal hybrid |
|---|---|---|
| L2 − L1: longer random negatives | **−0.010** [−0.017, −0.004] | +0.004 [−0.000, +0.008] |
| L4 − L3: longer BM25 negatives | **−0.037** [−0.047, −0.028] | +0.001 [−0.006, +0.008] |
| L3 − L1: BM25 source, positive's length | **−0.014** [−0.025, −0.003] | **+0.020** [+0.013, +0.028] |
| L4 − L2: BM25 source, BM25's length | **−0.041** [−0.052, −0.029] | **+0.018** [+0.009, +0.027] |
| Length effect (mean of the first two) | **−0.024** [−0.030, −0.017] | +0.002 [−0.002, +0.007] |
| Source effect (mean of the next two) | **−0.027** [−0.037, −0.017] | **+0.019** [+0.012, +0.026] |
| Interaction | **−0.027** [−0.037, −0.017] | −0.003 [−0.010, +0.005] |

Bold means the interval excludes zero. Intervals are not corrected for multiple comparisons.

- **Three seeds agree where they exist.** L2 − L1 is −0.014, −0.007 and −0.013 (mean −0.011 [−0.017, −0.005]). L3 − L1 is −0.017, −0.011 and −0.013 (mean −0.014 [−0.024, −0.003]).
- **Length and BM25 source make each other worse.** Extra length costs about 0.010 with random negatives and 0.037 with BM25 negatives.
- **Fine-tuning barely beats the frozen model.** L1 is +0.011 [−0.002, +0.024] against frozen BGE, which is not clear. L4 is clearly worse: −0.040 [−0.058, −0.023].
- **The dense damage does not carry over to the hybrid.** BM25-source arms are better under equal weights. Phase 2 found that this reversal did not replicate beyond BGE on FiQA.

## Evidence on the three hypotheses

| Hypothesis | Evidence so far (dev, BGE only) | Decision |
|---|---|---|
| **H3**, length bias | Both length comparisons clearly negative. The cleaner one, L2 − L1, is small | **INCONCLUSIVE**: the rule needs test scores and both models |
| **H1**, false negatives | BM25 negatives still hurt at the positive's length (L3 − L1) | **CONDITIONAL GO**, provisional |
| **H2**, semantic difficulty | Same comparison, same evidence | **CONDITIONAL GO**, provisional |

**This design cannot separate H1 from H2.** BM25 negatives are both harder and more often suspected false negatives (35–43% against about 1–2% for random), according to one reranker and no human labels.

**How much of the damage is length?** The gap from L1 to L4 is −0.051. Going through L2, length accounts for 0.010 of it. Going through L3, it accounts for 0.037. The answer depends on the order because the two factors interact, so no single share should be quoted.

## Remaining confounds

1. **L4 − L3 is not length alone.** L3's negatives rank lower in BM25 (median 12 against 2) and are less often suspected false negatives (35% against 43%). Part of the 0.037 may be H1 or H2. L2 − L1 has no such imbalance.
2. **One model and one dataset**, and H3 was formed on FiQA test results. FiQA cannot confirm it independently.
3. **The contrast is diluted.** In 37% of rows L3 and L4 use the same document. Rows with very short positives were dropped.
4. **The length gap belongs to our BM25 setting** (`b=0.4`). At `b=0.75` it nearly disappears ([P3_NEGATIVE_AUDIT.md](P3_NEGATIVE_AUDIT.md)).
5. **Two complete seeds** describe training variation poorly. Seeds are not independent datasets.

## Hardware and time

Mac mini, 32 GB unified memory, PyTorch MPS with no CPU fallback. Window: 17:58 to 23:58 on 2026-12-31.

| Run | Training, min | Encoding, min |
|---|---|---|
| L1, L2, L3, L4 seed 0 | 9.7, 10.3, 9.5, 10.4 | 3.1 each |
| L1 seed 1 | 9.6 | 3.3 |
| L2 seed 1 | 15.1 | 6.8 |
| L3, L4 seed 1 | 29.6, 52.7 | 5.8, 7.3 |
| L1, L2, L3 seed 2 | 24.9, 27.2, 42.8 | 5.5, 5.7, 6.4 |

- **Slowdown is why the phase is incomplete.** The first five runs took about 13 minutes each; the last six took 22 to 60. All runs had the same size and settings.
- **Likely cause: memory shortage.** Swap use averaged 10.8 GB in the first full hour and 13 to 14 GB afterwards, peaking at 16.7 GB. macOS recorded no thermal or performance warning. The cause was not proven.
- Peak MPS memory was 15 to 16 GB. Training took 4.0 hours and encoding 0.9 hours in total.

## Continue

```bash
export HF_HUB_OFFLINE=1
bash experiments/p3_queue.sh experiments/p3/jobs.txt    # skips the 11 finished runs; runs BGE L4 seed 2, then MiniLM
.venv/bin/python -m embedlab.p3_eval final              # only after all 24 runs: scores test once and applies the registered rule
.venv/bin/python -m embedlab.p3_plots final
```

At the early speed the 13 remaining runs need about 2 hours: 13 minutes for BGE and roughly 9 minutes for each MiniLM run, the latter extrapolated from Phase 2. At the late speed it could take several times longer, so restart the machine or close large applications first.
The queue skips finished runs by reading `logs/p3/`, which is local. On another machine all 24 runs start again.

Machine-readable results: `experiments/p3/results_fiqa_dev.json` (seeds 0 and 1), `results_fiqa_dev_available_seeds.json` (three-seed comparisons), `dev/` (per run) and `experiments/training/p3_*.json` (training logs).
To regenerate them: `.venv/bin/python -m embedlab.p3_eval dev` and `.venv/bin/python -m embedlab.p3_seeds`.
