# ANTIQUE: independent test of the length effect

**CONFIRMED: random negatives that are longer than the positives lower dense nDCG@10 on ANTIQUE too, in both models and all three seeds.**
The effect is small for BGE (−0.009) and larger for MiniLM (−0.027). It is one cause of the damage from BM25 negatives, not the whole explanation.

All 24 runs finished and passed validation. Test labels were downloaded after that and scored once. The rule was registered before any ANTIQUE data was matched (`DECISION_LOG.md` items 71–79).

## Primary result: L2 − L1, dense nDCG@10

L1 and L2 are both random negatives. L1 has the positive's length; L2 has the length of the BM25 negative, which is usually longer. Intervals are 95%, paired over 200 test queries.

| | BGE | MiniLM |
|---|---|---|
| **Test** | **−0.009** [−0.012, −0.006] | **−0.027** [−0.033, −0.021] |
| By seed | −0.004, −0.011, −0.011 | −0.022, −0.029, −0.029 |
| Supports the effect (interval below 0, all seeds negative) | Yes | Yes |
| Reaches −0.01, the size we called meaningful | **No** | Yes |
| Check: dev and test together, 400 queries | −0.007 [−0.010, −0.005] | −0.020 [−0.023, −0.016] |
| Check: test with the official relevance mapping | −0.009 [−0.012, −0.006] | −0.026 [−0.031, −0.021] |
| FiQA test, for comparison | −0.009 [−0.014, −0.005] | −0.022 [−0.028, −0.017] |

Resampling seeds as well as queries still excludes zero (BGE [−0.014, −0.003], MiniLM [−0.035, −0.020]).

## Test scores

Means over three seeds. "Equal hybrid" is BM25 and dense with equal weights.

| Model | Arm | Negative | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Equal hybrid nDCG@10 |
|---|---|---|---|---|---|---|---|
| BGE | Frozen | none | **0.414** | 0.295 | 0.571 | 0.727 | 0.430 |
| | L1 | random, positive's length | 0.410 | 0.295 | 0.582 | 0.722 | **0.438** |
| | L2 | random, BM25's length | 0.401 | 0.290 | 0.570 | 0.711 | 0.435 |
| | L3 | BM25, positive's length | 0.355 | 0.249 | 0.487 | 0.681 | 0.434 |
| | L4 | BM25, original | 0.303 | 0.216 | 0.445 | 0.624 | 0.416 |
| MiniLM | Frozen | none | **0.284** | 0.200 | 0.425 | 0.583 | 0.364 |
| | L1 | random, positive's length | 0.254 | 0.185 | 0.418 | 0.533 | 0.366 |
| | L2 | random, BM25's length | 0.227 | 0.166 | 0.395 | 0.499 | 0.354 |
| | L3 | BM25, positive's length | 0.241 | 0.172 | 0.367 | 0.521 | **0.370** |
| | L4 | BM25, original | 0.181 | 0.137 | 0.314 | 0.410 | 0.338 |

**Training never improved dense nDCG@10 here.** The best arm, L1, is −0.004 [−0.017, +0.008] against frozen for BGE and −0.030 [−0.045, −0.015] for MiniLM. The experiment explains damage; it does not offer a better recipe.

## Secondary effects, test nDCG@10

Bold means the interval excludes zero. No correction for multiple comparisons.

| Comparison | BGE dense | MiniLM dense | BGE equal hybrid | MiniLM equal hybrid |
|---|---|---|---|---|
| L2 − L1, length, random | **−0.009** | **−0.027** | −0.003 | **−0.012** |
| L4 − L3, length, BM25 | **−0.053** | **−0.060** | **−0.018** | **−0.032** |
| L3 − L1, source, positive's length | **−0.055** [−0.071, −0.038] | −0.013 [−0.030, +0.003] | −0.004 | +0.003 |
| L4 − L2, source, BM25's length | **−0.098** | **−0.047** | **−0.019** | **−0.016** |
| Interaction | **−0.044** | **−0.033** | **−0.015** | **−0.019** |

- **L4 − L3 is not a pure length comparison.** L4's negatives also rank higher in BM25 and score higher with the reranker.
- **BM25 negatives at matched length clearly hurt only BGE.** For MiniLM the test interval includes zero and the dev estimate is positive (+0.013 [+0.001, +0.025]). This matters for H1 and H2: what remains after removing length depends on the model.

![Effects for BGE](figures/p3_effects_bge_antique_test.png)

![Effects for MiniLM](figures/p3_effects_minilm_antique_test.png)

## Who loses: long relevant documents

Recall@10 of the relevant documents, L2 − L1, split into fifths by length:

| Median tokens | 14 | 31 | 49 | 77 | 149 |
|---|---|---|---|---|---|
| BGE | +0.004 | **+0.009** | −0.006 | **−0.011** | **−0.027** |
| MiniLM | +0.002 | −0.005 | **−0.014** | **−0.032** | **−0.038** |

- The same pattern appeared on FiQA: training against long negatives teaches the model to score long documents lower.
- **Cut-off text does not explain it.** With only relevant documents that fit the 256-token training window, the effect is still −0.005 [−0.009, −0.001] for BGE and −0.017 [−0.021, −0.013] for MiniLM.

## Decision

| | |
|---|---|
| Registered result | **CONFIRMED** |
| H3 | Stays **GO** (`DECISION_LOG.md` item 66), now with independent support |
| Supported claim | Longer negatives cause a loss in dense retrieval in this training setup, on two datasets and two models |
| Not supported | That length is the main cause, that the loss is always large enough to matter (BGE: under 0.01), or that it carries over to other recipes |

## Limits

1. **The gate passed narrowly.** The standardised length difference of L2 − L1 is 0.502 against a limit of 0.5.
2. **Very short answers are not covered.** Matching dropped 15% of the training rows, whose positives have a median of 10 tokens.
3. **Similar kind of data.** FiQA and ANTIQUE are both question-and-answer collections from the web.
4. **Possible exposure.** BGE's training sources are not fully listed, so ANTIQUE may have been in them.
5. **One training recipe**: batch 32, one explicit negative, learning rate 1e-5, one epoch.

## Time and interruptions

The runs took from 09:39 to 22:14 on 2027-01-01, on a GPU shared with another project for part of the day. The Mac restarted once (hardware watchdog, 18:16). The run in progress was repeated from its start; finished runs were not affected (item 86).

## Reproduce

```bash
.venv/bin/python -m embedlab.p3_match build antique && .venv/bin/python -m embedlab.p3_match diagnose antique
experiments/p3_queue.sh experiments/p3/jobs_antique.txt
.venv/bin/python -m embedlab.p3_validate antique
.venv/bin/python -m embedlab.p3_antique_test
.venv/bin/python -m embedlab.p3_eval final antique
.venv/bin/python -m embedlab.p3_plots final antique
```

Numbers: `experiments/p3/results_antique_final.json`.
