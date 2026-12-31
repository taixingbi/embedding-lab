# Phase 3 matching diagnostics (FiQA)

**The four arms are well matched and the length contrast is adequate, though only just above the registered minimum.** The main imbalance left is BM25 rank: length-matched BM25 negatives come from lower in the list.
Built from training data only, before any Phase 3 training. Rules: `DECISION_LOG.md` items 55 and 57; settings: `configs/p3.yaml`.

## Arms

| Arm | Source | Visible length target | Selection |
|---|---|---|---|
| L1 | Random | Positive | Closest to L2 in frozen similarity, among up to 64 documents of the right length |
| L2 | Random | BM25 negative | Random draw at the length of L4 |
| L3 | BM25 top 50 | Positive | Within 20% of the positive's length, closest to L4 in frozen similarity |
| L4 | BM25 top 50 | Original | The original BM25 negative |

All arms share the same rows, positives and row order per seed. Visible length means tokens after truncation at 256.

## Coverage and selection bias

| | Kept | Dropped |
|---|---|---|
| Rows (query and positive) | 12,305 of 14,131 (87.1%) | 1,826 |
| Queries | 5,248 of 5,498 (95.5%) | 250 |
| Median positive length, tokens | 200 | **50** |
| Median query length, words | 10 | 12 |
| Median query–positive similarity, frozen BGE | 0.74 | 0.71 |

**Dropped rows have very short positives**, because BM25 rarely returns documents that short. Those are the rows with the largest length gap, so this experiment tests a *milder* imbalance than the original data had, and says nothing about very short positives.

## Is the length contrast large enough?

Standardised difference in log visible tokens:

| Comparison | Value | Registered requirement | Met |
|---|---|---|---|
| L2 − L1 | 0.56 | at least 0.5 | Yes |
| L4 − L3 | 0.54 | at least 0.5 | Yes |
| L1 − positive | 0.00 | within ±0.1 | Yes |
| L3 − positive | +0.02 | within ±0.1 | Yes |
| L2 − L4 | 0.00 | within ±0.1 | Yes |

- **The contrast sits in under half the rows.** The longer arm's document is over 20% longer in 45% of random rows and 44% of BM25 rows. In 37% of BM25 rows L3 and L4 are the *same* document, against 4% for L1 and L2.
- L4 − L3 is therefore a diluted estimate of what length does within BM25 negatives.

## Balance on everything else

Standardised difference (distribution overlap in brackets; 1 is identical):

| Comparison | Similarity, BGE | Similarity, MiniLM | Reranker score | Log BM25 rank |
|---|---|---|---|---|
| L2 − L1 (length, random) | 0.01 (0.97) | 0.00 (0.97) | +0.11 (0.95) | – |
| L4 − L3 (length, BM25) | +0.09 (0.96) | +0.06 (0.96) | **+0.23 (0.91)** | **−1.26 (0.50)** |
| L3 − L1 (source, positive length) | 2.33 (0.25) | 2.35 (0.25) | 2.83 (0.15) | – |
| L4 − L2 (source, BM25 length) | 2.33 (0.25) | 2.31 (0.25) | 2.98 (0.13) | – |

| Arm | Median visible tokens | Median full tokens | Median BM25 rank | Suspected false negatives | Distinct documents |
|---|---|---|---|---|---|
| L1 | 199 | 199 | – | 0.8% | 10,677 |
| L2 | 256 | 331 | – | 1.6% | 9,472 |
| L3 | 203 | 203 | 12 | 35.3% | 8,711 |
| L4 | 256 | 332 | 2 | 43.1% | 7,859 |

Reranker columns use a fixed sample of 1,500 rows and a model's scores, not human labels. No labelled positive is used as a negative in any arm.

## What the design can and cannot say

- **L2 against L1 is the clean test of length.** Everything measured is balanced except length.
- **L4 against L3 is confounded in a known direction.** L3 has fewer suspected false negatives (35% against 43%) and lower ranks, so part of any L3 gain could come from H1 or H2.
- **Source comparisons are not matched on difficulty and could not be.** Random and BM25 negatives share almost no common support in similarity (overlap 0.25), so we did not force a match. A source effect mixes H1, H2 and lexical overlap.

## Reproduce

```bash
export HF_HUB_OFFLINE=1
.venv/bin/python -m embedlab.p3_match build       # writes experiments/p3/matching_fiqa.json
.venv/bin/python -m embedlab.p3_match diagnose    # writes experiments/p3/balance_fiqa.json
```
