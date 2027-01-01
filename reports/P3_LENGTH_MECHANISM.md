# Phase 3 length mechanism (FiQA test)

**Training with negatives longer than the positives makes both models rank long documents lower.** Long relevant documents lose most of the recall. BGE gains a little on short ones; MiniLM gains only on the very shortest.
The effect also appears with random negatives, where measured difficulty is balanced. Scores and decisions are in [P3_RESULTS.md](P3_RESULTS.md).

Arms: L1 and L2 use random negatives, L3 and L4 BM25 negatives. L2 and L4 have the longer ones. "Length effect" is the mean of L2 − L1 and L4 − L3, with 95% intervals over queries.

## Who loses

Recall@10 by length of the relevant document, 1,706 labelled pairs. The median is 176 tokens.

| Model | Relevant document | Frozen | L1 | L2 | L3 | L4 | Length effect |
|---|---|---|---|---|---|---|---|
| BGE | Short | 0.376 | 0.402 | 0.413 | 0.393 | 0.412 | **+0.015** [+0.009, +0.022] |
| | Long | 0.465 | 0.466 | 0.441 | 0.443 | 0.362 | **−0.053** [−0.063, −0.043] |
| MiniLM | Short | 0.244 | 0.286 | 0.287 | 0.278 | 0.277 | −0.001 [−0.007, +0.006] |
| | Long | 0.245 | 0.224 | 0.171 | 0.209 | 0.111 | **−0.076** [−0.090, −0.063] |

Length effect by fifth of document length:

| Median tokens | 58 | 117 | 176 | 270 | 465 |
|---|---|---|---|---|---|
| BGE | +0.025 | +0.018 | −0.012 | −0.050 | −0.072 |
| MiniLM | +0.009 | +0.003 | −0.038 | −0.095 | −0.069 |

**BM25 source also hurts long documents more.** At matched length (L3 − L1), long documents lose 0.023 for BGE and 0.015 for MiniLM, both clear. Short ones lose 0.009 and 0.008, neither clear. Poor recall on long documents is therefore not unique to the length gap.

## Is it a change in length preference?

| Check | Model | Frozen | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|---|
| Correlation of score with length, 5,000 random documents | BGE | +0.22 | +0.08 | −0.01 | +0.09 | −0.02 |
| | MiniLM | +0.15 | +0.28 | +0.21 | +0.28 | +0.17 |
| Median tokens of the ten retrieved documents | BGE | 183 | 163 | 139 | 154 | 115 |
| | MiniLM | 171 | 128 | 109 | 127 | 99 |
| Score change per unit of log length, frozen score fixed | BGE | – | −0.17 | −0.40 | −0.23 | −0.61 |
| | MiniLM | – | −0.20 | −0.45 | −0.22 | −0.62 |
| Recall@10, long minus short, within the same query | BGE | +0.108 | +0.079 | +0.045 | +0.076 | −0.019 |
| | MiniLM | −0.020 | −0.065 | −0.136 | −0.082 | −0.193 |

- **Longer negatives shift preference in the same direction in both models.** The score–length correlation falls by 0.10 for BGE and 0.09 for MiniLM. BM25 source moves it by 0.00 and −0.02.
- **Initial relevance does not explain it.** Within the frozen model's top 200, longer documents lose more score even with the frozen score held fixed.
- **Query type does not explain it.** In the 294 queries with both a short and a long relevant document, the length effect is −0.065 [−0.081, −0.051] for BGE and −0.091 [−0.115, −0.069] for MiniLM.

**Two observations do not fit a simple story.**
- Training on matched lengths also shortens the retrieved documents (L1 and L3 against frozen). In-batch negatives or the domain may cause this; we did not test it.
- In MiniLM, the correlation over *random* documents rises after matched-length training while retrieved documents get shorter. Behaviour over the whole corpus and near the top of the ranking can differ, so no single number captures "length preference".

## Original or visible length?

Arms were matched on visible length, with training cut at 256 tokens. Evaluation reads up to 512.

| Length effect on recall@10 | BGE | MiniLM |
|---|---|---|
| Relevant documents up to 256 tokens | +0.005 [−0.000, +0.010] | **−0.018** [−0.026, −0.011] |
| Over 256 tokens, cut in training | **−0.068** [−0.083, −0.054] | **−0.080** [−0.098, −0.063] |

- Most of the loss is on documents that training would cut. For MiniLM there is a smaller loss below the limit too, so truncation is not the whole explanation there.
- The longer negatives have a median of 256 visible tokens. The model may be learning to avoid *full windows* or cut-off text rather than length as such. This design cannot separate these.
- ANTIQUE can help, because only 3% of its positives are cut ([P3_EXTERNAL_DATASET_AUDIT.md](P3_EXTERNAL_DATASET_AUDIT.md)).

## What this supports

| Claim | Status |
|---|---|
| A length gap in training pairs causes a shift against long documents, in this setting | Supported. L1 and L2 were built to differ only in length, and measured properties are balanced |
| The same mechanism adds to the damage from BM25 negatives | Likely. L4 − L3 is larger but also differs in BM25 rank and suspected false negatives |
| Length is the primary cause of the damage from BM25 negatives | **Not supported** |
| The effect holds on other datasets or models | **Unknown** |

## Reproduce

`.venv/bin/python -m embedlab.p3_eval final` writes the `length` sections of `experiments/p3/results_fiqa_final.json`.
