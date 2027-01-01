# After Phase 3

**Recommended next: repeat the four arms on ANTIQUE to test the length hypothesis independently.** Nothing has been started. This step waits for a research review.

## Decisions

| Hypothesis | Decision | Reason |
|---|---|---|
| H3, length bias | **GO** to independent confirmation | Passed the registered rule in both models, on dev and test |
| H1, false negatives | **CONDITIONAL GO** | BM25 negatives hurt at matched length, but H1 and H2 are not separated |
| H2, semantic difficulty | **CONDITIONAL GO** | Same evidence as H1 |
| Length-aware negative sampling | **Wait** | Needs confirmation first. So far no arm clearly beats the frozen model on dense nDCG@10 |

Evidence: [P3_RESULTS.md](P3_RESULTS.md). GO means "worth confirming", not "confirmed": H3 came from FiQA and was tested on FiQA.

## Is ANTIQUE justified?

**Yes.** It was chosen on training data alone and its test labels have not been downloaded. Its BM25 negatives are longer than its positives (visible ratio 1.82), and only 3% of positives are cut, so it also separates length from truncation.

| Risk | What to do |
|---|---|
| Expected contrast is 0.51, barely above the 0.5 minimum | Check it after matching, before any training. Stop if it is below 0.5 |
| Documents are short (positives: median 39 tokens) | The effect may be smaller. Agree beforehand what a null result would mean |
| BGE may have seen Yahoo! Answers text | Check its published training data. Treat MiniLM as the cleaner model |
| It is community Q&A, like FiQA | Agreement would not show that the effect holds in other domains |

## Questions for the review

1. **Is the clean comparison enough?** For BGE, L2 − L1 is −0.009, below the 0.01 we called meaningful. We suggest registering L2 − L1 as the primary test on ANTIQUE, because L4 − L3 is partly confounded.
2. **Both models or MiniLM first?** MiniLM shows the larger effect and trains twice as fast.
3. **What does a null result mean?** With short documents, the rule should be able to return "no effect here" as well as "inconclusive".

## Commands

```bash
export HF_HUB_OFFLINE=1
# Data: download as in P3_EXTERNAL_DATASET_AUDIT.md, plus antique-test-queries.txt (query texts only)
.venv/bin/python -m embedlab.p3_antique                 # dev split and training rows; already run
.venv/bin/python - <<'PY'
from embedlab.evaluate import score
from embedlab.p2 import model_cfg
from embedlab.p3 import tag
for m in ("bge", "minilm"):                             # frozen embeddings, needed for matching
    c = model_cfg(m); print(m, score(tag(m, "antique", "frozen"), c["model"], "antique", "dev", c, save=False)[0])
PY
.venv/bin/python -m embedlab.p3_match build antique
.venv/bin/python -m embedlab.p3_match diagnose antique  # stop here if the contrast is below 0.5
for m in minilm bge; do for s in 0 1 2; do for a in L1 L2 L3 L4; do .venv/bin/python -m embedlab.p3 $m $a $s antique; done; done; done
.venv/bin/python -m embedlab.p3_validate antique
```

- **Only the first command has been run on ANTIQUE.** The rest work on FiQA.
- **Time one run before planning all 24.** Each run encodes 403,493 documents, seven times as many as FiQA, though much shorter.
- **Test labels come last.** They still need a download and a small conversion script (grades 3 and 4 count as relevant). Then run `embedlab.p3_eval final antique`, once.

## Later, not now

- **Separating H1 from H2** needs human judgments of BM25 negatives. These wait for the complete manuscript draft, ideally from another team. The fixed samples and seeds in `experiments/p3/` let them label the same pairs.
- **A sampling method** only if ANTIQUE agrees. The idea would apply known work ([P3_LITERATURE_REVIEW.md](P3_LITERATURE_REVIEW.md)), so its value would have to be practical.
- **Retuning BM25's `b`** removes the length gap but also changes which negatives are found. It needs its own controlled comparison.

## What could be published

At most: a factorial test of negative source and document length in dense retriever training, with losses traced to long documents. The general mechanism is known, and our literature search was targeted rather than systematic.
