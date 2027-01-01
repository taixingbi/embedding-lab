# After Phase 3

**First finish the 13 missing runs and score test once. Only then decide on the length hypothesis.** Nothing in the design should change before that.

## Decisions

| Hypothesis | Decision | Reason |
|---|---|---|
| H3, length bias | **INCONCLUSIVE** | The registered rule needs test scores from both models. Dev results for BGE point towards it |
| H1, false negatives | **CONDITIONAL GO**, provisional | BM25 negatives hurt at matched length on dev, but H1 and H2 are not separated |
| H2, semantic difficulty | **CONDITIONAL GO**, provisional | Same evidence as H1 |
| Length-aware negative sampling | **Not yet** | Needs H3 to pass, and a direct application of known work would need a clear practical gain |

## Step 1: complete Phase 3 (about 2 hours at normal speed)

```bash
export HF_HUB_OFFLINE=1
bash experiments/p3_queue.sh experiments/p3/jobs.txt
.venv/bin/python -m embedlab.p3_eval final
.venv/bin/python -m embedlab.p3_plots final
```

Free memory first: later runs were up to five times slower while swap was high ([P3_RESULTS.md](P3_RESULTS.md)).

## Step 2: independent confirmation on ANTIQUE

Do this if H3 reaches GO or CONDITIONAL GO. ANTIQUE was chosen on training data alone, and its test labels have not been downloaded.

```bash
export HF_HUB_OFFLINE=1
# Download as in P3_EXTERNAL_DATASET_AUDIT.md, plus antique-test-queries.txt (query texts only)
.venv/bin/python -m embedlab.p3_antique                 # dev split and training rows
.venv/bin/python - <<'PY'
from embedlab.evaluate import score
from embedlab.p2 import model_cfg
from embedlab.p3 import tag
for m in ("bge", "minilm"):                             # frozen embeddings, needed for matching
    c = model_cfg(m); print(m, score(tag(m, "antique", "frozen"), c["model"], "antique", "dev", c, save=False)[0])
PY
.venv/bin/python -m embedlab.p3_match build antique
.venv/bin/python -m embedlab.p3_match diagnose antique  # stop here if the contrast is below 0.5
for s in 0 1 2; do for a in L1 L2 L3 L4; do .venv/bin/python -m embedlab.p3 bge $a $s antique; done; done
```

- **Only the first command has been run.** The others work on FiQA but are untested on ANTIQUE.
- **Encoding is the main cost.** ANTIQUE has seven times as many documents as FiQA, though much shorter ones. Time one run before planning 24.
- **Register the plan before training**: same rule, dev and test roles, and a BGE exposure check for Yahoo! Answers data.
- **Test labels come last.** Converting them (grades 3 and 4 count as relevant) still needs a small script. Then run `embedlab.p3_eval final antique`.
- ANTIQUE resembles FiQA, so agreement would not establish the effect in other domains.

## Step 3: separate H1 from H2

The remaining source effect needs judgments of whether BM25 negatives are truly irrelevant. Human labelling waits for the full manuscript draft. The fixed samples and seeds in `experiments/p3/` let another team label the same pairs.

## Not recommended now

- A new loss or sampling algorithm.
- Retuning BM25's `b` as a remedy. It removes the length gap but also changes which negatives are mined, so it would need its own controlled comparison.
- More fusion work.

## What could be published

At most, a factorial test of negative source and document length in dense retriever training. The general mechanism is already known ([P3_LITERATURE_REVIEW.md](P3_LITERATURE_REVIEW.md)), and the search was targeted rather than systematic.
