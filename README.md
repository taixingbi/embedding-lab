# embedding-lab

Training and evaluating domain-specific embedding models for retrieval, on Apple MPS. The current question is why
BM25 negatives damage dense retrieval: false negatives, difficulty or document length.

**Findings so far** (FiQA and NFCorpus; BGE-small and MiniLM; three seeds in most arms):

- BM25 hard negatives lower dense nDCG@10 against random negatives in all four dataset and model combinations.
- Filtering them with a reranker recovers part of the loss and never clearly beats random negatives.
- BM25 negatives win under equal-weight fusion only for BGE on FiQA. That reversal did not replicate.
- On FiQA the damage falls mostly on long relevant documents, and BM25 negatives are unusually long there. This was a post hoc finding; Phase 3 tests it.
- **Phase 3, a controlled test on FiQA (24 runs, two models):** negatives longer than the positives lower dense nDCG@10, by 0.021 for BGE and 0.035 for MiniLM, mostly on long relevant documents. BM25 negatives also hurt when lengths match.
- **Independent test on ANTIQUE (24 runs): the length effect is confirmed.** Longer random negatives lower dense nDCG@10 by 0.009 for BGE and 0.027 for MiniLM. At matched length, BM25 negatives clearly hurt only BGE there.
- **Phase 4, difficulty against estimated false-negative risk at matched length (FiQA, 30 runs):** very hard negatives lower dense nDCG@10 by about 0.02 for MiniLM, with no clear effect for BGE. Higher estimated risk at equal difficulty has no clear effect in either model. Risk is a model's estimate, not a human label.

**Reports**

- Phase 4: [results](reports/P4_RESULTS.md), [mechanism](reports/P4_MECHANISM_ANALYSIS.md), [difficulty audit](reports/P4_DIFFICULTY_AUDIT.md), [false negatives](reports/P4_FALSE_NEGATIVE_ANALYSIS.md), [matching](reports/P4_MATCHING_DIAGNOSTICS.md),
  [literature](reports/P4_LITERATURE_REVIEW.md), [next steps](reports/P4_NEXT_PHASE.md)
- Phase 3: [results](reports/P3_RESULTS.md), [ANTIQUE confirmation](reports/P3_ANTIQUE_RESULTS.md), [length mechanism](reports/P3_LENGTH_MECHANISM.md), [matching](reports/P3_MATCHING_DIAGNOSTICS.md), [negative audit](reports/P3_NEGATIVE_AUDIT.md),
  [literature](reports/P3_LITERATURE_REVIEW.md), [external dataset](reports/P3_EXTERNAL_DATASET_AUDIT.md), [hardware](reports/P3_HARDWARE_DIAGNOSTICS.md), [next steps](reports/P3_NEXT_PHASE.md)
- Phase 2: [results](reports/P2_RESULTS.md), [fusion](reports/P2_FUSION_SENSITIVITY.md), [mechanism](reports/P2_MECHANISM_ANALYSIS.md),
  [negative audit](reports/P2_NEGATIVE_AUDIT.md), [literature](reports/P2_LITERATURE_REVIEW.md), [next steps](reports/P2_NEXT_PHASE.md)
- Pilot: [reports/PILOT_RESULTS.md](reports/PILOT_RESULTS.md)
- Questions and hypotheses: [RESEARCH_QUESTIONS.md](RESEARCH_QUESTIONS.md)
- Rules fixed before training, and later changes: [DECISION_LOG.md](DECISION_LOG.md)
- Plan: [ROADMAP.md](ROADMAP.md)

## Data and licence

FiQA's original terms allow non-commercial use only. This repository contains no dataset text, embeddings or model weights;
the commands below download or regenerate them.

## Reproduce

```bash
uv venv --python 3.11 .venv
uv pip install -p .venv -r requirements.lock && uv pip install -p .venv -e . --no-deps

# Data: extract to datasets/raw/fiqa and datasets/raw/nfcorpus
B=https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets
for d in fiqa nfcorpus; do curl -fL -o /tmp/$d.zip $B/$d.zip && unzip -q /tmp/$d.zip -d datasets/raw; done

.venv/bin/python -m embedlab.prepare            # audit + negative mining
.venv/bin/python -m pytest -q                   # metrics vs pytrec_eval, leakage, encoder parity, loss
.venv/bin/python -m embedlab.baselines          # B0-B2, dev and test
.venv/bin/python -m embedlab.audit_negatives    # cross-encoder false-negative audit

# Train one arm and score it on dev: "NAME EXPERIMENT LR SEED"
experiments/run_queue.sh "E1/lr1e-5_s0 E1 1e-5 0"

.venv/bin/python -m embedlab.analyze            # final test analysis; reads experiments/selection.json
```

If a cached Hugging Face login has expired, model loading can fail even for public models. Once the models are cached, set `HF_HUB_OFFLINE=1`.

Exploratory analyses: `embedlab.filter_negatives`, `embedlab.fusion_sensitivity`, `embedlab.mechanism`, `embedlab.exposure`, `embedlab.regressions`.

The exact training queue is in `experiments/queue_commands.txt`.

Phase 2 commands are at the end of [reports/P2_RESULTS.md](reports/P2_RESULTS.md); its training jobs are in `experiments/p2/jobs.txt`.

Phase 3 commands are at the end of [reports/P3_RESULTS.md](reports/P3_RESULTS.md#reproduce); its training jobs are in `experiments/p3/jobs.txt`.

Phase 4 commands are at the end of [reports/P4_RESULTS.md](reports/P4_RESULTS.md#reproduce); its training jobs are in `experiments/p4/jobs.txt`.

## Layout

| Path | Contents |
|---|---|
| `configs/pilot.yaml`, `configs/p2.yaml`, `configs/p3.yaml`, `configs/p4.yaml` | Frozen settings for each phase |
| `src/embedlab/` | Library and command-line modules |
| `experiments/` | Machine-readable results, per-query metrics, training logs |
| `reports/` | Written reports |
| `datasets/`, `checkpoints/`, `runs/` | Local only, not in git |
