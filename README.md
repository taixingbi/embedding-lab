# embedding-lab

Training and evaluating domain-specific embedding models for retrieval. Phase 1 is finance (BEIR FiQA) with
`BAAI/bge-small-en-v1.5` on Apple MPS.

- Results: [reports/PILOT_RESULTS.md](reports/PILOT_RESULTS.md)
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

## Layout

| Path | Contents |
|---|---|
| `configs/pilot.yaml` | Frozen settings |
| `src/embedlab/` | Library and command-line modules |
| `experiments/` | Machine-readable results, per-query metrics, training logs |
| `reports/` | Written reports |
| `datasets/`, `checkpoints/`, `runs/` | Local only, not in git |
