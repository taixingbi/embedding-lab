"""BEIR loading. Test labels are locked: only evaluation code may unlock them."""
import csv, json, re
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW, PROC, RUNS, CKPT, RESULTS = (ROOT / p for p in
    ("datasets/raw", "datasets/processed", "runs", "checkpoints", "experiments"))


def config():
    return yaml.safe_load((ROOT / "configs/pilot.yaml").read_text())


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_corpus(name):
    """id -> 'title text' (stripped)."""
    return {d["_id"]: f"{d.get('title') or ''} {d['text']}".strip() for d in _jsonl(RAW / name / "corpus.jsonl")}


def load_queries(name):
    return {q["_id"]: q["text"] for q in _jsonl(RAW / name / "queries.jsonl")}


def load_qrels(name, split, unlock_test=False):
    if split == "test" and not unlock_test:
        raise PermissionError("test qrels are locked; only final evaluation and audits may unlock them")
    out = {}
    with open(RAW / name / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["score"]) > 0:
                out.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    return out


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()
