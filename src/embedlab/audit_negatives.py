"""False-negative audit: does a cross-encoder rate the 'negative' at least as relevant as the labelled positive?"""
import json, time
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .data import *

JUDGE = "BAAI/bge-reranker-v2-m3"
CACHE = ROOT / "runs/hf"


@torch.inference_mode()
def rerank(tok, model, pairs, bs=32):
    order, out = np.argsort([-len(d) for _, d in pairs]), np.zeros(len(pairs))
    for i in range(0, len(order), bs):
        sel = order[i:i + bs]
        b = tok([pairs[j][0] for j in sel], [pairs[j][1] for j in sel], truncation="only_second", max_length=320,
                padding=True, pad_to_multiple_of=32, return_tensors="pt").to(model.device)
        out[sel] = model(**b).logits[:, 0].float().cpu().numpy()
    return out


if __name__ == "__main__":
    c, q = load_corpus("fiqa"), load_queries("fiqa")
    rows = [json.loads(x) for x in open(PROC / "train_triples.jsonl")]
    pick = np.random.default_rng(1).choice(len(rows), 1000, replace=False)
    rows = [rows[i] for i in pick]
    local = next((CACHE / ("models--" + JUDGE.replace("/", "--")) / "snapshots").iterdir())
    tok = AutoTokenizer.from_pretrained(local)
    model = AutoModelForSequenceClassification.from_pretrained(local, dtype=torch.float16).to("mps").eval()
    t = time.time()
    s = {k: rerank(tok, model, [(q[r["qid"]], c[r[k]]) for r in rows]) for k in ("pos", "random", "bm25")}
    p = {k: 1 / (1 + np.exp(-v)) for k, v in s.items()}
    top1 = np.array([r["bm25_rank"] == 1 for r in rows])
    out = {"judge": JUDGE, "n": len(rows), "seconds": round(time.time() - t, 1),
           "median_prob": {k: float(np.median(v)) for k, v in p.items()},
           "neg_scored_at_least_positive": {k: float((s[k] >= s["pos"]).mean()) for k in ("random", "bm25")},
           "neg_prob_over_0.5": {k: float((p[k] > .5).mean()) for k in ("pos", "random", "bm25")},
           "bm25_rank1_scored_at_least_positive": float((s["bm25"] >= s["pos"])[top1].mean())}
    (RESULTS / "false_negative_audit.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
