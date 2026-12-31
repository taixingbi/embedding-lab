"""Contrastive fine-tuning (full or LoRA) with one explicit negative per query plus in-batch candidates.

Every arm sees the same (query, positive) pairs in the same order for a given seed; only the
explicit negative (random vs BM25) and the parameterisation (full vs LoRA) differ.
"""
import argparse, json, math, os, platform, time
import numpy as np, psutil, torch
import torch.nn.functional as F
import transformers, peft
from .data import *
from .encoder import collate, device, embed, embed_chunked, load


def build(cfg, method, seed):
    torch.manual_seed(seed)
    tok, model = load(cfg["model"], pooling=cfg.get("pooling", "cls"))
    if method == "lora":
        l = cfg["train"]["lora"]
        model = peft.get_peft_model(model, peft.LoraConfig(r=l["r"], lora_alpha=l["alpha"], target_modules=l["targets"], lora_dropout=0.0))
    return tok, model


def loss_fn(q, p, n, qids, pids, nids, known, tau):
    """Cross-entropy over all batch positives + negatives; other known positives of a query are masked."""
    sim = q @ torch.cat([p, n]).T / tau
    docs = pids + nids
    mask = torch.tensor([[j != i and d in known[qid] for j, d in enumerate(docs)] for i, qid in enumerate(qids)])
    sim = sim.masked_fill(mask.to(sim.device), float("-inf"))
    return F.cross_entropy(sim, torch.arange(len(qids), device=sim.device))


def train(name, method, negatives, lr, seed, epochs, n_queries, cfg, max_steps=None, dataset="fiqa", triples="train_triples.jsonl"):
    t, dev = cfg["train"], device()
    assert dev == "mps", "MPS is required for the pilot"
    corpus, queries, known = load_corpus(dataset), load_queries(dataset), load_qrels(dataset, "train")
    rows = [json.loads(x) for x in open(PROC / triples)]
    if n_queries:
        ids = sorted({r["qid"] for r in rows}, key=int)
        keep = set(np.random.default_rng(0).choice(ids, n_queries, replace=False))  # same subset for all arms
        rows = [r for r in rows if r["qid"] in keep]
    tok, model = build(cfg, method, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.device.type == "mps" for p in model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=t["weight_decay"])
    B = t["batch_size"]; per = len(rows) // B; total = min(per * epochs, max_steps or 10**9)
    warm = max(1, int(total * t["warmup_frac"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    rng, log, step, peak, peak_rss = np.random.default_rng(seed), [], 0, 0, 0
    swap0, start = psutil.swap_memory().used, time.time()
    out = CKPT / name; out.mkdir(parents=True, exist_ok=True)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(rows))
        for b in range(per):
            if step >= total:
                break
            batch = [rows[i] for i in perm[b * B:(b + 1) * B]]
            qids, pids, nids = [r["qid"] for r in batch], [r["pos"] for r in batch], [r[negatives] for r in batch]
            q = embed(model, collate(tok, [cfg["query_prefix"] + queries[x] for x in qids], t["max_query_len"], dev))
            d = embed_chunked(tok, model, [corpus[x] for x in pids + nids], t["max_doc_len"])
            loss = loss_fn(q, d[:B], d[B:], qids, pids, nids, known, t["temperature"])
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                v = loss.item()
                if not math.isfinite(v):
                    raise RuntimeError(f"non-finite loss at step {step}")
                peak = max(peak, torch.mps.driver_allocated_memory()); peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
                log.append({"step": step, "loss": v, "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                            "sec": round(time.time() - start, 1), "swap_gb": round(psutil.swap_memory().used / 1e9, 2)})
                if step % 50 == 0:
                    print(name, log[-1], flush=True)
                if torch.mps.driver_allocated_memory() > 14e9:
                    torch.mps.empty_cache()
    dur = time.time() - start
    if method == "lora":
        model.save_pretrained(out / "adapter")
        size = sum(f.stat().st_size for f in (out / "adapter").glob("*.safetensors"))
        merged = model.merge_and_unload()
    else:
        merged, size = model, None
    merged.save_pretrained(out); tok.save_pretrained(out)
    size = size or (out / "model.safetensors").stat().st_size
    rec = {"name": name, "dataset": dataset, "model": str(cfg["model"]).split("/models--")[-1], "method": method, "negatives": negatives, "lr": lr, "seed": seed, "epochs": epochs, "steps": step,
           "train_queries": len({r["qid"] for r in rows}), "pairs": len(rows), "batch_size": B,
           "trainable_params": sum(p.numel() for p in params), "total_params": sum(p.numel() for p in merged.parameters()),
           "seconds": round(dur, 1), "pairs_per_sec": round(step * B / dur, 2), "peak_mps_driver_gb": round(peak / 1e9, 2),
           "peak_rss_gb": round(peak_rss / 1e9, 2), "swap_start_gb": round(swap0 / 1e9, 2), "swap_end_gb": log[-1]["swap_gb"],
           "checkpoint_mb": round(size / 1e6, 1), "device": dev, "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
           "software": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                        "python": platform.python_version(), "macos": platform.mac_ver()[0]}, "log": log}
    p = RESULTS / "training" / f"{name.replace('/', '_')}.json"
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(rec, indent=1))
    print("DONE", name, f"{dur:.0f}s", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True); a.add_argument("--exp", required=True, choices=["E1", "E2", "E3", "E4", "E2f"])
    a.add_argument("--lr", type=float, required=True); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, default=1); a.add_argument("--n-queries", type=int); a.add_argument("--max-steps", type=int)
    a = a.parse_args(); cfg = config(); e = cfg["experiments"][a.exp]
    train(a.name, e["method"], e["negatives"], a.lr, a.seed, a.epochs, a.n_queries, cfg, a.max_steps)
