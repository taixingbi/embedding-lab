"""Encoder with CLS (BGE) or mean pooling + L2 normalisation, on MPS."""
import numpy as np, torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(path, dtype=torch.float32, pooling="cls"):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, add_pooling_layer=False, dtype=dtype).to(device())
    model.pooling = pooling
    return tok, model


def embed(model, batch):
    h = model(**batch).last_hidden_state
    if getattr(model, "pooling", "cls") == "mean":
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        return F.normalize((h * m).sum(1) / m.sum(1), dim=-1)
    return F.normalize(h[:, 0], dim=-1)


def collate(tok, texts, max_len, dev):
    # Padding to a multiple of 32 bounds the number of distinct MPS graph shapes.
    b = tok(texts, truncation=True, max_length=max_len, padding=True, pad_to_multiple_of=32, return_tensors="pt")
    return {k: v.to(dev) for k, v in b.items() if k in ("input_ids", "attention_mask", "token_type_ids")}


def embed_chunked(tok, model, texts, max_len, chunk=16):
    """Same embeddings as one padded batch, but length-sorted chunks waste far less compute on padding."""
    idx = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.cat([embed(model, collate(tok, [texts[i] for i in idx[s:s + chunk]], max_len, model.device))
                     for s in range(0, len(idx), chunk)])
    return out[torch.argsort(torch.tensor(idx)).to(out.device)]


@torch.inference_mode()
def encode(tok, model, texts, max_len, token_budget=16384):
    model.eval()
    lens = np.array([min(len(x), max_len) for x in tok(texts, truncation=True, max_length=max_len)["input_ids"]])
    idx, out, i = np.argsort(-lens), np.zeros((len(texts), model.config.hidden_size), np.float32), 0
    while i < len(idx):
        n = max(1, min(256, token_budget // int(-(-lens[idx[i]] // 32) * 32)))
        sel = idx[i:i + n]
        e = embed(model, collate(tok, [texts[j] for j in sel], max_len, model.device))
        out[sel] = e.float().cpu().numpy()
        i += n
    return out


def search(q_emb, d_emb, qids, dids, k):
    dids = np.array(dids); k = min(k, len(dids)); out = {}
    for s in range(0, len(qids), 256):
        sc = q_emb[s:s + 256] @ d_emb.T
        top = np.argpartition(-sc, k - 1, axis=1)[:, :k]
        for i, q in enumerate(qids[s:s + 256]):
            out[q] = {dids[j]: float(sc[i, j]) for j in top[i]}
    return out
