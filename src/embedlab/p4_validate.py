"""Check every finished Phase 4 run before test is scored: python -m embedlab.p4_validate [DATASET]. Writes validation_{ds}.json; exits with an error on any problem."""
import hashlib, json, sys
import numpy as np, torch
from safetensors.torch import load_file
from .data import *
from .p4 import OUT, P4, passes, rows_of, tag

if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else P4["dataset"]; rows, known, dev = rows_of(ds), load_qrels(ds, "train"), set(load_qrels(ds, "dev")); bad, out, H = [], {}, {}; nq, nd = len(load_queries(ds)), len(load_corpus(ds))
    assert not {r["qid"] for r in rows} & dev and not any(r.get(a) in known[r["qid"]] for r in rows for a in P4["arms"]), "dev query or labelled positive in the training negatives"
    for m in P4["models"]:
        frozen = np.load(RUNS / tag(m, ds, "frozen") / f"{ds}.npz")["d"]
        for s in P4["seeds"]:
            for a in P4["arms"]:
                t = tag(m, ds, a, s)
                if not (RUNS / t / f"{ds}.npz").exists(): continue
                rec = json.loads((RESULTS / "training" / f"{t.replace('/', '_')}.json").read_text()); f = CKPT / t / "model.safetensors"; w = load_file(f); z = np.load(RUNS / t / f"{ds}.npz"); h = hashlib.sha256(f.read_bytes()).hexdigest()
                ok = {"weights finite": all(torch.isfinite(x).all().item() for x in w.values()), "weights unique": h not in H, "embedding shape": z["q"].shape[0] == nq and z["d"].shape[0] == nd, "embeddings finite, unit length": bool(np.allclose(np.linalg.norm(z["d"].astype(np.float32), axis=1), 1, atol=5e-3)),
                      "moved from frozen": float((z["d"].astype(np.float32) * frozen).sum(1).mean()) < .9999, "full length": rec["steps"] == len(rows) // rec["batch_size"] * passes(len(rows)), "data and settings": (rec["pairs"], rec["lr"], rec["negatives"], rec["seed"], rec["dataset"], rec["batch_size"]) == (len(rows), float(P4["lr"]), a, s, ds, 32),
                      "on MPS, no fallback": rec["device"] == "mps" and rec["mps_fallback_env"] == "0", "loss finite": bool(np.isfinite([x["loss"] for x in rec["log"]]).all()), "dev scored": (OUT / "dev" / f"{t.replace('/', '_')}.json").exists()}
                H[h] = t; bad += [f"{t}: {k}" for k, v in ok.items() if not v]; out[t] = {"sha256": h, "seconds": rec["seconds"], "software": rec["software"], "checks": ok}
    (OUT / f"validation_{ds}.json").write_text(json.dumps({"runs": len(out), "problems": bad, "detail": out}, indent=1)); print(len(out), "runs,", len(bad), "problems", *bad, sep="\n"); sys.exit(bool(bad) or not out)
