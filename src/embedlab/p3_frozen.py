"""Frozen embeddings and dev scores, needed for matching: python -m embedlab.p3_frozen DATASET MODEL"""
import sys, time
from .evaluate import score
from .p2 import model_cfg
from .p3 import tag

if __name__ == "__main__":
    ds, m = sys.argv[1:3]; c, t = model_cfg(m), time.time()
    r = score(tag(m, ds, "frozen"), c["model"], ds, "dev", c, save=False)[0]; print("FROZEN", ds, m, r, f"{time.time() - t:.0f}s", flush=True)
