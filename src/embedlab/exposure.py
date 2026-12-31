"""Train-vs-dev dense nDCG@10: how large is the gap for a model known to have trained on the train split?"""
import json
import numpy as np
from .data import *
from .encoder import search
from .ranking import mean, trec_metrics

if __name__ == "__main__":
    sel = json.loads((RESULTS / "selection.json").read_text())["arms"]
    ids = {q: i for i, q in enumerate(load_queries("fiqa"))}; dids, out = list(load_corpus("fiqa")), {}
    for t in ["frozen", sel["E1"][0], sel["E2"][0], sel["E3"][0]]:
        z = np.load(RUNS / t / "fiqa.npz"); q, d = z["q"].astype(np.float32), z["d"].astype(np.float32); out[t] = {}
        for s in ("train", "dev"):
            qr = load_qrels("fiqa", s); qids = sorted(qr)
            out[t][s] = mean(trec_metrics(qr, search(q[[ids[x] for x in qids]], d, qids, dids, 100)))["ndcg@10"]
        print(t, out[t], flush=True)
    (RESULTS / "exposure.json").write_text(json.dumps(out, indent=1))
