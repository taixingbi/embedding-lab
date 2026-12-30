import bm25s, Stemmer
import numpy as np


class BM25:
    def __init__(self, doc_ids, texts, cfg):
        self.ids = np.array(doc_ids)
        self.stop, self.stem = cfg["stopwords"], Stemmer.Stemmer(cfg["stemmer"])
        self.model = bm25s.BM25(k1=cfg["k1"], b=cfg["b"], method=cfg["method"])
        self.model.index(self.tok(texts), show_progress=False)

    def tok(self, texts):
        return bm25s.tokenize(texts, stopwords=self.stop, stemmer=self.stem, show_progress=False)

    def search(self, qids, texts, k):
        k = min(k, len(self.ids))
        idx, sc = self.model.retrieve(self.tok(texts), k=k, show_progress=False)
        return {q: {self.ids[j]: float(s) for j, s in zip(idx[i], sc[i]) if s > 0} for i, q in enumerate(qids)}
