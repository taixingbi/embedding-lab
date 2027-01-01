import json
import numpy as np, pytest
from embedlab.data import PROC, load_qrels, load_corpus, config
from embedlab.ranking import METRICS, own_metrics, paired_bootstrap, rrf, trec_metrics


def random_case(seed, ties):
    r = np.random.default_rng(seed)
    qrels, run = {}, {}
    for q in range(40):
        docs = [f"d{i}" for i in r.choice(500, 150, replace=False)]
        s = r.integers(0, 20, 150) if ties else r.random(150)
        run[f"q{q}"] = {d: float(x) for d, x in zip(docs, s)}
        qrels[f"q{q}"] = {f"d{i}": int(r.integers(1, 3)) for i in r.choice(500, r.integers(1, 15), replace=False)}
    run["q0"] = {}  # a query with no results must score 0, not be dropped
    return qrels, run


@pytest.mark.parametrize("ties", [False, True])
def test_metrics_match_pytrec_eval(ties):
    for seed in range(5):
        qrels, run = random_case(seed, ties)
        a, b = own_metrics(qrels, run), trec_metrics(qrels, run)
        assert a.keys() == b.keys() == qrels.keys()
        for q in qrels:
            for m in METRICS:
                assert a[q][m] == pytest.approx(b[q][m], abs=1e-6), (q, m)


def test_rrf_hand_computed():
    out = rrf([{"q": {"a": 2., "b": 1.}}, {"q": {"b": 9., "c": 3.}}], 60, 10)["q"]
    assert out == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})


def test_bootstrap_sign():
    x = np.zeros(200)
    r = paired_bootstrap(x, x + 1)
    assert r["lo"] == r["hi"] == 1


def test_test_labels_locked():
    with pytest.raises(PermissionError):
        load_qrels("fiqa", "test")


@pytest.mark.skipif(not (PROC / "train_triples.jsonl").exists(), reason="run embedlab.prepare first")
def test_triples_are_clean():
    rows = [json.loads(x) for x in open(PROC / "train_triples.jsonl")]
    train, dev = load_qrels("fiqa", "train"), load_qrels("fiqa", "dev")
    test = load_qrels("fiqa", "test", unlock_test=True)
    corpus = load_corpus("fiqa")
    for r in rows:
        assert r["pos"] in train[r["qid"]] and r["qid"] not in dev and r["qid"] not in test
        assert r["random"] not in train[r["qid"]] and r["bm25"] not in train[r["qid"]]
        assert corpus[r["pos"]] and corpus[r["bm25"]] and corpus[r["random"]]


def test_encoder_matches_sentence_transformers():
    from sentence_transformers import SentenceTransformer
    import torch
    from embedlab.encoder import encode, load
    name = config()["model"]
    texts = ["short", "what is an index fund? " * 40, "Bonds pay interest. " * 200, "taxes on a gift"]
    ref = SentenceTransformer(name, device="cpu").encode(texts, normalize_embeddings=True)
    for dt in (torch.float32, torch.float16):
        got = encode(*load(name, dt), texts, 512)
        assert (got * ref).sum(1).min() > 0.9995


def test_chunked_encoding_matches_single_batch():
    import torch
    from embedlab.encoder import collate, embed, embed_chunked, load
    tok, model = load(config()["model"]); model.eval()
    texts = [("stock option volatility " * n).strip() for n in (90, 3, 40, 7, 60, 1, 20)]
    with torch.no_grad():
        a = embed(model, collate(tok, texts, 256, model.device)); b = embed_chunked(tok, model, texts, 256, chunk=2)
    assert (a - b).abs().max() < 1e-4


def test_rounding_ties_follow_trec_eval():
    """Two RRF sums that are equal apart from float64 rounding: both evaluators must order them by document id."""
    hi, lo = 0.018070818070818073, 0.01807081807081807
    assert hi != lo and np.float32(hi) == np.float32(lo)
    for n in (8, 9):  # inside the top 10, and across the cut at 10
        run = {"q": {**{f"x{i}": 1.0 - i / 100 for i in range(n)}, "a": hi, "b": lo}}
        qrels = {"q": {"a": 3}}
        a, b = own_metrics(qrels, run)["q"], trec_metrics(qrels, run)["q"]
        assert all(abs(a[k] - b[k]) < 1e-6 for k in a), (n, a, b)
