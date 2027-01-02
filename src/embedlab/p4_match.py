"""Phase 4B-4D data: candidates by difficulty band and length, reranker scores, arms, balance. Train labels only.

python -m embedlab.p4_match pool | score | build | diagnose  [DATASET]      pool, build, diagnose: CPU; score: reranker on MPS, resumable
"""
import json, sys, time
import numpy as np
from .data import *
from .p2 import P2, rows_of as p2_rows, tag as p2_tag
from .p3_audit import MAXLEN, dist, spearman, token_lengths
from .p3_match import overlap, smd
from .p4 import OUT, P4, passes, rows_of, triples

B, ARMS, C = P4["bands"], tuple(P4["arms"]), P4["candidates"]


class Space:
    """Lengths and the difficulty scale of one dataset. 0 = random document, 1 = average labelled positive, both on training rows."""
    def __init__(self, ds):
        self.c = load_corpus(ds); self.ids = list(self.c); self.di = {d: i for i, d in enumerate(self.ids)}; self.qi = {q: i for i, q in enumerate(load_queries(ds))}
        self.full, _ = token_lengths(list(self.c.values())); self.seen = np.minimum(self.full, MAXLEN); self.rows = p2_rows(ds); self.train = load_qrels(ds, "train")
        self.emb = {m: [np.load(RUNS / p2_tag(m, ds, "frozen") / f"{ds}.npz")[k].astype(np.float32) for k in "qd"] for m in P2["models"]}
        self.Q, self.pos = np.array([self.qi[r["qid"]] for r in self.rows]), np.array([self.di[r["pos"]] for r in self.rows]); rd = np.random.default_rng(0).integers(0, len(self.ids), len(self.rows))
        self.lo = {m: float(self.sim(m, self.Q, rd).mean()) for m in self.emb}; self.hi = {m: float(self.sim(m, self.Q, self.pos).mean()) for m in self.emb}

    def sim(self, m, q, d):
        return np.einsum("ij,ij->i", self.emb[m][0][q], self.emb[m][1][d])

    def scaled(self, m, s):
        return (s - self.lo[m]) / (self.hi[m] - self.lo[m])

    def pairs(self, q, d):
        return np.mean([self.scaled(m, self.sim(m, q, d)) for m in self.emb], 0)

    def all(self, q):
        return np.mean([self.scaled(m, D @ Qm[q]) for m, (Qm, D) in self.emb.items()], 0)


def lexical(ds, qids):
    from .p2_negatives import bm25_top
    return bm25_top(ds, qids, C["bm25_depth"])


def pool(ds):
    """Per row and band: unlabelled documents of the positive's length. Half come from BM25's list when it has enough, so both risk levels can be found among lexical matches."""
    S = Space(ds); rng = np.random.default_rng(C["seed"]); top = lexical(ds, sorted({r["qid"] for r in S.rows})); text = np.array([norm(t) for t in S.c.values()], object); out, avail = [], {b: [] for b in B}
    for i, r in enumerate(S.rows):
        v, L = S.all(S.Q[i]), S.seen[S.pos[i]]; ok = np.abs(S.seen / L - 1) <= P4["length_tolerance"]; known = S.train[r["qid"]]; bad = {text[S.di[d]] for d in known}; bm = top[r["qid"]]; rec = {"row": i, "qid": r["qid"], "pos": r["pos"]}
        for b, (lo, hi) in B.items():
            j = np.flatnonzero(ok & (v >= lo) & (v <= hi)); avail[b].append(len(j)); n = C[b]
            lex = sorted((x for x in j if S.ids[x] in bm), key=lambda x: -bm[S.ids[x]])[: n - n // 3 if b in ("hard", "very_hard") else 0]
            rest = rng.permutation(np.setdiff1d(j, lex))
            pick = [x for x in [*lex, *rest[: n + 5]] if S.ids[x] not in known and text[x] and text[x] not in bad][:n]
            pick = [pick[k] for k in rng.permutation(len(pick))]     # scoring order does not depend on the source
            rec[b] = [[S.ids[x], round(float(v[x]), 4), int(S.seen[x]), round(float(bm.get(S.ids[x], 0.)), 3)] for x in pick]
        out.append(rec)
    (RUNS / "p4").mkdir(parents=True, exist_ok=True); (RUNS / "p4" / f"pool_{ds}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out)); OUT.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": ds, "rows": len(out), "scale": {"random_mean": S.lo, "positive_mean": S.hi}, "documents_available": {b: dist(a) | {"rows_with_any": round(float(np.mean(np.array(a) > 0)), 4)} for b, a in avail.items()},
           "rows_with_all_bands": round(float(np.mean([all(x[b] for b in B) for x in out])), 4), "pairs_to_score": {b: sum(len(x[b]) for x in out) for b in B}}
    (OUT / f"pool_{ds}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


def load_pool(ds):
    return [x for x in (json.loads(l) for l in open(RUNS / "p4" / f"pool_{ds}.jsonl")) if all(x[b] for b in B)]


def low(s, p):
    return s <= p - P4["risk"]["margin"] and s < 0


def score(ds, limit=None):
    """Hard band first, in steps until a row has both risk levels; the other bands only for such rows. Stops early after `limit` minutes and keeps what it has."""
    from .p2_negatives import Judge
    J, R, t = Judge(ds), load_pool(ds), time.time(); J([(x["qid"], x["pos"]) for x in R]); g = lambda x, d: J.cache.get(f"{x['qid']}|{d}"); (a, b), (a2, b2) = P4["positive_logit"], P4["extension"]["positive_logit"]; inside = lambda x: a <= g(x, x["pos"]) <= b; M = [x for x in R if inside(x)]; E = [x for x in R if not inside(x) and a2 <= g(x, x["pos"]) <= b2]
    R = [M[i] for i in np.random.default_rng(C["seed"]).permutation(len(M))]; main = len(R); R += [E[i] for i in np.random.default_rng(C["seed"] + 1).permutation(len(E))]; limit = float(limit or 1e9) * 60; n = 0; step = P4["score_step"]
    def has(x, band, ok):
        return any((s := g(x, d[0])) is not None and ok(s, g(x, x["pos"])) for d in x[band])
    def rounds(part, band, done):
        for i in range(0, C[band], step[band]):
            part_open = [x for x in part if not done(x)]; J([(x["qid"], d[0]) for x in part_open for d in x[band][i:i + step[band]]])
        return [x for x in part if done(x)]
    starts = [*range(0, main, 500), *range(main, len(R), 250)]
    for k, end in zip(starts, [*starts[1:], len(R)]):
        if k >= main and n >= P4["extension"]["target_rows"]: print("TARGET reached"); break
        part = R[k:end]; keep = rounds(part, "hard", lambda x: has(x, "hard", low) and has(x, "hard", lambda s, p: s >= p)); keep = rounds(keep, "very_hard", lambda x: has(x, "very_hard", low))
        J([(x["qid"], d[0]) for x in keep for b in ("easy", "medium") for d in x[b]]); n += len(keep); print(f"SCORED {k + len(part)} of {main} planned rows (+{len(R) - main} in reserve), {n} can fill every arm, {time.time() - t:.0f}s", flush=True)
        if time.time() - t > limit: print("LIMIT"); break


def second(ds):
    """A second, independently trained cross-encoder on the matched rows: does it agree about which negatives are risky? Not ground truth either."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .audit_negatives import CACHE, rerank
    local = next((CACHE / "models--cross-encoder--ms-marco-MiniLM-L6-v2" / "snapshots").iterdir()); tok = AutoTokenizer.from_pretrained(local); model = AutoModelForSequenceClassification.from_pretrained(local, dtype=torch.float16).to("mps").eval()
    R, c, q = rows_of(ds), load_corpus(ds), load_queries(ds); J = json.loads((RUNS / "p2" / f"judge_{ds}.json").read_text()); pick = [R[i] for i in np.sort(np.random.default_rng(5).choice(len(R), min(len(R), 3000), replace=False))]
    A = ["pos"] + [a for a in ARMS if all(a in r for r in pick)]; s = {a: rerank(tok, model, [(q[r["qid"]], c[r[a]]) for r in pick]) for a in A}; f = {a: np.array([J[f"{r['qid']}|{r[a]}"] for r in pick]) for a in A}; x, y = (np.concatenate([v[a] - v["pos"] for a in A[1:]]) for v in (f, s))
    rec = {"dataset": ds, "rows": len(pick), "second_model": "cross-encoder/ms-marco-MiniLM-L6-v2", "spearman_of_margins": round(spearman(x, y), 3), "at_or_above_positive": {a: {"reranker": round(float((f[a] >= f["pos"]).mean()), 3), "second": round(float((s[a] >= s["pos"]).mean()), 3)} for a in A[1:]}, "both_margins_spearman_by_arm": {a: round(spearman(f[a] - f["pos"], s[a] - s["pos"]), 3) for a in A[1:]}}
    (OUT / f"agreement_{ds}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


def balanced(pairs, gap, feats, rounds=30, weight=40.):
    """One (D3, D5) pair per row: close within the row, and with group means of D5 - D3 near zero on every feature. Uses features only, never an outcome."""
    F = [np.array([feats(b) for _, b in p]) - np.array([feats(a) for a, _ in p]) for p in pairs]; G = [np.array([gap(a, b) for a, b in p]) for p in pairs]; k = [int(g.argmin()) for g in G]; n = len(pairs)
    sd = np.std([feats(d) for p in pairs for d in p[0]], 0); F = [f / sd for f in F]; tot = np.sum([f[i] for f, i in zip(F, k)], 0)
    for _ in range(rounds):
        moved = 0
        for r in range(n):
            rest = tot - F[r][k[r]]; cost = G[r] / n + weight * (((rest + F[r]) / n) ** 2).sum(1); j = int(cost.argmin())
            if j != k[r]: k[r], moved = j, moved + 1
            tot = rest + F[r][k[r]]
        if not moved: break
    return [p[i] for p, i in zip(pairs, k)]


def build(ds):
    J = json.loads((RUNS / "p2" / f"judge_{ds}.json").read_text()); S = Space(ds); R, seen_rows, out, why = load_pool(ds), 0, [], {}; todo = []
    core = [a for a in ARMS if a in P4["core"]]; mid = {b: sum(v) / 2 for b, v in B.items()}; tol = np.log(1 + P4["length_tolerance"])
    for x in R:
        g = lambda d: J.get(f"{x['qid']}|{d}"); p = g(x["pos"])
        if p is None or not P4["extension"]["positive_logit"][0] <= p <= P4["extension"]["positive_logit"][1] or all(g(d[0]) is None for d in x["hard"][:P4["score_step"]["hard"]]): continue
        seen_rows += 1; L = None; cand = {}
        for a in ARMS:
            b, risk = P4["arms"][a]; cand[a] = [d for d in x[b] if g(d[0]) is not None and (low(g(d[0]), p) if risk == "low" else g(d[0]) >= p)]
        miss = [a for a in core if not cand[a]]
        if miss: why["+".join(miss)] = why.get("+".join(miss), 0) + 1; continue
        # D3 and D5: the pair closest in difficulty, visible length and BM25 score
        gap = lambda a, b: abs(a[1] - b[1]) / .2 + abs(np.log(a[2] / b[2])) / tol + abs(np.log1p(a[3]) - np.log1p(b[3])) / 3
        todo.append((x, cand))
    q = lambda x, d: [float(S.sim(m, [S.qi[x["qid"]]], [S.di[d[0]]])[0]) for m in S.emb]
    pairs = [[(a + q(x, a), b + q(x, b)) for a in c["D3"] for b in c["D5"]] for x, c in todo]; chosen = balanced(pairs, gap, lambda d: (d[1], d[4], d[5], np.log(d[2]), np.log1p(d[3])))
    for (x, cand), (d3, d5) in zip(todo, chosen):
        near = lambda a: min(cand[a], key=lambda d: abs(d[1] - mid[P4["arms"][a][0]]) / .2 + abs(np.log(d[2] / d3[2])) / tol)
        sel = {"D1": near("D1"), "D2": near("D2"), "D3": d3, "D4": near("D4"), "D5": d5} | ({"D6": near("D6")} if cand["D6"] else {})
        out.append({"row": x["row"], "qid": x["qid"], "pos": x["pos"], **{a: d[0] for a, d in sel.items()}})
    (PROC / triples(ds)).write_text("".join(json.dumps(r) + "\n" for r in out))
    rec = {"dataset": ds, "rows_total": len(p2_rows(ds)), "rows_with_all_bands": len(R), "rows_scored": seen_rows, "kept_rows": len(out), "kept_queries": len({r["qid"] for r in out}), "queries_total": len({r["qid"] for r in p2_rows(ds)}), "passes": passes(len(out)), "steps": len(out) // 32 * passes(len(out)),
           "rows_with_D6": sum("D6" in r for r in out), "dropped_because_missing": dict(sorted(why.items(), key=lambda z: -z[1])[:12])}
    (OUT / f"matching_{ds}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


def diagnose(ds):
    from .analyze import bm25s_tokens
    S, R = Space(ds), rows_of(ds); J = json.loads((RUNS / "p2" / f"judge_{ds}.json").read_text()); top = lexical(ds, sorted({r["qid"] for r in R})); qs = load_queries(ds); q = np.array([S.qi[r["qid"]] for r in R]); text = {d: norm(t) for d, t in S.c.items()}
    class T: stop, stem = config()["bm25"]["stopwords"], __import__("Stemmer").Stemmer("english")
    arms = [a for a in ARMS if all(a in r for r in R)]; sets = {"pos": [r["pos"] for r in R], **{a: [r[a] for r in R] for a in arms}, "original_bm25": [S.rows[r["row"]]["bm25"] for r in R], "original_random": [S.rows[r["row"]]["random"] for r in R]}
    uq = sorted({r["qid"] for r in R}); qt = dict(zip(uq, map(set, bm25s_tokens(T, [qs[x] for x in uq])))); ud = sorted({d for v in sets.values() for d in v}); dt = dict(zip(ud, map(set, bm25s_tokens(T, [S.c[d] for d in ud]))))
    F, A = {}, {}; rr = lambda n: np.array([J.get(f"{r['qid']}|{d}", np.nan) for r, d in zip(R, n)]); P = rr(sets["pos"])
    for a, n in sets.items():
        j = np.array([S.di[d] for d in n]); s = rr(n); bm = np.array([top[r["qid"]].get(d, 0.) for r, d in zip(R, n)]); k = ~np.isnan(s)
        F[a] = {"log_tokens_seen": np.log(S.seen[j]), "log_tokens_full": np.log(S.full[j]), "difficulty": S.pairs(q, j), **{f"sim_{m}": S.sim(m, q, j) for m in S.emb}, "reranker": s, "bm25_score": bm, "query_terms_in_doc": np.array([len(qt[r["qid"]] & dt[d]) / max(1, len(qt[r["qid"]])) for r, d in zip(R, n)])}
        A[a] = {x: dist(v[~np.isnan(v)]) for x, v in F[a].items() if "log" not in x} | {"tokens_seen": dist(S.seen[j]), "tokens_full": dist(S.full[j]), "truncated": round(float((S.full[j] > MAXLEN).mean()), 3), "in_bm25_top1000": round(float((bm > 0).mean()), 3), "distinct_docs": len(set(n)),
                "margin_below_positive": dist((P - s)[k]), "suspected_false_negative": round(float((s >= P)[k].mean()), 3), "reranker_prob_over_half": round(float((s > 0)[k].mean()), 3), "scored_share": round(float(k.mean()), 3), "known_positive": sum(d in S.train[r["qid"]] or text[d] in {text[p] for p in S.train[r["qid"]]} for r, d in zip(R, n)) if a != "pos" else None}
    ps = [("D2", "D1"), ("D3", "D2"), ("D4", "D3"), ("D4", "D1"), ("D5", "D3"), ("D1", "pos"), ("D3", "pos"), ("D5", "pos"), ("D4", "original_bm25")] + ([("D6", "D4")] if "D6" in arms else []); clean = lambda a, b, x: (F[a][x][~np.isnan(F[a][x])], F[b][x][~np.isnan(F[b][x])])
    bal = {f"{a}-{b}": {x: {"smd": round(smd(*clean(a, b, x)), 3), "overlap": round(overlap(*clean(a, b, x)), 3)} for x in F[a]} for a, b in ps}; G = P4["balance"]; core = P4["core"]
    Ls = {f"{a}-{b}": round(smd(F[a]["log_tokens_seen"], F[b]["log_tokens_seen"]), 3) for i, a in enumerate(core) for b in core[:i]}
    ag = json.loads((OUT / f"agreement_{ds}.json").read_text())["at_or_above_positive"]; gate = {"length_smd": Ls, "steps": len(R) // 32 * passes(len(R)), "second_model_risk_gap_D5-D3": round(ag["D5"]["second"] - ag["D3"]["second"], 3), "difficulty_smd_D5-D3": bal["D5-D3"]["difficulty"]["smd"], "rows": len(R)}; gate["H2_length_ok"] = all(abs(v) <= G["max_length_smd"] for k, v in Ls.items() if "D5" not in k); gate["H1_ok"] = abs(Ls["D5-D3"]) <= G["max_length_smd"] and abs(gate["difficulty_smd_D5-D3"]) <= G["max_difficulty_smd"]; gate["rows_ok"] = len(R) >= G["min_rows"]; gate["risk_agrees"] = gate["second_model_risk_gap_D5-D3"] >= P4["risk_agreement"]
    (OUT / f"balance_{ds}.json").write_text(json.dumps({"dataset": ds, "rows": len(R), "gate": gate, "arms": A, "balance": bal}, indent=1)); print(json.dumps(gate))
    for a, v in A.items(): print(a, "diff", v["difficulty"]["p50"], "seen", v["tokens_seen"]["p50"], "rr", v["reranker"]["p50"], "sfn", v["suspected_false_negative"], "p>.5", v["reranker_prob_over_half"], "terms", v["query_terms_in_doc"]["p50"], "bm1000", v["in_bm25_top1000"], "distinct", v["distinct_docs"], "known", v["known_positive"])
    for k, v in bal.items(): print(k, {x: y["smd"] for x, y in v.items()})


if __name__ == "__main__":
    a = sys.argv[2:] or [P4["dataset"]]; {"pool": pool, "score": score, "build": build, "second": second, "diagnose": diagnose}[sys.argv[1]](*a)
