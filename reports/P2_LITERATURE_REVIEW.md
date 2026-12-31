# Phase 2 literature review

Reviewed 2026-12-30, before any Phase 2 model was trained. Two searches of about 25 queries in total, plus direct downloads. This is a targeted review, not a systematic one:
there was no citation-graph search. "Not found" below means not found in this search.

**Reading depth.** The papers in the tables were opened, and the relevant sections and tables were read; none was read end to end unless noted.
*Calculated* marks our arithmetic on published tables; the authors do not make those claims. Titles and years were checked against arXiv records.
Key figures from NV-Retriever, CLEAR, ANCE and The Fusion Tax were checked a second time in the PDFs.

## Are the research questions already answered?

| Question | Status | What remains open |
|---|---|---|
| RQ1: does fusion reverse the ranking of training methods? | **Partly.** Published tables already show equal-weight fusion reordering retrievers and dense-leaning weights restoring the order | Whether *negative type alone* causes it, with model, data, loss and budget fixed |
| RQ2: do false negatives explain the damage from BM25 negatives? | **Largely, for the first half.** Filtering is known to recover part of the loss and often stay below random negatives | Separating false negatives from lexical avoidance, using accepted negatives matched on difficulty |
| RQ3: does it replicate? | Damage from hard negatives recurs across many domains, but not all | A random / BM25 / filtered comparison *trained on* NFCorpus |

Consequences for this phase: "fusion weight changes which model looks best" and "filtering recovers only part of the loss" must not be presented as new.
We added two controls (E2m and E3d in `DECISION_LOG.md`) because no paper we found has them.

## Negative sampling and fusion (RQ1)

| Paper | Objective and negatives | Retrieval and fusion | Data | Relevant finding | Difference from this study |
|---|---|---|---|---|---|
| [CLEAR](https://arxiv.org/abs/2004.13969), 2020 | Hinge loss with a BM25-residual margin; negatives from BM25 errors, ablated against random | Bi-encoder + BM25, linear | MS MARCO, TREC DL | **Closest on the intervention.** Fused MRR@10: BM25-error negatives 0.338, random 0.241 | Ablation reported after fusion only; no dense-only score or weight sweep |
| [The Fusion Tax](https://arxiv.org/abs/2610.30612), 2026 | None (five released encoders) | RRF, interpolation, CombMNZ | 7 BEIR sets, including FiQA and NFCorpus | **Closest on the outcome.** Calculated, FiQA: BGE-large is below Qwen3-0.6B alone (0.443 / 0.467) and above it under RRF (0.399 / 0.389) | Compares released encoders, not training methods |
| [Wang et al.](https://arvinzhuang.github.io/files/shuai2021interpolateDR.pdf), ICTIR 2021 | Released RepBERT and ANCE | Linear: equal, sweep, per-query oracle | MS MARCO, TREC DL | Calculated: RepBERT is below ANCE alone (0.304 / 0.330) and marginally above it at equal weight (0.3222 / 0.3208) | Whole systems differ; not RRF |
| [Patent embeddings](https://arxiv.org/abs/2605.24297), 2026 | None (released models) | Weight sweep; RRF | Patent citations | Calculated: the weakest of five dense models ranks first under RRF | Released models |
| [Know When to Fuse](https://arxiv.org/abs/2409.01357), 2024 | Contrastive, in-batch + hard | RRF, score fusion; equal and tuned | French legal | After in-domain training, untuned fusion usually hurts | Negative type not varied |
| [Analysis of Fusion Functions](https://arxiv.org/abs/2210.11934), 2022 | None | Convex combination, parametric RRF | MS MARCO, NQ, FiQA and others | RRF is sensitive to its parameters, and tuned RRF transfers poorly | No training comparison |
| [DPR](https://arxiv.org/abs/2004.04906), 2020 | Random, BM25, in-batch | Linear, dev weight | Five QA sets | BM25-only negatives trail random at top-20 (63.3 / 64.3); in-batch plus one BM25 negative is best | Negative ablation is dense-only |
| [DPR replication](https://arxiv.org/abs/2104.05740), 2021 | None (released checkpoints) | Linear, tuned | Five QA sets | A better BM25 and tuned weight reverse a published hybrid conclusion | No negative comparison |
| [Spider](https://arxiv.org/abs/2112.07708), 2021 | Self-supervised spans vs supervised DPR | Linear, fixed weight | Six QA sets | Calculated, SQuAD top-5: order reverses after fusion | Training data differs too |
| [RoC](https://aclanthology.org/2023.acl-long.746), ACL 2023 | DPR loss plus complementarity terms | Linear, dev weight | MS MARCO, NQ, Robust04 | Optimises complementarity directly | Negative type not varied |

**Counter-evidence.** [TCT-ColBERTv2](https://aclanthology.org/2021.repl4nlp-1.17.pdf) and [SPAR](https://arxiv.org/abs/2110.06918) keep the same order after fusion.
[Out-of-Domain Semantics](https://arxiv.org/abs/2201.10582) finds untuned RRF better than tuned interpolation on two collections.

**A simpler explanation to rule out.** Equal weights may just penalise whichever dense model is stronger. The reversal would then say little about negatives.
We therefore report the full weight curve and test the interaction directly.

## False negatives and lexical avoidance (RQ2)

| Paper | Objective and negatives | Data | Relevant finding | Difference from this study |
|---|---|---|---|---|
| [WebFAQ 2.0](https://arxiv.org/abs/2602.17327), 2026 | MNR or MarginMSE; random, reranked BM25 top 4, cross-encoder denoised | WebFAQ, MIRACL-HN, Mr. TyDi | **Same three arms.** Calculated: denoising recovers 55–94% of the loss and stays below random | Filtering also changes difficulty; no lexical test |
| [Penha & Hauff](https://arxiv.org/abs/2204.10558), 2022 | Cross-entropy; random, BM25, bi-encoder | Three dialogue sets | **Closest in intent.** Tests false negatives against rival hypotheses and finds most support for false negatives. Yet few turned up in a small hand check of BM25 negatives, and denoised BM25 stays below random | "Denoising" lowers difficulty; rivals do not include lexical avoidance |
| [Sinha et al.](https://arxiv.org/abs/2603.20990), 2026 | MNR; BM25, dense, LLM, mixtures | MS MARCO to 11 BEIR sets | **Closest on the lexical variable.** Query-term coverage tracks which negatives transfer; BM25 is worst | Correlational; no trained random arm |
| [NV-Retriever](https://arxiv.org/abs/2407.15831), 2024 | Contrastive, 4 filtered negatives | NQ, HotpotQA, FiQA | FiQA: BM25 0.392, random 0.447. NQ: BM25 0.531, random 0.512 | BM25 loses on FiQA even with a score filter; not FiQA-only training |
| [ANCE](https://arxiv.org/abs/2007.00808), 2020 | NLL; random, BM25, self-mined | MS MARCO, NQ, TriviaQA | Top-100 overlap with BM25 is lowest for BM25-negative training (11.9%, against 17.4% for ANCE) | Consistent with avoidance but confounded; no random-only row |
| [STAR/ADORE](https://arxiv.org/abs/2104.08051), 2021 | Pairwise; random, static, dynamic | MS MARCO, TREC DL | BM25 negatives gain MRR@10 and lose recall. Blames *static* negatives | A third explanation, besides false negatives and lexical avoidance |
| [RocketQA](https://arxiv.org/abs/2010.08191), 2020 | Cross-batch, cross-encoder denoising | MS MARCO, NQ | Denoised hard negatives *beat* the easy baseline (36.4 / 33.3) | Dense-mined negatives, far more data |
| [RLHN](https://arxiv.org/abs/2505.16967), 2025 | InfoNCE, 7 negatives, LLM relabelling | 16 BEIR sets | Removing false negatives, E5-base: FiQA 0.439 → 0.445, NFCorpus 0.378 → 0.382 | No random arm |
| [ARHN](https://arxiv.org/abs/2604.11092), 2026 | LLM filtering or relabelling | 16 BEIR sets | Filtering alone: FiQA 0.439 → 0.441, NFCorpus 0.378 → 0.374 | No random arm |
| [GPL](https://arxiv.org/abs/2112.07577), 2021 | MarginMSE on cross-encoder labels | FiQA and 5 others | FiQA: hard negatives alone hurt (28.7 → 26.0); soft labels rescue them (32.8) | Synthetic queries; dense-mined negatives |

**Background, skimmed:** [debiased contrastive learning](https://arxiv.org/abs/2007.00224) and [hard-negative contrastive learning](https://arxiv.org/abs/2010.04592) correct for
unlabelled positives in the loss; [SimANS](https://arxiv.org/abs/2210.11773) samples negatives that score near the positive. None isolates BM25 negatives.

**What would and would not support lexical avoidance.** Damage left after filtering does not establish it: missed false negatives, difficulty or static negatives would leave the
same trace. Stronger evidence is a gap between lexical and non-lexical negatives matched on difficulty, together with lower ranks for *relevant* documents that BM25 finds.

## Benchmark contamination

- **FiQA is in BGE's published training collection** (all 5,500 train queries; no dev or test queries). NFCorpus is not in it. RLHN and ARHN train on that collection, so their FiQA figures are not zero-shot.
- For `bge-small-en-v1.5` itself, no FiQA or NFCorpus training is disclosed, and the disclosure is incomplete.
- We found no measurement of how much FiQA or NFCorpus exposure inflates scores.

## Narrowest claims still open

1. With model, data, loss and budget fixed, switching from random to BM25 negatives changes the sign of the method difference between equal-weight and tuned fusion, across datasets and models.
2. With negatives a reranker accepts, matched on difficulty and count, BM25 origin still lowers dense quality and specifically demotes relevant documents that BM25 finds.

Neither may be called novel without a systematic search.

## Added 2026-12-31, after the results: document length

The results point to length bias, which the review above did not cover. Two quick searches found:

- Dense retrievers tend to prefer short documents: [Fayyaz et al., 2025](https://arxiv.org/abs/2503.05037).
- Similarity function and training length range affect length preference: [GTR](https://arxiv.org/abs/2112.07899), citing BEIR; [Length is a Curse and a Blessing](https://arxiv.org/abs/2310.16193).
- No study was found that attributes damage from BM25 negatives to a length gap between negatives and positives.

Only search summaries were read. **A proper search on this point is required before any claim.**
