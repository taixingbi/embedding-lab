# Literature review

Scope: methods relevant to adapting a small dense retriever to one domain and combining it with BM25.
Reading depth is marked, because it limits what can be claimed: **[T]** paper text read for the cited result,
**[A]** abstract, search extract or partial text only, **[K]** background knowledge, not re-checked in this pilot.

## Summary

Fine-tuning an embedding model on domain data with mined hard negatives is well established, including on FiQA.
Published results also show that it can lower effectiveness. The narrower question of how the *choice of negatives*
changes the gain left after BM25 fusion was not isolated in any paper we read. That is a candidate gap, not a
demonstrated one: the search was a few hours of work and not a systematic review.

## What is already known

### Domain-specific adaptation

- **Tamber et al. 2025** (arXiv:2502.19712) [T]. Standard InfoNCE fine-tuning can reduce effectiveness even in-domain.
  On FiQA, contrastive fine-tuning moved BGE from 40.6 to 39.5 nDCG@10, GTE from 48.7 to 45.1 and Arctic from 42.5 to 41.8.
  Listwise distillation from a cross-encoder moved BGE to 44.8. They train on synthetic queries, whereas we use FiQA's human ones.
- **FinMTEB / Fin-E5** (EMNLP 2025, arXiv:2502.10990) [A]. A 64-dataset finance benchmark and an adapted 7B model.
- **BAM embeddings** (arXiv:2411.07142) [A]. Finance retrieval; reports hard negative mining and data scale as its two main sources of gain.
- **GPL** (arXiv:2112.07577) [K] and **remined GPL** (arXiv:2501.14434) [A]. Unsupervised adaptation by pseudo-labelling; refreshing the negatives helps on most BEIR datasets.

### Contrastive learning and hard negatives

- **DPR, ANCE, RocketQA** [K]. BM25 negatives, model-mined negatives and cross-encoder denoising, respectively.
- **RLHN** (Thakur et al. 2025, arXiv:2505.16967) [T]. LLM relabelling of false negatives in the BGE training collection improves
  retrievers by 0.7–1.4 nDCG@10 points on BEIR. Its Table 1 lists FiQA-2018 with 5,500 training queries, of which 3,632 (66%)
  were flagged as having at least one false hard negative at stage 1 and 1,833 (33%) at the stricter stage 2.
- **NV-Retriever** (arXiv:2407.15831) [A]. Filters candidates that score too close to the positive.
- **Enterprise hard negatives** (arXiv:2505.18366) [T]. Embedding-geometry selection for rerankers; evaluates on FiQA.

### Lexical-aware negatives

- **Sinha et al. 2026** (arXiv:2603.20990) [T]. Compares BM25, dense and LLM-generated negatives on MS MARCO and measures transfer
  to 11 BEIR datasets. BM25 negatives transfer worst for all three encoders. FiQA nDCG@10 with E5: BM25 .158, dense .326, LLM .319.
  This directly overlaps with any claim that lexical hardness is a poor proxy for training value.
- **CLEAR** (arXiv:2004.13969) [T, abstract and introduction]. Trains the dense model on the residual of the lexical model, so optimising for the hybrid is not new either.
- **On Complementarity Objectives for Hybrid Retrieval** (ACL 2023) [A]. Argues CLEAR's objective is incomplete and proposes a ratio-of-complementarity objective.

### Dense and hybrid retrieval

- **The Fusion Tax** (arXiv:2610.30612) [T, partial]. Fusion ranks relevant documents below the better component on 13–48% of queries. RRF is
  weakest where the dense retriever is clearly stronger. All encoders are off the shelf; none is fine-tuned.
- **Know When to Fuse** (arXiv:2409.01357) [T, partial]. French legal retrieval. After in-domain training, fusion generally hurts relative to the best
  single system unless weights are tuned. **This anticipates our RQ2.** We found no comparison of negative types in it.

### Full fine-tuning, LoRA, transfer and forgetting

- **Back to Basics** (arXiv:2311.09765) [T, partial]. LoRA beats full fine-tuning out of domain by 1.6–4.6 points on BEIR and loses in domain. It
  recommends in-batch negatives unless hard negatives are well constructed.
- **LoRA vs Full Fine-tuning: An Illusion of Equivalence** (arXiv:2410.21228) [A]. LoRA's forgetting advantage depends on hyperparameters.
- **RE-AdaptIR** (arXiv:2406.14764), **domain model merging** (arXiv:2509.21966) [A]. Weight-space methods that limit forgetting.

## Novelty assessment

| Idea | Status |
|---|---|
| Domain fine-tuning of an embedding model | Not novel |
| BM25 hard negatives; false-negative filtering | Not novel |
| LoRA versus full fine-tuning for retrieval | Not novel |
| Observing that fusion helps less after in-domain training | Reported for French legal text |
| Optimising a dense model to complement BM25 | Not novel (CLEAR and successors) |
| How negative type during adaptation changes *post-fusion* gain, tested across domains | Not found in our reading; needs a systematic search |
| Measuring adaptation gain when the base model has already seen the domain's training split | Not found in our reading; methodologically useful, narrow |
