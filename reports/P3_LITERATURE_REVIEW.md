# Phase 3 literature review: length bias and negatives

**The general mechanism is already known, so we should not claim it.** A surface difference between positives and mined negatives can become a retriever shortcut
([Huang et al., 2026](https://arxiv.org/abs/2604.06163)). What we did not find is that test for *document length* in a dense retriever. "Not found" means not found in this search.

Reviewed 2026-12-31: about 20 web queries, 29 arXiv field queries, and citation lists of four papers. This is targeted, not systematic. Titles and first authors were checked against arXiv records. Reading depth is given for each paper.

| Question | Status |
|---|---|
| Do dense retrievers have a length preference? | **Yes, already shown.** Usually for shorter documents; it varies with model and similarity function |
| Does training data induce it? | **Shown for other surface features** (fluency, evidence position, an injected token) and for length in older text matching. No direct test found for document length in dense retrievers |
| Is BM25 or hard-negative mining tied to a length imbalance? | **Not found** |
| Do mitigations exist? | **Yes, for length in general.** No evaluation of length-matched mined negatives found |

## The starting paper

[Collapse of Dense Retrievers](https://arxiv.org/abs/2503.05037) (Fayyaz et al., 2025; main bias sections read, appendix skimmed)

- It pairs an evidence sentence alone with the same sentence plus the rest of its document. Every model shown prefers the short version (six dense models, plus ColBERTv2 and ReasonIR-8B).
- With several biases combined, the evidence document wins less than 10% of the time.
- **It does not attribute the length preference to training data.** The authors conjecture that pooling compresses long documents. It does not analyse negative length or mining.

## Closest prior work

| Paper | Read | Finding | How ours differs |
|---|---|---|---|
| [Huang et al., 2026](https://arxiv.org/abs/2604.06163) | Main sections, two appendices | Changing only the negatives changes preference for LLM-written text. BM25 negatives drawn only from other queries' positives remove it, so the pool rather than the mining is responsible | Fluency and term specificity, not length |
| [Jiang et al., 2022](https://arxiv.org/abs/2109.02431) | Main text | Text-matching models exploit length divergence between classes; rebalancing the training data helps in almost all cases | Classifiers, not dense retrieval; no mining comparison |
| [Sinha et al., 2026](https://arxiv.org/abs/2603.20990) | Abstract, setup, one table | After MS MARCO training, FiQA scores are far lower with BM25 than dense-mined negatives (E5-base 0.158 against 0.326) | **The FiQA harm is therefore not new.** They study lexical coverage; no length analysis found |
| [Yu et al., 2026](https://arxiv.org/abs/2605.26578) | Abstract, training setup | Evidence position in training data steers position bias. Batches come from one length bin | Position, not length |
| [Valentini et al., 2026](https://arxiv.org/abs/2606.02814) | Injection experiment | A token placed mostly in positives becomes a query-independent prior, with BM25 negatives and length-matched documents | Token, not length; learned priors often favour *longer* documents, including on FiQA |

## Evidence on length preference

- [BEIR](https://arxiv.org/abs/2104.08663) (results, appendix H): with everything else fixed, cosine similarity prefers shorter documents and dot product longer ones. We use cosine.
- [Length is a Curse and a Blessing](https://arxiv.org/abs/2310.16193) (abstract, main results): lengthening texts by repetition inflates their similarity; behaviour depends on training length range.
- [Length-Induced Embedding Collapse](https://arxiv.org/abs/2410.24200) (abstract, retrieval analysis): blames self-attention. This is an architectural rival to H3.
- [Late-interaction notes](https://arxiv.org/abs/2603.26259) (one section): one modern single-vector model shows *no* significant length bias.
- [Form Bias survey](https://arxiv.org/abs/2612.24877) (length and mechanism sections): calls training data the best-supported cause of such biases but lists no length study.

## Rival explanations for the damage

- **False negatives.** [RocketQA](https://arxiv.org/abs/2010.08191) (excerpts) found about 70% of inspected top-ranked unlabelled passages relevant. [Thakur et al.](https://arxiv.org/abs/2505.16967) (abstract) gain 0.7 to 1.4 points by relabelling. [Cai et al.](https://arxiv.org/abs/2209.05072) (excerpts) treat it as pooling bias.
- **Static negatives.** [Zhan et al., 2021](https://arxiv.org/abs/2104.08051) (excerpts) show instability with no reference to length.
- **Position and truncation.** [Coelho et al., 2024](https://arxiv.org/abs/2404.04163) (abstract): embeddings favour the start of documents, and fine-tuning worsens it. Losses on long documents may partly be this.

## BM25 itself does not imply long negatives

[Lv and Zhai, 2011](https://timan.cs.illinois.edu/czhai/pub/cikm11-bm25.pdf) (excerpts) show BM25 can *over*-penalise very long documents, and larger `b` penalises them more.
Our own sweep agrees: the FiQA gap exists at `b=0.4` and nearly vanishes at `b=0.75` ([P3_NEGATIVE_AUDIT.md](P3_NEGATIVE_AUDIT.md)).

## Existing mitigations

- Length-grouped batches in [M3-Embedding](https://arxiv.org/abs/2402.03216) (one passage), used for efficiency.
- Rebalanced training data (Jiang et al.), and inverse-propensity sampling for length shortcuts in sentence embeddings, [DebCSE](https://arxiv.org/abs/2309.07396) (abstract, introduction).
- Balancing surface features when sampling negatives (Huang et al.). **Length-aware negative sampling would be a direct application of this idea.**

## What could still be claimed

At most: *a factorial test of negative source and document length in dense retriever training, scored by relevant-document length.* That is a specific case of a known mechanism, not a new one.

Before any novelty claim, check "Reducing the Length Divergence Bias for Textual Matching Models via Alternating Adversarial Training" (seen by title only) and ACM-only papers, which this search covers poorly.
