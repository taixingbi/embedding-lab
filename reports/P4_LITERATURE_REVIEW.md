# Phase 4 literature review: hard negatives, false negatives and difficulty

**The separate facts behind H1 and H2 are already established. What we did not find is an experiment that varies one while holding the other, and document length, fixed.**
This was a targeted search (nine queries, 2027-01-01), not a systematic review. Not finding an equivalent experiment does not show that none exists.

## Already established

| Topic | Finding | Source |
|---|---|---|
| Hard negative mining | Mined hard negatives are often unlabelled positives. Training on them without filtering lowered a dense retriever's quality; filtering with a cross-encoder fixed it | [RocketQA](https://arxiv.org/abs/2010.08191) |
| Same, with a different outcome | Mined hard negatives helped without cross-encoder filtering when the encoder was pre-trained for retrieval | [Condenser](https://arxiv.org/abs/2104.08253) |
| Semi-hard sampling | Negatives scored near the positive work better than the very top or the far tail. MS MARCO MRR@10 rose from 39.5 to 40.9 | [SimANS](https://arxiv.org/abs/2210.11773) |
| Difficulty in contrastive learning (images) | The hardest 5% of negatives were necessary and sufficient. The hardest 0.1% were unnecessary and sometimes harmful, which the authors link to same-class negatives | [Cai et al.](https://arxiv.org/abs/2010.06682) |
| False-negative debiasing | The loss can be corrected for negatives that share the anchor's class, without knowing the labels | [Chuang et al.](https://arxiv.org/abs/2007.00224) |
| Hardness and debiasing together | Hard sampling with a user-set hardness works best combined with debiasing | [Robinson et al.](https://arxiv.org/abs/2010.04592) |
| Denoised training data | LLMs flagged false negatives in up to 56% of MS MARCO training pairs. Relabelling them as positives beat removing them: for E5 (base) on five AIR-Bench domains, 0.386 against 0.374 and a default of 0.368 | [Thakur et al.](https://arxiv.org/abs/2505.16967) |
| Curriculum learning | Raising difficulty during training helps in distillation | [CL-DRD](https://arxiv.org/abs/2204.13679) |
| Fine-tuning can hurt | Standard InfoNCE fine-tuning can lower a strong retriever's quality even in its target domain | [Tamber et al.](https://arxiv.org/abs/2502.19712) |
| Negative-sampling shortcuts | Generated negatives can carry a style that the model learns instead of relevance | [When Hard Negatives Hurt](https://arxiv.org/abs/2606.01304) |

## What the closest papers do not do

| Paper | Varies difficulty? | Fixes or measures false-negative risk? | Matches document length? |
|---|---|---|---|
| SimANS | Yes, by score distance from the positive | No. It argues that the top ranks carry more risk, and does not measure it | Not mentioned in the parts we read |
| Hard Negatives, Hard Lessons | No | Yes: removes or relabels what an LLM flags. Removal also changes how hard the remaining negatives are | Not mentioned |
| Multilingual data utilisation ([Huang et al.](https://aclanthology.org/2025.emnlp-main.624)) | No | Yes, LLM filtering as one pipeline step | Not mentioned |
| When Hard Negatives Hurt | No, compares mined and generated negatives | Named as a risk, not tested | Not mentioned in the parts we read |

We read the text of these four papers for these questions; for the two read as web pages (SimANS and When Hard Negatives Hurt), only about the first third to two thirds word for word. The other sources are cited from abstracts or excerpts.

## What remains open

1. **Does difficulty hurt when estimated false-negative risk is low?** Filtering studies change both at once.
2. **Does estimated risk hurt at equal difficulty?** Same reason.
3. **Is part of either effect document length?** Hard negatives found by BM25 are longer than positives in our data (Phase 3). None of the four papers above reports matching on it.

Phase 4 tests these on small encoders. Any contribution would be the controlled comparison, not the idea that hard or false negatives can hurt. A systematic search is needed before claiming novelty.
