# After Phase 4

**Recommended next: repeat the difficulty comparison with difficulty measured on each model's own scale.** Nothing has been started. It needs approval.

## Decisions

| Hypothesis | Decision | What it allows |
|---|---|---|
| H1, false negatives | **INCONCLUSIVE** | No claim. Needs longer training and, in the end, human labels |
| H2, semantic difficulty | **CONDITIONAL GO** | "Very hard negatives hurt MiniLM on FiQA at matched length." Not a general claim |
| H3, length | **GO** | Length is one cause of the damage, on two datasets and two models. Not "the primary cause" |

## Recommended experiment

**Question:** does BGE also lose quality when its negatives are as hard for BGE as D4 was for MiniLM?

| Design choice | Proposal | Why |
|---|---|---|
| Difficulty | Each model's own scale, so each model has its own matched rows | The shared scale gave BGE 0.89 and MiniLM 1.17 |
| Arms | D1, D3, D4, D5 and D6 (very hard, higher risk) | D3 to D6 form a complete 2×2 and test the interaction. D2 added little |
| Extra balance | Query words found, in D3 and D4 | The main remaining confound |
| Steps | At least 300 (four passes at the current size) | Otherwise a missing effect is again INCONCLUSIVE |
| Everything else | Unchanged | Comparable with this phase |

**Check before training:** whether enough rows can fill all five arms. D6 alone would cut the current rows from 2,629 to 2,109, below this phase's minimum of 2,500. If too few remain, drop D5 and D6 and test difficulty only.

**Time:** about 4 to 5 hours of training for 30 runs on the Mac mini, scaled from this phase, plus matching and scoring.

**If BGE also loses quality**, H2 would hold in two models and be worth testing on another dataset. **If it does not**, sensitivity to very hard negatives depends on the model, which is also a useful result.

## Independent evidence

FiQA test has been used in four phases, and ANTIQUE test once. A confirmatory H2 experiment needs a new dataset, chosen on training data only. NFCorpus is unsuitable because its risk estimates are unreliable.

## Waiting

| Work | Waits for |
|---|---|
| Human labels for D3 and D5 pairs, ideally by another team | The complete draft of Paper 1 |
| A new sampling method or loss | Evidence that an arm beats the frozen model. None does on dense nDCG@10 |
| Papers 2 and 3, GRPO, larger models | Not part of this phase |

## What could be published

A controlled comparison of negative length, difficulty and estimated risk in small dense retrievers. The separate facts are known ([P4_LITERATURE_REVIEW.md](P4_LITERATURE_REVIEW.md)). Our targeted search found no experiment that varies one factor while matching the others, which does not show that none exists. A systematic search must come before any novelty claim.
