# Next phase

## Decisions

| Question | Decision | What to do with it |
|---|---|---|
| RQ1: fusion reverses the ranking of negative types | **NO-GO** | Stop. Report it as a failed replication and an argument for always tuning fusion weights |
| RQ2: false negatives against lexical avoidance | **CONDITIONAL GO** | Continue, with document length added as a third explanation and tested first |
| RQ3: replication | **GO** | The damage to dense retrieval is stable enough to study. Do not cite NFCorpus as evidence about false negatives |

## Recommended experiment: does length cause the damage?

**Claim to test:** on FiQA, most of the damage from BM25 negatives comes from their length, not from BM25 origin or false negatives.

| Arm | Negative | Isolates |
|---|---|---|
| E1, E2 | As now | Reference points |
| **L1** | BM25 hits matched in length to the row's positive | Removes the length gap and keeps lexical overlap |
| **L2** | Random documents matched in length to the row's BM25 negative | Adds the length gap without lexical overlap |
| **L3** | L1 plus the reranker filter | False negatives, with length held fixed |
| **L4** | E3d matched in length to L3 | Lexical overlap, with length and difficulty held fixed |

**Predictions, to be registered before training**
- Length explains most of it if L1 recovers at least half of the E2 loss *and* L2 loses clearly against E1.
- False negatives matter if L3 clearly beats L1.
- Lexical avoidance matters if L3 clearly trails L4.

**Practical details**
- Data: FiQA, both encoders, three seeds. MiniLM needs about 1.5 hours for the four new arms and BGE about 3 hours, plus negative preparation. This fits in one night on the same machine.
- Length here should mean *tokens after truncation*, since training cuts documents at 256 tokens. Compare matching on both full and truncated length.
- **Use fresh evaluation data.** The length idea came from FiQA test scores. Confirm on dev and on a dataset whose test set has not been examined, and choose one where BM25 negatives are much longer than positives.
- Keep the learning rate fixed at 1e-5 for all arms to avoid mixing rate with negative type.

## Before or alongside

1. **Label the blinded packets** (80 pairs per dataset, `docs/ANNOTATION_GUIDE.md`), NFCorpus first. Until then every statement about false negatives rests on one reranker.
2. **Search the literature on length bias from hard negatives.** Only two quick searches have been done.
3. **Finish the four leftover runs** only if the tables are to be published; they are very unlikely to change a decision. Commands are in [P2_RESULTS.md](P2_RESULTS.md).

## Not recommended yet

- **A new algorithm.** If length is the cause, matching lengths when mining may be enough.
- **Legal-domain training**, until the mechanism is settled on data already in hand.
- **More work on the fusion reversal.** It appeared in one cell of four.

## What could be published

At this stage, a careful negative result: the hybrid reversal does not replicate, and filtering by reranker is confounded by length and difficulty. A stronger claim about length needs the experiment above and a systematic search.
