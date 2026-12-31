# Phase 3 external dataset audit

**ANTIQUE is the recommended dataset for confirming the length hypothesis.** It was chosen on training data alone. No test query, test label or model score was looked at.

## Measured candidates

| | ANTIQUE | SciFact | FiQA, for reference |
|---|---|---|---|
| Domain | Community Q&A, non-factoid | Scientific claims | Financial Q&A |
| Corpus documents | 403,493 | 5,183 | 57,638 |
| Training queries / relevant pairs | 2,426 / 19,813 | 809 / 919 | 5,500 / 14,131 rows used |
| Median tokens: positive / BM25 negative | 39 / 71 | 311 / 362 | 176 / 335 |
| BM25-to-positive ratio, visible tokens | **1.82** | 1.00 | 1.26 |
| Positives cut at 256 tokens | 3% | 74% | 32% |
| Standardised length gap, BM25 against positive | **0.72** | 0.09 | 0.56 |
| Same for random negatives | −0.13 | −0.16 | −0.66 |
| Rows with a length match in BM25's top 50 | 85% | 99.5% | 87% |
| Contrast expected after matching | 0.51 | 0.06 | 0.54 |
| Licence | "Publicly available for research purposes" | CC BY-SA 4.0 on its BEIR card | Not stated by its source |

The FiQA gap of 0.56 is on the retained rows; other FiQA values are from [P3_NEGATIVE_AUDIT.md](P3_NEGATIVE_AUDIT.md).

- **ANTIQUE passes every criterion.** Truncation is rare, so full and visible length are almost the same. That removes a complication FiQA has.
- **Its expected contrast is only just above the 0.5 minimum.** The balance check must be repeated after building the arms.
- **SciFact fails** on training size (919 pairs, about 28 steps) and has no visible length gap.

## Ruled out without measurement

| Dataset | Reason |
|---|---|
| TREC-COVID | No training split in BEIR |
| NFCorpus | Lengths already balanced (Phase 2); test results already examined |
| HotpotQA, FEVER, MS MARCO | Corpora of 5 to 9 million passages are too costly to encode repeatedly on this machine |
| BSARD (legal) | French, so it does not suit the two English encoders; 886 training questions; licence is CC BY-NC-SA |

## Cautions for ANTIQUE

- **Exposure:** its texts come from Yahoo! Answers. General embedding models are often trained on such data, and we have not checked this for BGE. MiniLM discloses only MS MARCO.
- **Labels:** grades run from 1 to 4, and the authors count 3 and 4 as relevant. Only 3% of the first ten BM25 negatives have a human grade, so most suspected false negatives would remain unverified.
- **It has no dev split.** One must be held out from the training queries before any mining.
- **It resembles FiQA.** Both are community Q&A, so agreement would not show that the effect holds in other domains.

## Reproduce

```bash
mkdir -p datasets/raw/antique && cd datasets/raw/antique
for f in antique-collection.txt antique-train.qrel antique-train-queries.txt readme.txt; do curl -LO https://ciir.cs.umass.edu/downloads/Antique/$f; done; cd -
HF_HUB_OFFLINE=1 .venv/bin/python -m embedlab.p3_external antique     # writes experiments/p3/external_antique.json
```
