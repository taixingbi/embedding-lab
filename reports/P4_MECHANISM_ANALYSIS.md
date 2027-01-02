# Phase 4 mechanism analysis

**For MiniLM, very hard negatives mainly cost it relevant documents that it used to find easily. BGE shows no such clear loss, but for BGE these negatives were not equally hard.**
Everything here is exploratory: no correction for multiple comparisons, FiQA test already used before, no human labels.

## 1. "Very hard" meant different things for the two models

Difficulty was registered as the mean over both encoders. Split by encoder (found after the test scores were seen):

| Mean difficulty on the model's own scale | D1 | D2 | D3 | D4 | D5 | Labelled positives |
|---|---|---|---|---|---|---|
| BGE | 0.03 | 0.38 | 0.75 | **0.89** | 0.75 | 0.94 |
| MiniLM | −0.01 | 0.40 | 0.76 | **1.17** | 0.76 | 0.89 |

- **For MiniLM, D4 lies above the positives. For BGE it lies slightly below them.**
- **So there are two explanations for the difference between models**: BGE may be more robust, or it may not have been given negatives that were hard enough. This experiment cannot tell which.
- D1 to D3 and D5 are about equal on both scales, so the risk comparison is not affected.

## 2. Where the loss falls

Change in recall@10 from D3 to D4, by type of labelled relevant document (test). Bold means the 95% interval excludes zero.

| Relevant document | BGE | MiniLM |
|---|---|---|
| Short (median 80 tokens) | +0.007 | −0.006 |
| Medium (176) | +0.001 | **−0.041** [−0.058, −0.024] |
| Long (374) | −0.008 | **−0.028** [−0.046, −0.012] |
| Least similar to the query | +0.005 | +0.002 |
| Middle | +0.002 | −0.010 |
| **Most similar to the query** | −0.008 | **−0.067** [−0.090, −0.048] |

- **MiniLM loses the documents closest to the query**: recall@10 in that group falls from 0.62 (D3) to 0.55 (D4). This fits the idea that pushing away very similar documents also pushes away true answers. It does not prove it.
- **The least similar group says little about MiniLM.** Its recall there is under 1% in every arm, so there is almost nothing to lose.
- **BGE gains a little on the least similar documents**: D4 − D1 is +0.014 [+0.005, +0.024]. That could contribute to its small hybrid gain.

## 3. The questions set for this phase

| Question | Answer |
|---|---|
| Does quality fall steadily with difficulty? | No. In MiniLM it drops only at the hardest level; in BGE there is no clear trend |
| Is an intermediate level best? | Not shown. D3 has the highest mean, without a clear margin over D1 |
| Are very hard negatives harmful? | Yes for MiniLM. Not seen for BGE at a lower effective difficulty |
| Does higher estimated risk hurt at equal difficulty? | No clear effect on nDCG@10 in either model |
| Do these hold at equal length? | Yes. All arms have the same visible length, so length does not explain the MiniLM loss |
| Do the two models agree? | On risk, yes. On difficulty, no |
| Do difficulty and risk interact? | Not tested |

## 4. Link with Phase 3

In Phase 3, BM25 negatives of the positive's length still lowered dense nDCG@10 on FiQA, by 0.016 for BGE and 0.011 for MiniLM.

- **MiniLM:** difficulty is a plausible part of it. BM25 negatives average about 1.0 on its scale, between D3 and D4.
- **BGE:** neither factor reproduces it. Its D4 is as hard as BM25 negatives (both 0.89), and D5 is riskier, yet neither hurts clearly.
- **Possible reasons for the BGE gap:** different rows, fewer steps, or something that BM25 negatives have and these arms have less of. Word overlap is one candidate: BM25 negatives contain 73% of the query's words, D4 40% and D5 57%. None of these has been tested.

## 5. What still cannot be separated

1. **Difficulty from true relevance.** A document more similar than the average positive may be an unlabelled answer that both rerankers miss.
2. **Difficulty from word overlap**, in D4 − D3.
3. **Model robustness from effective difficulty**, as in section 1.

Numbers: `experiments/p4/results_fiqa_final.json` (`groups`) and `posthoc_fiqa.json`.
