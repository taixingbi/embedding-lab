# Roadmap

Scope: embedding training and retrieval. No generator training, agent orchestration or general RAG infrastructure.

| Phase | Work | Enters when |
|---|---|---|
| A | Finance adaptation pilot | done, see `reports/PILOT_RESULTS.md` |
| B | Negative sampling: replication on FiQA and NFCorpus with two encoders | done, see `reports/P2_RESULTS.md` |
| C1 | Mechanism: length-matched negatives on FiQA | done, length effect found (GO); see `reports/P3_RESULTS.md` |
| C2 | Independent confirmation on ANTIQUE, with L2−L1 as the primary comparison | done, length effect confirmed in both models; see `reports/P3_ANTIQUE_RESULTS.md` |
| C2b | Phase 4: negative difficulty against estimated false-negative risk, at matched length | **in progress**; plan in `DECISION_LOG.md` from item 90 |
| C3 | Human labels to separate false negatives from difficulty | a full manuscript draft exists |
| D | Larger or different models and more than one training recipe | phases C1 to C3 separate length, false negatives and difficulty |
| E | Legal: the same comparison | phase D is complete |
| F | Manuscript | a systematic literature search supports the claimed gap |

Details of the next step are in `reports/P3_NEXT_PHASE.md`.
