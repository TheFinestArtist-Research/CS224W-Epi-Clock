# Milestone paragraph: proposed directions toward a GNN that beats ElasticNet

Draft by lk for the milestone report (due 2026-11-11). It is text to paste into the team Google
Doc; the Doc itself was not edited. The paragraph has 294 words. It lists proposals, not results.
Background and sources: `reports/plan/gnn_win_ideas.md`.

## Text to paste

**Proposed directions toward a GNN that beats ElasticNet**

This section lists proposals, not results. On the leave-study-out test, the same-run 2,000-CpG
ElasticNet (cohort-mean MAE 3.945 years, pooled MAE 3.353; P1, 10 seeds) is ahead of every GNN we
ran. Development diagnostics on 15 inner splits, which are not test results, suggest why. Our
neural training does not reach ElasticNet's optimum, even for a linear model. Co-methylation
neighbours mostly share what differs between studies, and they add little age signal beyond the
CpGs that ElasticNet selects. Choices made on one validation cohort group often fail on other
cohorts. Only a small MLP on ElasticNet's CpGs comes close (cohort-mean MAE 3.60 vs 3.69 on the
inner splits, or 3.73 vs 3.76 under a second selection rule); this has not been checked on the
test folds. From the course lectures and from papers on organ-specific and cell-type-specific
clocks we listed thirteen candidate designs, and independent reviewers tried to refute the seven
strongest. Two passed, with conditions. (1) A GNN-ElasticNet blend, already in our plan: before
any training we will measure on inner predictions how similar the errors of the two models are,
and we will report the blend next to an MLP-ElasticNet blend and a linear-partner blend.
(2) Averaging models that were each stopped on a different held-out cohort group, to reduce fit
noise. Five designs did not pass, among them an ElasticNet-anchored GNN with one shared
correction function and an offset-aware graph with messages from age-invariant reference CpGs.
Their expected gains were small, or ElasticNet would gain as much. We keep them only as cheap
development checks with stop rules fixed in advance. All choices are made on inner validation
rows, the test folds are scored once under the pre-registered nested test, and every graph model
keeps its rewired, no-edge and same-input MLP controls.

## Where each number comes from

| Statement | Scale and data | Source |
|---|---|---|
| ElasticNet 3.945 and 3.353 | cohort-mean, pooled MAE; LSO test; P1 | `LOG.md` 1144-1150 |
| "ahead of every GNN we ran" | pooled MAE; LSO test; P1, P2, P7 | `LOG.md`; P2, P7 tables |
| Neural training below ElasticNet's optimum | fitting objective; 15 inner units | Anna's E5 |
| MLP 3.60 vs 3.69; 3.73 vs 3.76 | mean-unit cohort MAE; 15 inner units; not test | Anna's E1, E2 |
| Thirteen designs, seven reviewed, two passed | review outcome, not a result | `gnn_win_ideas.md` |

Notes for whoever pastes it:
- The ElasticNet in the first number is the same-run 2,000-CpG ElasticNet of P1. The ElasticNet in
  "3.60 vs 3.69" is the native 2,000-CpG ElasticNet refit on inner rows (pooled-MAE selector).
  They are different fits on different rows; do not compare 3.945 with 3.69.
- "Reviewers" were AI agents told to refute each design. Say so if the report describes methods.
- If the report must be shorter, the two sentences on the five designs that did not pass can go.
- An earlier draft of this paragraph (four directions) is replaced by this one: three of its
  four directions did not pass the review.
