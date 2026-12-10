# Milestone paragraph: proposed directions toward a GNN that beats ElasticNet

Draft by lk for the milestone report (due 2026-11-11). It lists proposals, not results.
Background and sources: `reports/plan/gnn_win_ideas.md`.

Status: on 2026-11-11 at 19:24 PST the agent inserted the version for section 3 into the team
Google Doc `CS224W_Milestone_Report_AC`, after Leonardo asked for that in chat. Nothing else in
the Doc was changed. Until then this file was only text to paste.

## Where it goes

- Draft: the Google Doc `CS224W_Milestone_Report_AC` (Anna's report draft; last changed
  2026-11-09, read again on 2026-11-11).
- Place: the end of section 3, "Remaining Work and New Directions for Final Report (By Dec 10)",
  after the two new directions (probe reconstruction; pathway or module edges).
- Nothing is deleted. Section 3 of that draft does not mention the GNN push that was approved on
  2026-10-31 (`reports/plan/plan_gnn_push.md`). This paragraph adds it.
- Use the first version below there. Section 2 of that draft already explains why the GNNs
  trail ElasticNet, so this version does not repeat it and names the proposed steps one by one.
- Section 3 then holds two groups of proposals, five in all. The two "new directions" of the
  draft change the setting (probes missing across platforms) or the edges (pathways, modules).
  This paragraph is the matched-budget test of our current GNNs on the original task, with a
  blend and an ensemble. The groups do not overlap. The words "Besides the two directions above"
  tie them together.
- How it sits in the Doc: the title is a bold lead at the start of the paragraph, followed by a
  colon, like the draft's lead "Two new directions motivated by our milestone findings:". The
  paragraph has that lead paragraph's style (Times New Roman, 11 pt, justified, no indent). It is
  the last paragraph of the Doc. The PDF export has 3 pages before and after the insert.

## Text to paste (version for section 3, 281 words)

<!-- short:start -->
**Proposed directions toward a GNN that beats ElasticNet**

These are proposals, not results. Besides the two directions above, we propose three steps on
the original age-prediction task, because our GNNs so far ran with default settings.
(1) Matched-budget tuning. We tune GCN, GIN and GraphSAGE, each with a
linear skip, and give ElasticNet and an MLP the same search budget. Every choice is made on inner
validation cohorts. (2) A GNN-ElasticNet blend. We report a weighted average of the tuned GNN and
ElasticNet next to an MLP-ElasticNet blend and a blend of ElasticNet with a second linear model,
so that a gain from plain averaging is not credited to the graph. Before training we measure on
inner predictions how similar the errors of the two models are. (3) A cohort-rotation ensemble,
as a secondary result. We average models that were each stopped on a different held-out cohort
group, for every model type, to reduce fit noise. We also listed thirteen candidate designs from
the course lectures and from papers on organ-specific and cell-type-specific clocks, and AI
reviewers tried to refute the seven strongest. Only the check in (2) and the ensemble in (3)
passed. Five did not, among them an ElasticNet-anchored GNN with one shared correction function
and a graph with messages from age-invariant reference CpGs. Their expected gains were small, or
ElasticNet would gain as much, and none showed a way for the graph itself to add accuracy. So we
expect a small gain at best, most likely from the blend. A loss after matched tuning would still
be stronger evidence than today's untuned comparison. The test folds are scored once under the
pre-registered nested test, and every graph model keeps its rewired, no-edge and same-input MLP
controls.
<!-- short:end -->

## What is a proposal in this text

| Step | What | Status |
|---|---|---|
| 1 | Matched-budget tuning of GCN, GIN and GraphSAGE | approved 2026-10-31 (F1a); not new |
| 2, first part | GNN-ElasticNet blend next to an MLP-ElasticNet blend | approved 2026-10-31 |
| 2, second part | Check before training; blend with a second linear model | new; needs an OK |
| 3 | Cohort-rotation ensemble as a secondary result | new; needs an OK |

- Steps 1 and 2 (first part) are the approved push: R\*, H\* and H_MLP in the plan.
- The new parts passed the adversarial review with conditions (`gnn_win_ideas.md` section 5).
  None of them uses the graph.
- The sentences from "We also listed" to "add accuracy" are not proposals. They say why no
  further GNN design is added. They can be cut if space is short (83 of the 281 words).
- Step 3 needs a dated entry in protocol section 8 before any S1 or S2 result, and about three
  times the nested S5 fits. If that is not decided, change "as a secondary result" to "which we
  may add as a secondary result".
- The blend with a second linear model is new too. If it is not wanted, delete "and a blend of
  ElasticNet with a second linear model".
- "So we expect a small gain at best" is a judgment from the review, not a measurement.

## Four places in that draft to check when pasting

All are in Anna's part of the draft. They are questions for Anna, not edits made here. Items 3
and 4 are about the two new directions, which are proposals too.

1. "beats ElasticNet" for the MLP on S: section 1, last sentence; section 2, the heading "How we
   beat ElasticNet", finding 1 and the first row of Table 2.
   - These are development numbers: mean-unit cohort MAE on 15 inner units. The MLP on S has
     3.60 and the native 2,000-CpG ElasticNet 3.69 (pooled-MAE selector); with the cohort-MAE
     selector they have 3.73 and 3.76. Nothing was scored on the test folds.
   - One wording should hold in the whole report. Suggested: "is slightly ahead of ElasticNet on
     inner development splits (not test folds)".
2. Table 2, first row, and finding 1: "GCN on S (4.17 yr)" under "Real Graph", with "3.71" under
   "Rewired".
   - In Anna's logs 4.17 is the GCN on S with no edges. With the real graph it has 3.88 and with
     the rewired graph 4.09 (cohort-mean MAE, 15 inner units, development;
     `log/2026-11-06_ac_gnn_support.md` on `origin/ac/enet-support`).
   - The later run E3 gives 3.89 real, 4.07 rewired and 4.16 no edges with the cohort-MAE
     selector (`reports/analysis/ac_codex_argon_20261108/e3_analysis/RESULTS.md`, same branch).
   - We could not find which model the 3.71 belongs to.
   - The reading that the GCN on S is behind the MLP on S (3.60) does not change. But the row now
     reads "rewired is 0.46 years better than real". The logs show the other sign: real minus
     rewired is -0.21 years (SD 0.74 over the 15 units), and the sign changes with the selector.
3. New direction 1 (probe reconstruction across platforms). The draft says "graph-based probe
   reconstruction" and cites that the real graph beats random graphs.
   - Finding 3 of the same draft says that graph-local reconstruction loses to ElasticNet
     reconstruction in 15 of 15 splits (MSE 0.00170 against 0.00133; development).
   - Anna's write-up of this direction uses an ElasticNet bridge from the available probes to S,
     not a graph (`reports/milestone/graph_exploration_and_pivot.md` section 4, direction A, on
     `origin/ac/enet-support`). Which one is proposed?
   - It is a new setting (probes missing by design), not a GNN that beats ElasticNet on the
     original task. In `gnn_win_ideas.md` it is W13, not reviewed.
4. New direction 2 (pathway or module edges with study-level centering).
   - Edges from outside knowledge ran twice. The typed RGCN had same-gene and STRING relations
     next to co-methylation: pooled MAE 4.63 real, 4.67 rewired, 4.58 no edges, with the
     same-run 2,000-CpG ElasticNet at 3.42 (LSO test, 3 seeds; reading "inconclusive"). STRING
     context in development gave 3.608 against 3.603 for the MLP on S (cohort-mean MAE, 15 inner
     units).
   - The text could say what is different this time (curated modules; centering).
   - It is close to two designs that failed our mechanism review: module sub-clocks (W8) and a
     cohort-bias penalty (W7). That review asked only about beating ElasticNet in accuracy, not
     about interpretation.
   - If the centering is also applied to a held-out study, it uses that study's unlabeled rows.
     The leakage rule in `AGENTS.md` (normalization is fitted on the training studies of each
     fold only) does not allow that today.

## Long version (294 words)

Use this one only in a draft that has no section on why the GNNs trail ElasticNet. It repeats
that part and names fewer steps.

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

## Where each number comes from (long version)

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
- "Reviewers" were AI agents told to refute each design. The version for section 3 says so.
- The first draft of this paragraph (four directions, 2026-11-10) is replaced: three of its four
  directions did not pass the review.
