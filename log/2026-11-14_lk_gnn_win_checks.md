# 2026-11-14 lk: development checks C1-C4 for the "GNN beats ElasticNet" ideas

- Author: Leonardo (Taehwan) Kim (lk)
- Agent: Claude Code, Claude Fable 5.2
- Branch: `ideas-gnn-win` (local only, not pushed)
- Commits: listed at the end of this file
- Time: started 08:16 PST on 2026-11-14 (from `date`)

Leonardo asked the agent to try the new ideas that are worth trying. This lifts the "no
experiments" rule of the 2026-11-10 session for these checks. All other rules stay.

Scope
- The checks C1-C4 of `reports/plan/gnn_win_ideas.md` section 8. Their stop rules were committed
  on 2026-11-10 (d78f013), before any of these numbers existed.
- Development only: the 15 inner units of Anna's scripts (fold seeds 0-2 x outer folds 0-4). A
  unit uses only the outer-training rows of its fold. No outer-test row is loaded or scored.
- Nothing here changes the protocol or the approved push plan. A passed check is exploratory.

## Rules fixed before any number was read (08:16 PST)

The details below complete the stop rules of section 8. They were written before the first
computation of this session.

Inputs for the checks without training
- Anna's saved scoring-row predictions on `origin/ac/enet-support` at 70dc496, exported with
  `git archive` to a scratch folder (her branch is not merged into this one):
  - E2: `results/selection_metric_ac_argon_codex_e2_20261108/predictions.csv.gz`
  - E3: `results/gcn_subset_controls_ac_argon_codex_e3_20261108/predictions.csv.gz`
  - E5: `results/linear_opt_check_codex_ac_argon_codex_e5_20261108/predictions.csv.gz`
- Rows: the scoring rows of each unit (cohort group 1 of the outer-training rows).
- Scale: mean-unit cohort MAE. For each unit, the cohort-mean MAE on its scoring rows; then the
  mean over units. A fold-seed group is the 5 units of one fold seed.
- ElasticNet: the native 2,000-CpG ElasticNet of the same file as the partner, with alpha chosen
  by pooled validation MAE (`enet__sel_pooled_mae`). Sensitivity: the cohort-MAE selector
  (`enet__sel_cohort_mae`) with the partners' `__sel_cohort` versions.

C1, blend check
- Blend = w x partner + (1 - w) x ElasticNet, in years.
- Neural partners: MLP on S (`mlp_S`), GCN on S (`gcn_S_rep0`, `gcn_S_rep1`), no-edge GCN on S
  (`gcn_empty_S`), MLP on the top-correlation panel (`mlp_T`), MLP on the random panel (`mlp_R`).
- Linear partners: the AdamW linear model on S (`lin_adam_S`), the ElasticNet refit on S
  (`enet_S`), the AdamW linear model with the ElasticNet penalty (`lin_adam_pen_2000`).
- Weights: w = 0.25, w = 0.5, and a fitted w. For fold seed s, the fitted w is the grid value
  (0, 0.05, ..., 1) with the lowest mean-unit cohort MAE on the 10 units of the other two fold
  seeds. It is applied to the 5 units of s.
- Gain on ElasticNet for fold seed s: mean over its 5 units of MAE(ElasticNet) - MAE(blend).
- Gain on the better member: the same against the member (ElasticNet or partner) with the lower
  mean-unit cohort MAE over all 15 units.
- Linear share: the largest 15-unit gain on ElasticNet among the linear partners' fitted-w blends,
  divided by the neural partner's 15-unit gain.
- "Go on" for a partner only if, for the fitted w, the gain on ElasticNet is at least 0.15 years
  and the gain on the better member at least 0.05 years in all three fold-seed groups, and the
  linear share is below two thirds. Otherwise the answer for that partner is "stop".
- Also reported per pair, as the mean of per-unit values: the RMS error ratio r, the uncentered
  error correlation on samples and on cohort-mean residuals, and the share of scoring cohorts
  whose two cohort-mean residuals have opposite signs.

C2 step 0, rerun noise (no training)
- From E2: the two GCN fits on S with the same seed (`gcn_S_rep0`, `gcn_S_rep1`). Gap = mean of
  the two single mean-unit cohort MAEs minus the MAE of their averaged prediction.
- Reading: a gap under 0.10 years means rerun noise adds little. This step does not stop step 1.

C4 step 1, split-half ceiling of a cohort offset (no new fit)
- From E2, the ElasticNet above. In each unit, each scoring cohort with at least 4 samples is
  split at random into two halves. The mean residual (prediction - age) of one half is
  subtracted from the predictions of the other half, and the other way round. Cohorts with fewer
  than 4 samples stay uncorrected. 200 random splits per cohort, seed 20261114.
- Ceiling = mean-unit cohort MAE before - after (mean over the 200 splits).
- Stop W4 if the ceiling is under 0.2 years.
- This uses the ages of the scoring cohorts, so it is an upper bound for any correction that
  does not use them. It is not a method.

Rules for the checks with training (C2 step 1, C3, C4 step 2) are added below before each run.
