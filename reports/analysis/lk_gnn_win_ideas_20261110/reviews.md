# Adversarial reviews of the seven strongest candidates (2026-11-10)

Fourteen reviews: two per candidate. The "repo" reviewer checked repeats, leakage and protocol
fit against the repo and the teammate's reports. The "mechanism" reviewer checked whether the
idea has a real mechanism to beat a matched ElasticNet, and could search the web. Both were
told to refute by default. The text below is the reviewers' own; nothing here was run.
The reviewed cards are in `idea_cards_as_reviewed.md` and use the IDs T1-T7. The main
document `reports/plan/gnn_win_ideas.md` uses W IDs:

| Card | Document | Candidate | Repo review | Mechanism review |
|---|---|---|---|---|
| T3 | W3 | Blend by design | pass_with_conditions | pass_with_conditions |
| T7 | W2 | Cohort-rotation ensemble | pass_with_conditions | pass_with_conditions |
| T1 | W1 | S-anchored compact GNN | pass_with_conditions | fail |
| T2 | W4 | Reference-anchor offset graph (RefNorm) | pass_with_conditions | fail |
| T5 | W6 | Cohort-aware test-time adaptation | pass_with_conditions | fail |
| T4 | W7 | Study-robust training objective | pass_with_conditions | fail |
| T6 | W8 | Module graph with sub-clocks and a robust readout | pass_with_conditions | fail |

Numbers quoted by the reviewers keep their own labels (scale, data, ElasticNet version).
Development numbers are not test results. In the source lists, a path that starts with
`ac/enet-support:` is a file of that branch, and `notes/` is a note of this session (the
literature notes and the idea cards in this folder; lecture notes were not committed).

## T3 (W3) Blend by design: repo review

Verdict: pass_with_conditions (confidence medium). Chance to beat ElasticNet: low.
Chance that the graph is shown to matter: very_low.

Summary. T3 repeats no finished run: the logs hold no convex ElasticNet-neural blend,
  complement-panel model or error-correlation check. But its core (H*, H_MLP) and variant (b) (the
  Huber and cohort-weight knobs) are already in the approved plan. The two new parts, a partner
  fitted on the complement of S and partner choice by inner blend score, conflict with F1a, where H*
  is R*, each fold's winner on its own inner score. They can run only as a labeled secondary blend,
  or after Leonardo amends F1a before F1b. Leak risks are fixable: refit S per rotation, choose
  variant and w per outer fold, run the rho check on inner predictions only. Chance to beat
  ElasticNet: low; graph effect: very low.

Strongest objection. Once the protocol is applied, T3 has nothing left that can be a primary result.
  The blend (H*, H_MLP) and the cohort-balanced Huber loss are already in the approved plan. The new
  parts redefine H* (F1a: R*, each fold's winner on its own inner score, blended with the matched
  ElasticNet), fall outside the grid-source rule and the S2 gate, and so can only be a labeled
  secondary family unless Leonardo amends F1a before F1b. The existing evidence also leans against
  them. In the pilot (outer test, LSO), validation chose 'no correction' for ElasticNet + GCN in 13
  of 15 fits, and the two chosen corrections raised test-fold MAE. In development (cohort selector,
  cohort-mean MAE), 7 of the 8 units where ElasticNet beat MLP-S on validation reversed on the
  scoring cohorts, so a w or a variant picked on validation cohorts is mostly noise. S had 54 to 877
  CpGs across the development units, so 'the complement of S' is 56-97% of the 2,000-CpG screen and
  is often nearly the planned full-panel model. A blend also scales any difference between graph
  arms by about w, so its controls can hardly show a graph effect, and under F1a a win could not be
  worded as 'a GNN beats ElasticNet'.

Repeat status: partial_overlap.

Closest prior work. (1) In the approved plan, not yet run: H* and H_MLP (protocol_p1.md:758-763;
  plan_gnn_push.md:65-70); the `huber` and `cohort_weight` knobs, drawn in every G1/G3 row and
  mirrored to the MLP (push_grid.py:210-213, 354-356; plan_gnn_push.md:211); the G3 `enet+` rows, a
  network trained on ElasticNet's cross-fitted residuals (push_grid.py:13-14). (2) Already run: the
  pilot's `enet+mlp` and `enet+gcn` stacking (LOG.md:302-311; prior_optimizer_inventory.md:10).
  Pooled MAE, outer test, LSO, 3 seeds: 3.50 and 3.84 vs 3.42 for the pilot's same-run 2,000-CpG
  ElasticNet. Validation chose 'no correction' for the GCN in 13 of 15 LSO fits; the two chosen
  corrections raised test-fold MAE (3.18 to 5.21, 3.66 to 8.61). (3) Teammate's branch, inner
  development units only (mean-unit cohort MAE, cohort selector): E3, MLP on non-S panels 4.04
  (top-|r|) and 4.40 (random) vs 3.73 on S and 3.76 for the in-run 2,000-CpG ElasticNet
  (session_report.md:82-88, 119-126); E1, E4, E10, E12 and E13 added CpGs outside S to a model on S,
  and each failed its fixed screen (ac_graph_failure_synthesis_20261108/README.md:21-35). (4) E7
  (rotation_proposal.md) is a three-rotation ensemble of one model; it was not agreed and not run.

Material difference. Not new: the blend itself (H*, H_MLP); variant (b), which is a planned knob, so
  only its selection rule changes (cosmetic as a model); the aim of a partner that fixes
  ElasticNet's errors (the `enet+` rows, run in the pilot). New: a partner fitted on the complement
  of S (never fitted alone, never blended), choosing the partner by the inner blend score, and the
  error-correlation check. LOG.md has no blend result, and the teammate's ledger has none. The new
  selection rule is material, and it is the part that conflicts with F1a. The complement panel is
  material as a run but unstable as a design: S had 54 to 877 CpGs across the 15 development units
  (e2_transfer/README.md:80-96), so the complement is 56-97% of the 2,000-CpG screen, and in small-S
  units it is nearly the planned full-panel model.

Leakage risks:

- S and its complement depend on ages (ElasticNet coefficients, alpha chosen on validation rows). If
  S is not refitted on each inner rotation's fitting rows and on each outer fold's training rows
  (for example an S reused across rotations, or taken from a --final model), validation or test ages
  enter the panel.
- The same rows are used three times. In sealed push runs rotation r validates on cohort group r
  (help text, train_gnn.py:1337-1338), and the plan names no separate scoring group. These rows
  choose ElasticNet's alpha (so S), the partner's epoch, then w and the variant. The inner blend
  score is optimistic, more so for the partner (up to 150 epochs) than for ElasticNet (40 alphas),
  which pushes w up.
- Pooled choice: a variant or w chosen on inner predictions pooled over outer folds uses each fold's
  test cohorts, because they are inner validation cohorts of the other folds. This is acceptable
  only for the descriptive frozen clock.
- The rho check: the repo's ready prediction files for ElasticNet, MLP and GCN (pilot and P1 runs)
  hold outer-test predictions; using them would make the go/no-go test-informed. The only inner
  predictions today are the teammate's 15 development units. They have been inspected many times
  and, as far as the exports show, do not leave out the 369 samples shared with the Kaggle data (a
  mild leak into the P8 design).
- Graph reading: a variant and a w chosen on the real arm and applied to the rewired, ER and empty
  arms favour the real graph. The 08:02 entry admits this for the per-fold winner; T3 adds two more
  choices made on the real arm.
- If S comes from each fold's selected matched ElasticNet (24 configs), each rotation's panel
  depends on its own validation ages through the config choice.
- Attribution, not leakage: a blend of ElasticNet with a linear partner on the complement panel is
  still a linear model on the screened CpGs. Without that control, a blend win can be credited to
  the neural or graph partner by mistake.

Protocol conflicts:

- H* is defined as R* blended with the matched ElasticNet, and R* is each fold's winner on its own
  inner scores (protocol_p1.md:758-766, 853-861). A partner chosen by blend score is not R*, so the
  T3 clock is not H*.
- The confirmatory family is fixed at 4 pairs, R* and H* against two bars (protocol_p1.md:770). A
  new blend clock is outside it unless Leonardo amends it.
- Grid levels must be literature defaults or round grids (protocol_p1.md:808; push_grid.py:10-11).
  'Complement of S' is neither; it comes from inner development results seen after F1a, so it needs
  Leonardo's decision at F1b.
- Matched budget: 24 configs per clock, enforced in code (push_grid.py:107, 490-492), and the
  ElasticNet gets the same reseeding and ensembling (protocol_p1.md:790-793). T3 adds partner
  variants and a second selection layer for the GNN and the MLP only.
- S2 gate (protocol_p1.md:814-816): a family goes on only if its best inner cohort-mean MAE is
  within 0.3 years of the matched ElasticNet. In development, MLPs on non-S panels were 0.28-0.64
  years behind the in-run 2,000-CpG ElasticNet (cohort selector), so a complement-panel partner
  would likely fail the gate on its own score.
- Timing: an amendment must be in section 8 before F1b and before any S2 result
  (protocol_p1.md:823). In this worktree F1b is not done (push_grid.py:86, PROVISIONAL = True; no
  F1b entry in section 8), and sealed mode and the Huber and cohort-weight knobs have not landed
  (train_gnn.py:212-214, 1393-1394), while F2 is on Nov 20.
- Motivation: no new test result is used. It rests on literature already in the plan, on test
  aggregates already in the F1a 'seen' list, and on inner development results seen after F1a. The
  last point must be recorded in the amendment or the label.

Safeguards:

- Per rotation and per outer fit: screen, ElasticNet with one pre-declared config, S, complement,
  scaling, P1-rule graph on the panel, partner; assert that no validation, scoring or test row
  enters; never reuse S (the teammate's E7 proposal states this rule, rotation_proposal.md:34).
  Feasible, but it needs a new panel knob that the S0 code list does not have.
- Variant and w chosen per outer fold from that fold's own inner rotations; w on a pre-declared
  coarse grid that includes 0; w = 0.5 and w = 0 reported next to it. Feasible.
- Honest blend score: either hold out a scoring group that chooses neither alpha nor epoch (the
  teammate's design; this changes F1a's inner design and needs Leonardo's OK), or keep the design
  and run H_MLP and a linear-partner blend through the identical procedure, so the optimism is
  shared. The second needs no amendment.
- Rho check on inner development predictions only, without the 369 shared IDs, on uncentered and
  cohort-level errors, with the stop rule written before the numbers are read, logged in the session
  log and the registry. Feasible, CPU only.
- All training in sealed mode (--val-only); the panel knob added to the push knobs so pilot and
  --final runs refuse it before F2; a registry row for every (partner, variant, w).
- Four arms with shared model seeds; per-arm w as a sensitivity analysis; the write-up says the
  variant and w were chosen on the real arm.
- No closed file is needed for any step of T3.

Required changes:

- Do not call the new clock H*. Run the F1a H* and H_MLP unchanged (partner = each fold's R*, chosen
  on its own inner score) and report them. The diversity blend is a separate clock in a labeled
  secondary family ('partner chosen on inner blend score; panel chosen after inner development
  results'), outside the 4-pair Holm family and without 'beats' wording. It can be primary only if
  Leonardo amends F1a in protocol section 8 before F1b and before any S2 result, with a note of what
  had been seen by then (P1-P7 test aggregates, E1-E16 development results).
- State that variant (b) is the planned `huber` and `cohort_weight` knobs. Add no configs for it:
  keep 24 configs per clock, or raise the ElasticNet, MLP and GNN budgets equally.
- Nested choice: each of the 10 outer folds picks its variant and its w from its own inner rotations
  only. Use a pre-declared coarse grid for w that includes 0, and also report w = 0.5 and w = 0. Any
  pooled or frozen choice is descriptive.
- Complement panel: in every inner rotation and every outer fit, redo the screen, the ElasticNet
  (one pre-declared config), S, the complement, the scaling and the P1-rule graph on that panel,
  from fitting rows only. Never reuse S. Log |S| and the panel size per unit.
- Rho check: use inner development predictions only (never the pilot or P1 prediction files, which
  hold outer-test predictions) and leave out the 369 shared sample IDs. Use uncentered and
  cohort-level errors, and compute the blend's cohort-mean MAE directly at fixed w. Use the
  teammate's MLPs on the top-|r| and random panels as no-training proxies for variant (a); the
  existing predictions hold no complement-panel or cohort-balanced model. Write the stop rule before
  reading the numbers and log the check.
- Controls: H_MLP built the same way (already in the card), plus a linear partner (ElasticNet or
  ridge on the complement panel) blended the same way; four graph arms with shared seeds; per-arm w
  as a sensitivity analysis. Say in the write-up that the variant and w were chosen on the real arm.
- Say in advance how the S2 gate applies. As a primary family the partner would be judged on its own
  inner cohort-mean MAE and would likely fail the 0.3-year gate; as a secondary family it cannot
  give a primary clock.
- Train only in sealed mode (--val-only), add the panel knob to the push knobs that pilot and
  --final runs refuse before F2, and log every (partner, variant, w) in the registry.
- Wording: 'GNN-ElasticNet blend'; a win without a gap to H_MLP and to the graph controls is not a
  graph effect. Replace 'a blend can only help if rho < SD ratio' with a statement that holds for
  cohort-mean MAE with biased errors. Check the scale of the AltumAge numbers in the paper before
  calling them 'pooled MAE': the files only repeat the plan's label, and I recall (not verified
  here) that the paper reports median absolute error.

Errors found in the card:

- 'Keep H* ... (as planned)' does not hold once the partner is picked 'by the inner blend score, not
  by the partner's own score'. Under F1a the partner in H* is R*, each fold's winner on its own
  inner scores (protocol_p1.md:758-766, 853-861). Only the choice of w is as planned.
- 'New: choosing the partner for diversity' overstates variant (b). The cohort-balanced Huber loss
  is the planned `huber` and `cohort_weight` knobs, drawn for every G1/G3 row and mirrored to the
  MLP (push_grid.py:210-213, 354-356; plan_gnn_push.md:211). The card's own T4 section calls it
  'already a planned knob'.
- 'Known overlap' omits the closest finished run: the pilot's ElasticNet + MLP and ElasticNet + GCN
  corrections (LOG.md:302-311), and the plan's G3 `enet+` rows (push_grid.py:13-14). The T1 card
  lists them.
- 'A blend can only help if rho < SD(ElasticNet error) / SD(partner error)' holds for squared error
  with zero-mean errors. No file states the opposite, but the files' numbers break the assumption:
  the pilot's LSO biases are not zero and differ by model (ElasticNet +0.57, MLP +1.20, GCN -0.06
  years; outer test, 3 seeds; LOG.md:296-298), and the primary scale is cohort-mean MAE. So the rule
  is neither necessary nor sufficient here.
- Checked and consistent with the files: the P1 test numbers (LOG.md:1144-1150), the development
  numbers (session_report.md:53-64, 119-126), the F1a summary, and the AltumAge numbers as quoted in
  plan_gnn_push.md:55-58 (their scale label could not be checked in the allowed files).

Sources named by the reviewer:

- notes/idea_cards.md:9-18,115-133
- AGENTS.md:73-82,84-159,161-180
- reports/plan/protocol_p1.md:13-18,39-50,758-766,770,788-816,819-823,853-864 (no F1b entry up to
  the last line, 917)
- reports/plan/plan_gnn_push.md:55-70,148-155,197-199,206-229
- src/push_grid.py:10-33,86,107,175-179,210-213,354-356,490-492
- src/train_gnn.py:45-48,192-194,212-214,383-414,1337-1338,1393-1394
- LOG.md:292-311,405-419,427-431,1144-1150 (a search of the whole file for 'blend', 'Huber' and
  'cohort weight' found nothing)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md:9-17,21-35,45
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md:9,27-45,53-70,82-88,102
  -111,119-128,142-144
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md:7-11
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md:59,65,125,129
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md:38-41
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md:34-54,80-96,110-116
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_analysis/README.md:16,22
- ac/enet-support:log/2026-11-04_ac_enet_support.md:42-74
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/rotation_proposal.md:3,34,50-54

## T3 (W3) Blend by design: mechanism review

Verdict: pass_with_conditions (confidence medium). Chance to beat ElasticNet: low.
Chance that the graph is shown to matter: very_low.

Summary. T3's mechanism is ensembling, not a graph or function-class effect: a second linear model
  on the complement panel, or with cohort weights, gives the same lever. The gain is bounded by the
  two-model blend formula. Every neural model measured on outer LSO folds is at least 14% worse than
  its same-run ElasticNet, which bounds the gain at about 0.02-0.03 years (cohort-mean MAE) at error
  correlation 0.8. Parity, as on development units, would allow 0.15-0.25 years. 'Beats' at df 9
  after Holm needs about 0.15-0.25 years. The diversity variants trade accuracy for diversity and
  cannot cancel shared cohort offsets. Run the free error-correlation check first, with stricter
  thresholds and a linear-partner control. No route to a graph claim.

Strongest objection. The mechanism is plain ensembling. It uses no graph and needs no nonlinearity:
  a second linear model fitted on the complement panel, or with cohort weights and a Huber loss,
  gives the same diversity lever, and its blend with the matched ElasticNet is still a linear model.
  So nothing in T3 is a GNN advantage, and the card gives no reason why message passing would make a
  partner's errors less like ElasticNet's. The size is bounded by the two-model blend formula,
  MSE_blend / MSE_ElasticNet = r^2 (1 - rho^2) / (1 + r^2 - 2 rho r), with r = partner error /
  ElasticNet error. Every neural model measured on outer LSO test folds so far is at least 14% worse
  than its same-run 2,000-CpG ElasticNet (P1 MLP 4.577 vs 3.945, cohort-mean MAE, 10 fold seeds;
  nested-tuned MLP 3.91 vs 3.42, pooled MAE, 3 fold seeds). At r = 1.14-1.16 and rho = 0.8 the best
  possible gain is 0.5-0.8%, about 0.02-0.03 years; from rho of about 0.86-0.88 upward it is zero.
  The two 'different on purpose' levers push the wrong way. Complement-like panels cost accuracy on
  inner development units (MLP 4.04 and 4.40 on equal-size top-correlation and random panels vs 3.73
  on S; mean-unit cohort MAE, cohort selector, not test). The error they would have to cancel is
  mostly a cohort offset shared by CpGs inside and outside S, and the card itself says that this
  part does not cancel. The 'beats' rule (Holm over 4 pairs at df 9, |t| of about 2.9-3.1) needs
  roughly 0.15-0.25 years, which only the most favourable case reaches.

Mechanism real: weak.

What a linear model can already do. Everything in T3 except the partner's nonlinear term. (1) A
  convex blend of ElasticNet with any linear partner is a linear model. ElasticNet or ridge on the
  complement panel, blended with ElasticNet on S, is a linear model on S plus complement with
  block-wise shrinkage (sparse + dense). The matched ElasticNet grid (k 1,000-10,000, l1_ratio
  0.1-0.99) already lets the linear model use complement CpGs and spread weight over correlated
  CpGs. One L1/L2 penalty will not find the exact sparse + dense mix, but a blend of two linear fits
  will. (2) Cohort weights and a Huber loss are a change of loss and row weights. ElasticNet takes
  sample weights, and a Huber-loss linear model with an elastic-net penalty is standard. (3) The
  weight w fitted on inner predictions is one extra fitted number; ElasticNet can get the same
  through a shrink factor or a blend of two of its own configs. Outside the linear class: only w
  times the partner's nonlinear term. Its measured size is small and depends on the selector: MLP on
  S vs native 2,000-CpG ElasticNet 3.60 vs 3.69 (pooled-MAE selector) or 3.73 vs 3.76 (cohort
  selector), mean-unit cohort MAE, inner development units, not test. The graph has no role in the
  claimed mechanism. Classification: a prior / ensembling difference, plus an input difference in
  variant (a). It is not a function-class difference and not a GNN advantage. ElasticNet gains
  equally from a second linear partner unless the linear-partner control shows otherwise.

Expected gain. Most likely -0.05 to +0.10 years of cohort-mean MAE for the blend against the matched
  ElasticNet (centre about +0.03); upper bound about +0.25. T3's own increment over the already
  planned H* is about zero (-0.05 to +0.05). Reasoning, with the squared-error blend formula at the
  best weight (an upper bound; MAE ratios stand in for RMS ratios): (1) Outer-test-like case: r =
  1.14-1.16 (nested-tuned MLP 3.91 vs 3.42, pooled MAE, 3 fold seeds; P1 MLP 4.577 vs 3.945,
  cohort-mean MAE; both vs the same-run 2,000-CpG ElasticNet, outer test) and rho = 0.8 give
  0.5-0.8%, that is 0.02-0.03 years; from rho of about 0.87 the gain is zero. (2) Development-like
  case: r = 0.98 (MLP-S 3.60 vs native 2,000-CpG ElasticNet 3.69, mean-unit cohort MAE, pooled-MAE
  selector, inner development units, not test) and rho = 0.8-0.9 give 4-6%, that is 0.15-0.25 years,
  of which 0.03-0.09 is the partner's own selector-dependent edge (3.73 vs 3.76 under the cohort
  selector). (3) Complement-panel partner: r = 1.08-1.18 by the development analogs (4.04 and 4.40
  vs 3.73-3.76), so a 0.1-year gain needs rho of at most about 0.67-0.78. (4) Published size: the
  AltumAge average is 8% below the better member on the median absolute error but about 3.3% in RMSE
  (MSE 58.986 vs 63.022), with equal members on pan-tissue data; 3.3% of 3.945 is 0.13 years. Noise:
  the paired SE of d on the cohort-mean scale in P1 was 0.09-0.14 with 10 fold seeds and
  single-model arms (outer test, LOG.md:1138-1147). For a blend at w of 0.3-0.5 with a 3-seed
  partner on 2 fold seeds I project an SE of 0.05-0.08 (a projection, not a measurement). Holm over
  4 pairs at df 9 needs |t| of about 2.9-3.1, so d of about 0.15-0.25 years, plus a lower pooled MAE
  (on development units the MLP-S edge on the mean-unit sample scale is only 0.03 years: 3.216 vs
  3.250 against the transformed-MSE-selected ElasticNet). Refit noise of neural members between two
  10-seed runs: MLP 0.13, GCN 0.28 years (cohort-mean, outer test). Only case (2) reaches the rule,
  and it rests on a development-only parity that depends on the selector.

Kill diagnostic. Claim under test, as one falsifiable sentence: on cohorts unseen in fitting, a
  neural partner made different from ElasticNet (complement panel and/or cohort-balanced Huber loss)
  has errors whose uncentered correlation with the matched ElasticNet's errors is far enough below
  RMS(ElasticNet error) / RMS(partner error) that a blend with a weight fixed on inner predictions
  lowers cohort-mean MAE by a detectable amount (about 0.15 years or more), and by more than the
  same blend with an MLP partner (graph claim) or a linear partner (neural claim). Cheapest check:
  no training, CPU minutes, on the saved inner predictions of E1-E5 (15 development units; the
  scoring cohorts lie inside the outer-training studies). Pairs: native ElasticNet (pooled-MAE
  selector, 3.69) with MLP-S, GCN-S repeat 0 and 1, MLP on the top-correlation panel, MLP on the
  random panel, full-panel MLP if saved, AdamW linear on S, ElasticNet refit on S. Compute r, rho
  (samples and cohort-mean residuals), the share of cohorts where the two cohort-mean residuals have
  opposite signs, and the blend's mean-unit cohort MAE at w = 0.25, 0.5 and a
  leave-one-fold-seed-out w. Stop T3 if any of these holds: the leave-one-fold-seed-out blend with
  the best neural partner gains less than 0.15 years on ElasticNet or less than 0.05 years on the
  better single member; the gain does not hold in all three fold-seed groups; a linear partner gives
  two thirds or more of the gain. Stop variant (a) if the cohort-level rho of the other-panel MLPs
  is above about 0.75, or if their blends do not beat the ElasticNet + MLP-S blend at the same w.
  What would change my verdict: to 'pass', a cohort-level rho of 0.75 or less with a partner within
  5% of ElasticNet, a cross-validated blend gain of 0.2 years or more in every fold-seed group, less
  than half of it reproduced by a linear partner, and a GNN-partner blend ahead of the MLP-partner
  blend by more than the identical-seed repeat spread (0.41 years on these units). To 'fail', rho of
  0.9 or more for every partner, or a cross-validated gain under 0.05 years. All of this is
  development evidence on units that were inspected many times: it can stop the idea, not confirm
  it.

Evidence for:

- Parity case on inner development units (15 overlapping units, not test), mean-unit cohort MAE: MLP
  on S 3.60 vs native 2,000-CpG ElasticNet 3.69 (pooled-MAE selector); 3.73 vs 3.76 (cohort
  selector). With a partner at parity the blend formula gives 4-6% at rho 0.8-0.9
  (session_report.md, E2 and E5).
- ElasticNet-vs-MLP-S differences changed sign between validation and scoring cohorts in 12 of 15
  development units (e2_transfer README, cohort selector, cohort-mean MAE), so the two are not the
  same model cohort by cohort.
- The selection logic is coherent. The plan's anchored partners (enet+ rows and skip_init = 1 in
  src/push_grid.py) start at ElasticNet, so their errors will be almost the same as ElasticNet's and
  a blend with them can gain almost nothing. Choosing a partner for the blend, not for itself,
  addresses that.
- AltumAge, leave-one-data-set-out, pan-tissue (page fetched): averaging the network and its
  ElasticNet moved the median absolute error from 3.194 / 3.204 to 2.934 and the MSE from 63.022 /
  67.317 to 58.986.
- Biomarkers of Aging Challenge (page fetched): first place on 500 unseen blood samples, mean
  absolute error 2.45, is an equal-weight ensemble of small skip-networks, each trained with one
  data set removed. The paper has no ElasticNet fit on the same data and no single-model ablation,
  so it shows that such ensembles generalise, not that they beat ElasticNet.
- Porter et al. 2021 (page fetched, summary level): clocks built from mainly different CpG sets had
  'roughly equivalent performance', and accuracy fell gradually as the most age-predictive sites
  were removed. So a complement panel can stay accurate in their data (adults, mainly blood; not a
  held-out-study design; no error correlations reported).
- General ensemble results (search-result summaries only): cross-family ensembles beat single models
  on TabArena; ensembles of averaged models gain about 4 points over single ERM models on DomainBed
  (classification, neural members only).
- The first step costs nothing and informs the already planned H* and H_MLP whatever it shows.

Evidence against:

- Outer LSO test folds: every neural model so far is at least 14% worse than its same-run 2,000-CpG
  ElasticNet. P1 MLP 4.577 and GCN 4.942 vs 3.945 (cohort-mean MAE, 10 fold seeds); nested-tuned MLP
  3.91 vs 3.42 (pooled MAE, 3 fold seeds; LOG.md:404-419). At r >= 1.14 the blend bound is at most
  0.8% at rho 0.8 and zero from rho of about 0.87.
- The GCN trailed the same-run ElasticNet in 40 of 44 cohorts in P1 and 43 of 44 in the replication
  (cohort-mean scale, outer test; review.md section 1). A partner that is worse in almost every
  cohort gives no cohort-level complementarity: by convexity the blend's cohort MAE can beat
  ElasticNet only through sample-level error cancellation.
- Diversity costs accuracy here (inner development units, mean-unit cohort MAE, cohort selector, not
  test): MLP on S 3.73, on an equal-size top-correlation panel 4.04, on a random screened panel
  4.40; in the CPU run the full-panel MLP 4.10 vs MLP-S 3.71. At r = 1.08-1.18 the partner needs rho
  of at most about 0.67-0.78 for a 0.1-year gain.
- The shared error part is large. Between-study variance is 65-73% of co-methylation neighbour-mean
  variance; about 54% of the top age-correlated CpGs outside S have |r| >= 0.8 with a CpG in S; P1
  edges show co-movement of age-residual study means (review.md sections 3-4). Complement CpGs are
  near copies of S with the same study offsets, and the card itself says shared offsets do not
  cancel.
- Linear versions of 'average in the redundant CpGs' gave no gain on outer LSO test folds: Graph-EN
  3.3514 vs matched 2,000-CpG ElasticNet 3.3535 (pooled MAE, 10 fold seeds); graph-smoothed
  ElasticNet 3.4476 vs 3.4188 (pooled MAE, 3 fold seeds). Feature-level use of outside-S CpGs with
  the MLP on S also failed its screens on development units (mean-unit cohort MAE): E1 outside gate
  3.67 vs 3.60; E4 outside PCs 3.72 vs 3.60 under the pooled selector and 3.66 vs 3.73 under the
  cohort selector; E13 3.605 vs 3.603.
- A validation-chosen neural correction on top of ElasticNet already behaved like w = 0: the
  cross-fitted residual GCN chose no correction in 13 of 15 LSO fits, and the two chosen corrections
  raised held-study MAE (prior_optimizer_inventory.md).
- Choosing w and the variant on inner scores is noisy. ElasticNet-vs-MLP-S validation wins reversed
  on scoring cohorts in 7 of 8 development units (cohort selector), and LOG.md:419 notes that the
  validation choice is noisy under LSO. Published (search-result summaries): estimated combination
  weights often lose to equal weights because of estimation error (forecast combination puzzle);
  validation overfitting inflates some neural members' weights in cross-model ensembles (TabArena);
  ensemble selection overfits its hill-climbing set (Caruana et al. 2004, via secondary sources).
- Published work on diversity (abstracts or search summaries only; classification or generic
  ensembles, not methylation clocks): interventions that raise diversity help ensembles of small
  models and hurt ensembles of large ones, and the best ensembles come from more accurate members
  (Abe et al., TMLR 2024); optimising members for the ensemble loss inflates diversity that does not
  generalise (Jeffares et al., NeurIPS 2023); diversity is a term to trade off, not to maximise
  (Wood et al., JMLR 2023). Models trained on the same data agree far more than independent errors
  would imply (Mania et al. 2019), also under shift (Baek et al. 2022).
- Refit noise of neural members is as large as the expected gain: P1 MLP 4.577 vs 4.706 and GCN
  4.942 vs 5.221 between two 10-seed runs (cohort-mean MAE, outer test); two identical-seed GCN
  executions differ by 0.41 years on development units (cohort selector).
- The AltumAge gain of 8% is on the median absolute error, with two equally accurate members on
  pan-tissue data. On squared error it is about 3.3% in RMSE. The paper reports no error correlation
  and no significance test for the average.
- Could not verify: any published error correlation between a neural clock and an ElasticNet clock
  under held-out-study evaluation on blood (none found; the 0.81 for AltumAge is the literature
  note's calculation, which I reproduced from the three MSEs, and it holds only if they cover the
  same pooled samples); how AltumAge aggregated its leave-one-data-set-out figures; the exact
  wording of the original two-forecast combination result (I re-derived the algebra instead).

Required changes:

- Run the no-training check first, and fix its thresholds before any number is read. Use the saved
  inner predictions of E1-E5 (15 development units, never test folds). Pair the native 2,000-CpG
  ElasticNet (pooled-MAE selector) with MLP-S, GCN-S (both repeats), the MLPs on the top-correlation
  and random panels, the full-panel MLP (if its predictions were saved) and the linear models of E5.
  For each pair compute the error ratio r (RMS), the uncentered error correlation rho on samples and
  on cohort-mean residuals, and the mean-unit cohort MAE of the blend at fixed w = 0.25 and 0.5 and
  at a leave-one-fold-seed-out w.
- Replace the go rule 'rho < SD ratio' (it only marks zero gain) by a size rule: go on only if the
  leave-one-fold-seed-out blend improves on ElasticNet by at least 0.15 years of mean-unit cohort
  MAE and on the better single member by at least 0.05 years. Use RMS errors and uncentered
  correlations, because cohort-level bias is part of the error.
- Drop variant (a), the complement panel, unless the check shows a cohort-level rho of at most about
  0.75 for the existing other-panel MLPs and a blend with one of them beats the ElasticNet + MLP-S
  blend at the same fixed w. If it stays, define S for a tuned matched ElasticNet (k and l1_ratio
  change by fold, so S is not one set of about 460 CpGs) and add 'full panel' as a control for
  'complement'.
- Add the missing linear-partner control: ElasticNet or ridge fitted on the partner's panel with the
  partner's loss and row weights, blended with the matched ElasticNet by the same rule. Also give
  the ElasticNet bar the same fitted degree of freedom (a slope / shrink factor, or a blend of two
  ElasticNet configs, chosen on the same inner predictions). Call a gain 'neural' only for the blend
  minus this linear blend.
- Do not pick the variant per fold by the blend score. Name one partner and one weight rule in
  advance (for example w = 0.5 when the partner's inner score is within 0.1 years of ElasticNet,
  otherwise w = 0) and report the tuned-w and fixed-w blends side by side. If selection by blend
  score stays, H_MLP gets the identical rule and the variants count in the matched 24-config budget.
- Settle the definition before any S2 result. Under F1a, H* is R* (chosen on its own inner scores)
  blended with the matched ElasticNet. A partner chosen for diversity is not R*. Either report the
  T3 blend as a labeled secondary clock, or record a section-8 change with the owner's OK.
- Say in advance that T3 cannot show a graph effect. A blend at weight w shrinks any real-vs-control
  difference of the partner by about w, while the 0.3-year equivalence margin stays fixed, so the H*
  graph reading leans toward 'no useful graph effect'. Report the graph reading on the partner
  alone, fix whether w is shared across the four arms, and add an A/A blend (two refits of the same
  partner) as the noise floor for H* minus H_MLP.
- Correct the AltumAge wording in the card (and in plan_gnn_push.md section 1): the paper's MAE is
  the median absolute error, the aggregation over left-out data sets is not stated, and on squared
  error the average is 6.4% below the better member in MSE (about 3.3% in RMSE).

Errors found in the card:

- T3, 'AltumAge reports 3.194 (network) and 3.204 (its ElasticNet) vs 2.934 for their average
  (leave-one-dataset-out, pooled MAE, pan-tissue)': the three numbers are right, the metric label is
  not. The paper defines MAE as the median absolute error (Results text and the footnotes of Tables
  1 and 2). The text the fetch tool read does not say how the leave-one-data-set-out figures were
  aggregated, so 'pooled' is unverified. On squared error the same passage gives MSE 58.986 vs
  63.022 and 67.317: 6.4% below the better member in MSE, about 3.3% in RMSE. The paper reports no
  error correlation and no significance test for the average. plan_gnn_push.md section 1 ('pooled
  MAE', 'the surest known gain') and lit_deep_vs_linear_clocks.md (its header says MAE = mean
  absolute error) carry the same label.
- T3, 'Keep H* = w * R* + (1 - w) * matched ElasticNet ... (as planned)' next to 'Pick the variant
  by the inner blend score, not by the partner's own score': the two lines conflict. Under the F1a
  entry, R* is the recipe chosen on its own inner scores and H* is that R* blended. A partner picked
  for diversity is not R*, so the design is not 'as planned'.
- T3 presents '(b) fit it with the cohort-balanced Huber loss' as a way to make the partner
  different on purpose. In src/push_grid.py, huber {0, 1.0} and cohort_weight {0, 0.5, 1.0} are
  already levels of every neural row and of its MLP mirror. Variant (b) adds no new partner; only
  the selection criterion is new.
- T3, 'a blend can only help if rho < SD(ElasticNet error) / SD(partner error)': this is correct
  only as the zero-gain boundary for squared error with w in [0, 1], and with RMS errors and
  uncentered correlation when cohort-level bias is present (my derivation of the standard
  two-forecast result). It is necessary, not sufficient: at r = 1.16 and rho = 0.80 the rule says
  'go' while the best possible gain is 0.5%, about 0.02 years. The project's metric is cohort-mean
  MAE, not squared error.

Sources named by the reviewer:

- notes/idea_cards.md (header lines 1-18; T3 lines 115-133)
- AGENTS.md (Leakage, Test blindness, Reading LSO results)
- reports/plan/protocol_p1.md (lines 1-140; F1a entry and df decision, lines 747-866)
- reports/plan/plan_gnn_push.md
- src/push_grid.py (lines 1-240)
- LOG.md (lines 400-419 and 1136-1162, pointed to by plan_gnn_push.md)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md
- notes/lit_deep_vs_linear_clocks.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9158789/ (AltumAge; fetched twice: MAE defined as median
  absolute error; 3.194 / 3.204 / 2.934; MSE 63.022 / 67.317 / 58.986)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11565782 (Biomarkers of Aging Challenge; fetched: winning
  ensemble, mean absolute error, no ElasticNet comparator)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8590098 (Porter et al. 2021, many clocks from different
  CpG sets; fetched, summary level)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC7576259 (Liu et al. 2020, Aging Cell; fetched: no
  error-correlation numbers between clocks)
- https://arxiv.org/abs/2302.00704 (Pathologies of Predictive Diversity in Deep Ensembles; search
  summary only)
- https://arxiv.org/abs/2301.11323 (Joint Training of Deep Ensembles Fails Due to Learner Collusion;
  search summary only)
- https://arxiv.org/abs/2301.03962 (A Unified Theory of Diversity in Ensemble Learning; search
  summary only)
- https://arxiv.org/abs/2205.04216 (Forecast combinations: an over 50-year review; search summary
  only, for the forecast combination puzzle)
- https://arxiv.org/abs/2506.16791 (TabArena; search summary only)
- https://arxiv.org/abs/2110.10832 (Ensemble of Averages, DomainBed; search summary only)
- https://arxiv.org/abs/1905.12580 (Model Similarity Mitigates Test Set Overuse; search summary
  only)
- https://arxiv.org/abs/2206.13089 (Agreement-on-the-Line; search summary only)
- Caruana et al. 2004, Ensemble selection from libraries of models (ICML): secondary sources in
  search results only, paper not opened

## T7 (W2) Cohort-rotation ensemble: repo review

Verdict: pass_with_conditions (confidence high). Chance to beat ElasticNet: low.
Chance that the graph is shown to matter: not_applicable.

Summary. T7 is not a rerun, but it overlaps the binding plan (3-model-seed ensembles, 3 inner
  rotations) and the teammate's unrun E7 rotation-ensemble proposal. The only new element is that
  rotations 1-2 join the final clock. There is no outer-test leak. But the rotation ensemble has no
  honest inner score: every inner cohort is training data for at least two of the three rotations.
  So it cannot be a grid level or be judged at the S2 gate or F2, and w needs a new definition. It
  changes F1a's clock and bars, so it needs Leonardo's section-8 amendment. The card's "2/3 of
  training rows" and "no extra training" claims do not match the files. The expected gain over the
  planned ensemble is small.

Strongest objection. The T7 ensemble cannot be scored honestly inside the outer-training cohorts.
  Rotations hold out groups 0, 1 and 2 of the 6 cohort groups, so each of those cohorts is training
  data for two rotations and stopping data for the third, and groups 3-5 are training data for all
  three. So T7 cannot be selected per fold on inner scores, cannot be judged at the S2 gate or at
  F2, and the H* weight w can only be fitted on single-rotation predictions, which are not the
  tested clock. T7 would have to be adopted blind, by an amendment that changes F1a's "every clock
  is a 3-model-seed ensemble" and its ElasticNet bars after the P1-P7 test aggregates were seen.
  Most of its variance reduction is already in the plan's 3-seed ensemble.

Repeat status: partial_overlap.

Closest prior work. (1) The approved plan: 'Every clock is a 3-model-seed ensemble' and 'Inner LSO
  CV: 3 rotations over the existing cohort groups' (reports/plan/protocol_p1.md:766, 788-789);
  src/push_io.py:1034-1041 already averages predictions in years over model-seed reps. (2) The
  teammate's E7 'full-refit rotation stability' proposal: a fixed equal-weight three-rotation
  prediction ensemble in years, with a different validation group per rotation and a full refit per
  rotation, for the native ElasticNet and MLP variants
  (ac_codex_argon_20261108/rotation_proposal.md:5, 13-19, 48-54). A runner and an auditor exist and
  passed synthetic checks, but it was not agreed and not run on project data
  (e7_prelaunch_review.md:3-7; session_report.md:140-142;
  ac_graph_failure_synthesis_20261108/README.md:28). (3) LOG.md:728 lists 'ensembles of re-fits' as
  an open question, and a P6 MLP seed ensemble ran on the Kaggle folds (protocol_p1.md:283).

Material difference. Material as a procedure, small in substance. Against the plan: the fits of
  rotations 1 and 2, which today only select configs, become final members. A neural clock then has
  9 members instead of 3, and the ElasticNet 3 fits instead of 1. push_io.py refuses this today ('an
  outer (S5) run fits rotation 0 only', lines 698-699). Against E7: the construction is the same. T7
  adds GNN arms and model seeds and uses the ensemble for the outer-test clock. It drops E7's
  separate scoring group, which is what made the ensemble gain measurable. No rotation ensemble has
  been run on project data, so T7 does not repeat a result. The card's 'Known overlap' section does
  not cite E7.

Leakage risks:

- Outer test: no leak as designed. Cohort groups come from outer-training cohorts only
  (train_gnn.py:961-962), and screen, scaling, graphs and the in-run ElasticNet come from each
  rotation's training rows (train_gnn.py:746-779; protocol_p1.md:788-789). No member, epoch, alpha,
  config or w uses outer-test cohorts.
- False inner score of the ensemble: if all 9 members are averaged on inner validation rows, 6 of
  the 9 were fitted on those rows. The optimism grows with model capacity, so it would favor the GNN
  and MLP over the ElasticNet and inflate the blend weight w toward R*.
- Selection mismatch: the per-fold winner is chosen on single-rotation scores
  (push_io.py:1072-1079), but the tested clock is the 9-member mean. This is a bias in what is
  selected, not a test leak. The inner score no longer describes the tested clock.
- Reuse of S2/S4 fits as final members: the real arm would keep the fits whose validation scores won
  the selection, while the rewired, ER and empty arms would be fresh fits. That favors the real
  graph in the section-4 reading. It also mixes pre-F2 commits with the frozen F2 hash.
- Choosing T7 from pooled development evidence (E2, or an E7-style check): each cohort that is a
  test cohort in one outer fold is an inner cohort in the other folds, so the choice is not nested
  per fold. It has the status F1a gives the frozen R* (descriptive).
- Provenance: the motivation cites outer-test quantities that F1a lists as seen: the GCN re-fit
  difference of 0.16 +- 0.32 years (pooled MAE, pilot LSO test folds, 3 fold seeds), the 3.2-year
  fold, and the P1 test gaps. It also cites the teammate's inspected development units. No T7
  setting was tuned on test folds, and F1a accepted seed ensembling with the same provenance.
- Open choices: K, which groups rotate, the rule for failed members, and whether the bars are
  ensembled can each be changed after inner results are seen, unless the entry fixes them first.
- A new single-cohort stopping group in a primary fold: in lso_s1 fold 3, cohort group 1 is
  GSE147740 alone (1,024 samples; e2_transfer/README.md:90; e2_numerical/README.md:53). That assumes
  the push uses the same group labels as the teammate's units (the fold call is the same:
  train_gnn.py:961; rotation_proposal.md:10). The rotation-1 member of that fold would be stopped on
  one cohort.

Protocol conflicts:

- F1a fixes 'Every clock is a 3-model-seed ensemble' (protocol_p1.md:766), and the 08:02 entry
  repeats it for the nested test and the graph reading (lines 858-861). T7 changes the clock, so it
  is a protocol change that needs Leonardo (AGENTS.md:337). F1b fixes only the grids
  (protocol_p1.md:811-812).
- T7 cannot be a grid level: a grid level is chosen on inner scores, and the rotation ensemble has
  none.
- src/push_io.py:698-699 and 719-720 stop an outer (S5) run that fits a rotation other than 0.
- Bars: 'the 10k-CpG ElasticNet and the matched ElasticNet' (protocol_p1.md:768) would become
  rotation averages. The ElasticNet version must be named (AGENTS.md:185-186).
- A change made after results exist needs a dated entry with the seen list, and the result under the
  original rule is reported too (protocol_p1.md:7-9; AGENTS.md:178-180). Together with 'scores its
  test cohorts once' (protocol_p1.md:765-766), the primary clock must be named in advance.
- w 'chosen on inner predictions only' (protocol_p1.md:761) and the S2 gate (lines 814-816) have no
  meaning at the level of the rotation ensemble.
- Cut order: 'Final seeds and control arms are never cut' (protocol_p1.md:817-818), so the K-fold
  cost of S5 cannot be absorbed there. A fallback has to be written in advance.

Safeguards:

- Keep sealed mode (--val-only) for all development. Build outer-test predictions only in the outer
  run after F2, with scripts written before F2.
- A guard in push_io.ensemble and in the selection code refuses averaging across rotations on inner
  rows. Averaging across rotations is allowed only on outer-test rows in an outer run.
- Fix K = 3, groups 0-2, equal weights, the mean in years, the failed-member rule and the bar
  definitions in the section-8 entry before any S1/S2 result.
- At S5, refit all members of all four arms at the frozen commit with shared model seeds. Do not use
  stored pre-F2 weights.
- Fit w on single-rotation predictions only, or fix it in advance. Use the same rule for H_MLP.
- Score the test cohorts once per clock that was named in advance, and report the rotation-0 3-seed
  clock as the original-rule result.
- Leave the 369 shared samples out of every member fit, as F1a requires for inner rotations.
- Any development check of the ensemble gain uses a cohort group held out from every member, and is
  labeled exploratory.

Required changes:

- Protocol amendment: Leonardo writes a dated section-8 entry before F1b and before any S1/S2 inner
  result. It defines the clock (rotations 0-2 of the existing 6 cohort groups x 3 model seeds,
  unweighted mean in years, K fixed at 3). It lists what had been seen: the P1-P7 test aggregates,
  including the GCN re-fit noise and per-study test errors, and the teammate's E1-E16 development
  results. T7 is not an F1b grid level.
- Name the primary clock in that entry. The protocol requires the result under the original rule
  (rotation 0 x 3 seeds) too; it is a subset of the T7 members, so it costs no extra training. The
  safer form keeps F1a's rule primary and reports T7 as a labeled secondary readout for every clock,
  bars included, with no Holm claim.
- Bars: state whether the matched ElasticNet and the 10k-CpG ElasticNet bars are the single
  rotation-0 fits or the 3-rotation averages. Report both and name the version in every comparison
  (for example 'rotation-averaged matched ElasticNet, 3 fits').
- Code guard: an ensemble prediction may average only members that neither fitted nor stopped on
  that row's cohort. Inner scores, the S2 gate, the S4 shortlist and w use single-rotation
  predictions only. The entry says that w is fitted on single-rotation predictions and applied to
  the rotation ensembles (or w is fixed in advance), with the same rule for H_MLP.
- No reuse of pre-F2 weights: at S5, refit every member of all four arms, the MLP and the ElasticNet
  in one run at the F2 commit, with shared model seeds. Drop the 'no extra training' claim. Change
  the rotation-0 guard in push_io.py (lines 698-699 and 719-720) and its tests before F2.
- Cost: re-estimate S5 after the smoke test, and S6 and the frozen R* runs if T7 applies there. Fix
  a fallback in advance: if S5 cannot finish, every clock reverts to rotation 0 x 3 seeds. Final
  seeds and control arms stay uncut.
- Failed members: fix the rule in advance. A missing member either stops the ensemble for all arms
  of that fold, or the fold reverts to rotation 0 for every clock. Never drop a member by its score.
- If a development check is wanted first: use a scoring group held out from every member (as in E7:
  validation groups 0, 2, 3; scoring group 1; inner units only). Include GCN arms, the MLP and the
  ElasticNet, and compare the 9-member ensemble with the rotation-0 3-seed ensemble. Label it
  exploratory. A T7 decision based on it is a choice on inner evidence pooled across folds (like the
  frozen R*), not a per-fold nested choice.
- Graph reading: control graphs are redrawn for every rep and rotation, so a control-arm ensemble
  averages 9 different random graphs while the real arm has 3 graphs (one per rotation). The
  write-up should name this difference in member diversity, and the F1a reading (rotation 0 x 3
  seeds) should stay the primary graph reading.
- Fix the card: members fit on 5 of 6 groups, the same amount as the planned rotation-0 clock. Cite
  E7 (rotation_proposal.md) under known overlap. Say that the challenge paper has no ElasticNet on
  the same data. Say that the three single-cohort folds are not in lso_s0 or lso_s1, and that
  rotation 1 of lso_s1 fold 3 holds GSE147740 alone.

Errors found in the card:

- Error: 'Each member sees fewer training rows (2/3 of the outer-training cohorts with K = 3)'. The
  existing split has 6 sample-balanced cohort groups (train_gnn.py:961-962; protocol_p1.md:25-28),
  and rotation r validates on group r (train_gnn.py:1337-1338). So each rotation member fits on 5 of
  6 groups, about 79-87% of the outer-training samples. That is the same amount as the planned final
  fit, which is rotation 0 only with no refit (push_io.py:698-699; protocol_p1.md:50). Example:
  lso_s0 fold 0 has 5,903 outer-training rows, 1,027 in group 0 and 825 in group 1
  (e2_transfer/README.md:82), so a rotation-0 member would fit on 4,876 rows and a rotation-1 member
  on 5,078, before the 369 shared samples are dropped. Sealed mode has not landed in this worktree
  (train_gnn.py:1393-1394), so this rests on the CLI help text and F1a's wording.
- Error in part: 'Cost: no extra training if the inner-rotation models of the chosen config are
  saved and reused'. S2 fits one arm and one rep (15 inner fits per config per fold seed:
  plan_gnn_push.md:225-227), and the winner is chosen on the real arm (protocol_p1.md:862-863). S4
  adds 2 seeds for the top 3 configs only (plan_gnn_push.md:235-238). The rewired, ER and empty arms
  are first fitted in S5 (plan_gnn_push.md:240-242), so three of the four GNN arms have nothing to
  reuse. A sealed run folder holds predictions, rows and fit rows, and no weights
  (push_io.py:11-20). GCN refits are not bit-identical (protocol_p1.md:55-59).
- Omission, not a contradiction: 'in 3 of 50 folds is one cohort alone (GSE147740)' is true for P1,
  but none of those folds is in lso_s0 or lso_s1 (protocol_p1.md:28-29, 853). Under T7, the
  rotation-1 member of lso_s1 fold 3 would be stopped on GSE147740 alone (e2_transfer/README.md:90;
  e2_numerical/README.md:53).
- Omission: 'Known overlap' does not cite the teammate's E7 rotation-ensemble proposal
  (rotation_proposal.md), which is the closest prior design.
- Imprecise: 'Neural fits have far more fit-to-fit variance than the deterministic ElasticNet'. On a
  rerun with the same seed the MLP is also bit-identical (protocol_p1.md:55-56; LOG.md:645-647). The
  cited 0.16 +- 0.32 is GCN execution noise. The files I read give no MLP variance over model seeds.
- Missing caveat on 'Published support': the literature notes say the challenge paper has no
  ElasticNet trained on the same data (lit_deep_vs_linear_clocks.md:214-215), and that their numbers
  were read through a summarising fetch tool (lines 7-9).

Sources named by the reviewer:

- notes/idea_cards.md:9-18, 216-250
- AGENTS.md:73-82, 155-156, 161-180, 185-186, 220-223, 332-337
- reports/plan/protocol_p1.md:7-9, 25-30, 46-59, 283, 747-866 (761, 764-768, 785-793, 806-818,
  853-866)
- reports/plan/plan_gnn_push.md:43-46, 76-81, 144-152, 190-200, 220-244, 263-272
- src/push_grid.py:1-12, 86, 107-108
- src/push_io.py:11-20, 134-135, 655-656, 698-699, 719-720, 1034-1041, 1072-1079
- src/train_gnn.py:352-373, 541-588, 721-723, 732-816, 961-962, 1337-1340, 1393-1394
- LOG.md:409-419, 427-431, 604-628, 645-649, 728
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/rotation_proposal.md:3-19, 48-58
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e7_prelaunch_review.md:3-7
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md:47-70, 138-142
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md:32-51, 80-96,
  110-116
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_numerical/README.md:11-27, 53
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md:17, 24, 28
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md:93-103
- notes/lit_deep_vs_linear_clocks.md:7-9, 199-218, 329-333, 427-428, 514-532
- Not found in the readable roots: the S0 spec (s0_spec.md, amendment 11 'xsel'),
  src/matched_enet.py and tests/test_sealed_mode.py. Sealed mode (C4) has not landed in this
  worktree.

## T7 (W2) Cohort-rotation ensemble: mechanism review

Verdict: pass_with_conditions (confidence medium). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: not_applicable.

Summary. T7 is a variance-reduction step, not a mechanism for beating ElasticNet. The files show a
  mostly systematic deficit (random-split gap, Adam-vs-native gap, no-edge GCN vs MLP on S) that
  averaging cannot remove. The planned 3-seed ensemble already takes two thirds of the network-only
  variance; going to 9 rotation members adds about 0.00-0.20 years of cohort-mean MAE relative to an
  equally averaged ElasticNet for R* and about nothing for H* (my estimates), while 'beats' at df 9
  needs roughly 0.4-0.9. Neither cited source has an ElasticNet control, and the challenge paper
  does not describe stopping members on their removed data set. Keep only as optional hygiene, after
  a cheap development check against a same-size seed ensemble.

Strongest objection. Averaging removes fit variance only, and most of the gap is not variance. Where
  repeat fits barely differ (random-donor split: four GCN fits span 3.39-3.48), the GCN still trails
  the same runs' 2,000-CpG ElasticNet (2.76) by about 0.7 years (pooled MAE, outer test folds of the
  random-split protocol). On inner development units (mean-unit cohort MAE, not test) an Adam-fitted
  linear model trails the native 2,000-CpG ElasticNet by 0.92 (4.61 vs 3.69) and a no-edge GCN on S
  trails the MLP on S by 0.44 (4.16 vs 3.73). The only variance that networks have and the
  ElasticNet lacks is seed and rerun noise: the planned 3-seed ensemble already removes two thirds
  of it, 9 members remove two ninths more, and in H* it is multiplied by w squared. The
  rotation-specific part (another validation group, another training subset) goes to the ElasticNet
  as well, and its alpha choice is also validation-sensitive. So T7 mostly lowers both sides, and
  its gain is largest for the unstable unanchored GCN rows that are furthest from the bar.

Mechanism real: weak.

What a linear model can already do. Everything except the model-seed part. The ElasticNet can take
  the identical rotation average: three alphas chosen on three validation groups, three fits on
  overlapping subsets, predictions averaged (still a linear clock in transformed age, with the union
  of the supports). That hedges its alpha choice, which the files show is validation-sensitive:
  three selectors on one path give 3.759 / 3.694 / 3.763 (native 2,000-CpG ElasticNet, mean-unit
  cohort MAE, inner development units, E2), and on the Kaggle seed-0 LSO test folds the P6
  ElasticNet and the refit ElasticNet differ by 0.85 (5.396 vs 6.246, pooled MAE). The blend H*
  already averages the network with a deterministic model, which shrinks network-only noise by w
  squared.

Expected gain. Back-of-envelope, cohort-mean MAE, increment over the planned clock (rotation 0 with
  3 model seeds; push_io.py:698-699). GNN: 0.05-0.25 for unanchored 2,000-CpG rows, 0.02-0.08 for
  compact or ElasticNet-anchored rows. MLP: 0.03-0.12. Matched ElasticNet: 0.00-0.06 with the plan's
  six groups (members fit about 5/6 of the rows), or -0.10 to +0.03 (a loss) if members really get
  2/3. Change of d = MAE(matched ElasticNet) - MAE(clock): 0.00 to +0.20 for R*, about 0.00 to +0.03
  for H*. For comparison: P1's SE of d for GCN vs the same-run 2,000-CpG ElasticNet was about 0.14
  on 50 units (outer test folds); with 10 units I project 0.17-0.30, and t(9) thresholds are 2.26
  (unadjusted) to about 3.1 (first Holm step of 4), so 'beats' needs d of roughly +0.4 to +0.9,
  while d today is -1.00 (P1 test, untuned GCN). T7's own effect is also too small to be seen in the
  nested test.

Kill diagnostic. Fix thresholds first; inner development units only, never test folds. Step 0 (no
  training): on the teammate's saved E2 predictions (two identical-seed GCN-on-S fits per unit, 15
  units), compare the cohort-mean MAE of the two-fit average with the mean of the two single-fit
  MAEs. If that gap is under 0.10 years, rerun noise adds under about 0.05 to a 3-to-9 step. Step 1
  (about 1-2 GPU-hours; E2 ran 120 trajectories in 19 minutes): the E7 layout on the same 15 units
  (score on cohort group 1, which no member sees; validation groups 0, 2, 3; fit on the other four
  groups) for the native ElasticNet, the MLP, the GCN and the no-edge GCN, with 3 model seeds per
  rotation, plus rotation 0 with 9 seeds. G(m) = mean MAE of the three single-rotation clocks minus
  MAE of the rotation ensemble (never negative). Stop T7 if G(GNN) - G(ElasticNet) is under 0.10
  years of mean-unit cohort MAE, or if the rotation ensemble is not at least 0.05 better than the
  9-seed rotation-0 ensemble, or if G(GNN) - G(ElasticNet) changes sign between the three fold-seed
  groups. The units overlap and were inspected before, so a pass is exploratory.

Evidence for:

- Network fits are noisy. Two identical 2,000-CpG GCN fits differ by 0.16 +- 0.32 years in pooled
  MAE over 3 fold seeds and by 0.42 (SD 0.61) in cohort-mean MAE (pilot run, outer LSO test folds;
  protocol_p1.md sections 3-4). Per-sample predictions of two same-setting GCN fits differ by 3.3
  years (outer LSO test folds, LOG.md:645-648) and by 1.4-1.6 years for the GCN on S (inner
  development units, E2 numerical repeats).
- A 3-seed MLP ensemble is better than its average member: 6.812 vs 6.995 (seeds 6.550 / 7.487 /
  6.947), pooled MAE, Kaggle seed-0 LSO test folds, P6 (LOG.md:1169-1171). The gain is real but
  small (2.6%), and the ensemble is worse than the best single seed.
- Validation groups are small (1-10 cohorts, protocol section 2). In E2 the kept checkpoint changed
  in 50 of 120 trajectories when the selector changed, with aggregate changes of -0.04 to +0.36
  years (mean-unit cohort MAE, inner development units).
- The GCN family's error on GSE147740 changes sign between fold seeds (bias -12.7, +10.9, +0.5 years
  for the gene/STRING GCN, outer LSO test folds, LOG.md:698-704), that is, between training sets
  that overlap about as much as two rotation members would. Offsets of that kind could partly cancel
  in a rotation average. This is 1 of 44 cohorts on the cohort-mean scale and 14% of the samples on
  the pooled scale.
- Published, networks only: the challenge's first-ranked entry averaged base models that each left
  one data set out (PMC11565782). Arpit et al. (NeurIPS 2022, abstract read) report that
  validation-based selection is unstable under domain shift and that averaging helps deep networks.
  Neither has a linear control.

Evidence against:

- The gap exists where fit noise is small. With random-donor splits four GCN fits span 3.392-3.482
  while the same pilot runs' 2,000-CpG ElasticNet is at 2.758 (pooled MAE, outer test folds of the
  random-split protocol; LOG.md:600-608; review.md section 6).
- Deterministic deficits that averaging leaves as they are (all mean-unit cohort MAE, inner
  development units, not test): default AdamW linear model 4.615 and EN-penalized Adam 3.945 vs
  native 2,000-CpG ElasticNet 3.694, with a higher objective than the native solver in 15 of 15
  units (E5); no-edge GCN on S 4.165 vs MLP on S 3.728 (E3).
- P1 (10 seeds, outer LSO test folds, cohort-mean MAE): the GCN is 1.00 behind the same-run
  2,000-CpG ElasticNet (95% CI 0.72-1.28) and behind in 40 of 44 cohorts; the no-edge GCN is 0.97
  behind.
- The plan already averages 3 model seeds, which removes two thirds of independent seed variance; 9
  members remove two ninths more. From the measured prediction disagreement (Gaussian approximation,
  my arithmetic): 2,000-CpG GCN, pooled MAE on outer test folds, single fit 4.42, 3 seeds about
  3.98, 9 members about 3.83, infinitely many about 3.75, against 3.35 for the same-run 2,000-CpG
  ElasticNet. So fit variance is at most about 60% of that single-fit gap, the planned ensemble
  already takes most of it, and the 3-to-9 step is about 0.15 (about 0.03-0.05 for the GCN on S on
  development units).
- In H* = w R* + (1 - w) ElasticNet the network's fit noise enters with w squared, so T7 changes the
  co-primary blend by about nothing.
- The MLP gives identical predictions on a rerun (protocol section 3); its seed variance on
  ComputAgeBench LSO is not measured in the files I read. The ElasticNet has selection variance of
  its own (see linear_model_can_do), so it gains from the rotation too.
- E2: aligning the selector with cohort scoring did not rescue the GCN (changes of -0.04 and +0.36
  for the two repeats), and validation wins reversed for the ElasticNet vs MLP-S as well (7 of 8),
  so the reversals are not specific to networks.
- T7 cannot change inner scores (each member is scored alone on its validation rows), so it cannot
  help a family through the S2 gate (within 0.3 years of the matched ElasticNet) or change the
  config choice.
- If members really fit 2/3 of the rows, each loses 20% of its rows. The only in-repo row-count
  sensitivity is on the Kaggle data with a within-study split, which by AGENTS.md must not decide
  anything about the LSO folds (context only): 20% fewer rows moved the ElasticNet from 3.420 to
  3.564 and the 3-seed MLP ensemble from 3.156 to 3.305 (test MAE, LOG.md:497-499, 819-821). That is
  as large as the whole averaging gain.
- Literature: the challenge paper has no ElasticNet on the same data and no single-model comparison,
  and its third-ranked entry, one residual network, is reported at MAE 2.46 vs 2.45 for the first;
  TabM has no linear baseline and no held-out-group split, and reports its weight-sharing ensemble
  above a plain ensemble of MLPs; Nixon et al. (2020 workshop paper, abstract read) report no
  benefit of data-resampled deep ensembles over simpler baselines; Abe et al. (2022, abstract read)
  report that an ensemble's out-of-distribution performance follows its in-distribution performance.
- Not verified: any published clock result that compares a rotation or bagged ensemble of networks
  with an equally averaged ElasticNet (I found none). No rotation ensemble has been run on project
  data (E7 was not run).

Required changes:

- Reframe the card: T7 is a variance-reduction step for the final clocks, not a route to 'beats'.
  State the expected size (my estimate: 0.00-0.20 years of cohort-mean MAE on d for R*, about 0 for
  H*) and that no cited source has an ElasticNet control.
- Run the kill test before any adoption, with thresholds fixed first, on inner development units
  only (a scoring group that no member sees; never test folds). See mechanism.kill_diagnostic.
- Add the same-size control: rotation 0 with 9 model seeds for the networks. Report the ElasticNet's
  own rotation gain next to the networks' gain, so 'rotation' is separated from 'more seeds' and
  from a gain that the ElasticNet shares.
- Define the members with the plan's six cohort groups (rotation r validates on group r; each member
  fits about 5/6 of the outer-training rows). Do not use a 3-group split: it would cut every member,
  the ElasticNet included, by 20% of its rows and could narrow the gap by weakening the bar.
- Protocol: Leonardo's decision and a section-8 entry before any S2 result; change the push_io guard
  'an outer (S5) run fits rotation 0 only'; refit the members in S5 (sealed runs store no weights,
  and inner rotations leave out the 369 shared samples); budget about 3x the nested S5 fits for all
  four graph arms, the MLP and the matched ElasticNet; say whether the 10k-CpG ElasticNet bar gets
  the same averaging or stays a single fit.
- Write down what T7 cannot change: inner scores, the S2 gate and the per-fold config choice use
  single-rotation members, and w for H* is tuned on those members, not on the final 9-member R*.
- Decide in advance how a single-cohort validation group is handled (in lso_s1 fold 3, cohort group
  1 appears to be GSE147740 alone). No member may be dropped after results.
- State that under T7 each random-graph control arm averages 9 redrawn graphs while the real arm has
  3 distinct graphs, so the graph reading is not the same estimand as with single fits.
- Correct the evidence paragraph (see factual_errors_in_card).

Errors found in the card:

- 'Each member sees fewer training rows (2/3 of the outer-training cohorts with K = 3)' does not
  match 'as in the plan's inner CV'. The plan splits the outer-training cohorts into 6 groups
  (train_gnn.py:961; protocol section 2: group 0 holds 13-21% of the samples) and 'rotation r
  validates on cohort group r' (train_gnn.py:1337-1338), so a member fits about 5/6 of the rows, the
  same as today's fit. 2/3 is the fitting share of the teammate's development units (4 fitting
  groups, 1 validation, 1 scoring; e2_transfer unit table). The sealed-mode split code (C4) is not
  in this worktree, so this rests on the flag text and on push_io.py.
- 'No extra training if the inner-rotation models of the chosen config are saved and reused' is not
  available in the planned code: sealed runs write only validation-row predictions
  (push_io.py:11-20), an outer run 'fits rotation 0 only' (push_io.py:698-699, 719-720), inner
  rotations leave out the 369 shared samples while the final models keep them (F1a), and a GCN refit
  does not reproduce the earlier fit (protocol section 3).
- 'Neural fits have far more fit-to-fit variance than the deterministic ElasticNet' is shown for the
  GCN only. Protocol section 3 says the MLP also gives identical predictions on a rerun, and its
  seed variance on ComputAgeBench LSO is not in the files I read. The ElasticNet's alpha choice
  depends on the validation rows (E2: 3.759 / 3.694 / 3.763 for three selectors, native 2,000-CpG
  ElasticNet, mean-unit cohort MAE, inner development units; LOG.md:1169-1177: P6 ElasticNet 5.396
  vs refit ElasticNet 6.246, pooled MAE, Kaggle seed-0 LSO test folds). So 'they should gain more
  from the same averaging' is not established.
- Challenge winner (PMC11565782, fetched twice): each base model was trained with one data set
  removed and a random 90% of the remaining samples, with AdamW and a OneCycle schedule over 3,000
  epochs, and validation used three independent data sets. The paper does not describe stopping a
  base model on its removed data set, which is T7's distinctive step. It reports no ElasticNet
  trained on the same data and no comparison with a single base model. The number of base models is
  not stated.
- TabM (arXiv:2410.24210; abstract and the first 100,000 characters of the HTML version read): the
  abstract's statement is that MLP-based models, TabM included, are stronger than attention- and
  retrieval-based ones. TabM is a jointly trained, weight-sharing ensemble, and the paper reports it
  above a plain ensemble of separately trained MLPs. Its baselines include no linear model; its
  splits are random (37 data sets) or time-aware (9), with no held-out-group evaluation; the median
  data set has about 20 features.
- 'in 3 of 50 folds [the validation group] is one cohort alone (GSE147740)' is correct for P1, but
  those folds are in fold seeds 2, 6 and 7 (protocol section 2), not in the primary test's lso_s0
  and lso_s1, where group 0 holds 2-10 cohorts (e2_transfer unit table). T7 would add a
  single-cohort member there: cohort group 1 of lso_s1 fold 3 appears to be GSE147740 alone
  (e2_transfer and e2_numerical; same six-group call as train_gnn.py:961, not checked in the push
  code).
- E2's reversals are cited as selection noise of the networks. The same table shows them for the
  ElasticNet vs MLP-S (7 of 8 validation wins reverse), and the E2 report says they are not specific
  to GCNs.

Sources named by the reviewer:

- notes/idea_cards.md (header, T7)
- AGENTS.md (Leakage, Test blindness, Reading LSO results, Seeds)
- reports/plan/protocol_p1.md (sections 2-4; section 8 lines 747-866)
- reports/plan/plan_gnn_push.md
- src/push_grid.py (lines 1-240)
- src/train_gnn.py (fit_nn 541-588; run_fold 956-978; rotation flags 1337-1340; sealed mode pending
  1394)
- src/push_io.py (lines 1-49, 134-135, 698-699, 719-720, 1034-1095)
- LOG.md (lines 400-431, 497-499, 600-629, 645-649, 698-707, 728, 819-821, 1144-1150, 1169-1177)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md (E2, E3, E5)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_numerical/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/rotation_proposal.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md (sections 1, 6)
- notes/lit_deep_vs_linear_clocks.md (sections 1.8, 1.13, 2.1-2.3, idea 1)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11565782 (challenge paper; Methods, 'Phase 1 Winning
  Model Architectures'; fetched twice)
- https://arxiv.org/abs/2410.24210 and https://arxiv.org/html/2410.24210 (TabM; abstract and first
  100,000 characters)
- https://mlanthology.org/neuripsw/2020/nixon2020neuripsw-bootstrapped (Nixon, Lakshminarayanan,
  Tran 2020; abstract)
- https://arxiv.org/abs/2202.06985 (Abe et al. 2022; abstract)
- https://arxiv.org/abs/2110.10832 (Arpit et al., NeurIPS 2022; abstract)

## T1 (W1) S-anchored compact GNN: repo review

Verdict: pass_with_conditions (confidence medium). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. T1 is a partial overlap. The exact ElasticNet offset with cross-fitted residuals ran in the
  pilot, a GCN on S with graph controls ran in the teammate's November runs, and gated graph
  corrections on a frozen base ran in E1, E8, E9 and E13. None gave a reliable gain. Only the
  nonlinear shared head without node-identity weights is new. No leak is unfixable, but S, the
  coefficients, the descriptors and the graph must be refit in every fold, rotation and cross-fit
  part. F1b cannot make T1 a primary G3 row; that needs Leonardo's section-8 amendment or the
  secondary label. As R* it would empty the blend and graph readings. Expect parity with ElasticNet.

Strongest objection. T1 cannot enter as a primary G3 row through F1b. F1a allows only ranges from
  literature defaults or round grids, the archs of PRIMARY_ARCHS, the P1 graph and 24 configs per
  clock, and F1b may look only at time and memory (protocol_p1.md:806-812; push_grid.py:10-11,
  27-29). T1 is a new model class. Its node set S and its graph on S were adopted after the
  teammate's development runs on lso_s0-s2 had already shown their accuracy and their inner graph
  effect, which is the condition F1a labels "secondary, chosen on inner graph effect". If T1 became
  R* anyway, both primary readings would be empty: H* would blend ElasticNet with ElasticNet plus a
  small correction, and four arms that all nearly equal ElasticNet would meet the +-0.3-year
  equivalence margin by construction.

Repeat status: partial_overlap.

Closest prior work. (1) Pilot enet+ models (LOG.md:292-311; train_gnn.py:45-48, 383-414, 892-903):
  ElasticNet kept exact as an offset, zero-initialized correction, cross-fitted residuals, "no
  correction" allowed, on 2,000 CpGs. Pooled MAE on outer LSO test folds, 3 seeds, same-run
  2,000-CpG pilot ElasticNet 3.42 +- 0.17: ElasticNet + MLP correction 3.50 +- 0.18, ElasticNet +
  GCN correction 3.84 +- 0.86. The GCN correction kept "no correction" in 28 of 30 fits (13 of 15
  under LSO), and the two chosen LSO corrections raised the fold's test MAE (3.18 to 5.21, 3.66 to
  8.61). (2) GCN on S with the P1 rule among S and rewired and no-edge controls: gnn_support_ac
  (anna log/2026-11-06_ac_gnn_support.md) and E2/E3 (session_report.md:47-94;
  e3_analysis/RESULTS.md). Cohort-mean MAE over 15 inner development units, not test, in-run
  2,000-CpG ElasticNet (MSE selector) 3.76: GCN on S 3.88, rewired 4.09, no edges 4.17, MLP on S
  3.60. In E3 no subset passed the advancement rule. (3) gnn_mlphead_ac
  (cohort_diagnostics/README.md:7, 25-27): a GCN on S with an adapted MLP head trailed the MLP on S
  by 0.197 years; the original readout trailed by 0.340 in the same run (same scale and units). (4)
  Validation-gated graph corrections on a frozen base, cohort-mean MAE, same 15 development units,
  base = MLP on S at 3.6031: E1 within-S warm gate 3.5835 with signs that differ across fold seeds;
  E8 neighbor products 3.6014, with rewired partners at 3.585 and 3.589; E9; E13 3.6053. All failed
  their fixed screens. (5) senet, a shared neighbor correction of the inputs before ElasticNet
  (LOG.md:557-572): pooled MAE on outer LSO test folds, 3 seeds, same-run 2,000-CpG ElasticNet
  3.419, senet 3.448, senet on the rewired graph 3.431; validation chose smoothing on the real graph
  in 11 of 15 LSO folds, and the test studies did not gain. (6) Planned: the G3 family
  (push_grid.py:13-14, 175-187, 345-388) already has 4 enet+ rows and 4 skip_init rows, with
  low-rank and MLP readouts, at k 1000-5000. Limit of this check: the export has no design file for
  gnn_mlphead_ac or gnn_diff_ac (session_search_inventory.md:42-48), so their overlap with the
  shared head could not be checked.

Material difference. New: a nonlinear correction function shared by all CpGs and conditioned on
  label-derived descriptors, with no node-identity embedding and no per-node readout, read out
  through the frozen ElasticNet coefficients; and the combination of the ElasticNet offset with S as
  node set (earlier S runs were standalone GCNs, earlier enet+ runs used 2,000 CpGs). Not new,
  despite the card: S as node set with the P1 rule and controls, the ElasticNet-exact start, the
  cross-fitted residual target, the validation gate, and a compact readout. The change is material
  as an architecture: a few thousand shared weights replace about 29,000 (S, hidden 32) to 128,000
  (2,000 CpGs) node-specific values, and full cross-fitting becomes possible. It is not material as
  a question: "a gated graph correction on a frozen sparse base" has been run five times without a
  reliable gain, and the linear part of T1's function class is senet restricted to S.

Leakage risks:

- S, the coefficients a_v and the alpha are label-dependent: fitting-row ages set them, and
  validation-row ages enter through the alpha choice. Taking them from another rotation, another
  fold, the --final fits or the teammate's result folders would put validation or test cohorts' ages
  into the node set, the readout weights and the descriptors.
- Descriptors: the age correlation and the ElasticNet coefficient use ages; the between-study
  variance share uses the cohort structure and the beta values; mean and SD use beta values. Any of
  them computed on more than the unit's fitting rows uses validation or test cohorts.
- The graph on S depends on S (so on ages) and on fitting-row correlations. The rewired and ER
  controls must be drawn from that unit's graph.
- The existing enet+ path cross-fits the coefficients only (train_gnn.py:760-778, 396-411). The
  screen, imputation, scaling and alpha, and in T1 also S, a_v and the descriptors, see the ages of
  the held-out part. The training offset comes from part models with their own supports, while the
  test offset is the full model whose coefficients are also the head's readout weights. This is a
  train-test mismatch for the head, not a test leak.
- Validation rows choose the alpha (and so S), the epoch and the "no correction" gate. As far as the
  plan says (rotation r validates on cohort group r; no separate scoring group; sealed mode has not
  landed, so this could not be checked in code), they also give the inner score. With epoch -1 as a
  candidate (train_gnn.py:565-581), an anchored row's selected validation MAE can never be above its
  in-run ElasticNet's, so its inner score, the S2 gate, the per-fold winner and w are biased in its
  favor.
- Design level: the architecture was chosen after repeated looks at 15 development units cut from
  the outer-training rows of lso_s0-s2, where 38 of the 44 cohorts were scored
  (cohort_diagnostics/README.md:15); lso_s0 and lso_s1 carry the primary test. It also rests on seen
  test aggregates (P1; the pilot's enet+ outcome).
- At test time there is no leak if prediction stays single-sample and every statistic is frozen from
  the fitting rows.

Protocol conflicts:

- Grid rule: F1a allows ranges from literature defaults or round grids, and F1b fixes grids after a
  smoke test of time and memory only (protocol_p1.md:806-812). "Node set = S" and the shared head
  come from development accuracy results, so F1b cannot add them. A section-8 amendment by Leonardo
  can (AGENTS.md:178-180, 337).
- Primary families use only the archs of PRIMARY_ARCHS and the P1 graph on the k screened CpGs
  (push_grid.py:27-29). T1 is a new model class without a trainable linear skip, while F1a describes
  R* as a GCN, GIN or GraphSAGE "with its linear skip" (protocol_p1.md:758-760).
- Primary graph: the rule is the P1 rule, but applied inside S it gives a different graph (73% of a
  kept CpG's P1 neighbours lie outside S; anna log/2026-11-07_ac_neighbor_resid.md:36-37). Its inner
  graph effect has been seen: GCN on S minus rewired -0.21 and minus no edges -0.29, cohort-mean
  MAE, 15 inner development units, with a sign change under the pooled selector in E3. F1a labels a
  graph adopted that way "secondary, chosen on inner graph effect" (protocol_p1.md:796-799).
- Matched budget: 24 configs per clock (G1 16 + G3 8; push_grid.py:12-17, 103-107). T1 rows must
  replace G3 rows, and the MLP must get the same non-graph knobs (protocol_p1.md:790-793).
- Seen list and registry: F1a's list (protocol_p1.md:806-808) does not name the E1-E16 development
  results or the pilot's enet+ test outcome (LOG.md:302-311), and that search is not in
  results/dev_lk_push/registry.csv.
- Anchor and bars: the enet+ path anchors on the in-run ElasticNet at l1_ratio 0.5
  (train_gnn.py:403), not on the matched ElasticNet (24 configs, k up to 10,000). The card does not
  say which ElasticNet defines S and the offset, so T1 may start behind both bars.
- H* is co-primary: with an anchored R*, H* is ElasticNet blended with ElasticNet plus a small
  correction, so the blend and the H* vs H_MLP comparison lose their meaning.
- Graph reading: four arms that all nearly equal ElasticNet meet the section-4 equivalence margin of
  +-0.3 years by construction (protocol_p1.md:87-88). That reading would describe the anchor, not
  the graph.
- S2 gate: an anchored family passes "within 0.3 years of the matched ElasticNet" almost by
  construction (protocol_p1.md:814-816).
- Test blindness: no conflict. T1 needs no closed file. Its motivation uses test aggregates that
  were already seen (P1, on the seen list; the pilot's enet+ outcome, not named there) and inner
  development results.

Safeguards:

- One function builds the screen, scaling, ElasticNet, S, a_v, descriptors, graph and control graphs
  from the unit's fitting rows, with the alpha as the only validation-dependent input. A unit test
  checks by row IDs that no validation or outer-test row enters them and that the 369 shared samples
  are dropped first.
- Full cross-fitting: each of the 5 cohort-disjoint parts gets its screen, scaling, ElasticNet, S_k,
  a_k, descriptors and graph from the other parts. This is feasible because the head has no
  node-specific weights; it costs 5 extra screens and graphs per unit and new code. A cohort-level
  sample split (ElasticNet on one half of the fitting cohorts, head on the other) is a simpler
  alternative.
- All development runs in sealed mode (--val-only), with every variant logged in
  results/dev_lk_push/registry.csv.
- Compare T1 with its in-run ElasticNet on rows that did not pick the epoch (a separate inner
  scoring group), or only in the nested outer test. Report how often "no correction" is kept.
- Descriptors use no graph statistic, so the four arms share them.
- A dated section-8 entry before any run that lists what had been seen: E1-E16 and the earlier ac
  runs on lso_s0-s2, and the pilot's enet+ test outcome.
- Feasibility: every safeguard is feasible, but all need new code on top of sealed mode (C4) and
  components C5-C7, which have not landed in this worktree (train_gnn.py:212-228, 1393-1394). F1b is
  overdue (target Nov 6, no section-8 entry, grid still PROVISIONAL) and F2 is on Nov 20.

Required changes:

- Run T1 only as a labeled secondary family ("chosen after inner development results on lso_s0-s2,
  including a seen inner graph effect on S"), never as R* and never inside H*. To make it primary,
  Leonardo must add a dated section-8 entry before any S1 or S2 result exists; F1b cannot do it.
- If Leonardo amends: extend the seen list (E1-E16, the earlier ac runs, the pilot's enet+ test
  outcome), name the G3 rows that T1 replaces so each clock keeps 24 configs, give the MLP clock the
  same non-graph knobs (S as input set, enet+mlp on S), and put T1 first in the cut order.
- Fix in writing before any run: the anchor ElasticNet (k, l1_ratio, selector), the graph
  construction on S, the message function (one of GCN, GIN, GraphSAGE), the descriptor list (no
  graph statistics, so the four arms share it), the head size, and which rotation's fit scores the
  outer test.
- Refit the screen, scaling, ElasticNet, S, a_v, descriptors, graph and control graphs inside every
  outer fold and every inner rotation, after dropping the 369 shared samples. Never reuse them
  across units, from the --final fits or from the teammate's result folders. Add a row-ID unit test
  in the style of tests/test_sealed_mode.py.
- Cross-fit fully (screen, scaling, S, a_v, descriptors and graph per part), or use a cohort-level
  sample split. The existing enet+ path cross-fits the coefficients only, which is not enough for a
  head whose inputs and readout weights are themselves fitted on ages.
- Run the CPU kill diagnostic first (see mechanism.kill_diagnostic), with its threshold fixed in
  advance, and stop if it fails.
- Report with every T1 result: its in-run ElasticNet, the no-edge head, enet+mlp on S, the share of
  fits that keep "no correction", and the mean absolute prediction change. State in advance that
  arms equal to ElasticNet do not show "no useful graph effect", and that a gain shared by the
  no-edge head or the MLP control is not a graph effect.
- Correct the card: S as node set is not new; add senet, E8, E9, E13, gnn_mlphead_ac and the planned
  low-rank and MLP readouts to the overlap; replace "removes two measured deficits" and "460 x 4,900
  pairs" with what the sources support; give the range of |S|.

Errors found in the card:

- "New here: S as the node set" is contradicted. The P1 GCN on S, with the P1 rule among S and
  rewired and no-edge controls, ran on 2026-11-06 (anna log/2026-11-06_ac_gnn_support.md:14-17) and
  again in E2/E3 (session_report.md:47-94). The card itself quotes that run's 4.16.
- "It removes two measured non-graph deficits": the sources measure gaps, not these causes. For (a),
  E5 states that it does not show how much of a GCN's error an optimizer change would recover
  (session_report.md:128; ac_graph_failure_synthesis README:9), and the frozen native offset was
  already in the pilot's enet+ models without a gain. For (b), the sources say only that the gap
  "exists without inter-CpG messages" (README:11); the one run that changed the readout
  (gnn_mlphead_ac) left a 0.197-year gap to the MLP on S (cohort-mean MAE, inner development units).
- "g is fitted on about 460 x 4,900 (CpG, sample) pairs, not on 4,900 rows": the training loss has
  one residual target per sample (train_gnn.py:555, 573). The supervised sample size stays about
  4,900 rows from fewer than 44 cohorts.
- "Training target: cross-fitted ElasticNet residuals (the existing enet+ path)": the existing path
  cross-fits the coefficients only. The screen, imputation, scaling and alpha use all inner-train
  rows (train_gnn.py:760-778, 402-411), and the path has no S, a_v or descriptors.
- "It could be a primary G3 row if F1b accepts ...": F1b only fixes the grids after a smoke test of
  time and memory (protocol_p1.md:811-812), and primary families are limited to PRIMARY_ARCHS and to
  literature or round-grid ranges (push_grid.py:10-11, 27-29). A new model class needs a section-8
  amendment by Leonardo.
- Imprecise: "about 460 CpGs". The logs give |S| from 49 or 54 to 877 with mean 451-452 on the
  development units, and a mean of 562 non-zero CpGs for the P1 ElasticNet on outer folds
  (ac_graph_gap_2026-11-07/review.md:83). With the matched ElasticNet's l1_ratio levels (0.1-0.99)
  and k up to 10,000 the size is not fixed.
- Omission in "Known overlap": senet (LOG.md:557-572), E8, E9, E13, gnn_mlphead_ac, and the planned
  low-rank and MLP readouts (push_grid.py:185-187).

Sources named by the reviewer:

- notes/idea_cards.md:9-18, 22-53
- AGENTS.md:73-82 (Leakage), 84-159 (Test blindness), 161-180 (Reading LSO results), 332-338
- reports/plan/protocol_p1.md:15-18, 62-98, 747-866 (F1a: 758-763, 788-801, 806-816; 08:02 entry:
  849-866); last section-8 entry is 2026-10-31 08:53 (line 867), no F1b entry
- reports/plan/plan_gnn_push.md:60-70, 137-188, 190-200, 206-229
- src/push_grid.py:8-35, 86-108, 174-219, 345-397
- src/train_gnn.py:45-48, 192-228, 383-414, 541-588, 732-778, 892-903, 1337-1338, 1393-1394
- src/gnn_models.py:105-112, 130-135, 173
- LOG.md:292-311, 340, 400-419, 557-572, 600-603, 808-809, 1144-1150
- ac/enet-support:log/2026-11-04_ac_enet_support.md:41-74
- ac/enet-support:log/2026-11-06_ac_gnn_support.md:14-17, 31-56
- ac/enet-support:log/2026-11-07_ac_neighbor_resid.md:34-61
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md:9-15, 19-35
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md:21-45, 47-94, 115-134,
  144
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md:7-11, 15
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e3_analysis/RESULTS.md:11-42
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e5_analysis/INTERPRETATION.md:13-29,
  63-69
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/cohort_diagnostics/README.md:7, 15, 21-35
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_search_inventory.md:36-51
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/rotation_proposal.md:34
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md:34-51, 79-89, 125
- ac/enet-support:reports/analysis/ac_graph_interaction_20261108/README.md:13-26, 46-59
- ac/enet-support:reports/analysis/ac_frozen_input_denoise_20261108/README.md:3-5, 13-47
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md:7, 16-29
- Not in the export, so not checked: experiment_registry.json of ac_codex_argon_20261108, and the
  result folders and design files of gnn_mlphead_ac and gnn_diff_ac. The S0 spec that push_grid.py
  cites (amendments 2, 6, 7, 10, 15) was not among the named files.

## T1 (W1) S-anchored compact GNN: mechanism review

Verdict: fail (confidence high). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. T1 guarantees parity with ElasticNet by construction but offers no credible way for a GNN
  to beat it. The head gets one cross-fitted residual per sample (about 4,900 targets, about 30-35
  cohorts), not 460 x 4,900 pairs. Its linear parts are inside ElasticNet's class; the no-edge part
  is an additive warp that a basis-expanded ElasticNet matches; the edge part repeats interactions
  measured at 0.00-0.03 years (cohort-mean MAE, inner development units) with rewired graphs as
  good. The existing anchored-correction path had a higher pooled MAE than its same-run ElasticNet
  under LSO in the pilot (outer test). Expected gain 0.00-0.03 years cohort-mean; Holm at df 9
  cannot show it. Keep only as a gated parity and attribution arm.

Strongest objection. The card's central premise is wrong, and its own claim is not a win. Claimed
  mechanism as one falsifiable sentence: one small function g, shared by the about 460 support CpGs
  and conditioned on fixed descriptors and a neighbour message, learns from cross-fitted ElasticNet
  residuals a correction that lowers held-out-cohort cohort-mean MAE below the matched ElasticNet,
  and more so with real edges than with rewired, random or no edges. The enet+ path that T1 reuses
  gives the head one out-of-fold residual per sample (about 4,900 targets from about 30-35 cohorts;
  src/train_gnn.py:555, 573, 777), not 460 x 4,900 supervised pairs. The head is therefore a
  regression of that residual on a few a_v-weighted pooled statistics of the sample's S values. Each
  part of it is one of three things: (1) inside ElasticNet's class (terms linear in z or in
  neighbour means, descriptor-dependent reweighting, slope recalibration); (2) an additive per-CpG
  warp that a native ElasticNet on a basis expansion, or a GAM, represents without a GNN or a graph;
  (3) a graph-local interaction of the kind E1 and E8-E12 already measured within about 0.03 years
  of the MLP on S (mean-unit cohort MAE, 15 inner development units), with rewired graphs as good or
  better. The only nonlinear gain measured in this data belongs to a full-interaction MLP on S; T1
  can represent only the additive and graph-local subsets of it. The ElasticNet-exact start is not
  new: the same anchored path scored 3.50 (MLP correction) and 3.84 (GCN correction) against 3.42
  for the same-run 2,000-CpG ElasticNet under LSO on the pilot's outer test folds (pooled MAE, 3
  seeds), and 2.74 against 2.76 under random splits. The card itself expects 'parity plus at most
  the small nonlinear gain' of the MLP on S (0.03-0.09 years, cohort-mean MAE, inner development
  units, native 2,000-CpG ElasticNet). That is the size of the ElasticNet's own selector spread
  (0.07 on the same units) and below what Holm over 4 pairs at df 9 can show. The blend H* adds
  nothing, because it equals ElasticNet plus a rescaled correction. The card names no graph
  mechanism at all.

Mechanism real: weak.

What a linear model can already do. No extra inputs: the head sees only the standardized values of
  S, while the anchor ElasticNet sees the whole 2,000-CpG screen, so the linear model has more
  inputs, not fewer. The descriptors d_v are constants per CpG and carry no per-sample information.
  Inside the linear class (ElasticNet can represent it; only its uniform penalty may not find it):
  every head term that is linear in z_v or in a neighbour mean m_v (all neighbours are in S),
  including 'self minus neighbours' contrasts; descriptor-dependent reweighting a_v(1 + c(d_v)),
  which is a weighted (penalty-factor) ElasticNet; a global slope or intercept recalibration.
  Outside the linear class: (1) a per-CpG nonlinear warp whose shape is shared through d_v. With no
  edges the model is exactly additive, y = EN + sum_v a_v g(z_v, d_v), a restricted GAM. A native
  ElasticNet on a basis expansion of S, or a 1-D recalibration of the output, represents it, so this
  part is a learned preprocessing step from which ElasticNet gains equally. (2) Nonlinear functions
  of (z_v, m_v): graph-local interactions, the only part that depends on edges. So against
  ElasticNet the claim is a small function-class difference, and against the same-input MLP on S it
  is only a prior (weight sharing), because the head's class is a strict subset of the MLP's. The
  card's own mechanism list (a, b) is deficit removal plus that prior; it names no graph mechanism.

Expected gain. About -0.08 to +0.10 years of cohort-mean MAE against its own anchor ElasticNet, most
  likely 0.00 to +0.03. Ceiling: the unrestricted MLP on S gains 0.09 (3.603 vs 3.694, pooled-MAE
  selector) or 0.03 (3.728 vs 3.763, cohort selector) over the native 2,000-CpG ElasticNet on the 15
  inner development units (mean-unit cohort MAE). That is 1-2.5%, or 0.04-0.10 on the scale of the
  P1 same-run ElasticNet (3.945 cohort-mean, outer test, 10 seeds). T1's class (additive plus
  graph-local terms) is a subset of that MLP, and the two existing models of those subsets on S, the
  no-edge GCN (4.16-4.17) and the real-graph GCN (3.82-3.96), sit above both the MLP on S and the
  ElasticNet on the same units. Floor: the same anchored path with an MLP head on 2,000 CpGs gave
  pooled MAE 3.50 vs 3.42 under LSO and 2.74 vs 2.76 under random splits (pilot outer test, 3 seeds,
  same-run ElasticNet). Closed-form corrections over the frozen MLP on S (E8-E13) stayed within
  about 0.03 (3.575-3.608 vs 3.603). Noise: the ElasticNet's selector alone moves it by 0.07 on the
  same units; small corrections change sign across fold seeds (E1: +0.08, -0.18, +0.04; E4: +0.20,
  -0.09, -0.13); E13 changed predictions by 0.40 years on average with a net cohort-MAE change of
  +0.002; identical GCN fits differ by 0.16 +- 0.32 (pooled MAE, outer test). Rule: Holm over 4
  pairs at df 9 needs |t| of 2.26 to 3.11, depending on rank. Even if the paired SE were only 0.03
  years (my assumption; no file measures it for anchored models), d would have to reach 0.07-0.09,
  the top of the range, with a lower pooled MAE as well. In hard cohorts the cohort MAE is close to
  the absolute cohort offset, which a per-CpG rule cannot move in a known direction. The blend adds
  nothing because H* is the same model with a rescaled correction.

Kill diagnostic. On the 15 existing inner development units (or the F1a inner rotations; never an
  outer test fold), with thresholds written down first. K1 (CPU, closed form, minutes): ridge
  regression of the leave-cohort-out ElasticNet residual on about 10 pooled statistics that span the
  head, phi_k = sum_v a_v b_k(z_v, m_v, d_v) (for example sum a_v z_v, sum a_v z_v^2, sum a_v
  relu(z_v), sum a_v z_v m_v, sum a_v z_v d_v), with cohort-level cross-fitting, for the real graph,
  two rewired graphs and no edges. This is the convex version of T1's head. K2 (CPU): native
  ElasticNet on S with a per-CpG basis expansion (z, z^2, hinge), same alpha path and selector as
  the matched ElasticNet. K3 (about 10 GPU-minutes, existing code path): enet+mlp restricted to S,
  the superset class of the head. Stop T1 if none of K1-K3 lowers mean-unit cohort MAE below the
  same-selector ElasticNet by at least 0.05 years with the same sign in all three fold seeds, or if
  validation keeps 'no correction' in most fits. If K2 shows the gain, it belongs to the ElasticNet
  bar and is not a GNN effect. Stop the graph claim if K1 real minus rewired is under 0.02 years or
  changes sign across fold seeds. My verdict would change to a conditional pass only if K1 or K3
  gains at least 0.10 years in all three fold seeds and in at least 11 of 15 units, K2 and a 1-D
  recalibration do not reproduce it, and the real-graph terms beat both rewired graphs and no edges
  by more than 0.05 years in all three fold seeds.

Evidence for:

- Inner development units (15 overlapping units, mean-unit cohort MAE): MLP on S 3.603 vs native
  2,000-CpG ElasticNet 3.694 (pooled-MAE selector), 3.728 vs 3.763 (cohort selector). MLP on S vs a
  neural linear model on S: -0.23, with all three fold-seed means in favour (E5). A small nonlinear
  gain on S exists in development.
- Deficit (a) is measured: explicitly ElasticNet-penalized Adam has a higher fitting objective than
  the native solver in all 15 inner units (E5). Anchoring removes it by construction.
- The no-edge GCN on S (4.17 / 4.16, pooled / cohort selector, inner units) is 0.34 worse than a
  plain neural linear model on S (3.83 / 3.82; E5), although it contains a linear skip. The per-node
  branch costs accuracy, which fits (b) as a diagnosis.
- With free tables, the real-graph GCN on S scored below its rewired and empty arms on aggregate
  (3.89 / 3.90 vs 4.21 / 4.06 and 4.17; pooled selector, inner units; E2), so edges inside S are not
  inert for that model. It still trailed the MLP on S and the ElasticNet, and identical-seed repeats
  differed by up to 0.41.
- Published, within-data-set splits: AltumAge on the 903 ElasticNet-selected CpGs 2.302 vs its
  ElasticNet 2.621 (median absolute error; checked). GP-age on 30 CpGs: a GAM 2.19 and the Gaussian
  process 2.10 vs linear regression 2.70 (median error; the linear figure is for a different model
  version; checked). An additive per-CpG model carried most of the nonlinear gain reported there.
- Published, held-out blood studies: DeepMAge 2.77 vs a refit ElasticNet 3.23 (median absolute
  error, 15 verification studies; checked). How that ElasticNet was built is in the supplement: not
  verified.
- Diet Networks (checked): one parameter-prediction network shared across features and fed
  per-feature descriptors cut first-layer parameters by about 4,000 times and lowered error from
  8.31% to 7.44% against the unshared network (5-fold CV, classification, about 3,450 samples). Most
  differences are within one SD, and there is no sparse linear baseline.
- One statistical point in T1's favour: an anchored model's paired difference to its own ElasticNet
  should have a much smaller SE than a free GCN's (protocol section 4 projects about 0.2 years for
  free GCN arms), so a small but consistent gain is testable in principle.

Evidence against:

- The loss is one scalar per sample: MSE over rows on (target - out-of-fold ElasticNet prediction)
  (src/train_gnn.py:555, 573), with 5 cohort-level cross-fit parts (line 777). That is about 4,900
  targets from about 30-35 cohorts. The cohort offset is the main LSO error (pilot same-run
  ElasticNet, pooled MAE, outer test, 3 seeds: 2.76 random split vs 3.42 LSO); it has only that many
  realizations, and a per-CpG rule cannot see it at test time.
- The same anchored path already ran. Pilot outer test folds, pooled MAE, 3 seeds, same-run
  2,000-CpG ElasticNet: random split 2.74 (ElasticNet + MLP correction) vs 2.76; LSO 3.50 vs 3.42;
  ElasticNet + GCN correction 3.84 vs 3.42 under LSO. The GCN correction kept 'no correction' in 28
  of 30 folds, and the two chosen corrections raised the fold's MAE from 3.18 to 5.21 and from 3.66
  to 8.61 (LOG.md:296-311). Benchmark fits kept no correction in all 3 seeds (LOG.md:808-809).
- Graph-local terms fitted in closed form over the frozen MLP on S (E8-E12): 3.575-3.608 vs 3.603
  (mean-unit cohort MAE, inner units), with rewired graphs as good or better; within-S products
  3.590 and 3.594 (E10, E12). Within-S neighbour gates (E1): cold 3.672 vs MLP on S 3.603; warm
  3.584 with fold-seed differences +0.08, -0.18, +0.04 and no rewired control.
- Neighbours inside S share age signal: replacing a value by 'value minus neighbour mean' moved the
  CPU MLP on S from 3.713 to 5.662 (inner cohort MAE; review.md section 4). Messages from other
  clock CpGs cannot separate 'older person' from 'shifted cohort'.
- The no-edge T1 arm is an additive model. The existing additive model on S (no-edge GCN, free
  shapes) scores 4.16-4.17 against 3.83 for a plain neural linear model on S (inner units). This is
  confounded with the free tables and the optimizer, but it means the files hold no positive
  evidence for an additive gain; the only nonlinear gain belongs to the full-interaction MLP.
- A parameter-count reading of (b) does not fit: the free-table GCN on 460 nodes has about 32,000
  parameters (gnn_models.py:105-112, hidden 32, 2 layers), while the MLP on S has about 135,000 if
  it is the repo's MLPClock with 256 and 64 units (my assumption; the teammate's script is not in
  the export), and the MLP is the better model.
- ElasticNet does not gain from a refit on S (3.761 vs 3.694 pooled selector, 3.762 vs 3.763 cohort
  selector; inner units, E5), so undoing shrinkage is not a free gain.
- Readout mismatch: a_v, S and label-derived descriptors come from the full fit, the targets from
  other coefficient vectors. sum_v a_v z_v is the in-sample ElasticNet score of the training row, so
  a linear head component can learn to add it back; at test time that only rescales the prediction.
- Published, held-out data sets (checked): AltumAge 3.194 vs its ElasticNet 3.204 (median absolute
  error, leave-one-data-set-out, 20,318 CpGs), against 2.302 vs 2.621 within data sets on the
  ElasticNet-selected CpGs.
- Published (checked): a transformer with weights shared across CpG tokens, pre-trained on more than
  100,000 samples, scored 2.55 against 2.45 for an ensemble of small MLPs with per-CpG weights on
  500 unseen blood samples (mean absolute error). That paper has no ElasticNet fitted on the same
  data.
- Published (checked): a comparison of GNNs on feature graphs in transcriptomics concludes 'GNN
  rarely provides a real improvement in prediction performance'; random or complete graphs were
  comparable unless the graph was the true generating network. Bernabeu et al. keep 56 squared terms
  among 2,330 features at n = 24,674; the main text does not quantify their gain (supplement not
  read).
- The design's own source notes do not claim a win: lecture_03.md Idea 3 ('Unlikely to show that
  edges matter'), lecture_04.md ('effects of a few hundredths of a year in cohort-mean MAE at
  best'), lecture_05.md Idea 1 ('a gain beyond ElasticNet is uncertain').
- No blend gain: H* = w R* + (1 - w) ElasticNet = ElasticNet + w x correction. The error diversity
  behind the published averaging gain is absent by design.
- Not verified: whether a logit (M-value) warp changes ElasticNet clock accuracy (one search found
  no direct comparison); how AltumAge aggregates its leave-one-data-set-out values; any published
  test of a head shared across CpGs against an ElasticNet under held-out studies (none found). Web
  pages were read through a summarising fetch; figures and supplements were not read.

Required changes:

- State the claim as it is: parity by construction plus at most a small non-graph nonlinear gain.
  Remove 'fitted on about 460 x 4,900 pairs'; write 'one out-of-fold residual per sample, about
  4,900 targets from about 30-35 cohorts'.
- Gate T1 with the kill diagnostics on inner development units (mechanism.kill_diagnostic) before
  any GPU family is added. Write the thresholds down before reading the results.
- Add the missing controls: (a) a native additive model, ElasticNet on S with a per-CpG basis
  expansion (z, z^2, hinge), which is the no-edge arm's function class without Adam; (b) a 1-D
  recalibration of the ElasticNet output (slope, intercept, monotone spline) fitted on the same
  cross-fitted predictions; (c) a weighted ElasticNet whose penalty factors depend on the same
  descriptors; (d) descriptors shuffled across CpGs; (e) a global message (mean over all of S) to
  separate local structure from a per-sample state; (f) the free-table enet+gcn on S, to test the
  claim that the tables are what costs accuracy.
- Use as the bar the same ElasticNet that anchors the head in that fold (same k, l1_ratio and
  alpha). Otherwise the difference mixes in ElasticNet-version effects, which reach 0.07 years of
  cohort-mean MAE on inner development units from the selector alone (3.694 / 3.759 / 3.763).
- Remove the readout mismatch: a_v, S and the label-derived descriptors come from the full fit, but
  the residual targets come from 5 cross-fit models with other coefficients. For each training row
  use the coefficients, support and descriptors of the cross-fit model that produced its residual
  (or cross-fit screening, S and descriptors too), or project the head's output off the ElasticNet
  score.
- Use an age-adjusted between-study variance share as the descriptor. The unadjusted share also
  measures age differences between studies (review.md section 3).
- Report engagement for every arm: the share of fits that keep 'no correction' and the mean absolute
  correction in years. State in advance that the arms are identical whenever no correction is kept,
  so a section-4 equivalence result would then say nothing about the graph.
- Do not count H* for an ElasticNet-anchored model as separate evidence: it is the same model with a
  rescaled correction.
- Protocol: run it as a labeled secondary family unless Leonardo amends F1a before any S2 result.
  F1a defines R* as a GCN, GIN or GraphSAGE recipe with its linear skip on the P1 graph, and 'node
  set = S' comes from the inner development units.

Errors found in the card:

- 'g is fitted on about 460 x 4,900 (CpG, sample) pairs, not on 4,900 rows': the enet+ path that the
  card reuses trains on one out-of-fold residual per inner-train row (src/train_gnn.py:555 and 573,
  MSE over rows), from 5 cohort-level cross-fit parts (line 777). There are about 4,900 targets from
  about 30-35 cohorts and no node-level label; the 460 x 4,900 pairs are inputs. lecture_05.md
  section 3 makes the same statement for 2,000 x 4,900.
- 'New here: S as the node set': GCNs on S with real, rewired and empty arms already ran on the
  inner development units (E2 and E3 in session_report.md; review.md section 2). Real GCN on S:
  3.82-3.96 against 3.73 for the MLP on S and 3.76 for the native 2,000-CpG ElasticNet (mean-unit
  cohort MAE, cohort selector). New is only the shared head combined with the anchor.
- '(b) the GNN's identity embedding and readout cost accuracy even without edges (4.16 vs 3.73)':
  the numbers match E2 and E3 (inner units, cohort selector), but the files do not isolate the
  tables as the cause. The no-edge GCN is additive across CpGs while the MLP has all interactions
  (lecture_03.md section 3), and review.md says restricting to S changes 'feature identity, graph
  topology, parameter count and optimization together'. The card quotes '2 x 2,000 x 32 values' next
  to this claim; on S the tables hold about 2 x 460 x 32.
- 'Known overlap' leaves out results of the same anchored path. On the pilot's outer test folds
  (pooled MAE, 3 seeds, same-run 2,000-CpG ElasticNet 3.42 under LSO) the ElasticNet + MLP
  correction scored 3.50 and the ElasticNet + GCN correction 3.84; under random splits 2.74 and 2.76
  against 2.76 (LOG.md:296-303). The card says validation chose 'no correction' in 13 of 15 LSO fits
  but not that the two chosen corrections raised the fold's MAE from 3.18 to 5.21 and from 3.66 to
  8.61 (LOG.md:309-311). So deficit (a) was already removed in those runs.
- 'it could be a primary G3 row if F1b accepts node set = S and the shared head as grid levels': F1a
  defines R* as a GCN, GIN or GraphSAGE recipe with its linear skip on the P1 graph, and
  src/push_grid.py limits primary families to PRIMARY_ARCHS, k in (1000, 2000, 5000) and literature
  or round grids. This needs an F1a amendment or a secondary label, not only an F1b grid level.
- Minor: 'S (about 460 CpGs)' holds for the teammate's inner development units; review.md reports a
  mean of 562 non-zero CpGs for the P1 ElasticNet on outer folds.
- Outside the T1 section (T3 card; plan_gnn_push.md section 1; lit_deep_vs_linear_clocks.md 1.1):
  AltumAge's 3.194 / 3.204 / 2.934 are labelled 'pooled MAE' or 'MAE'. The paper defines MAE as the
  median absolute error, and its text does not say how the leave-one-data-set-out values are
  aggregated (checked on the PMC page).

Sources named by the reviewer:

- notes/idea_cards.md
- notes/lecture_03.md
- notes/lecture_04.md
- notes/lecture_05.md
- notes/lit_deep_vs_linear_clocks.md
- AGENTS.md
- reports/plan/protocol_p1.md (lines 1-140 and 747-866)
- reports/plan/plan_gnn_push.md
- src/push_grid.py (lines 1-240)
- src/gnn_models.py
- src/train_gnn.py (lines 36-55, 380-414, 538-588, 760-816; cited by plan_gnn_push.md and
  prior_optimizer_inventory.md)
- LOG.md (lines 284-334 and 800-815; cited by plan_gnn_push.md and prior_optimizer_inventory.md)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9158789/ (AltumAge: metric definition,
  leave-one-data-set-out values, ElasticNet-selected CpGs)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC10545910/ (GP-age: GAM, Gaussian process and linear
  models on the same CpGs; random 70/30 split)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8279523 (DeepMAge: held-out blood studies)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9976489/ (Bernabeu et al. 2023: quadratic terms,
  pre-selection)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11565782 (Biomarkers of Aging Challenge: top three
  entries)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC10939369/ (Brouard et al. 2024: GNNs on feature graphs in
  transcriptomics)
- https://ar5iv.labs.arxiv.org/html/1611.09340 (Diet Networks: parameter prediction shared across
  features)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6691990 (Snir et al. 2019, logarithmic epigenetic ageing;
  search summary only, not opened)

## T2 (W4) Reference-anchor offset graph (RefNorm): repo review

Verdict: pass_with_conditions (confidence medium). Chance to beat ElasticNet: low.
Chance that the graph is shown to matter: very_low.

Summary. T2 is not a pure repeat, but its question was already asked. It is a learned per-sample
  normalization, like the quantile-normalization runs, which protocol section 1 keeps secondary
  because the idea came from LSO test folds. Its subtraction operator, global-context controls and
  D1 gate were already run or computed (11-07 neighbour test, E4, E11, E13 accounting, E16). The
  leaks are fixable with per-rotation refits and cohort cross-fitting of Stage 1, but Stage 1 as
  written is an age-supervised fit in disguise. T2 cannot be R*, H* or a primary family; at most a
  labeled secondary family after a section-8 entry. Any gain would go equally to ElasticNet, and a
  graph-specific gain is unlikely.

Strongest objection. T2 is a learned sample normalization, and the protocol already makes
  normalization secondary because the idea came from LSO test folds (protocol_p1.md:15-16 and
  136-137; LOG.md:671-673). So T2 cannot be R*, H* or a primary family, whatever it scores. Where a
  normalization was tried (quantile normalization; pooled MAE on outer LSO test folds, 3 fold seeds,
  the pilot's same-run 2,000-CpG ElasticNet), ElasticNet gained as much as the networks: ElasticNet
  +0.313 years, MLP +0.287; with normalized inputs only, +0.328 against +0.218 (LOG.md:674-679,
  829-833). Under the matched-budget rule the same correction goes to the bar. The card also allows
  the native ElasticNet as Stage 2, so a win would read "ElasticNet on corrected inputs beats raw
  ElasticNet", not "a GNN beats ElasticNet". The graph part is a kernel over probe descriptors that
  dense ridge, global components or quantile normalization can reproduce. In E16 the real graph won
  only 2 of 15 development units against dense ridge and 0 of 15 against ElasticNet (clipped beta
  MSE).

Repeat status: partial_overlap.

Closest prior work. (1) Per-sample quantile normalization: LOG.md:457-462, 667-697 and 764-877,
  src/sample_quantiles.py (runs gnn_pilot_qnorm, gnn_pilot_qnorm_val, gnn_final_qnorm). Same purpose
  and same single-sample use at test time. Pooled MAE on outer LSO test folds, 3 fold seeds, the
  pilot's same-run 2,000-CpG ElasticNet: 3.419 to 3.106; MLP +0.287. Not confirmed on benchmark
  healthy controls (ElasticNet -0.03 [-0.37, +0.19]). (2) anna/log/2026-11-07_ac_neighbor_resid.md:
  the same operator (value minus neighbour message, then ElasticNet and MLP on S). Cohort-mean MAE
  on 15 inner development units: real P1 neighbours, MLP-S 3.71 to 5.66; rewired neighbours (a crude
  global-offset subtraction), MLP-S +0.08 and ElasticNet-S +0.17, so no gain. (3) Global context as
  extra inputs: E4 (e4_analysis/README.md: 16 components of screened CpGs outside S, 3.717 vs MLP-S
  3.603 with the pooled selector); E11 (ac_composition_interaction_20261108/README.md: five global
  quality and distribution fields, -0.000035 years); cell-proportion covariates (LOG.md:650-653:
  -0.009 pooled LSO for ElasticNet). (4) Predicting clock CpGs from linked CpGs across studies: E16
  (REPORT.md: graph-local ridge 0.001695 vs dense ridge 0.001451 and ElasticNet 0.001331, clipped
  beta MSE) and E13. (5) Variant (b)'s edge statistic: anna/log/2026-11-05_ac_residual_graph.md
  (study co-movement 0.911 on P1 edges, 0.547 for random pairs) and the plan's sec_ageadj family
  (push_grid.py:238). (6) D1: already computed in ac_frozen_input_denoise_20261108/README.md:80-96.
  The approved push plan has no reference-node or normalization family.

Material difference. New: reference CpGs from outside the age screen, chosen for age invariance
  (every E-experiment stayed inside the 2,000-CpG screen; rotation_proposal.md:34); a nuisance fit
  with one shared correction function instead of a fixed coefficient of one; a bipartite
  reference-to-clock graph; co-offset edges; diagnostics D2-D4. Not new: the question 'does a
  single-sample technical normalization help under LSO' (asked once, classified secondary); the
  subtraction operator; the random-reference control in spirit (rewired arm of 11-07); the
  global-component control in form (E4); D1 (0.68-0.73 years for the native 2,000-CpG ElasticNet and
  0.44 for MLP-S, cohort-mean MAE, development). For variant (a) the graph is cosmetic: nearest
  neighbours over mean beta, SD and design type give a smooth level-dependent per-sample curve, the
  same family as quantile or invariant-set normalization. Only variant (b) is a graph that a
  non-graph smoother cannot write down directly.

Leakage risks:

- Reference choice is a label-dependent screen (within-cohort age correlation, missingness,
  mean-beta strata). One reference list made on all 7,418 samples, or on any validation, scoring or
  outer-test cohort, leaks ages and features.
- Co-offset edges (variant b) use cohort labels and ages, so cohort means of validation, scoring or
  test cohorts must not enter. Picking nearest references among up to 180,335 candidates on about
  25-30 cohort means (my estimate of the fitting cohorts per rotation) overfits the fitting cohorts,
  so any in-sample check, such as D4 on fitting cohorts, is optimistic.
- Stage 1's target (the age-residualized CpG) is built from ages, so Stage 1 is a label-dependent
  fit despite 'no age loss'. As written, c takes z_v as input, and the least-squares optimum is then
  z~_v = slope_v x E[age | z_v, references]: an age regression that can use the references as a
  study fingerprint.
- Stage 1 is fitted and applied on the same fitting cohorts, so Stage 2 trains on inputs that are
  cleaned more than held-out cohorts will be (an in-fold stacking leak; the enet+ path avoids the
  same problem with out-of-fold predictions, train_gnn.py:775-779).
- Stage 2's weights multiply the reference-derived corrections. Near-duplicate clock CpGs with
  different reference sets let the age loss isolate reference contrasts, so the fingerprint path is
  narrowed, not closed.
- S and the ElasticNet coefficients depend on the validation cohorts through the alpha choice, and
  T2's own knobs are then chosen on the same validation cohorts. This favours T2's inner score
  against the matched ElasticNet and biases an S2-gate comparison.
- D1 and D2 use development-cohort ages. Every outer test cohort is a development cohort in the
  other folds of its fold seed, so design constants frozen globally from pooled diagnostics carry
  test-cohort label information into the fold where those cohorts are tested.
- The 15 development units were inspected throughout E1-E16, so small gains on them are not credible
  without a rule fixed in advance.
- A stand-alone T2 script that is not sealed could build outer-test predictions before F2.
- The 180,335-CpG candidate panel is defined by presence in all 46 studies, including each fold's
  test studies (the existing label-free caveat, LOG.md:671-673). T2 leans on that panel more than
  the 2,000-CpG models do.
- The idea itself is informed by test folds: the quantile-normalization gain and the per-study
  errors of GSE147740 and GSE130748. No in-fold step removes this; it can only be labeled.

Protocol conflicts:

- The primary graph is fixed to the P1 rule, and primary families use only the comethyl, rewired, er
  and empty arms (protocol_p1.md:796-798; push_grid.py:27-29 and 89-94). T2's bipartite reference
  graph is a different graph.
- Raw beta values are primary, and normalization is not to be chosen from test folds
  (protocol_p1.md:15-16 and 136-137). T2 is a learned sample normalization whose motivation is the
  test-fold quantile-normalization finding.
- R* must be a GCN, GIN or GraphSAGE recipe with its linear skip (protocol_p1.md:758-760). T2's
  graph part is fitted without the age loss and its clock may be the native ElasticNet, so it is not
  R*, and H* cannot be built from it.
- F1a names only signed and age-adjusted graphs as the secondary family (protocol_p1.md:798-799;
  push_grid.py:100-106 and 238). T2 is not covered, so even secondary status needs a new section-8
  entry with Leonardo's OK (AGENTS.md, 'Ask a human first').
- The bars and the Holm family are fixed: the 10k-CpG ElasticNet and the matched ElasticNet, 4 pairs
  (protocol_p1.md:768-771). A same-input ElasticNet bar or a T2 clock in the test would change the
  family.
- Precedent for test-informed choices: degree cap 30 is never selectable and can only be a labeled
  secondary arm (protocol_p1.md:799-801).
- Timing: this worktree records no F1b entry (protocol_p1.md ends with the 2026-10-31 08:53 entry;
  push_grid.py:86 has PROVISIONAL = True). S2 was planned for Nov 7-14 and F2 is Nov 20. T2 needs
  new code that is not in S0; secondary variants have a slot of about 10 GPU-hours on Nov 14-16
  (plan_gnn_push.md:231-233).
- F1a's four-arm rule (real, rewired, ER, empty, with shared model seeds) is only partly met: the
  card has rewired and no-edge arms but no Erdos-Renyi arm.

Safeguards:

- Refit on the fitting rows of every outer fold and every inner rotation: reference screen,
  reference means and SDs, descriptors, edges, age slopes, Stage 1, S and the ElasticNet. No global
  reference list; merged-cohort labels; the 369 shared samples left out. Feasible: the age screen
  already passes over all common CpGs in each rotation.
- Cross-fit Stage 1 by cohort group inside the rotation and train Stage 2 on out-of-cohort corrected
  values. Feasible and cheap for a small shared function.
- Drop z_v from the inputs of the nuisance fit, so c = c(m_v, d_v). If a level term is wanted, use
  fitting-row levels (descriptors). State the age-slope rule.
- Give ElasticNet and the MLP the references directly (raw references, reference components,
  dense-ridge-corrected inputs, quantile-normalized inputs) with the same number of configs. Count
  every T2 variant inside one fixed family size and log all of them in the registry.
- Choose variant, number of references, k and aggregator per outer fold on that fold's own inner
  scores. Use pooled diagnostics only as a family-level go / no-go with thresholds written before
  the run.
- Compute D2-D4 only on cohorts that were not used to pick references, build edges or fit c, and
  never on outer test rows. Run sealed (outer-training rows only) and add a sealed-mode test for the
  T2 script.
- Label every T2 result 'secondary: normalization-type input correction; idea informed by LSO test
  folds'. This is the only possible answer to the test-informed motivation.

Required changes:

- Status: labeled secondary family only. Never R*, never part of H*, never a candidate for a
  per-fold winner in the nested primary test, and outside the Holm family. Label every result:
  'secondary: normalization-type input correction; idea informed by LSO test folds; chosen on inner
  scores'.
- Before any T2 code touches data: a dated section-8 entry (or the F1b entry) with Leonardo's OK. It
  adds the family, fixes its size, arms, controls and stop rules, and lists what was seen: P1-P7
  test aggregates, the test-fold quantile-normalization results, per-study test errors, the E1-E16
  development results and the E13 residual accounting.
- Naming: with ElasticNet as Stage 2 the clock is 'ElasticNet on reference-corrected inputs', never
  a GNN clock. A graph claim needs a gap to the rewired-reference, bipartite Erdos-Renyi, no-edge,
  dense-ridge and global-component arms. A win over the raw ElasticNet alone is a normalization
  result.
- Fit everything on the fitting rows of each outer fold and each inner rotation: reference screen,
  missingness, means and SDs, descriptors, edges, age slopes, Stage 1, S and the ElasticNet
  coefficients. No global reference list. Use merged-cohort labels and leave out the 369 shared
  samples as F1a does.
- Cross-fit Stage 1 by cohort group inside the rotation, and train Stage 2 on out-of-cohort
  corrected values (as the enet+ path does with out-of-fold ElasticNet predictions).
- Fix Stage 1: remove z_v from the inputs of the nuisance regression, or drop the claim that the age
  loss cannot use the references. State whether the age slope is pooled or within-cohort.
- Matched budget: the same number of configs for T2, ElasticNet and MLP, with every T2 variant
  counted inside one fixed family size. ElasticNet and MLP get the references as raw inputs, as top
  components, as dense-ridge-corrected inputs and as quantile-normalized inputs. Report T2 against
  the same-input ElasticNet first.
- Variant (a) needs a non-graph twin: a per-sample smooth curve of reference deviation against mean
  beta (by design type). If it ties with the graph arm, the graph is not the cause.
- Replace D1, whose answer is already on file, by a first gate that can fail. Example: the no-graph
  dense-ridge or component correction followed by the native ElasticNet must beat the raw native
  ElasticNet by a margin fixed in advance (such as 0.1 years cohort-mean MAE in all three fold-seed
  means) on inner development units. Compute D2-D4 only on cohorts not used to pick references,
  build edges or fit c, with thresholds written before the run. Log every diagnostic and config in
  the registry.
- Choose variant, number of references, k and aggregator per outer fold on that fold's own inner
  scores. Use pooled diagnostics only as a family-level go / no-go.
- Sealed runs only: the T2 scripts load outer-training rows only and get their own sealed-mode test.
  No test fold is scored before F2.
- Schedule: only inside the secondary-variant slot. T2 never delays F1b, S2 or F2 and is first in
  the cut order.
- Correct the card: the protocol-fit line, D1, the wording of the 65-73% evidence, and the 'cannot
  be a study fingerprint' claim.

Errors found in the card:

- Protocol-fit line: 'secondary under F1a unless Leonardo amends the protocol before any S2 result'.
  F1a names only signed and age-adjusted graphs as the secondary family (protocol_p1.md:798-799;
  push_grid.py:100-106 and 238), so T2 needs its own entry even to be secondary. The 'before any S2
  result' deadline in F1a (line 823) belonged to the two open items, which were decided on
  2026-10-31 08:02 (lines 849-866). An amendment that made T2 primary would conflict with sections 1
  and 7 (normalization informed by test folds) and with the cap-30 precedent (lines 799-801).
- D1 is offered as an open go / no-go check, but its value is already on file. Subtracting each
  scoring cohort's mean residual lowers cohort-mean MAE on the 15 inner development units by 0.681
  years (pooled-MAE selector), 0.725 (pooled-MSE) and 0.729 (cohort-MAE) for the native 2,000-CpG
  ElasticNet, and by 0.435 for MLP-S (ac_frozen_input_denoise_20261108/README.md:80-96). The
  0.2-year threshold is passed in advance, so D1 stops nothing.
- '65-73% of co-methylation neighbour-mean variance is between-study' is used as evidence for a
  technical study offset. The source says study-membership variance also holds real differences in
  age distributions (ac_graph_gap_2026-11-07/review.md:65). The figure describes neighbour means of
  age-screened CpGs (original CpGs: 0.543), not reference CpGs outside the screen.
- 'The main nuisance is a study-level offset' does not match the one normalization result on file.
  Of the 0.313-year pooled gain of quantile normalization for the pilot 2,000-CpG ElasticNet (outer
  LSO test folds), 0.240 was within-study error, and five studies gave 71% (LOG.md:688-690).
- 'Level-dependent corrections are outside ElasticNet's class' does not hold for the comparison the
  protocol requires. ElasticNet already received a level-dependent per-sample correction as
  preprocessing (train_gnn.py:750-765) and gained +0.313 years pooled against +0.287 for the MLP
  (LOG.md:674-679). The card's own Stage 2 may be the native ElasticNet.
- Omission in the quantile-normalization evidence: normalized inputs alone were slightly worse for
  ElasticNet on benchmark healthy controls in all 3 seeds (+0.17 [-0.20, +0.53] years MAE), and
  GSE147740 got worse for ElasticNet on the LSO test folds (study MAE 2.67 to 3.03) (LOG.md:691,
  848-852, 868-870).
- Logic error, not a file contradiction: 'Stage 1 fits c WITHOUT the age loss ... so the age loss
  cannot use the references as a study fingerprint'. The Stage 1 target is built from ages. With z_v
  among the inputs of c, as the update formula has it, the least-squares optimum is z~_v = slope_v x
  E[age | z_v, references], an age regression that may use the references as a fingerprint. Stage
  2's free weights also multiply the reference-derived corrections.
- Minor: the header gives MLP on S as 3.60 (GPU run, pooled selector), while the T2 section uses
  3.71 (CPU run of 11-07). Both are cohort-mean MAE on inner development units from different runs;
  review.md:49 says to compare CPU and GPU models within their own runs.

Sources named by the reviewer:

- notes/idea_cards.md:1-18, 57-111
- AGENTS.md:73-82 (Leakage), 84-159 (Test blindness), 161-180 (Reading LSO results), 332-339 (Ask a
  human first)
- reports/plan/protocol_p1.md:15-18, 134-139, 747-866 (F1a and the 08:02 entry; key lines 758-763,
  764-774, 785-801, 806-816, 823-828), 867-917 (last entry; no F1b entry)
- reports/plan/plan_gnn_push.md:60-70, 137-200, 225-233, 266-272
- src/push_grid.py:8-35, 86-108, 235-238
- src/train_gnn.py:591-595, 750-765, 775-779, 1303-1310
- src/sample_quantiles.py:1-17, 116-135
- LOG.md:457-462, 474-480, 650-697, 723-727, 764-792, 823-877
- ac/enet-support:log/2026-11-07_ac_neighbor_resid.md:9-13, 34-61
- ac/enet-support:log/2026-11-05_ac_residual_graph.md:34-59
- ac/enet-support:log/2026-11-05_ac_cpg_robustness.md:31-47, 67-85
- ac/enet-support:reports/analysis/ac_frozen_input_denoise_20261108/README.md:3-5, 13-25, 80-96
- ac/enet-support:reports/analysis/ac_masked_probe_recovery_covariance_20261108/full_result_report/R
  EPORT.md:9-38
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e4_analysis/README.md:7-37
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/rotation_proposal.md:34 (O_r is the
  complement of S_r within the 2,000-CpG screen)
- ac/enet-support:reports/analysis/ac_composition_interaction_20261108/README.md:17-31, 49-51
- ac/enet-support:reports/analysis/ac_within_graph_20261108/README.md:5-7, 19-33
- ac/enet-support:reports/analysis/ac_cell_study_context_20261108/README.md:15-32, 77
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md:47-49, 59-77, 103
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md:17, 19-35, 45,
  53-57
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md:47-66, 98-111, 115-134
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md:5-15
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md:16-29, 40-41

## T2 (W4) Reference-anchor offset graph (RefNorm): mechanism review

Verdict: fail (confidence medium). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. T2's real content is a normalization step plus extra inputs (age-null CpGs outside the
  screen). Stage 1 is fitted without the age loss and its output can feed native ElasticNet, so a
  matched ElasticNet gains equally. The GNN-only residue (a correction that depends on the sample's
  own level, shared across CpGs) is small: I estimate 0 to 0.05 cohort-mean years, against an
  outer-test detection limit near 0.5 years (df 9, Holm). The closest tested analogue, quantile
  normalization, helped ElasticNet at least as much as the networks and was not confirmed on
  benchmark controls. Local reference messages are unlikely to beat global factors. Keep D1-D3 as
  shared diagnostics; treat any normalization as a secondary arm for all clocks.

Strongest objection. Nothing in T2 is specific to a GNN once the comparison is matched. The
  references are extra inputs that the age screen hides from every model today, and stage 1 is a
  preprocessing step whose output the card itself feeds to native ElasticNet. With the references
  (or their summaries) as inputs, ElasticNet represents every correction that is linear in the
  reference deviations, including a gain that depends on a CpG's fixed descriptors. What remains for
  the network is a correction that depends on the sample's own value, plus the head. The project's
  nearest evidence puts that remainder near zero: under per-sample quantile normalization the pilot
  2,000-CpG ElasticNet gained +0.313 and the MLP +0.287 (pooled MAE, outer LSO test folds, 3 seeds,
  exploratory and chosen after seeing test folds), ElasticNet stayed at 3.106 against 3.847 for the
  MLP and 4.137 for the GCN, and the benchmark healthy controls did not confirm the ElasticNet gain
  (-0.03 [-0.37, +0.19], sample-level MAE, final-fit 2,000-CpG ElasticNet). The cheap diagnostics
  can stop the idea, but they cannot confirm a GNN-specific gain of this size.

Mechanism real: weak.

What a linear model can already do. With the reference CpGs (or their summaries) as inputs,
  ElasticNet represents every correction that is linear in the reference deviations: sum_v a_v (z_v
  - g_v m_v) = sum_v a_v z_v - sum_j c_j r_j. This covers a gain g_v that depends on fixed
  descriptors of the CpG (mean level, SD, design type), because that is a constant per CpG. Mean
  aggregation over k references, global PCs, stratum means and dense ridge corrections are all
  linear. ElasticNet fitted on the stage-1 output is still ElasticNet: stage 1 is preprocessing.
  Even without references, mixed-sign weights can cancel an offset shared by the selected CpGs. This
  is consistent with GSE147740, whose whole beta distribution is shifted: the pilot 2,000-CpG
  ElasticNet had study MAE 2.21 there against 8.2-12.6 for the GCN family (outer LSO fold, seed 0).
  Outside its class: a correction that depends on the sample's own value of the clock CpG times the
  message (an interaction), attention or robust aggregation, and a nonlinear head. Inside its class
  but not available to it today: age-null CpGs, because the screen keeps the top CpGs by |r| with
  age (an input difference). It also cannot tie coefficients across CpGs (a prior, not a function
  class). So the claimed advantage is mostly extra inputs plus preprocessing, partly a prior (weight
  sharing and the two-stage fit), and only in a small part a function-class difference. ElasticNet
  gains equally from the first two.

Expected gain. (A) Gain that ElasticNet shares (preprocessing or extra inputs): 0 to about 0.3
  years, most likely 0.1-0.2. Basis: per-sample quantile normalization, the closest tested analogue,
  changed the pilot 2,000-CpG ElasticNet by +0.313 +- 0.147 (pooled MAE, outer LSO test folds, 3
  seeds; exploratory, chosen after seeing test folds) and by -0.03 [-0.37, +0.19] on benchmark
  healthy controls (sample-level MAE, final-fit 2,000-CpG ElasticNet). The whole LSO minus random
  gap of that ElasticNet is 0.66 pooled years, which caps any shift correction. The cohort-mean
  value is not in the files. It may be larger, because one small cohort can move it: for GSE130748
  (n = 37) the ElasticNet bias went from +15.4 to +1.5, and a 12-year drop in one of 44 cohorts is
  0.27 cohort-mean years. (B) Gain over a matched ElasticNet that receives the same references or
  the same corrected values: -0.05 to +0.10, most likely 0 to 0.05 cohort-mean years (my estimate).
  Basis: under quantile normalization the MLP gained no more than ElasticNet (+0.287 against +0.313,
  same run). The head's own advantage is 0.09 (MLP on S 3.60 against native 2,000-CpG ElasticNet
  3.69, pooled-MAE selector) or 0.03 (3.73 against 3.76, cohort selector) on the 15 inner
  development units (mean-unit cohort MAE; development numbers, not test results), and it exists
  without T2. (C) Gain of local reference edges over global factors: about 0. Noise: on the inner
  units, paired arm differences have an SD of 0.36-0.56 across units, so a 15-unit mean has an SE of
  0.1-0.15 at best (the units overlap), and fold-seed means swing by 0.1-0.3. On the outer test the
  nested test has df 9; Holm over 4 pairs needs |t| above about 3.1 for the first rejection and 2.26
  for the last. The protocol measured a cluster-robust SE of 0.40 cohort-mean years with 3 fold
  seeds of single GCN fits and projects about 0.2 with 10. With 2 fold seeds, a gain under about 0.5
  years cannot meet the 'beats' rule (my projection). So (B) and (C) are roughly ten times below
  what the test can see, and (A) belongs to ElasticNet as well.

Kill diagnostic. Claim in falsifiable form: on cohorts held out from all fitting, a correction
  shared by all clock CpGs and fed by each sample's k nearest age-null reference CpGs lowers the
  clock's cohort-mean MAE below (i) the same clock without the correction, (ii) native ElasticNet
  given the same references as inputs or the same corrected values, and (iii) the same correction
  with rewired references or with 2-5 global reference components. Cheapest stop check (CPU, native
  solver, the 15 inner development units, never a test fold). Step 1, no new fit: split-half D1.
  From the saved inner ElasticNet predictions, estimate each development cohort's mean residual on a
  random half of its samples and subtract it from the other half. Stop if mean-unit cohort MAE falls
  by less than 0.2 years. Step 2, one CPU job: linear RefNorm with native ElasticNet as stage 2 in
  every arm. Arms: ridge from the k nearest references, the same with rewired references, 2-5
  reference PCs, stratum means by level and probe type, dense ridge from all references, and
  per-sample quantile normalization. Stage 1 is cross-fitted by cohort. Stop the idea if the best
  reference arm is not at least 0.15 years below raw native 2,000-CpG ElasticNet (3.69 on these
  units, pooled-MAE selector; a development number) with the same sign in all three fold seeds. Stop
  the graph version if the kNN arm is not at least 0.1 years below the best global arm. What would
  change my verdict to pass_with_conditions: both stop rules passed, a nonlinear shared c that beats
  the linear c by 0.1 years or more in the same design, and a neural or T1 head on the corrected
  values that beats native ElasticNet on the same corrected values by clearly more than the
  0.03-0.09 already seen on S.

Evidence for:

- Preprocessing and platform move clock outputs by a systematic offset. McEwen et al. (2018) report
  median absolute differences of 0.68-5.55 years between preprocessing methods for the
  age-acceleration difference and 0.52-1.23 years for the residual (Horvath and Hannum clocks, 172
  monocyte samples). Checked on the paper page.
- Nuisance factors estimated on training data can be removed from single new samples and improve
  prediction a little. Frozen SVA (Parker et al. 2014) changed accuracy by -0.02 to +0.07 across 9
  expression studies; 5 gains had intervals above zero. It is a global linear factor correction for
  classification, without control features or a graph. Hornung et al. (2017) state that some addon
  normalization and batch-adjustment methods reduce cross-study prediction error (abstract only).
- RUV logic: features assumed free of the factor of interest can estimate unwanted variation
  (Gagnon-Bartsch and Speed 2012; RUVm's empirical controls). Checked at abstract level.
- In the project, per-sample quantile normalization changed the pilot 2,000-CpG ElasticNet's pooled
  MAE on outer LSO test folds from 3.419 to 3.106 (3 seeds; exploratory, chosen after seeing test
  folds), and the normalized values alone gave the whole gain (+0.328).
- Study shift costs the networks more than ElasticNet: LSO minus random pooled MAE is +0.66 for the
  pilot 2,000-CpG ElasticNet, +0.97 for the MLP and +1.45 for the GCN (3 seeds). On GSE147740, no
  normalized GCN-type fit exceeded study MAE 5.14, while 9 of 20 unnormalized fits exceeded 7. A
  per-sample correction may remove a GNN-specific failure. That closes a deficit; it does not create
  an advantage.
- The age-null choice does address the Nov 7 failure: a reference with no age slope cannot cancel
  the clock CpG's age slope within a study.
- There is offset variance to remove: the median CpG in S has a study share of 0.35 (fitting rows,
  15 inner units).

Evidence against:

- Quantile normalization, the closest tested analogue, did not narrow the gap to ElasticNet:
  ElasticNet +0.313, MLP +0.287, GCN +0.765 +- 1.025 (pooled MAE, outer LSO folds, 3 seeds, pilot
  2,000-CpG ElasticNet). After it: ElasticNet 3.106, LightGBM 3.628, MLP 3.847, GCN 4.137; the first
  three kept ranks 1 to 3 in every protocol and seed.
- Held-out check: on benchmark healthy controls (2,613 samples, 36 studies; sample-level MAE;
  final-fit 2,000-CpG ElasticNet) normalization changed ElasticNet by -0.03 [-0.37, +0.19], and
  normalized inputs alone by +0.17 [-0.20, +0.53], worse in all 3 seeds.
- The quantile-normalization gain was mostly not a study-offset gain: 0.240 of the 0.313 was
  within-study error. On GSE147740, ElasticNet got worse (study MAE 2.67 -> 3.03, bias +1.42 ->
  +2.63).
- Cancelling a global offset was already tried in a crude form. Subtracting the mean of about 15
  random screened neighbours gave MLP on S 3.71 -> 3.80 (+0.08, SD 0.36, better in 7 of 15 units)
  and ElasticNet on S 3.77 -> 3.93 (+0.17, SD 0.56, better in 6 of 15); cohort-mean MAE, 15 inner
  development units.
- Sample-level global factors as inputs did nothing for ElasticNet. Cell proportions (6 types)
  changed the pilot 2,000-CpG ElasticNet's pooled MAE by 0.001 (random split) and 0.009 (outer LSO
  folds) in the wrong direction, a deterministic null, with no gain for the MLP or GCN. Sixteen PCs
  of outside-S CpGs given to the MLP on S scored 3.717 against 3.603 (pooled selector) and 3.657
  against 3.728 (cohort selector), level with inside-S PCs (mean-unit cohort MAE, 15 inner units).
- For the stage-1 task itself (predict a clock CpG from other probes across held-out studies),
  graph-local ridge had 16.8% higher clipped beta MSE than dense ridge and 27.3% higher than
  ElasticNet (E16, 15 inner units; it won 2 of 15 and 0 of 15). The no-graph control is the likely
  winner of stage 1.
- ElasticNet already does a linear version inside the screen. It swaps top-|r| CpGs for weaker-age
  ones (|r| lower by 0.10 in 15 of 15 units) that have a higher study share (+0.03, 12 of 15), which
  fits weak-age CpGs acting as references. Wider panels help it without a graph: on benchmark
  healthy controls the 10k-CpG ElasticNet had MedAE 3.27 against 3.46 for the 2k-CpG ElasticNet
  (final fits, 3 seeds).
- Batch-prone probes are mostly specific to the data set (Ross et al. 2022: 53.8% in at least one of
  five data sets, 1.1% in all five). A per-sample operator can remove a field shared by many probes,
  not probe-specific offsets, and a rule learned on about 35 cohorts need not hold in the next one.
  Ori et al. (2022) found that the best of 101 preprocessing strategies differed between 41
  predictors (mean rho 0.40 across strategies).
- A field that is smooth in level and probe type is estimated more precisely by pooling thousands of
  references than by 10 neighbours, so global arms should match or beat local messages (my
  reasoning). Functional normalization corrects with 2 global control-probe components by default.
- The shared rule is learned from fewer independent cases than it seems: study offsets give about 35
  cohort vectors, so about 35 x 460 (cohort, CpG) offsets, not 460 x 4,900 pairs (my reasoning).
- RUV's authors state that use beyond differential expression has 'promise but substantial
  challenges'. Jacob et al. (2016) warn that the correction can remove the signal when unwanted
  variation correlates with the factor of interest. Here cohort offset and cohort mean age are
  confounded over about 35 cohorts.
- 'Age-null within a study' is not 'age-free between cohorts'. CpGs that change between childhood
  and adulthood can pass the screen, and their deviations then carry the cohort's age; subtracting
  what they predict removes true age differences between cohorts (my reasoning; the label-shift
  trade-off of Zhao et al. 2019 in the session's notes).
- An archived copy of the Horvath clock FAQ advises against extra batch removal before the clock
  ('danger that batch removal and other fancy pre-processing makes things worse').
- Not found: a published model with reference-node messages for nuisance removal, or a head-to-head
  of normalization methods scored by clock error on held-out cohorts (my searches and the session's
  literature notes).

Required changes:

- Reframe T2 as a normalization arm that ElasticNet, the MLP and the GNN all receive (secondary
  under F1a). A GNN claim then rests on one comparison: the same stage 1, with a neural or T1 head
  against native ElasticNet on the same corrected values.
- Run the stop checks first and write the stop rules down before any number is read. (i) Split-half
  D1: estimate each development cohort's mean ElasticNet residual on half of its samples and
  subtract it from the other half. Plain D1 overstates the ceiling for small cohorts and counts real
  cohort differences as offset. Stop under 0.2 years. (ii) Linear RefNorm with native ElasticNet as
  stage 2 in every arm (kNN references, rewired references, 2-5 reference PCs, stratum means by
  level and probe type, dense ridge, per-sample quantile normalization). Stop if the best reference
  arm is not at least 0.15 years below raw ElasticNet with the same sign in all three fold seeds.
  Drop the graph if the kNN arm is not at least 0.1 years below the best global arm.
- Fix D2 before running it: at most 3 components, leave-cohort-out, with a permutation null. About
  38 distinct development cohorts give a correlation an SE near 0.17, so only a large effect can
  pass.
- Cross-fit stage 1 by cohort, so that each training cohort is corrected by a model that did not see
  it. Otherwise training rows get an in-sample correction and test rows an out-of-sample one, and
  the clock is trained on cleaner inputs than it will see.
- Take z_v out of the inputs of c in stage 1, or force c to be zero when the message is zero. The
  stage-1 target is built with age labels (age-residualized values), so a c that sees z_v learns a
  per-CpG age denoiser, not an offset correction.
- Tighten the reference selection. Near-zero within-study age correlation does not make a CpG
  age-free between cohorts: within-cohort age ranges are narrow, and 9.9% of the training samples
  are under 18. Also require no relation between a reference's cohort offset and the cohort's mean
  age, and report the youngest and oldest development cohorts separately.
- Controls. The listed set does separate local messages from global factors (rewired, PCs, quantile
  normalization, dense ridge). It does not separate nonlinearity from information, the age-null
  choice from any extra probes, or the neural head from the correction. Add: a linear c on the same
  graph; stratum means by level and probe type (the no-graph equivalent of variant (a), so 'real
  beats rewired' alone is not a graph effect); random probes in place of age-null probes; the same
  pipeline on the logit (M-value) scale; ElasticNet on the clock CpGs plus the raw reference CpGs;
  ElasticNet on the corrected values.
- Drop variant (b) or treat it as a global-factor arm. Offsets over about 35 fitting cohorts have
  rank at most 34, and among tens of thousands of candidate references the 10 best 'co-offset'
  partners reach |r| of about 0.6 by chance (my calculation for 35 points).
- If a variant uses probe design type, add the Illumina manifest as a new external file with its own
  manifest.json first.

Errors found in the card:

- '65-73% of co-methylation neighbour-mean variance is between-study' is offered as evidence for an
  offset shared by technically similar probes. The files give this number for age-screened
  co-methylation neighbours and say that the study share also holds real differences in age
  distributions and biology (review.md section 3; synthesis README). Single CpGs already have a
  study share of 0.543 against 0.691 for neighbour means. The number says nothing about age-null
  references or technical neighbours.
- 'Array chemistry acts by probe class, so one shared rule can be learned from all CpGs': Ross et
  al. (2022) report that 53.8% of probes were batch-susceptible in at least one of five data sets
  and 1.1% in all five, and that the array features most affected differed between data sets
  (checked on the paper page). A class rule covers a small part at best.
- 'Level-dependent (nonlinear) corrections are outside its class' is too broad. Dependence on a
  CpG's fixed level or design type is a constant per CpG, so the correction stays linear in the
  inputs and inside ElasticNet's class once the references are inputs. Only dependence on the
  sample's own value is outside.
- 'Functional normalization needs only 2 control-probe components': the paper recommends m = 2 as
  its default and, as read from the page, reports that a larger m did better on two data sets and
  worse on a third. It does not state that technical variation has rank 2, and it uses control
  probes from raw IDAT files, which a beta matrix does not have.
- 'Horvath (2013) normalizes each sample to a gold standard': the main text only points to
  Additional file 2. An archived copy of the author's FAQ confirms a BMIQ-based normalization inside
  the clock and a QC statistic named corSampleVSgoldstandard; the same FAQ advises against extra
  batch removal. I could not verify the 'each sample to a gold standard' detail.
- 'This avoids the failure of the neighbour-mean test, where the neighbours were age-related
  partners' is incomplete. The Nov 5 residual-graph log says P1 edges are mostly shared non-age
  deviation (age explains a median 10.7% of a screened CpG's variance; study means co-move 0.911 on
  P1 edges against 0.547 for random pairs). The same Nov 7 run also had a rewired arm, where only a
  global offset can cancel, and it gave no gain: MLP on S 3.71 -> 3.80 and ElasticNet on S 3.77 ->
  3.93 (cohort-mean MAE, 15 inner development units). The card does not mention it.
- The quantile-normalization line leaves out facts in LOG.md that change its reading (pilot
  2,000-CpG ElasticNet, pooled MAE, outer LSO folds, 3 seeds): the MLP gained no more than
  ElasticNet (+0.287 against +0.313); 0.240 of the 0.313 was within-study error, not study bias; on
  GSE147740, the cohort with a documented shift of the whole beta distribution, ElasticNet got worse
  (study MAE 2.67 -> 3.03). On benchmark healthy controls, normalized inputs alone were slightly
  worse for ElasticNet in all 3 seeds (+0.17 [-0.20, +0.53]).
- 'So the age loss cannot use the references as a study fingerprint' holds for stage 2 only. The
  stage-1 model can itself memorise training-cohort offsets from the references, and its target is
  built with age labels.

Sources named by the reviewer:

- notes/idea_cards.md
- notes/lit_shift_robust_learning.md
- notes/lit_offset_invariant_graph_ops.md
- notes/lecture_01.md
- notes/lecture_04.md
- notes/lecture_07.md
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e4_analysis/README.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md
- ac/enet-support:log/2026-11-07_ac_neighbor_resid.md
- ac/enet-support:log/2026-11-05_ac_cpg_robustness.md
- ac/enet-support:log/2026-11-05_ac_residual_graph.md
- AGENTS.md
- reports/plan/protocol_p1.md (lines 1-140 and 747-866)
- reports/plan/plan_gnn_push.md
- src/push_grid.py (lines 1-240)
- LOG.md (lines 40-71, 286-335, 425-720, 762-880)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6192219/ (McEwen et al. 2018; opened)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9055778/ (Ross et al. 2022; opened, first 100k
  characters)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4283580/ (Fortin et al. 2014; opened, first 100k
  characters)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4015143/ (Horvath 2013; main text opened, Additional file
  2 not opened)
- https://gwern.net/doc/www/horvath.genetics.ucla.edu/06bb385c4548ec4686290dca49ec80bcbbf81d9c.html
  (archived copy of the Horvath clock FAQ; opened)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4179553/ (Parker, Corrada Bravo and Leek 2014, frozen
  SVA; opened)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9590227/ (Ori et al. 2022; opened, first 100k characters)
- https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:22101192%20AND%20SRC:MED&resu
  ltType=core&format=json (Gagnon-Bartsch and Speed 2012; abstract)
- https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:26286812%20AND%20SRC:MED&resu
  ltType=core&format=json (Jacob, Gagnon-Bartsch and Speed 2016; abstract)
- https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1093/bioinformatics/btw650&re
  sultType=core&format=json (Hornung et al. 2017; abstract only)
- Note: one WebFetch call for the Hornung et al. technical report
  (https://epub.ub.uni-muenchen.de/28298/1/TR.pdf) returned unreadable PDF bytes, and the tool saved
  a copy of that PDF in the session's tool-results folder on its own. I did not open it and wrote no
  file myself.

## T5 (W6) Cohort-aware test-time adaptation: repo review

Verdict: pass_with_conditions (confidence high). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. Not a repeat: no earlier run pooled a held-out cohort's unlabeled features. E14's plan and
  E9 excluded held-cohort statistics on purpose, and quantile normalization was single-sample. But
  the study node is a normalization statistic and graph edges fitted on test-fold rows, which
  AGENTS.md 'Leakage' forbids as written, for secondary analyses too. T5 cannot be R* or H*, and its
  motivation is test-informed. It is acceptable only after a section-8 amendment by Leonardo, as a
  separately labeled transductive side analysis, with ElasticNet and MLP given the same cohort
  summary and the inductive version reported next to it. A mean-pooled study node equals a
  cohort-mean feature, so I expect no graph effect. Card numbers check out.

Strongest objection. T5's defining step is to pool a held-out cohort's unlabeled features into a
  study node. The project's leakage rule forbids exactly this as written (AGENTS.md:74-75:
  normalization and graph edges are fitted on the training studies of each fold only), and every
  earlier run excluded it on purpose (E14 PLAN.md:31, E9 README:11, the quantile-normalization audit
  at LOG.md:668-671). So T5 cannot be R* or H*, cannot enter the F1a 'beats' test, and cannot
  support 'a GNN beats ElasticNet under leave-study-out': it changes what leave-study-out means for
  one model while the bars stay inductive. Give ElasticNet the same cohort summary and the graph has
  nothing left to add, because a mean-pooled study node is the same function as a cohort-mean input
  feature.

Repeat status: partial_overlap.

Closest prior work. (1) Quantile normalization, LOG.md:667-697 and 762-877 (runs gnn_pilot_qnorm,
  gnn_pilot_qnorm_sel, gnn_pilot_qnorm_val, gnn_final_qnorm): a label-free correction of
  study-related input shifts, single-sample by audit ('each test sample uses only its own quantiles.
  No test statistic enters'). Outer LSO test folds, pooled MAE, in-run 2,000-CpG ElasticNet, 3
  seeds: 3.419 -> 3.106; LOG.md:689-690 attributes 0.240 of the 0.313 years to within-study error.
  Benchmark healthy controls (not LSO folds), sample-level MAE, final-fit 2,000-CpG ElasticNet:
  -0.03 [-0.37, +0.19]. (2) E14, ac_sample_retrieval_20261108/README.md and PLAN.md: a graph from
  each query to 32 fitting participants. Inner development units, mean-unit cohort MAE: 3.623616 vs
  3.603146 for MLP-S (the native 2,000-CpG ElasticNet with the pooled-MAE selector scores 3.693893
  on the same units); screen failed. Its plan says 'No query-to-query edges, query-batch statistics
  or held-cohort normalization are allowed' (PLAN.md:31). (3) E11,
  ac_composition_interaction_20261108/README.md: five per-sample quality/distribution fields changed
  the result by -0.000035 years; composition scrambled within cohort scored 3.593391 and 3.596644 vs
  3.606024 for the real composition products (same units and scale). (4) E9,
  ac_within_graph_20261108/README.md:11: within-cohort centring of fitting rows for edge
  construction only; 'no validation/scoring cohort means are used'. (5) E4,
  session_report.md:98-111: 16 outside-S principal components as MLP-S context, 3.7168 vs 3.6031
  under the pooled selector (same units and scale). (6) Cell proportions as a sample-level shift of
  GCN node states, LOG.md:457-459 and 650-666: no model improved under LSO (pooled MAE, outer test
  folds, 3 seeds). (7) ac_cell_study_context_20261108/README.md:77 names the setting ('Normalizing
  with all of a new study's unlabeled samples is a separate cohort-level deployment setting and
  should be evaluated explicitly') but ran nothing. Push plan: only the cohort-weighted loss uses
  cohort labels, and only of training rows; nothing in plan_gnn_push.md or push_grid.py is
  transductive.

Material difference. Material, not cosmetic. T5 lets the unlabeled features of the held-out cohort
  enter each prediction, which every earlier run excluded on purpose. New: the cohort-level pooled
  state, the study node, and references taken outside the age screen. Not new: the aim (label-free
  removal of study offsets, already tested per sample by quantile normalization with mixed results),
  per-sample technical context (E11 fields: no change; E4 outside components: worse under the pooled
  selector), context injected into node states (cell proportions: no gain) and a sample-level graph
  (E14: failed its screen). The difference changes the evaluation setting itself, so a T5 result is
  not comparable with any earlier number or with the F1a bars.

Leakage risks:

- By design: each held-out cohort's study node is built from that cohort's validation or test rows.
  That is a normalization statistic and a set of graph edges fitted on the held-out fold. AGENTS.md
  'Leakage' (lines 74-75) and protocol section 1 (lines 17-18) allow these from training rows only.
  No test age enters, but test features and test cohort membership do.
- The pooled state can carry the cohort's age distribution. T2 picks references by near-zero
  within-study age correlation. That says nothing about association between cohorts (cohorts differ
  in age range, platform and cell type together), it is near zero for any CpG in a narrow-age
  cohort, and it misses non-linear age effects. With about 30 fitting cohorts a network can map the
  pooled state to a cohort age offset (a study fingerprint) instead of removing a technical offset.
- Label-dependent steps, in T5 and in T2 which it needs: the 2,000-CpG age screen, ElasticNet's
  support S and coefficients, the reference choice (uses ages), the Stage-1 age residualization and
  correction, the node descriptors (age correlation, between-study variance share) and the
  'co-offset' reference edges (ages and cohort labels). Any of these fitted once on all
  outer-training rows leaks validation labels into the inner scores.
- In-sample versus out-of-sample correction. For a fitting cohort, the pooled state and the Stage-1
  correction come from rows that trained the correction; for a held-out cohort they do not. Without
  leave-cohort-out cross-fitting, Stage 2 trains on cleaner inputs than it gets at validation and
  test, and inner scores mislead.
- Selection on validation rows (epoch, settings, blend weight w) would use study nodes built from
  validation features. Fitting the reference set, its size, k or the correction on validation rows
  would be a plain leak.
- Predictions depend on which rows are pooled: the 369 samples shared with the Kaggle data (left out
  of inner fitting and scoring by F1a), the 2 merged cohorts, and very small cohorts. Unless fixed
  first, the pooling unit and the exclusions are extra choices that can be tuned.
- The oracle ceiling (subtract each cohort's mean residual) uses ages. On inner development units it
  is a ceiling. On outer test folds it would be a new test result during development, which F1a
  forbids (protocol_p1.md:808-810).
- Test-informed design. The study-offset hypothesis and the normalization idea came from outer LSO
  test-fold failures (LOG.md:427-431, 441-446, 672-673) and from per-study test errors
  (LOG.md:190-200). Both are on the F1a 'seen' list.
- The 15 inner development units were inspected in E1-E16, so a T5 gain found on them is not
  independent evidence.

Protocol conflicts:

- Eligibility: not a primary clock; not one of the existing secondary families; possible only with a
  protocol amendment by Leonardo, and then only as a separately labeled transductive side analysis.
  Its motivation is informed by test results that were already seen.
- Leakage rule (AGENTS.md:74-75; protocol_p1.md:17-18): normalization and graphs come from training
  rows only. The secondary quantile-normalization analysis was audited to that standard ('each test
  sample uses only its own quantiles. No test statistic enters', LOG.md:668-671), so a 'secondary'
  label alone does not cover T5.
- Primary graph (protocol_p1.md:796-798; push_grid.py:27-29, 89): fixed to the P1 CpG graph. A
  sample-study graph with reference-to-clock edges is another graph.
- R* and H* (protocol_p1.md:758-763): R* is a GCN, GIN or GraphSAGE recipe with its linear skip, and
  H* is R* blended with the matched ElasticNet. T5 can be neither.
- Raw beta values are primary (protocol_p1.md:15-16). T5 is a learned normalization of the inputs,
  and normalization is secondary because it was chosen after seeing LSO test folds.
- Matched budget (protocol_p1.md:790-793) and 'every model sees the same outer folds, inner-train
  rows, validation rows and CpGs' (line 30): the cohort summary and the reference CpGs are non-graph
  inputs, so ElasticNet and MLP must get them. The two F1a bars are inductive, so T5 against them is
  not a like-for-like test.
- 'Beats' rule and Holm family (protocol_p1.md:769-771): defined for R* and H* against the two bars
  (4 pairs). A T5 comparison is outside it and descriptive.
- Secondary families (push_grid.py:30-33, 100-104, 235-238): only sec_signed and sec_ageadj, each a
  copy of a G1 row on another CpG graph. T5 fits neither; a new family and label would have to be
  written into the grids at F1b.
- Test-informed precedent (protocol_p1.md:799-800): degree cap 30 is never selectable because test
  results informed it. The same applies to T5.
- Graph controls (protocol_p1.md:796-797): rewired, ER and empty arms are defined for the CpG graph.
  For a study node they remove the cohort information itself, so the section-4 reading would credit
  the graph with what is access to held-out cohort features.
- Freezes (protocol_p1.md:811-813): F1b (target Nov 6) is still open (push_grid.py:86, PROVISIONAL =
  True), F2 is Nov 20, and there is no training after Dec 1. T5 is not in the S0 code, and pilot
  runs refuse push features until F2 (train_gnn.py:1230-1252).
- Rule changes (AGENTS.md:178-180, 337): changing the protocol needs Leonardo's OK and a dated
  section-8 entry that says what had been seen, and the result under the original rule is reported
  too.

Safeguards:

- Leonardo's dated section-8 amendment before any run (see required_changes). Needed, and only
  Leonardo can give it.
- Refit every label-dependent step on fitting rows inside each inner rotation and outer fold.
  Feasible: the screen code already does this for the age screen (train_gnn.py:735-768); the
  reference choice needs a new per-cohort correlation pass over the 180,335 common CpGs in each
  rotation.
- Cross-fit Stage 1 leave-cohort-out; give the study-node state to Stage 1 only, never to the age
  loss; compute the pooled state of fitting cohorts as for held-out ones (leave-one-out mean, large
  cohorts subsampled). Feasible, at several times the Stage-1 cost (my estimate).
- Age-leak check on inner units: predict cohort mean age from the pooled state alone,
  leave-cohort-out. If it predicts, the references are not age-invariant at cohort level and the arm
  stops. Cheap, CPU.
- Fix in advance the pooling unit, the small-cohort fallback (single-sample state; no cohort
  dropped) and the exclusion of the 369 shared samples from pooling. Feasible.
- Same-information controls: native ElasticNet and MLP with the same cohort summary; membership
  permuted within each data role; size-matched random pseudo-cohorts; one global node; no node.
  Feasible; the ElasticNet control runs on CPU.
- Develop only in sealed mode (--val-only); score test folds once after F2 with scripts written
  before F2; never compute the oracle on outer test folds. Feasible.
- Overall feasibility: technically yes. But T5 needs T2 built first, new cohort-batching code, and
  time on the one GPU during S2-S4, with F1b still open and F2 on Nov 20. It is hard to fit without
  displacing the approved push.

Required changes:

- Protocol amendment first. Before any T5 code runs on data, Leonardo approves a dated section-8
  entry that (a) defines a separate 'transductive, cohort-level' setting in which unlabeled features
  of held-out (validation and test) cohorts may be pooled, as a stated exception to AGENTS.md
  'Leakage' lines 74-75 and protocol section 1; (b) lists what had been seen by then (P1-P7 test
  aggregates, per-study test errors, the quantile-normalization LSO result, E1-E16 inner units, any
  S1/S2 inner scores); (c) says T5 is never selectable as R* or H* and stays outside the 4-pair Holm
  family. Without this entry, do not run T5. The only compliant version drops the test-cohort
  pooling, and that is T2.
- Label every T5 number: 'transductive: uses unlabeled features of the held-out cohort; motivated by
  test results seen before F1a; secondary'. Never write that it 'beats ElasticNet under
  leave-study-out'.
- Report the inductive counterpart next to it (the same model with the study node built from the
  sample alone), as AGENTS.md:178-180 requires when a rule changes.
- Same-information baselines under the matched budget: the native ElasticNet and the MLP get the
  same cohort summary and the same reference inputs, inner splits, rule, metric, number of configs,
  seeds and ensembling. Read any graph claim against these baselines, not against rewired
  membership.
- Study-node controls: cohort membership permuted within each data role, size-matched random
  pseudo-cohorts, one global node, and no node. Add a cohort-size check (large cohorts subsampled to
  6-40 samples).
- Refit every label-dependent step on fitting rows inside each inner rotation and outer fold: the
  age screen, ElasticNet's support and coefficients, the reference choice, the Stage-1 age
  residualization and correction, the descriptors and the reference edges. Cross-fit Stage 1
  leave-cohort-out. The study-node state enters Stage 1 only, never the age loss.
- Fix before any result: the pooling unit (the 44 LSO cohorts or the 46 studies), the fallback for
  small cohorts (use the single-sample state; never drop a cohort), and that the 369 shared samples
  are left out of pooling as well as of fitting and scoring.
- Go / no-go on inner development units only, with thresholds written down first: (a) the oracle
  ceiling (remove each scoring cohort's mean residual from the native ElasticNet and from MLP-S);
  (b) leave-cohort-out prediction of that cohort residual from the pooled reference state; (c) an
  age-leak check: the pooled state alone must not predict cohort mean age out of cohort; (d) native
  ElasticNet with the cohort summary versus with the sample's own summary. Never compute (a) on
  outer test folds.
- Sequence and freezes: T5 only after T2 is built and passes its own D1-D4. Its family and label go
  into the F1b grid files. Development in sealed mode (--val-only) only; test-scoring scripts
  written before F2 (Nov 20). It must not take GPU time from S2-S5 or change the cut order. No
  benchmark (--final) or Kaggle (P8) use without a separate rule.
- Fix the card: add 'Protocol fit' and 'Known overlap' lines (the quantile-normalization runs; E14
  and E9 excluded held-cohort statistics; the E11 context fields; the cell-study note), and say that
  a mean-pooled study node is the same function as a cohort-mean input feature.

Errors found in the card:

- Overstated: 'a cohort gives a precise [estimate of the study offset]'. Cohort sizes are very
  unequal: GSE112696 has six scored samples (session_report.md:152), GSE130748 has 37 (LOG.md:689),
  GSE147740 has 1,024 (protocol_p1.md:100-101). Cohort-mean MAE weights them equally, so the claim
  fails in cohorts that count as much as any other.
- Imprecise: 'one study node per cohort' for a 'study offset'. The LSO unit is the cohort, and 2 of
  the 44 cohorts merge two studies each (GSE116378+GSE77445, GSE125105+GSE128235;
  protocol_p1.md:13-14), so one node can pool two studies with different offsets.
- Unsupported premise: reference CpG means are treated as independent of the cohort's ages ('not of
  clock CpGs, whose mean depends on the cohort's ages'). T2 selects references by within-study age
  correlation only, and no file measures their association with age between cohorts. The teammate's
  files caution that study-membership variance includes real age and biological differences
  (review.md:63-65; synthesis README.md:17).
- Omission: the card calls the use of test features 'a different deployment setting' and has no
  'Protocol fit' or 'Known overlap' line. The files show it conflicts with a written rule
  (AGENTS.md:74-75) and that earlier work excluded it on purpose (E14 PLAN.md:31;
  direct_retrieval_design_review.md:51; E9 README.md:11; LOG.md:668-671).
- Inherited from T2: '65-73% of co-methylation neighbour-mean variance is between-study' is used as
  evidence of a technical offset. review.md:65 reports 0.691 (P1 graph) and 0.641
  (within-study-centred graph) and says this share includes real differences in age distributions
  between studies.
- Minor: the header's development numbers (3.60 vs 3.69; 3.73 vs 3.76; 4.16) do not name their
  scale. They are mean-unit cohort MAE on 15 overlapping inner units with the native 2,000-CpG
  ElasticNet (synthesis README.md:5; session_report.md:53-64, 119-126), not the cohort-mean MAE of
  P1.

Sources named by the reviewer:

- notes/idea_cards.md (lines 1-18 header, 57-111 T2, 167-184 T5)
- AGENTS.md (lines 73-82 Leakage, 161-180 Reading LSO results, 332-339 Ask a human first)
- reports/plan/protocol_p1.md (lines 11-30, 100-101, 134-139, 747-866)
- reports/plan/plan_gnn_push.md (lines 60-70, 137-200, 206-255)
- src/push_grid.py (lines 27-33, 86-104, 235-238)
- src/train_gnn.py (lines 735-768, 1230-1252)
- LOG.md (lines 178-200, 427-446, 457-488, 650-697, 762-809, 823-877)
- docs/PROJECT.md (lines 101-119, 153-158)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md (lines 5, 17,
  21-35, 43)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/direct_retrieval_design_revie
  w.md (lines 51-53)
- ac/enet-support:reports/analysis/ac_sample_retrieval_20261108/README.md (lines 3, 7, 11-25, 59-66,
  72)
- ac/enet-support:reports/analysis/ac_sample_retrieval_20261108/PLAN.md (lines 27-33)
- ac/enet-support:reports/analysis/ac_cell_study_context_20261108/README.md (lines 17-30, 69-79)
- ac/enet-support:reports/analysis/ac_composition_interaction_20261108/README.md (lines 11, 17-26,
  49-55)
- ac/enet-support:reports/analysis/ac_within_graph_20261108/README.md (line 11)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md (lines 53-70, 98-111,
  119-126, 148-152)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e4_analysis/README.md (lines 7-37)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md (line 10)
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md (lines 61-73, 97, 103)
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md (lines 28, 40-41)
- ac/enet-support:log/2026-11-05_ac_cpg_robustness.md (lines 31-47)

## T5 (W6) Cohort-aware test-time adaptation: mechanism review

Verdict: fail (confidence high). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. T5's mechanism is an input effect, not a GNN effect. A study node with mean pooling is a
  group mean of the cohort's unlabeled features. A linear model given that summary represents the
  pooled linear correction exactly, so a matched ElasticNet gains equally (the card itself says this
  control may capture the whole gain). The cohort-level mapping is learned from a few dozen cohorts
  for any model. My estimate, not a measurement: about 0.00 years against a same-input ElasticNet,
  about +0.03 (range -0.10 to +0.20) cohort-mean years against today's inductive ElasticNet. Both
  are below neural refit noise and the df-9 test's reach. On WILDS PovertyMap, the closest public
  regression analogue, unlabeled-target methods were null or worse than ERM.

Strongest objection. A study node with mean pooling over a cohort is a group-by mean of unlabeled
  features. It adds an input, not a function class. For any linear correction x' = x - B m_c (m_c =
  the cohort's pooled reference deviations), an ElasticNet fitted on [x, m_c], or on the corrected
  inputs, spans the same predictions. What is left for a GNN is a nonlinear, level-dependent
  correction shared across CpGs. That is T2's claim, not T5's, and on inner development units it is
  bounded by the gain of the MLP on S over native ElasticNet: 0.09 years with the pooled-MAE
  selector, 0.03 with the cohort selector (mean-unit cohort MAE). The cohort-level mapping has only
  a few dozen training examples (one summary vector per cohort) whatever the model. The only "graph"
  control available, shuffled cohort membership, removes the input itself, so it cannot separate
  graph structure from input. The best possible outcome is a better transductive baseline for every
  clock, not a GNN that beats a matched ElasticNet.

Mechanism real: no.

What a linear model can already do. Claimed mechanism as one falsifiable sentence: on inner
  development units, a clock corrected with the cohort-pooled mean deviation of age-invariant
  reference CpGs (features of the held-out cohort only) has a lower cohort-mean MAE than the same
  clock corrected with each sample's own reference deviations, by more than refit noise, and the
  gain is larger for a GNN than for a native ElasticNet given the same cohort summary. A linear
  model with the same inputs already represents all of it. (a) Per sample: subtracting any linear
  combination of reference CpGs from the clock CpGs, w'(x_S - B x_R), is a linear model on [x_S,
  x_R]. Today the age screen removes the references before ElasticNet sees them, and an L1 penalty
  rarely pays for suppressor variables, so the fix is to hand ElasticNet the references or a few of
  their components, ideally unpenalized. (b) Per cohort: with the pooled reference means m_c
  appended, w'x + v'm_c is a cohort intercept predicted from the summary, which is exactly what the
  pooled linear correction w'(x_S - B m_c) does. A cohort-specific slope needs one product feature
  (ElasticNet prediction times a summary component), still linear in the given features. Outside the
  linear class: a correction that depends on the CpG's own level, c(z_v, m_v, d_v), with one rule
  shared by all CpGs. That is T2's claim, not T5's. Sharing one rule is a prior, and where the rule
  depends on beta level and probe type it is what per-sample quantile normalization or BMIQ already
  do as preprocessing. So T5 is extra inputs (unlabeled held-out cohort features) plus a
  preprocessing step. It is not a function-class difference, and ElasticNet gains equally.

Expected gain. Estimate only; nothing in the files measures it. (1) Ceiling: the oracle that removes
  every cohort's mean ElasticNet residual (D1) has not been run. With a normal error model
  calibrated to the P1 outer-test cohort-mean MAE of the same-run 2,000-CpG ElasticNet (3.945), an
  RMS cohort bias of 1, 2 or 3 years gives a ceiling of about 0.08, 0.34 or 0.81 years. (2) A
  label-free estimate learned from a few dozen cohorts captures part of that. Published regression
  results for unlabeled-target adaptation run from harmful to null, so I assume -10% to +30% of the
  bias variance: -0.03 to +0.10 years at 2 years of bias, up to about +0.2 at 3 years. (3) Pooling
  over the cohort adds to a per-sample estimate only where that estimate is noisy. Co-methylation
  neighbour means (not the T2 references, which have not been built) are already 65-73%
  between-study on fitting rows, so pooling can raise the reliability of the offset input from about
  0.7 to 1.0: about a third of (2), 0.00 to 0.07 years. (4) GNN-specific share, against ElasticNet
  or the MLP given the same summary: about 0.00. The nonlinear part is bounded by the MLP-on-S gain
  over native full-panel ElasticNet on inner development units: 3.603 vs 3.694 with the pooled-MAE
  selector (0.09) and 3.728 vs 3.763 with the cohort selector (0.03), mean-unit cohort MAE. Net:
  about 0.00 (range -0.10 to +0.05) against a same-input ElasticNet; about +0.03 (range -0.10 to
  +0.20) against today's inductive ElasticNet, which is an unequal comparison. Noise: two identical
  GCN fits differed by 0.16 +- 0.32 years in pooled MAE and by +0.26, -0.10, +1.10 per seed on the
  cohort-mean scale (pilot LSO folds; protocol sections 3-4). Two same-seed GCN executions differed
  by 0.41 years on the development aggregate (E2). The development gap ElasticNet minus MLP on S
  (ElasticNet with its original selector) has fold-seed means +0.44, +0.01, +0.02. The nested test
  has df 9, so 'beats' needs t above 2.26 for one pair and about 3.1 at the first Holm step of 4.
  With my assumed SE of 0.05-0.15 for an ElasticNet-anchored clock, d must be about 0.1-0.5 years;
  with 0.2-0.35 for a free GNN, about 0.5-1.0 years. The expected gain is several times below that.

Kill diagnostic. CPU only, native ElasticNet, the 15 inner development units, no neural training,
  never a test fold. Step A (no ages): choose the T2 reference CpGs on fitting rows; compute each
  sample's scores on the top 5 reference components and each clock CpG's reference-neighbour mean;
  report their between-cohort variance share. If it is 0.9 or more, one sample already carries its
  cohort's state and pooling has nothing to add: stop T5 and keep only T2. Step B (ages of
  development cohorts only): compare three linear clocks, each selected on validation cohorts and
  scored on the scoring cohorts: plain ElasticNet; ElasticNet plus each sample's own reference
  summary; ElasticNet plus the cohort-pooled summary (2-5 components, unpenalized or ridge). Stop
  unless the pooled version beats BOTH others by at least 0.15 years in mean-unit cohort MAE with
  the same sign in all three fold-seed means. Also record the D1 oracle ceiling and stop if it is
  below 0.3 years. If Step B passes, the gain belongs to ElasticNet and becomes the new bar. My
  verdict would change only if a graph version then beats that same-input ElasticNet and the
  same-input MLP by at least 0.3 development years in all three fold-seed means, with a gain that
  grows with the number of pooled samples.

Evidence for:

- McEwen et al. 2018 (as read in lit_shift_robust_learning.md): platform and preprocessing mainly
  add a per-data-set offset to clock output (0.68-5.55 years median absolute difference for the raw
  age difference, 0.52-1.23 for the within-data-set residual). A cohort-level offset exists, and
  cohort-mean MAE punishes it.
- Hornung et al. 2017 (Bioinformatics 33:397). Only an abstract summary and the bapred manual were
  read, not the full text. Adjusting an unlabeled test batch towards the training data lowered
  cross-study prediction error for some methods; the manual recommends ComBat, mean-centring and
  ratio methods when the test set is not too small. The predictors were classical classifiers, so
  this supports the input effect, not a GNN effect.
- Handl et al. 2019 (wenda, PMC6612879): unlabeled target-tissue methylation data improved
  DNA-methylation age prediction with a weighted ElasticNet under a large shift. On their test set,
  cerebellum MAE was 18.75 +- 7.18 years for the standard ElasticNet and 6.07 +- 0.10 for the best
  variant; over the full test set (6.19 +- 0.90) the change was slight, and negative for large k. A
  linear model used the transductive information.
- Schneider et al. 2020 (as read in the literature notes) and ContextViT (Bao and Karaletsos 2023,
  abstract): statistics or a context token inferred from a batch of the test group improve image
  classification under shift. These are classification results with large models and many training
  groups.
- Project files: CpGs carry a large between-study share on fitting rows (0.543 for single CpGs and
  0.691 for neighbour means in review.md section 3; 65-73% in the pivot summary; median study_share
  0.35 for S vs 0.42 for other screened CpGs in the 2026-11-05 log). There is study-level structure
  to estimate. review.md notes that these shares include real differences in age distribution
  between studies.

Evidence against:

- ARM (Zhang et al. 2021), Table 2, WILDS PovertyMap (regression, held-out countries, worst-case
  Pearson r): ERM 0.45 +- 0.06, test-time BN adaptation 0.39 +- 0.17, ARM-BN 0.49 +- 0.21. ARM-CML,
  the context network closest to a study node, was not run on PovertyMap. The paper says no method
  beats ERM by a significant margin on FMoW or PovertyMap. Its main benchmarks have 14 (as read), 56
  and 262 groups.
- WILDS extension with unlabeled data (Sagawa et al. 2022), PovertyMap with unlabeled target-country
  images (worst urban/rural Pearson r, out of distribution): ERM 0.49 (0.06); CORAL 0.36, DANN 0.33,
  FixMatch 0.30, Noisy Student 0.42, SwAV 0.45. The paper states that all applicable methods
  underperformed ERM.
- Label shift. Test-time normalization 'is vulnerable to label distribution shifts, sometimes
  producing catastrophic failure' (Vianna et al. 2024, abstract). Development cohorts differ
  strongly in age (medians from 14 to 76 years among the cohorts listed in
  cohort_diagnostics/README.md). 'Age-invariant' is defined within studies; the cohort mean of such
  CpGs can still track tissue, platform or pipeline, and through them the cohort's mean age.
- Rank dilemma (reasoning plus sources). Functional normalization uses m = 2 control-probe
  components by default ('based on empirical observations'), needs control probes from IDAT files,
  and its authors still recommend batch-removal tools afterwards (Fortin et al. 2014). Lehne et al.
  2015 adjust for 30 control-probe components. If the offset is low rank, hundreds of references in
  ONE sample already estimate it, and pooling adds little. If it is CpG-specific, references cannot
  predict it: Dabrowski et al. 2024 fitted one offset per CpG for an external cohort from that
  cohort's methylation-age pairs and report no consistent direction across sites. That the fit used
  ages is my reading of the likelihood description, not a quoted sentence.
- Project files, single samples already carry the study state: in E14 the raw-S neighbourhoods of
  held-out samples concentrate in one fitting cohort (mean maximum cohort share 0.634;
  ac_graph_failure_synthesis README). The card's claim that one sample gives a noisy estimate has no
  measurement behind it.
- Project files, nearby negative results on inner development units (mean-unit cohort MAE): E4,
  outside-S principal components as context, 3.717 vs MLP on S 3.603 (pooled-MAE selector) and 3.657
  vs 3.728 (cohort selector), tied with inside-S components; E14 retrieval 3.624 vs 3.603. In the E2
  transfer analysis, validation wins reversed on scoring cohorts in 7 of 8 units for ElasticNet vs
  MLP on S and in 6 of 8 for the real GCN.
- Not found or not verified in this session: any published study that tests a label-free
  cohort-level correction by clock error on held-out cohorts; the full text of Hornung et al. 2017;
  the frozen-SVA paper (search snippet only). The card's quantile-normalization numbers (ElasticNet
  pooled LSO MAE 3.419 to 3.106, 3 seeds; benchmark healthy controls -0.03 [-0.37, +0.19]) are not
  in the files I was allowed to read; protocol section 1 says only that the choice was made after
  seeing LSO test folds.

Required changes:

- Reclassify T5: it is a transductive input variant of T2 (a preprocessing step), not a separate GNN
  idea. Give the identical cohort summary to ElasticNet, the MLP and the GNN, and state the question
  as 'does a cohort-level summary lower error for every clock'.
- Run the kill diagnostics first (CPU, native ElasticNet, the 15 inner development units, thresholds
  fixed before any result is read): the between-cohort share of per-sample reference summaries;
  plain ElasticNet vs ElasticNet + per-sample summary vs ElasticNet + cohort-pooled summary; the D1
  oracle ceiling.
- Add a dose-response control: build the study summary from m random samples of the cohort (m = 1,
  5, 20, all). The claimed mechanism predicts a gain that grows with m and then saturates; m = 1 is
  the per-sample T2 correction.
- Add an age-shortcut placebo: predict each cohort's MEAN AGE from its reference summary,
  leave-cohort-out. If it predicts, the node encodes the cohort's age distribution (through tissue,
  platform or pipeline), not a technical offset.
- Add a cohort-identity control (a fixed random vector per cohort in place of the summary) and a
  harmful-direction check (per-cohort centring of clock CpGs, then ElasticNet), so that memorizing
  training cohorts and removing age signal are both visible.
- Do not read 'real vs shuffled cohort membership' as a graph effect. A graph effect needs the GNN
  to beat the same-input ElasticNet and the same-input MLP.
- For any 'beats' statement use a transductive ElasticNet bar. A transductive clock against the
  inductive bars of F1a is not like for like. Label the analysis secondary and get a section-8 entry
  from Leonardo before any run, because the Leakage rule in AGENTS.md says normalization statistics
  are fitted on training studies only.
- Correct the card: 0.49 +- 0.21 on WILDS PovertyMap is ARM-BN, not ARM-CML, and add the WILDS
  unlabeled-data result for PovertyMap (every method that used unlabeled target-country data scored
  below ERM).

Errors found in the card:

- ARM attribution. The card says the context network (ARM-CML) had a gain inside the error bars on
  WILDS PovertyMap (0.49 vs 0.45). In the ARM paper's Table 2 the PovertyMap entry exists only for
  ARM-BN (0.49 +- 0.21 worst-case Pearson r; ERM 0.45 +- 0.06). ARM-CML and ARM-LL were not run on
  PovertyMap, so the context-network design has no regression result there. The same table has plain
  test-time BN adaptation at 0.39 +- 0.17, below ERM. The literature notes (part A3) attribute the
  number correctly.
- Omission that changes the reading: the WILDS extension with unlabeled data reports for PovertyMap
  that every method using unlabeled target-country data scored below ERM (ERM 0.49; CORAL 0.36, DANN
  0.33, FixMatch 0.30, Noisy Student 0.42, SwAV 0.45; worst urban/rural Pearson r, out of
  distribution).
- 'One sample gives a noisy estimate of the study offset' is stated as fact, but no file measures
  it. File evidence points the other way: large between-study shares for single CpGs and neighbour
  means on fitting rows, and E14's held-out samples whose raw-S neighbours concentrate in one
  fitting cohort (mean maximum cohort share 0.634).
- 'Only age-invariant references may be pooled' implies that pooling them is safe. 'Age-invariant'
  is defined within studies; the cohort mean of such CpGs can still covary with cohort mean age
  across studies. review.md notes that the study-membership variance share includes real
  age-distribution differences. This is unsupported, not contradicted by a measurement.
- 'It uses test features (never test ages)' is presented only as a different deployment setting.
  AGENTS.md (Leakage, first bullet) requires normalization statistics to be fitted on the training
  studies of each fold, so the design conflicts with the rule as written and needs a section-8
  entry.
- Inherited from the T2 controls: 'functional normalization needs only 2 control-probe components,
  so technical variation may be low rank'. The default m = 2 is confirmed, but its authors still
  recommend batch-removal tools afterwards, and another published pipeline (Lehne et al. 2015)
  adjusts for 30 control-probe components. Low rank is not established.

Sources named by the reviewer:

- notes/idea_cards.md
- notes/lit_shift_robust_learning.md
- notes/lecture_01.md
- notes/lecture_05.md
- AGENTS.md
- reports/plan/protocol_p1.md
- reports/plan/plan_gnn_push.md
- src/push_grid.py
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/cohort_diagnostics/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md
- ac/enet-support:log/2026-11-05_ac_cpg_robustness.md
- https://ar5iv.labs.arxiv.org/html/2007.02931 (ARM, Zhang et al. 2021; Table 2 and context-network
  description read)
- https://ar5iv.labs.arxiv.org/html/2112.05090 (Sagawa et al. 2022, WILDS with unlabeled data; Table
  2 PovertyMap row read)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6612879 (Handl et al. 2019, weighted elastic net for
  unsupervised domain adaptation, DNA methylation age)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4283580/ (Fortin et al. 2014, functional normalization)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4365767/ (Lehne et al. 2015, 30 control-probe components)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11485233 (Dabrowski et al. 2024, per-CpG cohort offsets)
- https://arxiv.org/abs/2402.04958 (Vianna et al. 2024, test-time normalization under label shift;
  abstract)
- https://arxiv.org/abs/2305.19402 (Bao and Karaletsos 2023, ContextViT; abstract)
- https://rdrr.io/cran/bapred/man/svabaaddon.html (bapred manual citing Hornung et al. 2017, doi
  10.1093/bioinformatics/btw650; abstract summary via Europe PMC; full text not read)
- https://peerj.com/articles/561 (Parker et al. 2014, frozen SVA; search snippet only, not opened)
- Side effect to report: a fetch of https://epub.ub.uni-muenchen.de/28298/1/TR.pdf returned an
  unreadable PDF, and the fetch tool saved a copy under the session's tool-results folder, outside
  the repo and the three allowed roots. I did not open it and wrote no other file.

## T4 (W7) Study-robust training objective: repo review

Verdict: pass_with_conditions (confidence high). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: not_applicable.

Summary. T4 is a partial overlap, not a repeat. Its base loss (cohort-balanced Huber) is the planned
  C5 knobs, still not coded. The cohort-mean-residual penalty and the anchor-regression ElasticNet
  appear in no run of E1-E16, P1-P7 or LOG.md. Leakage is avoidable, but only if the cohort
  projection and every cross-fit step use fitting rows alone. As written it conflicts with F1a: it
  changes the matched ElasticNet bar and adds an estimator outside the approved S0 options, so it
  needs Leonardo's section-8 entry or a secondary label. It uses no graph and gives the bar the same
  objective, so I rate its chance of making a GNN beat ElasticNet as very low.

Strongest objection. By its own design T4 gives the bar the same improvement and uses no graph, so
  it cannot change the answer to either project question. To give the ElasticNet that objective it
  must change the matched ElasticNet, which F1a names as a bar and which the draft grid defines as a
  full grid of 4 k values times 6 l1_ratio values, 24 configs (src/push_grid.py:17, 220-227,
  490-492). The part that is easy to run is empty or already planned: the base loss is the pending
  C5 knobs, and the in-sample penalty has nothing to act on in networks (the card says so) and
  little in the ElasticNet (the repo's own note at src/train_gnn.py:388-390). The part that is not
  empty, the cross-fitted penalty, is undefined. The present cross-fit code does not support it,
  because it does not re-screen CpGs or rebuild edges per part (src/train_gnn.py:760-778). It also
  resembles the cross-fitted ElasticNet + GCN correction that validation switched off in 13 of 15
  leave-study-out fits (LOG.md:309-311). Even with no study shift at all, the networks trail the
  same-run 2,000-CpG ElasticNet: random split, pooled MAE 2.76 against 3.26 (MLP) and 3.44 (GCN),
  pilot, outer test, 3 seeds (LOG.md:292-301).

Repeat status: partial_overlap.

Closest prior work. (1) Planned, not run: the C5 knobs huber {0, 1.0} and cohort_weight {0, 0.5,
  1.0}, row weight n_cohort^-a (src/push_grid.py:210-213; src/train_gnn.py:192-194), listed as 'a
  cohort-weighted Huber loss' in reports/plan/plan_gnn_push.md:211. They are still pending:
  src/train_gnn.py:212-218 and 531-552 raise NotImplementedError. (2) E2, cohort-MAE instead of
  pooled-MAE selection on unchanged fits (ac_codex_argon_20261108/e2_analysis/README.md,
  e2_transfer/README.md, session_report.md:47-70). Mean-unit cohort MAE, 15 inner development units:
  MLP on S from 3.6031 to 3.7284; native ElasticNet on the 2,000 screened CpGs 3.6939 (pooled-MAE
  selector), 3.7633 (cohort-MAE selector), 3.7592 (original MSE selector); the two real-GCN
  executions changed by -0.040 and +0.364. (3) The cross-fitted 'enet+' correction
  (src/train_gnn.py:383-414, 775-779; LOG.md:292-311, 808-809; prior_optimizer_inventory.md:10): it
  chose 'no correction' in 13 of 15 leave-study-out fits; pooled MAE, outer test, pilot, 3 seeds:
  3.84 against 3.42 for the same-run 2,000-CpG ElasticNet. (4) E9, within-cohort centring for graph
  construction only (ac_graph_failure_synthesis_20261108/README.md:17, 30), and the unrun Direction
  B 'within-study centering / domain-alignment penalty'
  (reports/milestone/graph_exploration_and_pivot.md:59-61). Full paths are in sources.

Material difference. Material for the ElasticNet arm: anchor regression is a different estimator,
  and no run in the ledger E1-E16, in P1-P7 or in LOG.md uses it. A search of LOG.md, protocol_p1.md
  and plan_real_question.md for anchor, invariance, DRO, IRM, CORAL and domain terms found nothing
  related. Material in form for the network penalty, with two limits. First, in its in-sample form
  the card itself expects it to be empty for networks, so that arm reduces in practice to the
  planned C5 knobs (cohort_weight = 1, huber = 1) and the difference is cosmetic. Second, in its
  cross-fitted form it is new but undefined, and its structure (learn from out-of-fold predictions
  inside the training cohorts) is that of the 'enet+' correction already run. E2 is the nearest
  evidence, not a repeat: it changed only which saved checkpoint or alpha is picked on an unchanged
  fit, and says so itself ('This does not test cohort-weighted training', e2_analysis/README.md:22).
  Not new: the cohort-balanced Huber base loss (planned, pending). Not checked: Leonardo's session
  logs after 2026-10-20 and the S0 spec text, which were not among the files given.

Leakage risks:

- Label use in the anchor projection. P_cohort is applied to X and to transformed age, so it holds
  each cohort's mean age. If it is built on, or applied to, validation or outer-test rows, held-out
  labels enter the fit or the prediction.
- Cross-fitted penalty rows. If the 'unseen' cohorts are the rotation's validation group, the rows
  that choose the epoch, alpha, gamma, lambda and the config also train the weights. That breaks 'No
  refit on validation rows' (protocol_p1.md:49-50) and inflates every inner score used at the S2
  gate and at F2.
- Partial cross-fitting. The present path screens CpGs, imputes, scales and builds the graph on all
  inner-train rows and cross-fits only the ElasticNet coefficients (src/train_gnn.py:760-778,
  383-414). Reused for T4, the 'unseen' cohorts would already have shaped the age-correlation screen
  (label-dependent), the scaling, the edges and, for G3 rows, the ElasticNet offsets and start
  weights.
- Cohort unit. A study-level anchor would split the two merged cohorts (GSE116378+GSE77445,
  GSE125105+GSE128235), so the same people would sit on both sides of a leave-cohort-out part. The
  369 samples shared with the Kaggle data must be dropped before cohort means and weights are
  computed (F1a).
- Intercept under the transform. enet_gpu takes the intercept from the means of the matrices it is
  given (src/enet_gpu.py:164-167, 244). After the transform those means are scaled by sqrt(gamma),
  so every prediction would carry a constant offset unless the intercept is recomputed from the raw
  fitting rows. This is a bias bug, not a leak, but it changes cohort-mean MAE directly.
- Extra hyperparameters on few cohorts. gamma and lambda are chosen on 1-10 validation cohorts
  (protocol_p1.md:27-29); with one validation cohort a variance over cohorts is undefined. In E2,
  validation wins of this size reversed on scoring cohorts in most units
  (e2_transfer/README.md:34-43). This is selection noise, not leakage, but any choice made outside
  the nested inner loop would be a leak.
- Test-time use. If cohort membership or cohort statistics of held-out rows were used at prediction
  (for example a per-cohort recentring), T4 would become transductive (card T5) and leave the
  protocol.
- Motivation. The picture of cohort offsets as the failure comes from outer-test results on the F1a
  seen list (LOG.md:198-200, 427-431, 688-691). Levels of gamma and lambda tuned to those results,
  or to E1-E16 winners, would carry test or development information into the grid.
- Development reuse. The 15 inner units were inspected across E1-E16
  (e2_transfer/README.md:110-112), so a pre-check that passes there is optimistic.

Protocol conflicts:

- Bars. F1a names 'the matched ElasticNet' as one of two bars and as the partner in H*
  (protocol_p1.md:760-768). The draft grid defines it as the full grid of 4 k values times 6
  l1_ratio values, 24 configs, and check_grids enforces 24 per clock type (src/push_grid.py:17,
  220-227, 490-492). A gamma knob needs levels removed from k or l1_ratio, or more than 24 configs.
  Either way a bar changes after F1a, and with fewer k or l1_ratio levels the bar could become
  weaker. The S2 gate, which is measured against the matched ElasticNet, would move with it.
- Approved options. The S0 list has 'a cohort-weighted Huber loss' but no cohort-bias penalty, no
  anchor transform and no cross-fitted fitting loop (plan_gnn_push.md:206-218). F1b only fixes the
  exact grids (protocol_p1.md:811-812). A new estimator is a rule change: it needs Leonardo's OK and
  a dated section-8 entry that lists what had been seen, and the result under the original rule must
  be reported too (AGENTS.md:178-180).
- Matched budget. F1a asks for the same inner splits, rule and metric for the ElasticNet, the MLP
  and the GNN (protocol_p1.md:790-793). The card gives the networks a cohort-balanced Huber loss
  with a possibly cross-fitted, equal-cohort penalty, and gives the ElasticNet an in-sample
  squared-error term that weights cohorts by their size. These are different rules, so a gap between
  clocks could come from the form of the objective.
- Graph question. The card says nothing uses a graph. A GNN row with this loss still needs the four
  arms with shared seeds, the mirrored MLP row and H_MLP (protocol_p1.md:796-801;
  src/push_grid.py:391-397). A win from the loss is not a graph effect, in line with the F1a wording
  on blends (protocol_p1.md:821-822).
- Secondary label. The secondary-family code accepts only GNN rows with a signed or age-adjusted
  graph (src/push_grid.py:475-479). A labeled non-graph secondary family for the ElasticNet and the
  MLP needs new code.
- Motivation and the seen list. T4 targets cohort offsets, which were seen on outer-test folds
  (per-study test errors, on the F1a seen list, protocol_p1.md:806-810). T4's own test result has
  never been seen, so it is not barred the way quantile normalization and degree cap 30 are, but the
  entry must say this.
- Calendar. In this worktree the grids are still provisional (src/push_grid.py:86), the last
  protocol entry is dated 2026-10-31 08:53, the C5 knobs raise NotImplementedError
  (src/train_gnn.py:212-218, 531-552) and src/matched_enet.py does not exist. F1b was due Nov 6, S2
  runs Nov 7-14 and F2 is Nov 20 (plan_gnn_push.md:274-286). T4 adds code and inner fits to a
  schedule that is already late, and it is not in the cut order. I could not check whether F1b has
  been fixed on another branch.

Safeguards:

- Build P_cohort from the fitting rows of each rotation only, with merged-cohort IDs, after the
  shared samples are dropped, and apply it to the fit only. Predictions use raw standardized values
  and take no cohort argument. Tests: gamma = 1 reproduces the plain ElasticNet predictions exactly;
  changing held-out rows or their ages does not change the fitted coefficients. Feasible and cheap.
- Recompute the intercept from raw fitting-row means and test it against a float64 reference.
  Feasible and cheap.
- Take the penalty's 'unseen' cohorts from the fitting rows only (a third split), never from the
  validation group. Feasible, but it reduces the rows that fit the main weights.
- Inside every cross-fit part, refit the CpG screen, imputation, scaling, the real graph and its
  controls, the ElasticNet support, offsets and start weights, Laplacian encodings and cohort
  weights. Feasible in code, but it multiplies the inner fits by the number of parts on top of 24
  configs times 15 inner fits times 2 fold seeds. I doubt it fits the S2 window; if it does not,
  drop the cross-fitted form.
- Keep all development in sealed mode (--val-only). Select gamma and lambda per outer fold on inner
  scores with the same metric as every other clock. Log every config in
  results/dev_lk_push/registry.csv.
- Fix the gamma and lambda levels from literature values or round grids, with the source in the
  range table, before any inner score with the knob exists. Record what had been seen in the
  section-8 entry.
- Keep every T4 clock inductive: one sample at a time at test, no cohort summary.

Required changes:

- Leave both F1a bars as approved: the 10k-CpG ElasticNet and the plain matched ElasticNet (4 k
  values times 6 l1_ratio values, 24 configs). Report the anchor-regression ElasticNet as an extra,
  labeled comparator next to them, outside the Holm family of 4 pairs, and keep H* blended with the
  plain matched ElasticNet. Making it a bar needs Leonardo's dated section-8 entry before any inner
  score with it exists, and the result under the original rule must be reported too
  (AGENTS.md:178-180).
- Get Leonardo's OK and a section-8 entry for the new loss term before F1b closes and before any S2
  inner score. The entry must list what had been seen: the F1a seen list plus the E1-E16 development
  results. Without it, T4 runs only as a labeled secondary analysis (non-graph objective, added
  after F1a) and never gives a primary clock.
- Label T4 as a non-graph change everywhere. Any GNN row that uses it keeps the four arms with
  shared seeds, its mirrored MLP row and H_MLP. A win is written as 'not a graph effect' unless the
  section 4 reading on the nested runs says otherwise.
- Write the estimator down before any run: which rows supply the 'unseen' cohorts (fitting rows
  only, never the validation group, never outer test); whether the penalty sends a gradient to the
  main weights; what 'a small anchored head' is (the F1a term 'ElasticNet-anchored' means something
  else); equal or size-weighted cohorts; and how cohort means are formed in a batch of 64 or 128
  rows over about 30 cohorts (a cohort-stratified sampler or a full-batch term changes the batch
  rule and must be identical in the four arms and the MLP mirror). Give all three clock types the
  same form: in-sample for all, or cross-fitted for all, the ElasticNet included.
- If the cross-fitted form is kept, refit the CpG screen, imputation, scaling, the graph and its
  controls, the ElasticNet support and offsets, and the cohort weights inside every part. The
  present path (src/train_gnn.py:760-778) does not. State the added GPU-hours. If S2 cannot carry
  them, drop this form.
- Anchor transform: build it from fitting rows and merged-cohort IDs only, after the 369 shared
  samples are dropped. Never apply it to validation or test rows. Recompute the intercept from raw
  fitting-row means (src/enet_gpu.py:164-167, 244). State whether the CpG screen uses raw or
  transformed rows. Tests: gamma = 1 equals the plain ElasticNet; the prediction path takes no
  cohort argument.
- Fix the gamma and lambda levels from literature values or round grids, with the source in the
  range table, and keep 24 configs per clock type. Select them per outer fold on inner scores only,
  in sealed mode, with every config in the registry.
- Run the kill diagnostic first, on inner development units and on CPU, with thresholds written
  before the numbers are read (see mechanism.kill_diagnostic). Stop if it fails.
- Correct the card: CpGs against rows, the number of cohorts in a fit, 'given equally',
  'V-REx-style', the missing overlaps (E2, the cross-fitted ElasticNet + GCN correction, Direction
  B), and add the 'Protocol fit' line that T1 and T2 have.
- Put T4 first in the cut order and do not move F1b or F2 for it. The C5 knobs and
  src/matched_enet.py are not in this worktree yet.

Errors found in the card:

- 'With many more CpGs than rows' does not hold for the planned inputs. Networks use k = 1,000,
  2,000 or 5,000 CpGs (src/push_grid.py:178-179). Fits have about 3,700-4,050 rows in the 15
  development units (e2_transfer/README.md:80-96) and about 4,600-5,400 in P1 (review.md:83;
  plan_gnn_push.md:53). At the P1 default of 2,000 CpGs the rows outnumber the CpGs. Only the
  10,000-CpG ElasticNet has clearly more CpGs than rows. Networks can still fit every cohort because
  of their parameter count (132,273 for the default GCN, review.md:83), which is a different
  argument and does not apply to the ElasticNet at 2,000 CpGs or fewer.
- 'About 35 training cohorts' is the number of outer-training cohorts (44 times 4/5, my arithmetic).
  The inner validation group holds 1-10 of them (protocol_p1.md:27-29), so one fit sees about 25-34
  cohorts, and fewer under a leave-cohort-out cross-fit. The teammate's development units have fewer
  still, because 1-9 scoring cohorts are also held out (e2_transfer/README.md:71-73).
- The title says the objective is 'given equally to ElasticNet, MLP and GNN', but the design gives
  different objectives: cohort-balanced Huber plus an equal-cohort variance penalty (possibly
  cross-fitted) for the networks; an in-sample squared-error anchor term, which weights each cohort
  by its sample count and has no Huber part, for the ElasticNet. The planned ElasticNet grid has no
  cohort-weight knob (src/push_grid.py:156).
- 'Already a planned knob' is right only as a plan. huber and cohort_weight are pending under C5 and
  the code raises NotImplementedError (src/train_gnn.py:212-218, 531-552). The card's base loss is
  one corner of two drawn knobs (cohort_weight = 1, huber = 1), which the balanced draw gives to
  about one row in six (src/push_grid.py:37-39, 210-213), not a fixed setting.
- 'Same grid size for all clock types' cannot hold as written: the draft ElasticNet grid already has
  24 configs without gamma (src/push_grid.py:220-227, 490-492). The card does not say which k or
  l1_ratio levels it would remove.
- 'Known overlap' omits three related items: E2's cohort-MAE selection (e2_analysis/README.md), the
  cross-fitted ElasticNet + GCN correction (LOG.md:309-311) and the unrun 'within-study centering /
  domain-alignment penalty' of Direction B (graph_exploration_and_pivot.md:61).
- 'V-REx-style' is loose. This point comes from my own reading of the literature, not from the repo
  files: V-REx penalizes the variance of per-environment risks, while the variance of cohort-mean
  residuals is the between-cohort term of anchor regression. So the two halves of T4 are one idea in
  two forms, not two methods.
- The T4 card has no 'Protocol fit' line, unlike T1 and T2, so it does not state whether it claims
  primary or secondary status.

Sources named by the reviewer:

- notes/idea_cards.md lines 1-18 and 137-163
- AGENTS.md lines 73-82, 84-159, 161-180
- reports/plan/protocol_p1.md lines 15-18, 25-30, 49-50, 64-98, 747-866 (F1a and the 08:02 entry),
  867-917 (last entry in the file)
- reports/plan/plan_gnn_push.md lines 28-58, 137-200, 202-229, 266-286
- reports/plan/plan_real_question.md lines 47, 51, 67 (searched for related terms only)
- src/push_grid.py lines 8-41, 86, 100-108, 149-156, 174-227, 345-397, 448-492
- src/train_gnn.py lines 45-48, 192-218, 383-414, 531-588, 732-779, 900-902
- src/enet_gpu.py lines 18-19, 131-167, 244
- src/matched_enet.py (does not exist in this worktree)
- LOG.md lines 132-140, 187-200, 292-311, 400-431, 667-697, 808-809
- docs/PROJECT.md lines 33-40, 207-225
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md lines 9-17, 19-35
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md lines 47-70, 115-134,
  144
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md lines 5-15
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_analysis/README.md lines 3-22
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md lines 32-43, 69-116
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/cohort_diagnostics/README.md line 7
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md lines 65, 69-75, 83, 93-103,
  125
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md lines 40-41, 59-61
- ac/enet-support:log/2026-11-05_ac_cpg_robustness.md lines 33-47
- Not read: the S0 spec (the named files give no path for it), Leonardo's session logs after
  2026-10-20, and anything under a results folder. No closed file was opened, no code was run and no
  file was written.

## T4 (W7) Study-robust training objective: mechanism review

Verdict: fail (confidence high). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. T4 gives no mechanism for a GNN to beat a matched ElasticNet. The same cohort-bias penalty
  goes to all three models and nothing uses the graph, so the expected change in the
  GNN-minus-ElasticNet gap is zero; theory and an exact solver exist only for the linear arm. With
  roughly 25-34 fitting cohorts and 460-10,000 CpGs, zero cohort-mean residual is under-identified
  and can be reached by reading cohort fingerprints. Published gains for such penalties are about
  0-4% of the error (0-0.1 years here), against the roughly 0.35-0.9 years that the df-9 Holm test
  needs. At most a cheap secondary check, which may strengthen the ElasticNet bar.

Strongest objection. Claim under test, as one falsifiable sentence: a penalty on cohort-mean signed
  residuals (anchor gamma > 1 for the ElasticNet, lambda times the variance of cohort-mean residuals
  for the MLP and the GNN) lowers cohort-mean MAE on held-out cohorts by more for the GNN than for
  the ElasticNet, by at least the roughly 0.35-0.9 years that the nested test needs. Objection: the
  idea is symmetric by construction, and where it is not symmetric it favours the ElasticNet. (1)
  The anchor guarantee is a population worst-case-MSE statement for linear models and for shifts
  inside the span of the training cohorts' offsets. For held-out cohorts drawn from the same pool
  and scored by an average, the population target is gamma = 1 with cohort weights, which is the
  cohort-weighted fit already planned. The anchor paper itself says gamma > 1 trades accuracy on
  unshifted data for stability. (2) There are roughly 25-34 fitting cohorts and 460-10,000 CpGs, the
  paper's under-identified case. A predictor that is orthogonal to the offsets and a predictor that
  reads each training cohort's fingerprint to fix its mean both give zero penalty, and the second is
  the cheap one for a flexible network. Only held-out cohorts can tell them apart, and inner
  leave-study-out selection already does that with the same few cohorts. (3) The feasible held-out
  version (cross-fitted ElasticNet offsets plus a small head) is the existing enet+ path with a
  re-weighted loss. There, validation chose no correction in 13 of 15 LSO fits.

Mechanism real: no.

What a linear model can already do. Everything T4 adds. Anchor regression is a row transform
  followed by the native ElasticNet, so its solution is an ordinary linear model on the same CpGs:
  the same function class with a different estimator. The one extra dial is the relative weight of
  between-cohort and within-cohort residuals. The pooled squared-error fit already contains the
  squared cohort-mean residual with weight 1 (MSE = within-cohort part + between-cohort part); gamma
  only rescales that part, and cohort weights rescale it per cohort. T4 has no nonlinearity, no
  interaction, no graph term and no extra input. So the claimed advantage is a regularization
  difference that all three models receive. It is not a function-class difference, not a GNN prior
  and not an input difference. The exact solver and the theorem exist only on the linear side; the
  intensive-care anchor study says its nonlinear variant has no such guarantee.

Expected gain. Differential (GNN gain minus ElasticNet gain): about -0.1 to +0.1 years of
  cohort-mean MAE, centred on 0. Parts: (i) anchor ElasticNet 0.00-0.08 lower (the intensive-care
  data-set-anchor study reports about 1-4% of MSE or AuPRC on held-out databases, roughly 0.5-2% of
  an absolute error; base 3.945 = P1 same-run 2,000-CpG ElasticNet, cohort-mean MAE, outer test, 10
  seeds); (ii) networks -0.15 to +0.15 (GOOD-ZINC: V-REx -2.8% to +5.0% of MAE against ERM; WILDS
  PovertyMap: no invariance method above ERM). Needed for 'beats': t of about 2.3-3.1 (df 9, Holm
  over 4 pairs) times an SE that I guess at 0.15-0.3 (neural arm differences in the P1 replication
  had SE about 0.25-0.30 on 50 units; two identical GCN fits differed with SD 0.61 per seed on the
  cohort-mean scale), so roughly 0.35-0.9 years. That is 3-9 times the upper end, and the
  cohort-balanced objective can also raise pooled MAE, the third condition. Ceilings: the whole
  unseen-study cost is about 0.65 years for the 10k-CpG pilot ElasticNet (study-macro MAE 3.02
  random donor split vs 3.67 LSO, outer test folds, 3 seeds). For a typical cohort it is small: a
  bias of 1.35 years (the LSO median) on an error SD of about 3.8 costs about 0.2 years of MAE, so
  most of the 0.65 sits in a few cohorts with large offsets, the ones least like the training
  cohorts. Removing all of it for every model keeps the order seen without study shift (pooled MAE,
  pilot outer test folds, random donor split: matched 2,000-CpG ElasticNet 2.76, tuned MLP 2.96,
  tuned GCN 3.39 with 1 seed). On development units (mean-unit cohort MAE, 15 inner units, native
  full-panel ElasticNet) the MLP on S stands at 3.60 vs 3.69 (pooled selector) or 3.73 vs 3.76
  (cohort selector), and differences of that size changed sign across fold seeds in E1 and E4.
  Development numbers are not test results.

Kill diagnostic. Three steps on the 15 inner development units, never on test folds, with thresholds
  fixed first. (a) Almost free: for the ElasticNet and the MLP on S at their selected settings,
  compare the RMS cohort-mean residual on fitting cohorts with that on the cohort-disjoint scoring
  cohorts (needs fitted values on fitting rows; an ElasticNet refit takes minutes). If the in-sample
  value is under about a quarter of the held-out value, a penalty on training residuals has nothing
  to act on: drop that variant. (b) Minutes on the batched solver: anchor ElasticNet with gamma in
  {0.25, 0.5, 1, 2, 4}, a full alpha path per gamma, gamma chosen on validation cohorts, plus the
  same run with cohort labels shuffled. Stop T4 if the gain of the chosen gamma over gamma = 1 is
  under 0.1 years of mean-unit cohort MAE, or changes sign across the three fold-seed means, or is
  matched by the shuffled-label run. (c) Only if (b) passes: MLP on S with and without the penalty
  (same sampler, 3 model seeds). T4 stays alive as a route to 'beats ElasticNet' only if the
  network's gain exceeds the ElasticNet's gain by at least 0.3 years with the same sign in all three
  fold-seed means. That result would move my verdict to pass_with_conditions. A graph claim would
  also need real edges to beat rewired and empty edges under the penalty in a 2 x 2 run. Note that
  the oracle intercept check (D1 of the literature note) is not a kill test here: its ceiling is
  probably large, and the open question is the recoverable share.

Evidence for:

- Anchor regression (Rothenhaeusler et al.): the transform and Theorem 1 were checked on the paper
  page. The card's formula I - (1 - sqrt(gamma)) P is correct, and the paper covers an L1 penalty on
  the transformed data.
- Data-set identity as anchor has one positive real-data report: an intensive-care study (9
  databases, about 400,000 patients) reports gains of about 1-4% (MSE or AuPRC) on held-out
  databases, largest for the most dissimilar targets, with gamma in [1, 4] chosen by
  leave-one-environment-out CV. The authors call the gains small in absolute terms.
- There is unseen-study bias to remove. 10k-CpG pilot ElasticNet, outer test folds, 3 seeds:
  study-macro MAE 3.02 (random donor split) vs 3.67 (LSO); median absolute study bias 0.62 vs 1.35
  years (LOG.md:190-200).
- The networks pay a larger unseen-study cost than the ElasticNet, so they have more room. Pooled
  MAE, pilot outer test folds, random donor split to LSO: matched 2,000-CpG ElasticNet 2.76 to 3.42;
  tuned MLP 2.96 to 3.91; tuned GCN 3.39 to 4.87 (1 seed) (LOG.md:400-416).

Evidence against:

- Symmetry: the card states that the penalty goes equally to all three models and that nothing uses
  a graph.
- WILDS PovertyMap (regression, held-out countries; checked on the paper page): worst urban/rural
  Pearson r ERM 0.45, CORAL 0.44, IRM 0.43, Group DRO 0.39.
- GOOD-ZINC (graph regression; checked): V-REx vs ERM test MAE 0.2094 vs 0.1995, 0.1270 vs 0.1306,
  0.2384 vs 0.2427, 0.1419 vs 0.1403. V-REx is worse on 2 of 4 splits, the mean change is +0.4%, and
  every difference is within about one run SD.
- Rosenfeld et al. 2021 (IRM, classification; checked): with no more environments than
  environment-varying feature dimensions, the solution relies on non-invariant features. Here there
  are roughly 25-34 cohorts and hundreds to thousands of CpGs that carry cohort offsets.
- Anchor paper (checked): gamma > 1 trades accuracy on unshifted data for stability. The
  finite-sample bound scales with |S*| (log d + log|A|) / n_min; cohorts here have as few as 6
  samples and the support has about 460-900 CpGs, so the bound gives no guarantee. The paper's GTEx
  example used other anchors and measured replicability of variable selection, not held-out
  prediction error.
- DomainBed and Wild-Tab abstracts (checked): ERM is state of the art or robust across evaluations.
  Sagawa et al. (checked): a model with vanishing average training loss also has vanishing
  worst-group training loss. Rosenfeld et al. 2022 (abstract checked): ERM or a noisy variant is
  minimax-optimal under their notion of interpolation and extrapolation.
- Project: the ElasticNet + cross-fitted residual GCN chose no correction in 13 of 15 LSO fits, and
  the two corrections worsened held-study MAE (prior_optimizer_inventory.md). The comment at
  src/train_gnn.py:388-390 says in-sample ElasticNet residuals are too small to teach a correction.
- Project, development units (mean-unit cohort MAE, 15 inner units): choosing checkpoints by cohort
  MAE instead of pooled MAE made the MLP on S worse by 0.125 (3.603 to 3.728) and the native
  full-panel ElasticNet worse (3.694 to 3.763). Steering by cohort-level quantities from few cohorts
  did not transfer.
- Project, pilot outer test folds: the GCN family's bias on one large cohort (GSE147740) was -12.7,
  +10.9 and +0.5 years in three fold seeds, and validation did not flag it (LOG.md:702-703). That is
  unstable extrapolation, which ensembling targets; a penalty learned on other cohorts cannot
  predict its sign.
- Project, pilot outer test folds, pooled MAE: under random donor splits, with no unseen-study
  shift, the order is already matched 2,000-CpG ElasticNet 2.76, tuned MLP 2.96, tuned GCN 3.39 (1
  seed). A method that only removes study shift cannot reverse that order.
- Message passing raises the between-study share of a feature (study-membership variance share 0.543
  for CpGs vs 0.691 for P1 neighbour means, fitting rows; review.md section 3). A cohort-bias
  penalty therefore pushes a GNN toward ignoring its messages, which would shrink real-vs-control
  differences.
- The one domain-adaptation method for methylation age that I found (a weighted elastic net, Handl
  et al. 2019) is linear and uses unlabeled target samples. It is not evidence for a training-only
  penalty, and it shows that such adaptations are available to the ElasticNet.
- Not verified in this session: numeric results of DRIG on single-cell data (abstract only); the
  transition-point result of Guan, Parmigiani and Patil (search snippet only); the intensive-care
  study's numbers were read through a page summary and its last part was not read. Two searches
  found no paper that trains a methylation clock with an invariance or anchor penalty; that is not
  proof that none exists.

Required changes:

- Reclassify T4. It is not a candidate for 'GNN beats ElasticNet'. At most it is a matched secondary
  knob or a robustness analysis. State in advance that a gain shared by the ElasticNet is neither a
  GNN result nor a graph result.
- Run the three-step kill test (mechanism.kill_diagnostic) on inner development units before any GPU
  budget goes to penalised networks, with the thresholds fixed first.
- Controls. The four graph arms, the same-input MLP and the anchor ElasticNet all carry the same
  penalty, so they cannot attribute a penalty gain to the graph; they only repeat the base graph
  reading. Missing: (a) a penalty-off twin for every arm with the same sampler and cohort weights;
  (b) a placebo with cohort labels shuffled among fitting rows (same group sizes), because a gain
  the placebo matches is generic regularization; (c) gamma = 1 and gamma < 1 in the ElasticNet grid;
  (d) a parity check that a linear network with the penalty reproduces the anchor ElasticNet (as E5
  did for the plain penalty); (e) for any graph claim a 2 x 2 run (penalty on/off x real/control
  graph), read on the interaction.
- Use one penalty for all models: the anchor form (squared cohort-mean residual on transformed age,
  with a stated cohort weighting). Drop the 'V-REx' label, because V-REx penalizes the variance of
  risks.
- Give the ElasticNet the same cohort weights as the networks (the GPU solver takes 0/1 row masks
  today). Keep the plain ElasticNet (gamma = 1, no weights) at all 24 (k, l1_ratio) configs in the
  matched bar, and leave the 10k-CpG bar unchanged, so that the change can only make the bar
  stronger.
- Search gamma on both sides of 1 (for example 0.25, 0.5, 1, 2, 4) and re-tune alpha for each gamma.
  Random-effects reasoning points below 1 and the robustness reasoning above 1. Fix in advance
  whether columns are standardized again after the transform: without that, gamma > 1 makes CpGs
  with a large between-cohort variance cheaper under the L1 penalty. Test that gamma = 1 reproduces
  the native fit and that the intercept is mapped back from the transformed scale.
- For the networks, compute cohort means on the full fitting set, on large cohort-stratified batches
  or as running means. With batch 64-128 over about 30 cohorts, a batch cohort mean is mostly sample
  noise and the squared term becomes extra MSE. The penalty-off twin must use the same sampler.
- Drop the 'cross-fitted' variant or specify it fully: say which parameters the penalty's gradient
  updates. If it is the enet+ head, call it a G3 row with a re-weighted loss, cite the earlier
  13-of-15 result, and cross-fit the CpG screen and the scaling as well.
- Report pooled MAE next to cohort-mean MAE for every penalised arm. Equal cohort weights take the
  1,024-sample cohort from roughly a fifth of the fitting rows to about 1/30 of the loss, and
  'beats' also needs a lower pooled MAE.

Errors found in the card:

- T4 design, 'With many more CpGs than rows, training residuals of every cohort can be driven to
  zero': the models are fitted on screened CpGs (2,000 in P1; 1,000-5,000 drafted for the networks,
  10,000 only for the ElasticNet grid; about 460 on S) and on about 4,600-5,400 rows (protocol_p1.md
  section 1; review.md section 5; push_grid.py). So p < n for the linear model at k <= 2,000, and
  its row residuals are not near zero. 'Many more CpGs than rows' holds only for the unscreened
  180,335-CpG panel. What can be driven to zero is the set of cohort-mean residuals (fewer cohorts
  than features), and a network with 132,273 parameters can interpolate.
- 'about 35 training cohorts': about 35 of the 44 cohorts are in outer training, but each fit holds
  one of 6 cohort groups out for validation (1-10 cohorts; protocol_p1.md section 2), so the weights
  see roughly 25-34 cohorts (my arithmetic). Imprecise, not wrong in spirit.
- 'a V-REx-style penalty': V-REx penalizes the variance of per-domain risks (checked on the
  abstract; the literature note says the same). The card's penalty on cohort-mean signed residuals
  is the anchor penalty with cohort dummies. So V-REx benchmark numbers are indirect evidence, and
  both arms of T4 get the same penalty family.
- 'GOOD-ZINC: gains of 2-5% of MAE': these are the best of the listed methods per split, picked
  after the fact (1.8%, 3.1%, 3.8%, 4.6%). V-REx itself is worse than ERM on two of the four splits
  (+5.0%, +1.1%) and better on two (-2.8%, -1.8%). The card's number understates the evidence
  against the idea.
- 'Anchor regression has a robustness guarantee for linear models under additive shifts': correct
  but incomplete. It is a population worst-case-MSE result for shifts in the span of the training
  anchors' effects up to strength gamma. It is not an average-case or MAE result, and the paper says
  gamma > 1 costs accuracy on unshifted data.
- 'given equally to ElasticNet, MLP and GNN' with 'cohort-balanced, already a planned knob': huber
  and cohort_weight are drafted for the neural rows only (push_grid.py NN_RANGES). The ElasticNet
  grid is k x l1_ratio, the GPU solver takes 0/1 row masks, and in this worktree row weights still
  raise NotImplementedError (src/train_gnn.py:531-552). Equal treatment needs solver and grid
  changes before F1b.
- Checked and found correct: the anchor transform formula, the Sagawa et al. point, and the WILDS
  PovertyMap numbers (0.45, 0.44, 0.43, 0.39).

Sources named by the reviewer:

- notes/idea_cards.md
- notes/lit_shift_robust_learning.md
- AGENTS.md
- reports/plan/protocol_p1.md (lines 1-140 and 747-866)
- reports/plan/plan_gnn_push.md
- src/push_grid.py (lines 1-240)
- src/train_gnn.py (lines 383-414, 531-588, 732-816)
- src/enet_gpu.py (lines 131-170, by search)
- LOG.md (lines 160-218, 400-431, 676-707; pilot test aggregates on the F1a 'seen' list)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md
- https://ar5iv.labs.arxiv.org/html/1801.06229 (anchor regression: transform, Theorem 1, Theorem 5,
  GTEx and bike-sharing examples)
- https://arxiv.org/html/2507.21783v2 (anchor regression with data-set anchors in intensive care;
  read through a page summary, last part not read)
- https://ar5iv.labs.arxiv.org/html/2012.07421 (WILDS, PovertyMap table)
- https://ar5iv.labs.arxiv.org/html/2206.08452 (GOOD benchmark, GOOD-ZINC table)
- https://arxiv.org/abs/1911.08731 (Sagawa et al., group DRO, abstract)
- https://arxiv.org/abs/2003.00688 (V-REx, abstract)
- https://ar5iv.labs.arxiv.org/html/2010.05761 (Rosenfeld et al. 2021, risks of IRM)
- https://arxiv.org/abs/2102.13128 (Rosenfeld et al. 2022, ERM minimax-optimal, abstract)
- https://arxiv.org/abs/2007.01434 (DomainBed, abstract)
- https://arxiv.org/abs/2312.01792 (Wild-Tab, abstract)
- https://arxiv.org/abs/2307.10299 (DRIG, abstract only)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6612879/ (Handl et al. 2019, weighted elastic net for
  domain adaptation in methylation age prediction)
- https://arxiv.org/abs/1905.07382 (Guan, Parmigiani, Patil; search snippet only, not opened)

## T6 (W8) Module graph with sub-clocks and a robust readout: repo review

Verdict: pass_with_conditions (confidence high). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. Partial overlap, not a full repeat: per-module ElasticNet sub-clocks with a per-sample
  robust readout were never run, but annotation structure (gene/STRING prior GCN, typed RGCN,
  Graph-EN, cell fractions, E11, E12) has not shown an advantage over its control in any earlier
  run. T6 has no GCN/GIN/GraphSAGE layer and does not use the P1 graph, so under F1a it cannot be R*
  or H* and cannot support a 'beats' claim; it is also outside the one named secondary family, so it
  needs Leonardo's section-8 amendment and a 'not a GNN, exploratory' label. Leaks are fixable: drop
  published-clock modules, cross-fit the combiner by cohort, keep the readout per sample. Chance to
  beat the matched ElasticNet: very low.

Strongest objection. The version of T6 that fits F1a is a repeat, and the version that is new does
  not fit F1a. Rebuilt as a GCN/GIN/GraphSAGE on module co-membership edges (the only form F1a's
  secondary family allows), the gene-module case is the gene/STRING prior GCN and the typed RGCN
  again: pooled MAE 4.983 and 4.625 on outer LSO test folds, 3 fold seeds, vs 3.419 for the
  2,000-CpG ElasticNet on the same folds; no prior-specific effect was shown and the RGCN graph
  reading was inconclusive. As written (native-solver sub-clocks plus a trimmed-mean readout) it is
  not a GNN, not R*, not H* and not in the Holm family of 4 pairs, so no result it gives can be
  called 'beats'. The card itself expects random modules to do as well as real ones; what is left
  then is a random-subspace ElasticNet ensemble, a non-graph method that can only be a labeled
  exploratory analysis.

Repeat status: partial_overlap.

Closest prior work. (1) Gene annotation as graph structure, outer LSO test folds, pooled MAE, 3 fold
  seeds: gene/STRING prior GCN 4.983 +- 0.639 vs 3.419 for the 2,000-CpG ElasticNet on the same
  folds ('No prior-specific effect is shown', LOG.md:698-707; graph defined in
  src/train_gnn.py:34-35); typed RGCN with same-gene and STRING relations 4.625 +- 0.561 vs the same
  ElasticNet, graph reading inconclusive (ac_graph_gap_2026-11-07/review.md:30;
  docs/PROJECT.md:222); Graph-EN on gene/STRING 3.40 vs 3.42 for the same-run 2,000-CpG ElasticNet
  (LOG.md:404-407, 420-423). (2) E12, STRING edge products around MLP-S
  (ac_string_products_20261108/README.md): 3.597588 vs MLP-S 3.603146, rewire0 3.577552, fixed
  screen failed (mean-unit cohort MAE, 15 inner development units, not test; native ElasticNet with
  the pooled-MAE selector 3.693893). (3) Cell-type marker structure: Houseman fractions from Reinius
  / Salas markers as covariates, same-run 2,000-CpG ElasticNet 3.419 -> 3.428 pooled MAE on outer
  LSO test folds, 3 seeds (ac_cell_study_context_20261108/README.md:21-28; LOG.md:650-666); E11
  composition x CpG products 3.606024 vs MLP-S 3.603146, behind both scrambled-composition controls
  (ac_composition_interaction_20261108/README.md; same development units and ElasticNet version as
  E12). (4) Module-like summaries: E4 outside-S principal components 3.7168 vs MLP-S 3.6031 with the
  pooled selector (ac_codex_argon_20261108/session_report.md:98-111; development units). (5) Plans
  without a documented run: the teammate's Direction B
  (reports/milestone/graph_exploration_and_pivot.md:59-61) and the heterogeneous CpG-to-gene and
  gene-level graphs of docs/PROJECT.md:144-145 (on the cut list,
  reports/plan/plan_real_question.md:51). (6) The blend with ElasticNet is H* / H_MLP of
  plan_gnn_push.md:60-70; an ElasticNet plus cross-fitted GCN correction chose 'no correction' in 13
  of 15 LSO fits (ac_codex_argon_20261108/prior_optimizer_inventory.md:10). Note: the milestone
  table lists other values for E10-E12 than the experiment READMEs; I quote the READMEs.

Material difference. New: hard CpG-to-module pooling with one native-solver ElasticNet sub-clock per
  module; a per-sample robust readout (trimmed mean or consensus-deviation weights); PRC2 /
  chromatin annotation as a module source; random modules as the control. Not new: annotation
  (genes, STRING, cell-type markers) as the graph; the claim that annotated structure beats a
  randomized one; the blend with ElasticNet; the module bottleneck as a proposal. The difference is
  material for the estimator and cosmetic for the graph question. The push plan does not contain T6;
  its nearest element is the low-rank (rank 16) readout knob, a learned and unannotated pooling.

Leakage risks:

- Module source 'published clock CpG modules': published clocks were fitted with ages of public
  blood studies. Any of the 44 cohorts that was in a clock's training data passes its ages into the
  module definition when it is the held-out cohort. This is label-dependent feature selection done
  outside the fold (AGENTS.md:74-75). The files show such overlaps exist in this data family: the
  Kaggle set shares 618 samples with ComputAgeBench (docs/PROJECT.md:115-119), and pretrained
  AltumAge had seen about 59% of one test split (LOG.md:497-498).
- Cell-type marker modules: GSE110554 is a training study (LOG.md:135) and, from memory (not in the
  files), the series behind the Salas EPIC reference. If so, the marker choice used a held-out
  cohort's methylation and cell labels (not ages) in one fold per fold seed. LOG.md:547 records that
  a Salas-reference leakage finding was refuted for the covariate use; the reason must be restated
  for module use.
- Stacking leak: robust weights, trim fraction, the stacking control and the blend weight w fitted
  on in-sample sub-clock predictions see the training ages twice. In-sample module ages agree far
  more than they will on a new cohort, so the learned combination does not transfer.
- Validation reuse: each of K sub-clocks picks an alpha from a 40-value path on the validation rows.
  Fitting or choosing the combiner on the same rows gives optimistic inner scores, which bias the S2
  gate and the per-fold winner. Validation holds 1-10 cohorts and is GSE147740 alone in 3 P1 folds
  (protocol_p1.md:27-29).
- Design selection on pooled development units: the scoring cohorts of unit (seed, fold f) are the
  test cohorts of the other outer folds of that seed. Choosing the module source, K or the readout
  from the pooled 15 units uses ages of each fold's test cohorts; F1a treats a choice on pooled
  inner scores as descriptive only (protocol_p1.md:772-774). The same 15 units were already read in
  E1-E16.
- Cohort statistics at scoring time: the claimed mechanism is a cohort-level offset. Any
  cohort-level estimate of which modules are corrupted (centring module ages within the scored
  cohort, cohort-level weights) uses test-fold features and changes the setting to a transductive
  one.
- Label-dependent steps that must stay inside each inner rotation: the |r|-with-age screen,
  imputation and scaling statistics, module membership after the screen, sub-clock coefficients,
  module weights or reliability scores from module errors, residual SDs used for deviation weights,
  any data-driven module (clusters), and the ElasticNet used as consensus or blend partner.
- Input drift: marker or annotation CpGs outside the age screen enter T6 but not the matched
  ElasticNet, so a gain could come from extra columns and not from structure.
- Control selection: one random-module draw, or draws from another CpG universe, can make real
  modules look better or worse by chance. In E12 the two rewires differed from each other by 0.036
  years, more than real vs either (mean-unit cohort MAE, inner development units).
- The 369 samples shared with the Kaggle data must be left out of inner fitting and scoring
  (protocol_p1.md:802-805); new code can miss this.
- Motivation: the 'study offset' premise comes partly from LSO test-fold failures already seen
  (GSE147740, LOG.md:427-431; quantile normalization, protocol_p1.md:15-16). Nothing in T6 was tuned
  on a test result, but the card does not say what was seen.

Protocol conflicts:

- R* must be a GCN, GIN or GraphSAGE with its linear skip (protocol_p1.md:758-763;
  push_grid.py:92-93). T6 has no such layer and no trained network, so it cannot be R*, and its
  blend is not H*.
- The primary graph is fixed to the P1 rule (protocol_p1.md:796-798). The only secondary family F1a
  names is signed and age-adjusted co-methylation graphs, run with the first G1 row of each
  architecture (protocol_p1.md:798-799; push_grid.py:30-33, 101, 238). A bipartite module graph with
  a non-GNN estimator is in neither; it needs a new section-8 entry (AGENTS.md:178-180, 337-338).
- 'Beats' is defined only for R* and H* against the two ElasticNet bars, Holm over 4 pairs
  (protocol_p1.md:768-771). T6 cannot give a 'beats' statement; adding it to that family would be a
  rule change after results were seen.
- Four arms (real, rewired, ER, empty) with shared model seeds and the section 4 reading
  (protocol_p1.md:796-797, 860-863). The card has one graph control (random modules); ER and 'empty'
  are undefined, and with no modules the model is just the ElasticNet.
- Matched budget: same number of configs, same inner splits, rule and metric, and the MLP gets every
  non-graph knob (protocol_p1.md:790-793). The card has no config count, no MLP control on the
  module ages and no H_MLP comparison.
- Same CpGs for every model (protocol_p1.md:30): the card does not name its node set.
- S2 gate (protocol_p1.md:814-816): a blend that contains the ElasticNet always passes; the gate has
  to apply to the unblended module readout.
- 3-model-seed ensembles (protocol_p1.md:765-767): the native solver is deterministic, so the card
  must say what a seed is (random-module draws only).
- ElasticNet version: 'the full ElasticNet' is not one of the named bars (matched ElasticNet,
  10k-CpG ElasticNet); AGENTS.md:185-186 requires the version in every comparison.
- Timing: no F1b entry exists in protocol_p1.md and push_grid.py:86 is still PROVISIONAL; F2 is Nov
  20. T6 needs new downloads and new code, and the S3 slot is for the signed and age-adjusted
  variants (plan_gnn_push.md:231-233). Final seeds and control arms are never cut
  (protocol_p1.md:817-818).
- Test blindness: T6 needs no closed file. Development must run sealed (no outer-test predictions),
  and no new test result may be made before F2 (protocol_p1.md:785-787, 808-810).
- Eligibility: not a primary clock; not one of F1a's secondary families as written; only with a
  protocol amendment by Leonardo, and then only as a labeled exploratory secondary analysis.

Safeguards:

- Use only age-label-free, fixed annotation (PRC2 / CpG island / chromatin state, gene and pathway
  maps) with pinned versions and a manifest.json; drop published-clock modules. Feasible.
- Check the reference series of Reinius / Salas / EpiDISH against the cohort list and record the
  reasoning, or leave marker modules out. Feasible: a table lookup by Leonardo (the cohort list is
  under results/qc, which I did not open).
- Nested cross-fitting by cohort group for every sub-clock prediction that feeds the combiner, with
  screen and scaling redone in each split; reuse the 3 inner rotations of F1a. Feasible on CPU with
  the native solver, but it is new code: about K x splits x 3 rotations x 10 outer folds path fits.
- One selection level: every T6 choice is a row of a fixed grid (24 configs) chosen per outer fold
  on its own inner scores; nothing is chosen from pooled development units after the spec is frozen.
  Feasible only if the spec is frozen before its first score.
- Per-sample readout with all scales from cross-fitted inner-train residuals, plus a unit test that
  one sample's prediction does not depend on the other rows of its cohort. Feasible.
- Same CpG columns for T6, the matched ElasticNet and the MLP; coverage reported per fold. Feasible.
- At least 3 random-module draws per (fold seed, fold), degree-preserving on both sides of the
  bipartite graph, from the same CpG universe, with fixed seeds. Feasible.
- Sealed val-only mode with a unit test, a registry of every config, and the shared-sample exclusion
  reused from the push code. Feasible; depends on the S0 code being merged.
- A section-8 entry that lists what was seen before the idea was written. Feasible; needs Leonardo.

Required changes:

- Status and label: T6 cannot be R* or H* (F1a: R* is a GCN, GIN or GraphSAGE with its linear skip;
  the primary graph is the P1 graph). Run it only as a labeled exploratory secondary analysis named
  'module sub-clock ensemble (not a GNN)'. No 'beats' wording; it stays outside the Holm family of 4
  pairs.
- Amendment first: Leonardo's OK and a dated section-8 entry in protocol_p1.md before any T6 fit.
  The entry adds the family, lists what had been seen (P1-P7 test aggregates, per-study and
  per-cell-type test errors, the E1-E16 development results, any S1/S2 inner score) and fixes the
  node set, module sources and versions, minimum module size, sub-clock grid, readout variants,
  arms, reading rule and number of configs.
- Drop 'published clock CpG modules' and any module built from published clock CpG lists or weights:
  those clocks were fitted with ages of public blood studies that may be benchmark cohorts, and this
  step cannot be fit inside a fold. Keep only age-label-free annotation with pinned files and a
  manifest.json. For Salas / Reinius marker modules, record the check of the reference series
  against the cohort list (GSE110554 is a training study, LOG.md:135) and why it is acceptable
  (LOG.md:547 says a Salas-reference leakage finding was refuted for the covariate use).
- Same inputs: name the node set (S, the 2,000 screened CpGs, or a wider panel). The matched
  ElasticNet and the MLP get exactly the same CpG columns (protocol section 2, line 30). Report
  module coverage and sizes per fold before any score; on the 2,000-CpG panel gene modules are
  near-singletons, and S has 54-877 CpGs.
- Fit inside the fold: screen, imputation, scaling, module membership after the screen, sub-clock
  coefficients and alphas use inner-train rows of each inner rotation only. The combiner (robust
  weights, trim fraction, stacking control, blend weight w) is fitted only on leave-cohort-out
  cross-fitted sub-clock predictions, with screening and scaling redone inside each cross-fit split.
  Do not fit or choose the combiner on the validation rows that chose the sub-clock alphas.
- Per-sample readout only: no statistic of the scored cohort (no cohort centring, no cohort-level
  module weights); every scale comes from cross-fitted inner-train residuals. Add a unit test that
  one sample's prediction does not change when the other rows of its cohort change. A cohort-level
  version is the transductive setting of T5 and needs its own label.
- Fix the arms and the reading rule before any run: real modules; degree-preserving bipartite
  rewiring (same module sizes, same number of modules per CpG, same CpG universe, at least 3 draws,
  drawn again per fold seed and fold); a random-membership arm with the same expected edge count;
  and a declared no-graph arm (singleton modules, or one all-CpG module, which is the matched
  ElasticNet). Read with the section 4 rule.
- Matched budget and non-graph controls: 24 configs as for the other clock types, same inner
  rotations, rule and metric. Add an MLP on the same module ages, keep ElasticNet stacking, and
  compare the blend with H_MLP. Apply the 0.3-year S2 gate to the unblended module readout, because
  a blend that contains the ElasticNet passes trivially. Name the blend partner as the matched
  ElasticNet of the same outer fold.
- Sealed code: a val-only mode that never builds outer-test predictions, a unit test like
  tests/test_sealed_mode.py, every config in a registry committed before F2, the 369 shared samples
  left out of inner fitting and scoring, a new results folder (--out-tag).
- Run the kill diagnostic first, on inner development units only, with the stop rule written before
  any score is read. Report its numbers as development numbers (mean-unit cohort MAE, 15 overlapping
  units already inspected in E1-E16), never as test results.
- Card text: add a 'Known overlap' line (gene/STRING prior GCN, typed RGCN, Graph-EN on gene/STRING,
  cell fractions v1/v2/Salas, E4, E11, E12, the planned heterogeneous and gene-level graphs,
  Direction B) and a 'Protocol fit' line. Agree with the teammate that Direction B and T6 are one
  experiment, not two tuned on the same development units.
- Do not let T6 displace S1-S6: final seeds and control arms are never cut (F1a), F2 is Nov 20 and
  exam week is Nov 16-18.

Errors found in the card:

- Header, shared facts: 'other graphs form labeled secondary families'. F1a names one secondary
  family (signed and age-adjusted co-methylation graphs) and one labeled secondary arm (degree cap
  30); it gives no general rule for other graphs (protocol_p1.md:796-801; push_grid.py:30-33, 101,
  238). A module graph needs a new section-8 entry.
- Header: the cards are called candidates for 'a GNN that beats ElasticNet'. T6 as designed has no
  GNN layer and no trained network (the sub-clocks are native-solver ElasticNets, the readout is a
  trimmed mean or deviation weights), so it is not a GNN in F1a's sense (protocol_p1.md:758-763).
- Omission: T6 has no 'Known overlap' and no 'Protocol fit' line, and 'Known issues' names only
  E11-E12. The files hold closer runs on outer LSO test folds: gene/STRING prior GCN
  (LOG.md:698-707), typed RGCN with same-gene and STRING relations (src/train_gnn.py:34-43;
  ac_graph_gap_2026-11-07/review.md:30), Graph-EN on gene/STRING (LOG.md:404-407, 420-423), cell
  fractions as covariates v1, v2 and Salas (LOG.md:478-482, 650-666), and the planned heterogeneous
  CpG-to-gene and gene-level graphs (docs/PROJECT.md:144-145).
- 'STRING and composition structure did not help in E11-E12': E11 is the composition test and E12
  the STRING test (order swapped), and E11's README says it is 'not a graph-topology result'. In E12
  the real STRING products had a lower mean than MLP-S (3.597588 vs 3.603146, mean-unit cohort MAE,
  15 inner development units; native ElasticNet with the pooled-MAE selector 3.693893) but failed
  the fixed screen (seed 0 worse; rewire0 3.577552). 'Failed the fixed development screen' is the
  accurate wording.
- 'genes' as a module source for 'a small ElasticNet per module': on the 2,000-CpG panels the
  annotated CpGs map to 1,626-2,054 distinct genes (ac_string_products_20261108/README.md:69), so a
  gene module holds about one screened CpG. S has 54-877 CpGs (same file:56), so 30-50 modules over
  S would hold about 1-29 CpGs each. The files do not support sub-clocks at this size.
- 'A linear model has fixed weights and cannot do this' is true for ElasticNet but leaves out the
  planned non-graph control: an MLP (MLP-S, or an MLP on the module ages) has sample-dependent
  effective weights, and MLP-S already scores 3.60 vs 3.69 for the native ElasticNet with the
  pooled-MAE selector (mean-unit cohort MAE, inner development units, not test;
  session_report.md:119-126).
- Direction B is cited next to the mechanism. It is a proposal with no run, and its design differs:
  30-50 curated modules over S with a within-study centring or domain-alignment penalty
  (graph_exploration_and_pivot.md:59-61).
- Not checked: the literature statements (Oh et al. 2023, Sehgal et al. 2025, PathwayAge, XAI-AGE,
  Tong et al. 2024, PC clocks). No file in the allowed folders covers them, so I neither confirm nor
  dispute them.

Sources named by the reviewer:

- notes/idea_cards.md:1-18, 188-212
- AGENTS.md:73-82 (Leakage), 84-159 (Test blindness), 161-180 (Reading LSO results), 185-186, 209,
  220-223, 332-338
- reports/plan/protocol_p1.md:13-18, 27-30, 62-98, 134-139, 747-848 (F1a), 849-866 (08:02 entry);
  the file ends at line 917 with no F1b entry
- reports/plan/plan_gnn_push.md:60-70, 137-185, 190-200, 225-233
- src/push_grid.py:8-35, 86-108, 174-238, 420-427
- LOG.md:135, 278-279, 302-311, 400-431, 454-482, 497-498, 547-549, 650-666, 667-697, 698-707
- src/train_gnn.py:34-43 (prior and typed graph definitions)
- src/gnn_models.py:61-68, 98-113
- docs/PROJECT.md:115-119, 140-146, 222
- reports/plan/plan_real_question.md:51
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md:19-45, 49-57
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md:47-70 (E2), 76-94 (E3),
  98-111 (E4), 115-134 (E5)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md:5-15
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md:30, 59, 103, 125
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md:16-29, 40-41, 59-61 (its E10-E12
  table values differ from the experiment READMEs; I quote the READMEs)
- ac/enet-support:reports/analysis/ac_composition_interaction_20261108/README.md:1-5, 17-31, 49-55,
  61-65 (E11)
- ac/enet-support:reports/analysis/ac_string_products_20261108/README.md:1-5, 11-24, 39, 41-56, 69
  (E12)
- ac/enet-support:reports/analysis/ac_complementary_graph_20261108/README.md:53, 73-77 (E10)
- ac/enet-support:reports/analysis/ac_cell_study_context_20261108/README.md:5-13, 15-32, 40, 77
- Not opened: anything under a results folder, any closed file, the Drive archive, the log/ session
  files after 2026-10-20 (names unknown), the S0 spec. No code was run.

## T6 (W8) Module graph with sub-clocks and a robust readout: mechanism review

Verdict: fail (confidence medium). Chance to beat ElasticNet: very_low.
Chance that the graph is shown to matter: very_low.

Summary. T6 fails the mechanism test. Its sub-clocks and any linear stack are inside ElasticNet's
  class; only the per-sample robust readout is not. That readout gains only if study offsets hit a
  minority of modules by more than about 1.3-2 single-sample SDs of a sub-clock. The files point to
  dense, low-rank offsets instead, which fixed linear weights already handle and a median cannot
  reject. Expected gain for the blend is about 0 (-0.05 to +0.1 years cohort-mean MAE), below the
  roughly 0.2-0.5 years needed at df 9. Random modules should do as well, so no graph effect; the
  design has no GNN layer. A minutes-long CPU check of module offsets on inner units can confirm.

Strongest objection. The only part of T6 outside the linear class is the per-sample robust readout
  over module sub-clocks, and it helps only under a specific offset structure that nobody has
  measured: fewer than half of the modules shifted, each by more than about 1.3 SDs (break-even) to
  2 SDs (about 27% less bias) of a single sample's module-specific sub-clock error, which I estimate
  at 3-7 years. Below that size the median's bias equals the mean's and its noise SD is 25% higher.
  What the files do measure is the opposite structure: about 8 effective dimensions among the
  roughly 450 CpGs of S, 16 principal components carrying 75-78% of the variance, a study share of
  variance of 0.35-0.42 for the median screened CpG, and co-moving study means even for random CpG
  pairs. For dense, low-rank offsets fixed weights are the right tool, and there is no clean
  majority of modules for a robust rule to find. Any gain that remained would come equally from
  random modules (a random-subspace ensemble), so the controls would not show a graph effect. The
  design also has no trained graph layer and is outside the F1a family for R*.

Mechanism real: weak.

What a linear model can already do. Claimed mechanism as one falsifiable sentence: in held-out
  cohorts a study offset shifts the sub-clock ages of only a minority of annotation modules, so a
  per-sample median, trimmed mean or consensus-weighted mean of K module sub-clocks has lower
  cohort-mean MAE than any fixed-weight combination of the same sub-clocks and than the matched
  ElasticNet, and the advantage disappears with size-matched random modules. What a linear model
  already covers: every sub-clock is linear, and any linear stack of them (equal weights, precision
  weights, non-negative or ElasticNet stacking) is one linear model on the union of module CpGs, so
  it differs from the joint ElasticNet only by regularization. Averaging probe noise over many CpGs
  is also linear and is inside the matched ElasticNet's grid (l1_ratio 0.1 to 0.99, k up to 10,000).
  For a dense, low-rank offset, fixed weights that are insensitive to the offset directions are the
  right tool, and the ElasticNet support already leans that way (study share of variance, median
  0.35 in S vs 0.42 in the other screened CpGs, fitting rows of the inner units). Annotation is side
  information that ElasticNet can take as a feature restriction or as penalty factors; marker CpGs
  from outside the age screen are extra inputs, and ElasticNet on the same union gains equally.
  Outside the linear class: only the input-dependent weights of the robust readout. That function is
  piecewise linear, so a same-input MLP can represent it; relative to the MLP it is a prior, not a
  new class. Nothing in the design is a trained graph layer: the 'graph' is a fixed partition.

Expected gain. Blend with the matched ElasticNet: about 0, plausible range -0.05 to +0.10 years
  cohort-mean MAE. The robust readout alone is likely 0.2 to 1.0 years worse than the matched
  ElasticNet. These are estimates, not measurements. Reasoning: (a) Ceiling for a same-input
  nonlinear readout: MLP on S vs ElasticNet on the 15 inner development units, mean-unit cohort MAE,
  3.60 vs 3.69 (pooled-MAE selector) or 3.73 vs 3.76 (cohort selector); against the ElasticNet's
  original selector the 0.16-year gap is +0.44 / +0.01 / +0.02 by fold seed. (b) Robust vs mean: no
  bias advantage until a module offset exceeds about 1.3 sigma, and a certain 25% noise-SD cost on
  module-specific error. (c) Blend arithmetic (idealized, optimal weight): a blend helps only if the
  error correlation rho is below SD(ElasticNet error) / SD(partner error); with a partner 15% worse,
  rho 0.8 gives about 0.03 years and rho 0.7 about 0.10 years on 3.945 (P1 outer test, same-run
  2,000-CpG ElasticNet, cohort-mean MAE). Two linear-type models on the same CpGs are likely above
  0.8; AltumAge's network and ElasticNet, two different model classes, imply about 0.7 from their
  median absolute errors. (d) Needed for 'beats': Holm p < 0.05 over 4 pairs at df 9 means |t| of
  about 3.1 for the first pair; with an SE of d of 0.05-0.18 years (my estimate from the fold-seed
  SD of 0.25 of a paired gap on inner units) the gain must be roughly 0.2-0.5 years, plus a lower
  pooled MAE. The S2 gate (within 0.3 years of the matched ElasticNet on inner cohort-mean MAE)
  would probably stop the stand-alone readout, and a blend passes it trivially at weight 0.

Kill diagnostic. Two steps on the 15 inner development units, never on test folds, CPU only, native
  solvers. Step 1 (minutes, no new clocks): split the fitted ElasticNet's prediction into module
  contributions, remove each module's age trend estimated on fitting rows, and average the remainder
  per scoring cohort. This gives a cohort x module offset matrix whose row sums are the ElasticNet's
  cohort bias. Stop if the offsets are dense: the top 20% of modules carry less than about half of
  the absolute offset mass, or the real partition concentrates the mass no more than 20 size-matched
  random partitions do. Step 2 (1-2 hours): fit the K sub-clocks, calibrate them, and compare median
  and trimmed mean with the precision-weighted mean, a linear stack and the full ElasticNet, for
  real and for random modules; also compute the error correlation with the ElasticNet and the SD
  ratio. Stop if the robust readout is not better than the linear stack in all three fold-seed
  means, if the real partition lies inside the random range, or if rho >= SD(ElasticNet error) /
  SD(partner error). My verdict would change to pass_with_conditions only if step 1 shows sparse
  offsets and the robust readout with real modules beats the matched ElasticNet by at least 0.2
  years cohort-mean MAE in all three fold-seed means and beats at least 19 of 20 random partitions.

Evidence for:

- Function class: a median, trimmed mean or consensus-weighted mean of K linear sub-clocks has
  per-sample weights, which no single linear model has.
- Robust aggregation has guarantees when corruption is sparse and the inputs are precise: a
  breakdown point of 0.5 for robust GNN aggregation against adversarial edges (Geisler et al. 2020,
  checked at search level) and consistency of the weighted median when at least 50% of the weight
  comes from valid inputs (Bowden et al. 2016).
- Module-then-combine designs reach usable chronological-age accuracy in the papers I opened:
  PathwayAge 2.113-6.837 years on its independent blood cohorts (regression second stage); Ageome
  pathway clocks with mean errors of 3.70 / 4.53 / 5.12 years (Hallmark / KEGG / Reactome, human
  test set) and an inverse-RMSE-weighted average; XAI-AGE 2.83 vs 3.0 years for its elastic net.
  None reports a same-data ElasticNet together with a random-module control, and none uses a robust
  readout.
- Offsets of the targeted kind exist at the scale of years for published clocks: McEwen et al. 2018
  report a median absolute difference of 1.44-3.10 years between 450K and EPIC age estimates across
  preprocessing methods (search-level check).
- A small nonlinear gain exists on the same inputs: MLP on S 3.60 vs native full-panel ElasticNet
  3.69 (pooled-MAE selector), or 3.73 vs 3.76 (cohort selector); mean-unit cohort MAE on the 15
  inner development units, not test results.
- The pipeline is deterministic (native solvers) and runs on CPU, so it has none of the refit noise
  of the neural arms (two identical GCN fits differ by 0.16 +- 0.32 years in pooled MAE, protocol
  section 3).

Evidence against:

- Robust-statistics arithmetic (mine): with 20% of 30 modules shifted by B and module-specific noise
  SD sigma per sample, the median breaks even with the equal-weight mean near B = 1.3 sigma and has
  about 27% less bias at B = 2 sigma; for small B its bias equals the mean's. Its efficiency under
  normal noise is 2/pi, a 25% larger noise SD. This is a comparison with an equal-weight mean of the
  same sub-clocks, which is itself weaker than the joint ElasticNet.
- A single sample's module vote is imprecise: sub-clock errors are several years (Ageome mean
  3.70-5.12 years in-distribution; Levine 2022 module scores correlate 0.016-0.76 with age according
  to the research note, which I could not re-check). A cohort offset is constant over the cohort,
  but a per-sample rule cannot pool the cohort to find it; pooling is the transductive setting of
  T5.
- The measured structure is dense and low rank (fitting rows of inner units): participation ratio
  0.018 of |S|, about 8 effective dimensions (fold seed 0, 5 units); 16 principal components capture
  74.5% (inside S) and 78% (outside S) of the variance (E4, 15 units); study share of variance
  median 0.35 in S and 0.42 in the other screened CpGs; study-membership share 0.543 for CpGs and
  0.691 for P1 neighbour means; study co-movement 0.547 for random CpG pairs vs 0.911 on P1 edges. I
  did not open the scripts that define these scores.
- Indirect signs that the ElasticNet's remaining error has a global component: per-sample quantile
  normalization moved the ElasticNet's pooled LSO MAE from 3.419 to 3.106 (outer test, 3 seeds,
  exploratory, chosen after seeing test folds, not confirmed on the healthy-control benchmark);
  functional normalization uses 2 control-probe components by default (Fortin et al. 2014, search
  level); the PC-clock paper states that PC clocks remain vulnerable to batch effects that influence
  many CpGs systematically.
- Shrinkage: each weak sub-clock is pulled to the training mean age, so the consensus of many weak
  modules sits near the mean age and a consensus rule flags the strong modules at the age extremes.
  After inverse calibration and precision weighting the estimator is close to the linear stack,
  which is inside the linear class.
- The sub-clock route gives up the joint fit that the files identify as ElasticNet's edge: at equal
  input count the MLP scores 3.73 on S, 4.04 on the top-|r| CpGs and 4.40 on random screened CpGs
  (cohort selector, mean-unit cohort MAE, 15 inner units); subtracting real-neighbour means takes
  the ElasticNet on S from 3.77 to 5.69 (cohort-mean MAE, same units), so the component shared
  inside a co-methylated group carries the age signal.
- Module identity is unlikely to matter: in E8-E12 matched rewired partners did as well as or better
  than real ones (E12 STRING 3.598 vs rewire 3.578, with the MLP on S at 3.603; E11 composition
  products 3.606 vs scrambled controls 3.593 and 3.597; mean-unit cohort MAE, inner units). In GNN
  pooling, random cluster assignments matched learned ones (Mesquita et al. 2020, search level).
  Annotation modules are internally redundant, so size-matched random modules give stronger and more
  equal voters.
- No source opened here or in the research notes uses a robust readout over sub-clocks for
  chronological age or shows a module design beating a same-data ElasticNet across studies. Oh et
  al. 2023 keep the organ models separate; Systems Age combines system scores linearly with
  mortality as the target.
- Selection noise on the inner units: ElasticNet-vs-MLP validation wins reversed on scoring cohorts
  in 7 of 8 units (E2 transfer), and the ElasticNet-minus-MLP gap is +0.44 / +0.01 / +0.02 years by
  fold seed, so an effect of 0.05-0.1 years from module source, K, trimming fraction or blend weight
  cannot be selected reliably.

Required changes:

- Run the kill diagnostic first (inner development units only, CPU), with its stop rules written
  down before any score is read. Train nothing else until it passes.
- Fix the node set and the modules before any score. |S| runs from 54 to 877 over the 15 inner
  units, so modules must be built on the 2,000 screened CpGs or a fixed annotation universe, with K
  and module sizes stated. Drop the optional 'system' level: the research note says it cannot be
  built from this data (no clinical biomarkers, no tissue-enriched counterpart among blood CpGs).
- Add an inverse calibration per sub-clock and precision weights before any consensus rule. Without
  them the weak sub-clocks pull the consensus to the training mean age, and the strong modules are
  the ones flagged as outliers in young and old cohorts.
- Add controls: at least 20 size-matched random partitions (a null distribution, not one draw) and
  one correlation-matched partition (co-methylation clusters); plain mean and precision-weighted
  mean readouts; a non-negative linear stack; an MLP on the K sub-clock outputs; a bagged or
  random-subspace ElasticNet blended with the full ElasticNet in the same way; the matched
  ElasticNet on the union of all CpGs the modules use; singleton modules and one all-CpG module as
  the two 'no edges' arms; a synthetic sparse offset and a synthetic dense offset injected into
  inner scoring cohorts as positive and negative controls.
- Compare any blend with H_MLP built the same way, and give the ElasticNet the same calibration
  step.
- State the protocol status: T6 is not a GCN / GIN / GraphSAGE recipe and does not use the P1 graph,
  so under F1a it cannot be R* or H*. It could only be a labeled secondary, non-GNN family, and only
  with Leonardo's decision recorded in protocol section 8.
- If only a cohort-level consensus looks useful (pooling a test cohort's unlabeled samples to find
  shifted modules), treat it as the transductive question of T5 with its own protocol decision, not
  as T6.

Errors found in the card:

- T6, 'Organ-specific and system-specific clocks (Oh et al. 2023; Sehgal et al. 2025) use the same
  sub-clock-then-combine structure'. Oh et al. 2023 keep the 11 organ models separate and report no
  combined age estimate (checked in the PMC full text; lit_organ_system_clocks.md lines 41-43 says
  the same). Sehgal et al. 2025 do combine 11 system scores, but with PCA and a Cox elastic net on
  mortality; each system score is a function of all 125,175 CpGs through principal components, and
  the paper reports no chronological-age error in years. Neither uses a robust readout, and neither
  is evidence about chronological-age accuracy.
- T6, 'A linear model has fixed weights and cannot do this'. Correct for per-sample reweighting, but
  incomplete: for the offset structure the files measure (dense, low rank), fixed weights can be
  insensitive to the offset directions, and the ElasticNet support already leans to study-stable
  CpGs (study share of variance, median 0.35 in S vs 0.42 in the other screened CpGs, lower in 15 of
  15 inner units, fitting rows).
- T6 gives no node set. The cards describe S as 'about 460' CpGs; over the 15 inner units |S| runs
  from 54 to 877 (e2_transfer/README.md, column n_S; mean 451), so 30-50 modules on S would hold 1-2
  CpGs each in the smallest unit.
- T6 has no 'Protocol fit' line. Under F1a it is not a GCN / GIN / GraphSAGE recipe and its graph is
  not the P1 graph, so it can only be a labeled secondary family.
- T6, PathwayAge 'on 15 unseen blood cohorts': the range 2.113-6.837 years and '15 independent
  cohorts' are in the paper, but the Methods text I fetched describes the verification set as 14
  studies, so the count is not consistent in what I could read. T6, XAI-AGE 'on a mixed split': the
  paper says 75% / 25% and does not say whether cohorts were split, so 'mixed' is an inference.
- Outside T6 (card T3 and plan section 1): AltumAge's 3.194 / 3.204 / 2.934 are median absolute
  errors. The paper defines MAE as median absolute error (142 held-out data sets), so the label
  'pooled MAE' puts them on a different scale from the project's mean absolute error.
- Not errors (checked and found as stated in T6): the PC-clock statement, Tong et al. 2024 (about
  39% with the naive / memory split, 11 cohorts), XAI-AGE 2.83 vs 3.0 years with the dense network
  doing better, PathwayAge without a same-data ElasticNet or a random-pathway control for accuracy,
  and E11-E12. Not re-checked: the Levine 2022 correlation range (the preprint site returned HTTP
  429).

Sources named by the reviewer:

- notes/idea_cards.md
- notes/lit_organ_system_clocks.md
- notes/lit_cell_type_clocks.md
- notes/lecture_02.md
- notes/lecture_05.md
- AGENTS.md
- reports/plan/protocol_p1.md (sections 1-7 and the F1a entries, lines 747-866)
- reports/plan/plan_gnn_push.md
- src/push_grid.py (lines 1-240)
- ac/enet-support:reports/analysis/ac_graph_failure_synthesis_20261108/README.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/session_report.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/prior_optimizer_inventory.md
- ac/enet-support:reports/analysis/ac_graph_gap_2026-11-07/review.md
- ac/enet-support:reports/milestone/graph_exploration_and_pivot.md
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/cohort_diagnostics/README.md (fold-seed
  gaps)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e2_transfer/README.md (validation
  transfer; n_S per unit)
- ac/enet-support:reports/analysis/ac_codex_argon_20261108/e4_analysis/README.md (variance captured
  by 16 components)
- ac/enet-support:reports/analysis/ac_composition_interaction_20261108/README.md (E11)
- ac/enet-support:log/2026-11-05_ac_cpg_robustness.md (study share; participation ratio)
- ac/enet-support:log/2026-11-05_ac_residual_graph.md (study co-movement)
- ac/enet-support:log/2026-11-07_ac_neighbor_resid.md (neighbour-mean subtraction)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC10700136/ (Oh et al. 2023; full text fetched)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC13222069/ (Sehgal et al. 2025; full text fetched)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9586209/ (Higgins-Chen et al. 2022; full text fetched)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12272452/ (PathwayAge; full text fetched)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC10789766/ (XAI-AGE; full text fetched)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11723652/ (Tong et al. 2024; full text fetched)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11429788 (Ageome; full text fetched; not cited in the
  card)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9158789/ (AltumAge; MAE defined as median absolute error)
- https://arxiv.org/abs/2010.11418 (Mesquita et al. 2020, random cluster assignments in GNN pooling;
  search level)
- https://arxiv.org/abs/2010.15651 (Geisler et al. 2020, robust aggregation in GNNs; search level)
- https://pubmed.ncbi.nlm.nih.gov/27061298/ (Bowden et al. 2016, weighted median estimator; search
  level)
- https://pmc.ncbi.nlm.nih.gov/articles/4283580/ (Fortin et al. 2014, functional normalization;
  search level)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6192219 (McEwen et al. 2018, platform and preprocessing
  offsets; search level)
- https://arxiv.org/pdf/1908.00462 (efficiency of the median, 2/pi; search level)
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12762258/ (EnsembleAge abstract; search level, no
  head-to-head margin found)
- https://www.biorxiv.org/content/10.1101/2022.02.13.480245v2 (Levine et al. 2022; HTTP 429, not
  re-checked; 12 modules and 5,717 CpGs confirmed at search level only)
- Note: I wrote no file. WebFetch cached one public PDF copy of the Levine 2022 preprint in the
  session's own tool-results folder; it was unreadable and I did not use it.

