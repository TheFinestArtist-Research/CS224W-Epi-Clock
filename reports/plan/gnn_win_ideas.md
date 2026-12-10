# Ideas for a GNN that beats ElasticNet: candidates and their review

Status:
- This is a list of candidates with the outcome of an adversarial review. It is not an approved
  plan and not a protocol change.
- It was written on 2026-11-10 in a reading-only session: lectures, papers and existing reports.
  No experiment, training, GPU job or data download was run. No new test result was seen.
- Update of 2026-11-14: Leonardo asked for the checks of section 8. C1-C4 were run on the 15
  inner development units. No test fold was scored. The outcomes are at the end of sections 1
  and 8, with a note under each idea in sections 5 and 6. Everything else in this file is the
  text of 2026-11-10. Log: `log/2026-11-14_lk_gnn_win_checks.md`.
- Every item needs Leonardo's OK before it enters the push grid or the protocol.
- The binding rules stay in `reports/plan/protocol_p1.md` section 8 (entry F1a) and in
  `reports/plan/plan_gnn_push.md`. Where this file and those differ, they win.

How this list was made:
- Agents worked in four workflows; the main agent read the repo and wrote this file.
  1. Eight readers, one per CS224W lecture PDF (lectures 1-8), listed techniques with slide pages.
  2. Five literature researchers checked papers on organ and cell-type clocks, study shift,
     deep versus linear clocks, and offset-invariant graph operators. They opened each source.
  3. Fourteen reviewers tried to refute the seven strongest candidates. For each candidate, one
     reviewer checked repeats, leakage and protocol fit against the repo and Anna's reports, and
     one checked the mechanism against theory and papers. Each was told to refute by default.
- Supporting notes: `reports/analysis/lk_gnn_win_ideas_20261110/` (literature notes, lecture
  techniques, the reviewed idea cards and the reviews).
- Development numbers come from Anna's branch `origin/ac/enet-support` (commit 70dc496). They use
  15 inner units and are not test results.
- Test numbers are quoted only from `LOG.md`, `log/` and existing analysis reports.

## 1. Short answer

- We listed 13 candidates (section 4). The 7 strongest were reviewed (section 7).
- **Two candidates passed both reviews, each with conditions. Neither uses the graph.**
  - W3, the GNN-ElasticNet blend. It is already co-primary in the plan (H*). New is a check with
    no training that says in advance whether a blend can pay.
  - W2, the cohort-rotation ensemble. It reduces fit noise. The reviewers call it optional
    hygiene, not a route to "beats".
- **Five candidates failed the mechanism review:** W1 (ElasticNet-anchored GNN with a shared
  head), W4 (reference-anchor offset graph), W6 (cohort-level adaptation), W7 (study-robust
  objective) and W8 (module sub-clocks). The reasons repeat:
  - the gain would go to ElasticNet as well (W4, W6, W7 are preprocessing, inputs or a loss);
  - the part that only a network can do is small (W1, W4, W8);
  - a similar test already ran without a gain (W1, W4).
- **No candidate has a credible mechanism by which the graph itself makes a GNN beat a matched
  ElasticNet.** The reviewers' estimates of a GNN-specific gain are 0.00-0.10 years of cohort-mean
  MAE. Their projections of what the plan's "beats" rule can detect at df 9 are about 0.15-0.25
  years for a blend and 0.4-0.9 years for a free GNN.
- What this means for the push: keep the approved plan as it is. The most likely final result is
  a matched-budget comparison "within this search space and budget", with graph controls, and
  possibly a small blend gain if a neural partner first reaches parity with ElasticNet.
- Recommended order of work (details in sections 5 and 8):
  1. C1, the blend check on saved inner development predictions (no training, CPU minutes).
  2. The approved push, unchanged for the primary analysis (F1b is still open).
  3. A decision on W2 as a labeled secondary readout, after its development check C2.
  4. Optional: the gated checks C3 and C4. They cannot make a failed idea a recommendation by
     themselves, but they are good material for "why the graph does not help".
- The review also found errors in our own notes (section 7). One touches the approved plan: the
  AltumAge numbers there are median absolute errors, not pooled mean absolute errors.

Update of 2026-11-14: what the checks C1-C4 showed
- All numbers in this update: mean-unit cohort MAE in years on the 15 inner development units.
  They are not test results. "ElasticNet" is the in-run 2,000-CpG ElasticNet with alpha chosen
  by validation MSE (3.759 for a single fit). Tables and rules are in section 8 and in the log.
- "Stop" means "not shown" on 15 noisy units. It does not prove that an idea cannot work.
- C1 (W3, blend): stop. No blend passes the fixed rule. Where a network is below ElasticNet,
  the blend is level with the network alone.
- C2 (W2, rotation ensemble): not stopped, for the models on S that were checked. The rotation
  ensemble lowers the error of every model: ElasticNet from 3.727 (mean of its three single
  rotations; rotation 0 alone 3.759) to 3.547, the networks on S by more.
- C3 (W1, anchored head): stop. None of three cheap stand-ins for the anchored head lowers the
  ElasticNet error. The full head was not built.
- C4 (W4, reference CpGs): stop. No linear correction from reference CpGs helps ElasticNet
  (best arm 3.762 against 3.759).
- With rotation ensembles on both sides, the MLP on S (3.305), the no-edge GCN on S (3.379) and
  the GCN on S (3.398) are below ElasticNet (3.547). This comparison was not a fixed rule. It
  is the only comparison so far with the same procedure on both sides in which a GCN is below
  ElasticNet in all three fold-seed groups.
- That margin is weak for the GCN. A network has 9 fits in its rotation ensemble and
  ElasticNet 3. With one seed per rotation the GCN on S is 0.057 years below ElasticNet and not
  in every fold-seed group; the MLP on S stays 0.174 below.
- A post-hoc control gave ElasticNet two more alpha rules and one fit on all five cohort
  groups. Its best form is still a rotation ensemble (3.532). The margins above shrink by about
  0.015 years and keep their signs.
- A single MLP on S with a new seed is level with a single ElasticNet (3.750 against 3.759). The
  seed of the earlier development work is the best of nine for the MLP on S and the GCN on S.
- The bold sentence above still holds. The GCN with the real graph is level with the GCN
  without edges and behind the MLP on the same CpGs. The checks show no graph effect.
- What changes for the push: nothing by itself. W2 as a labeled secondary readout is now a
  real option (section 9, item 3), but it is untested for the models of the grid, which have a
  fixed number of CpGs. The other three ideas stay closed.

## 2. Where we start

Test results (ComputAgeBench, 44 cohorts, 5-fold leave-study-out (LSO), P1, 10 seeds;
`LOG.md` lines 1144-1150). "ElasticNet" here is the same-run 2,000-CpG ElasticNet.

| Model | Cohort-mean MAE | Pooled MAE |
|---|---|---|
| ElasticNet (same-run, 2,000 CpGs) | 3.945 | 3.353 |
| Graph-EN (Laplacian ElasticNet) | 3.942 | 3.351 |
| MLP | 4.577 | 4.158 |
| GCN, real graph | 4.942 | 4.416 |
| GCN, no edges | 4.913 | 4.576 |

- PNA, GAT, GIN, GraphSAGE and typed RGCN: pooled MAE 4.57-4.91 with 3 seeds, next to their
  same-run ElasticNet at 3.419 (Anna's review of P2 and P7).
- The real graph was not shown to be better than the rewired graph in any family.

Development results (15 inner units of the ComputAgeBench training cohorts; mean-unit cohort MAE;
not test results; Anna's session report of 2026-11-08):

| Model | Pooled-MAE selector | Cohort-MAE selector |
|---|---|---|
| Native ElasticNet, 2,000 screened CpGs | 3.694 | 3.763 |
| MLP on ElasticNet's support S | 3.603 | 3.728 |
| GCN on S, no edges | 4.175 | 4.165 |
| GCN on S, real graph (two repeats) | 3.887 and 3.897 | 3.847 and 4.262 |
| Linear model trained with AdamW, 2,000 CpGs | 4.615 | 4.961 |
| Linear model trained with Adam and the ElasticNet penalty | 3.945 | 4.018 |

- S has 54 to 877 CpGs across the 15 units (mean 452).
- The MLP on S is 0.09 years below that ElasticNet with one selector and 0.035 with the other.
  The 15 units overlap and were inspected many times, so this is a hint, not a result.
- Where the errors sit (Anna's E13 report, same units, descriptive): for the ElasticNet with the
  pooled-MAE selector, 3.013 of the 3.694 years remain after each scoring cohort's mean residual
  is removed, and 0.681 come from the cohort means. For the MLP on S: 3.168 and 0.435. So the
  MLP on S is not more accurate inside a cohort; its cohort means are less off.

## 3. What limits the GNN, and what each limit asks for

1. **The neural fit is weaker than the native ElasticNet fit, before any edge is used.**
   - A linear model trained with Adam does not reach ElasticNet's objective in any of 15 units (E5).
   - A GCN on S without edges scores 4.165, the MLP on S 3.728 (cohort selector, development).
     The files do not isolate the cause: the no-edge GCN is additive across CpGs, while the MLP
     has all interactions, and the two differ in optimization too.
   - Ask: start exactly at ElasticNet and learn only a small correction.
   - Already tried in the pilot (pooled MAE, LSO test folds, 3 seeds, same-run 2,000-CpG
     ElasticNet 3.42): ElasticNet + MLP correction 3.50, ElasticNet + GCN correction 3.84.
2. **Co-methylation neighbours mostly share what varies between studies.**
   - On fitting rows the between-study share of variance is 0.54 for the screened CpGs and 0.69
     for their neighbour means (five units; Anna's review, section 3). Anna's summary gives
     65-73% for neighbour means. This share also holds true differences in age between studies.
   - Subtracting the neighbour mean removes age signal: the MLP on S went from 3.71 to 5.66
     (cohort-mean, development). Subtracting the mean of rewired neighbours, which can cancel
     only a global offset, gave no gain either: 3.71 to 3.80.
   - Ask: estimate the offset from CpGs that carry no age signal, and subtract only that.
3. **Given S, the neighbours add little.**
   - Residual age correlation given the anchor and the cohort: 0.046 on real edges, 0.095 on
     random pairs. ElasticNet already keeps one CpG of each correlated group.
   - Ask: new information must come from outside the age screen, or from another kind of edge.
4. **Validation choices transfer poorly.**
   - P1 chooses the epoch on one cohort group (1-10 cohorts).
   - Validation gains often reverse on the scoring cohorts, for networks and for ElasticNet (E2).
     Two GCN fits with the same seed differ by 0.16 +- 0.32 years in pooled MAE under LSO, and by
     up to 3.2 years in one fold.
   - Ask: average models that were stopped on different cohorts; fix rules before looking.

The review in section 7 tested whether each "ask" leads to a real advantage over ElasticNet.
Mostly it does not: the asks of limits 2 and 4 help ElasticNet as much as the networks.

What the papers add (list in section 12):
- Preprocessing and platform move a linear clock by a systematic offset per data set: 0.68-5.55
  years median absolute difference between four preprocessing methods, while the within-data-set
  residual moves by only 0.52-1.23 years (McEwen et al. 2018).
- Which probes are batch-prone differs between data sets: 53.8% of probes in at least one of five
  data sets, 1.1% in all five (Ross et al. 2022). A per-sample operator can remove only the part
  of an offset that many probes share.
- Methods that learn invariance across domains rarely beat plain training: WILDS PovertyMap
  (regression, held-out countries), GOOD-ZINC (graph regression), DomainBed, Wild-Tab.
- With held-out data sets a deep clock and ElasticNet tie: AltumAge reports a median absolute
  error of 3.194 for the network and 3.204 for its ElasticNet, and 2.934 for their average.
- The best entry of the Biomarkers of Aging Challenge (500 unseen blood samples, mean absolute
  error 2.45 years) is an unweighted mean of small networks with a linear skip, each trained
  with one data set removed. That paper has no ElasticNet fitted on the same data.
- No paper we found tests a graph clock with held-out studies, an ElasticNet fitted on the same
  data and a rewired graph. Our controls are new evidence whatever the result.
- In blood, the naive-to-memory lymphocyte shift is useful age signal (about 39% of R2 in Tong et
  al. 2024). Models that remove composition lose chronological-age accuracy.

## 4. The candidates

Thirteen candidates. "Limit" points to section 3. "Review" is the outcome of section 7.
"Beats" is the chance that the clock beats the matched ElasticNet under the plan's rule (Holm
p < 0.05, d > 0, lower pooled MAE). "Graph" is the chance that the real graph beats its rewired,
no-edge and same-input MLP controls. For reviewed candidates both are the reviewers' ratings;
for the others they are our judgment. None is a measurement.

Table 4a. The candidates and their review.

| ID | Candidate | Limit | Review | Beats | Graph |
|---|---|---|---|---|---|
| W1 | S-anchored compact GNN (ElasticNet start, shared head) | 1 | failed | very low | very low |
| W2 | Cohort-rotation ensemble for every clock type | 4 | passed, conditions | very low | none |
| W3 | Blend check; a partner chosen for the blend | 1, 4 | passed, conditions | low | very low |
| W4 | Reference-anchor offset graph ("RefNorm") | 2, 3 | failed | very low | very low |
| W5 | Offset-invariant pair and dispersion messages | 2 | not reviewed | low | low |
| W6 | Cohort-level adaptation (study node, reliability) | 2 | failed | very low | very low |
| W7 | Cohort-bias penalty; anchor-regression ElasticNet | 2, 4 | failed | very low | none |
| W8 | Module sub-clocks with a robust readout | 2 | failed | very low | very low |
| W9 | 12-cell-type bipartite graph (naive / memory split) | 3 | not reviewed | low | low |
| W10 | Descriptor or positional codes, no identity tables | 1 | not reviewed | low | low |
| W11 | Graph-biased attention on S | 1, 3 | not reviewed | low | low |
| W12 | Annotation and genomic-position edges | 3 | not reviewed | low | low |
| W13 | Missing-probe reconstruction (Anna's direction A) | other | not reviewed | - | - |

- "Failed" means the mechanism review failed it. Every reviewed candidate passed the repeat,
  leakage and protocol review with conditions: none is a pure repeat or has an unfixable leak.
- W13 asks another question (does a graph help when probes are missing?). E16 found that real
  neighbourhoods beat rewired ones for reconstruction and lose to ElasticNet imputation.

Table 4b. Status under F1a, data, and cost. GPU-hours are rough estimates for the RTX 5070 Ti;
nothing was timed in this session. "Work" is coding and checking time for one person.

| ID | Status under F1a | Extra data; in `Data` now? | GPU-h | Work |
|---|---|---|---|---|
| W1 | secondary family only; needs a section-8 entry | none | 5-10 | 3 days |
| W2 | needs a section-8 entry; safer as secondary readout | none | 3x nested S5 | 2 days |
| W3 | H* stays as planned; new parts are secondary | none | 0-15 | 1-2 days |
| W4 | secondary only; own entry; test-informed | probe design type: no | 5-15 | 4-5 days |
| W5 | as W4 | as W4 | 5 | 2 days |
| W6 | not allowed as written (leakage rule) | none | under 5 | 2-3 days |
| W7 | changes the ElasticNet bar; needs an entry | none | 5-10 | 2 days |
| W8 | not a GNN; exploratory only | gene map: yes; other lists: no | under 5 | 3 days |
| W9 | secondary or exploratory | 12-cell reference: no | 5 | 3 days |
| W10 | partly planned (Laplacian codes, first in cut order) | none | 5 | 1-2 days |
| W11 | new model class; needs an entry | none | 10-20 | 3-4 days |
| W12 | secondary family; needs an entry | coordinates, islands: yes | 5-10 | 2 days |
| W13 | other question | none | - | Anna's code |

- F1b can fix only grid ranges, after a smoke test of time and memory. A new model class, a new
  graph family or a new ensemble rule needs Leonardo's dated entry in protocol section 8.
- The secondary family that F1a names holds only the signed and the age-adjusted graph.
- Data check done in this session: `Data/external/infinium/` holds the Zhou gene manifests for
  450K and EPIC with CpG coordinates, genes, distance to TSS and CpG-island context. They have no
  probe design type (Infinium I or II) and no colour channel.
- Basis of the GPU estimates: S2 was estimated at about 44 GPU-hours for 24 configs in one lane
  (Leonardo's notes after the S0 smoke run). Models on S are far smaller: Anna's E3 fitted 585
  small models in 38 minutes on her GPU.

Can a candidate enter the push grid before F2 (Nov 20)?
- As a primary grid row: none. See the two notes above.
- W3: yes for the part that matters. The check C1 and the planned H* and H_MLP need no grid
  change. A partner chosen for the blend can run only as a labeled secondary clock.
- W2: only with a section-8 entry before any S1 or S2 result. Without it: no.
- W1 and W4: only as labeled secondary families, in the slot for secondary variants (S3, about 10
  GPU-hours), after their checks C3 and C4, and first in the cut order.
- W5 to W13: no.

Table 4d. Main leakage risk and its safeguard.

| ID | Main leakage risk | Safeguard |
|---|---|---|
| W1 | S, coefficients, descriptors, graph depend on ages | refit per fold, rotation and part |
| W2 | the ensemble has no honest inner score | select on single rotations; refit at S5 |
| W3 | weight chosen on rows that also chose alpha and epoch | same rule for H_MLP, linear partner |
| W4 | reference choice and stage 1 use ages | per fold; cross-fit stage 1 by cohort |
| W5 | as W4 | as W4 |
| W6 | uses unlabeled features of the test cohort | declared side analysis only |
| W7 | a penalty on training residuals is empty | cross-fitted predictions |
| W8 | sub-clock outputs seen in training | out-of-study sub-clock outputs |
| W9 | reference studies may be among our cohorts | check the GEO series first |
| W10 | none new | codes from the fold's own graph |
| W11 | none new | - |
| W12 | none: annotation uses no sample data | - |
| W13 | hidden values entering imputation | masks fixed before outcomes |

- W3 also needs care in the check itself: the pilot and P1 prediction files hold outer-test
  predictions. Only inner development predictions may be used.
- W4 and W6 are informed by test results that F1a lists as seen (the quantile-normalization
  runs, per-study test errors). No safeguard removes that; it can only be labeled.

Table 4c. Controls and sources. L = lecture (PDF pages), section 11; papers in section 12.

| ID | Controls that show whether the graph matters | Sources |
|---|---|---|
| W1 | rewired, ER, empty; ElasticNet-offset MLP on S; no-edge head | L4 15-16, 52-55; L5 14-16 |
| W2 | same ensemble for ElasticNet, MLP, all graph arms; 9 seeds | L5 55-56; challenge paper |
| W3 | H_MLP built the same way; a linear partner; fixed weight | AltumAge; plan section 2 |
| W4 | rewired references; global factors; same-input ElasticNet, MLP | L1 38-39; L7 60-68; RUVm |
| W5 | rewired pairs; ElasticNet on the same pair features | L6 46, 54-57; L7 16-18; EdgeConv |
| W6 | ElasticNet with the same cohort summary; shuffled cohorts | L1 26-28; L5 20, 37; ARM; wenda |
| W7 | same loss for MLP; lambda = 0; shuffled cohort labels | anchor regression; V-REx; WILDS |
| W8 | random modules of equal size; random-subspace ensemble | L2 63; L5 34-36; Systems Age |
| W9 | permuted reference rows; ElasticNet + 12 fractions | L1 35-36; Tong 2024; Luo 2023 |
| W10 | real vs rewired vs random basis at equal size | L2 20-23; L7 41-44; L8 49-54 |
| W11 | attention without the edge bias; rewired bias; MLP on S | L8 23-28, 57-59 |
| W12 | rewired; random groups of equal size | L1 35-39, 50; L5 11-13 |
| W13 | rewired; dense ridge; ElasticNet imputation | Anna's E16; GRAPE |

One line on each candidate that was not reviewed:
- W5: messages of the form h(x_i - x_j) are exactly invariant to an offset shared by both CpGs,
  and a dispersion (std) aggregator is nonlinear. But the pairs must not be co-methylation
  partners (they share the age signal), squared terms along edges were tried as products (E8),
  and ElasticNet on the same pair features is a strong control. The W4 review applies here too.
- W9: the six fractions tried so far have no naive / memory split, which carries most of the
  composition signal for age. But ElasticNet already reads this axis from ordinary CpGs.
- W10: replacing the free embedding by fixed codes cuts the node-specific values to a few
  thousand. It can narrow the gap to the MLP. It adds no information.
- W11: attention over the CpGs of S with an edge bias contains the MLP on S more naturally than
  message passing does. It is the most costly to build and tune.
- W12: edges from annotation use no sample data, so they cannot carry a study offset or leak.
  STRING edges, also external, did not help.

## 5. The two candidates that passed the review

### W3. Blend check, and a blend partner chosen for the blend

Review: passed both reviews with conditions. Chance to beat ElasticNet: low. It cannot show a
graph effect.

What it is
- The plan already has H* = w x R* + (1 - w) x matched ElasticNet, with H_MLP as its control.
  That stays exactly as planned.
- New part 1, no training: measure on saved inner development predictions how the errors of
  ElasticNet and of each neural model relate, and what a blend would score (check C1, section 8).
- New part 2, only if part 1 passes: a partner chosen for the blend, not for its own score. Under
  F1a this is not H* (H* uses R*, each fold's winner on its own inner score). It can only be a
  separate, labeled secondary clock, unless Leonardo amends F1a before F1b.

Why it could beat ElasticNet
- Averaging two predictors with partly independent errors lowers the error. This is ensembling.
  It needs no graph and no nonlinearity; a second linear model gives the same lever.
- Bound for squared error at the best weight, with r = partner error / ElasticNet error and rho
  the error correlation: MSE(blend) / MSE(ElasticNet) = r^2 (1 - rho^2) / (1 + r^2 - 2 rho r).
  - Test-like case: every neural model on outer test folds so far is at least 14% worse than its
    same-run ElasticNet (P1 MLP 4.577 vs 3.945, cohort-mean). With r = 1.14-1.16 and rho = 0.8
    the best gain is 0.5-0.8%, about 0.02-0.03 years. From rho of about 0.87 it is zero.
  - Development-like case: r = 0.98 (MLP on S 3.60 vs 3.69) and rho = 0.8-0.9 give 4-6%, about
    0.15-0.25 years.
- So the blend pays only if a neural partner first reaches parity with ElasticNet.
- Published size: for AltumAge the average is 8% below the better member on the median absolute
  error, and 6.4% below it in MSE (about 3.3% in RMSE). Both members were equally accurate.
- Reviewers' estimate for the blend against the matched ElasticNet: -0.05 to +0.10 years, at
  most about +0.25. "Beats" needs about 0.15-0.25 years (their projection for df 9 and Holm).

How it meets the limits of section 3
- It does not remove any limit. It averages over them. Errors that both models share (a cohort
  offset in the inputs) do not cancel.

What is new, and what is not
- Not new: H* and H_MLP; the cohort-balanced Huber loss (`huber` and `cohort_weight` are grid
  knobs of every neural row already).
- New: the check before training, the size rule, the linear-partner control, a partner named in
  advance. No blend of ElasticNet with a neural model has been scored in any log so far.

Conditions from the review
1. Run C1 first, and write its thresholds down before any number is read.
2. Use inner development predictions only. The pilot and P1 prediction files hold outer-test
   predictions and must not be used for this.
3. Replace the rule "rho below the SD ratio" by a size rule. That rule only marks zero gain for
   squared error with unbiased errors; our errors are biased by cohort and the scale is MAE.
4. Add a linear partner (ElasticNet or ridge with the partner's panel and loss), blended the same
   way. Call a gain "neural" only for the blend minus this linear blend.
5. Name one partner and one weight rule in advance, for example w = 0.5 when the partner's inner
   score is within 0.1 years of ElasticNet, else w = 0. Report tuned and fixed weights side by side.
6. Drop the complement-panel partner unless C1 shows a cohort-level rho of at most about 0.75 for
   the existing MLPs on other panels. "The complement of S" is 56-97% of the screen, and MLPs on
   non-S panels were 0.28-0.64 years behind ElasticNet in development (cohort selector).
7. For an ElasticNet-anchored partner a blend adds nothing: H* = ElasticNet + w x correction.
8. Say in advance that a blend cannot show a graph effect: at weight w it shrinks any difference
   between graph arms by about w. Read the graph on the partner alone, and add an A/A blend (two
   refits of the same partner) as the noise floor for H* minus H_MLP.

Check outcome (2026-11-14; development units; details in section 8)
- C1 says stop for every partner, on Anna's saved predictions and on the new ensembles.
- On the saved predictions a blend of ElasticNet with the MLP on S or a GCN on S gains 0.07-0.17
  years on average, but not in every fold-seed group (0.04 to 0.30 for the MLP on S).
- Where the partner alone is below ElasticNet (the MLP on S; every network rotation ensemble),
  the blend is level with the partner (within 0.02 years).
- So no partner is added "for the blend". H* and H_MLP stay as planned.

### W2. Cohort-rotation ensemble

Review: passed both reviews with conditions. Chance to beat ElasticNet alone: very low. The
reviewers call it optional hygiene.

Design (as corrected by the review)
- Use the plan's six groups of whole cohorts. Rotation r validates on group r, so each member
  fits about 5/6 of the outer-training rows, the same as today's single fit.
- Members: rotations 0-2 x 3 model seeds. A network has 9 members, the ElasticNet 3 fits.
- Final clock = unweighted mean of the members' predictions, in years. No learned weights.
- The same procedure for ElasticNet, MLP, GNN and every graph arm.

Why it could help, and its limits
- It removes fit noise only. Most of the gap is not noise: with random-donor splits four GCN fits
  span 3.39-3.48 while the same runs' ElasticNet is at 2.76 (pooled MAE, pilot test folds).
- The planned 3-seed ensemble already removes two thirds of independent seed variance. Nine
  members remove two ninths more. In H* the network's noise enters with w squared.
- ElasticNet gains from the rotation too: its alpha choice depends on the validation rows (three
  selectors give 3.759, 3.694 and 3.763 on the same path; development units).
- Reviewers' estimate: the difference to the matched ElasticNet improves by 0.00-0.20 years for
  R* and by about nothing for H*.
- In our logs a 3-seed MLP ensemble scored 6.812 against 6.995 for the mean of its members
  (pooled MAE, Kaggle LSO test folds, P6; `LOG.md` line 1171): 2.6%.
- Published support is for networks without a linear control. The challenge paper does not
  describe stopping a base model on its removed data set, and its third-ranked entry, a single
  network, scored 2.46 against 2.45.

What is new, and what is not
- Not new: 3-model-seed ensembles and 3 inner rotations for config selection (plan); Anna's E7
  proposal of a three-rotation ensemble, which was reviewed and never run.
- New: rotations 1 and 2 join the final clock.

Conditions from the review
1. It needs Leonardo's dated section-8 entry before F1b and before any S1 or S2 inner result. The
   safer form keeps F1a's clock (rotation 0 x 3 seeds) primary and reports the rotation ensemble
   as a labeled secondary readout for every clock, bars included, with no Holm claim.
2. The rotation ensemble has no honest inner score: every inner cohort is training data for at
   least two of the three rotations. Inner scores, the S2 gate, the shortlist and w must use
   single-rotation predictions.
3. No reuse of weights from before F2. Refit every member of all four arms, the MLP and the
   ElasticNet in one run at the F2 commit. Cost: about 3 times the nested S5 fits. The guard in
   `src/push_io.py` ("an outer (S5) run fits rotation 0 only") must change before F2.
4. Run check C2 first (section 8). Stop if rotation is no better than the same number of seeds.
5. Fix in advance: what happens when a member fails; how a single-cohort validation group is
   handled; and say that each random-graph arm then averages 9 redrawn graphs while the real arm
   has 3, so the graph reading is no longer the same quantity.

Check outcome (2026-11-14; development units; details in section 8)
- C2 does not stop it. G(GCN on S) - G(ElasticNet) is 0.245 years and positive in all three
  fold-seed groups. The rotation ensemble of the GCN on S is 0.353 years below nine seeds of
  rotation 0.
- Rotation ensembles: ElasticNet 3.547 (single fit 3.759), MLP on S 3.305, GCN on S 3.398,
  no-edge GCN on S 3.379, rewired GCN on S 3.446.
- So "ElasticNet gains from the rotation too" holds (G = 0.18 years), and the networks gain
  more (G = 0.31-0.52).
- D mixes three things that the check cannot separate. The members of a rotation ensemble fit
  on all cohort groups between them (the nine seeds on the same four); they stop on three
  groups; and each rotation has its own CpG set S (2.6 times apart in size in the median unit).
- With disjoint members (six seeds of rotation 0 against the six fits of rotations 1 and 2)
  the rotations are not ahead in fold seed 0 for any network. The effect rests on fold seeds
  1 and 2.
- The check used models on S. Whether a rotation ensemble helps the models of the grid was not
  checked.
- The conditions above stay. The check is exploratory. It cannot confirm the idea.

## 6. The candidates that failed the mechanism review

"Failed" means: the reviewer found no credible mechanism for a gain over a matched ElasticNet,
or an expected gain inside the noise. Each entry says what could reopen it.

### W1. S-anchored compact GNN

Design
- Nodes: ElasticNet's support S, re-fit inside every inner rotation. Edges: the P1 rule on S.
- Output = ElasticNet prediction (native solver, kept as an exact offset) + a correction. The
  correction is the sum over nodes v of a_v x delta_v, with a_v the ElasticNet coefficient.
- delta_v = g(z_v, m_v, d_v): one small network g shared by all nodes; z_v the standardized
  value, m_v the neighbour message, d_v fixed descriptors of the CpG from fitting rows.
- The last layer of g starts at zero. No per-node embedding table, no per-node readout matrix.
- Trained on cross-fitted ElasticNet residuals (the `enet+` path of `src/train_gnn.py`).

Why the mechanism review failed it
- It gives parity with ElasticNet by construction, and no way to beat it.
- The head sees one cross-fitted residual per sample: about 4,900 targets from 30-35 cohorts.
  Our card said "460 x 4,900 pairs"; that counts inputs, not targets.
- Its parts are: (1) terms linear in z or in neighbour means, which are inside ElasticNet's
  class; (2) without edges, an additive warp per CpG, which a native ElasticNet on a basis
  expansion of S can represent without a network; (3) graph-local interactions, which E1 and
  E8-E12 measured within about 0.03 years of the MLP on S, with rewired graphs as good.
- The one nonlinear gain measured so far belongs to an MLP with all interactions on S. W1 can
  represent only the additive and the graph-local parts of it.
- The same anchored path already ran in the pilot and was not better than its ElasticNet (limit
  1 in section 3). Validation chose "no correction" in 28 of 30 fits for the GCN correction, and
  the two chosen corrections raised the test-fold MAE (3.18 to 5.21 and 3.66 to 8.61).
- A blend adds nothing to an anchored model.
- Reviewers' estimate: 0.00-0.03 years, range -0.08 to +0.10.

What the repo review adds
- "S as the node set" is not new: GCNs on S with rewired and empty controls ran in development
  (3.88 real, 4.09 rewired, 4.17 no edges, against 3.60 for the MLP on S; cohort-mean).
- It cannot become a primary G3 row through F1b. It is a new model class, and its node set comes
  from development results. It can only be a labeled secondary family with a section-8 entry.
- If it were R*, both primary readings would be empty: H* would blend ElasticNet with itself
  plus a small correction, and four arms that all nearly equal ElasticNet would meet the
  +-0.3-year margin by construction.

What could reopen it: check C3 (section 8).
What it is still good for: an attribution ladder for the final report. A native additive model
on S, the ElasticNet-offset MLP on S and graph-local terms say where the small nonlinear gain
comes from, without any graph claim.

Check outcome (2026-11-14; development units; details in section 8)
- C3 says stop. Against ElasticNet at 3.759: K1 with node terms 3.974, K1 with the real graph
  3.787 (rewired graphs 3.807 and 3.896), K2 3.937, K3 3.779. No arm gains 0.05 years.
- Validation chose "no correction" in 6 of the 15 units for K1 and in 8 of 15 for K3.
- K1 real against rewired changes sign between the fold-seed groups. No graph claim.
- K1-K3 are cheap stand-ins. The head described above was not built, so this is "not reopened"
  and not a test of the full design.
- W1 stays closed.

### W4. Reference-anchor offset graph ("RefNorm")

Design (with the review's corrections)
- Two node types. Clock nodes: S or the screened CpGs. Reference nodes: CpGs from the 180,335-CpG
  panel outside the age screen, chosen on fitting rows only. They must show no age relation
  within studies and no relation between their cohort offset and the cohort's mean age.
- Edges: reference -> clock, the 10-30 references that are technically most alike (design type,
  mean beta). Message: the reference's deviation from its fitting mean, on the raw scale.
- Update: x~_v = x_v - c(m_v, d_v), one correction function c shared by all clock CpGs. The
  clock CpG's own value is not an input of c.
- Two-stage fit. Stage 1 fits c to the age-adjusted value of each clock CpG, cross-fitted by
  cohort. Stage 2 fits the clock on the corrected values.
- Each test sample is corrected from its own reference values only.

Why the mechanism review failed it
- It is a normalization step plus extra inputs. Stage 1 can feed the native ElasticNet, so a
  matched ElasticNet gains as much as a GNN.
- With the references as inputs, ElasticNet represents every correction that is linear in the
  reference deviations. That includes a gain that depends on fixed properties of the CpG (level,
  design type). Only a correction that depends on the sample's own value is outside its class.
- The nearest tested case is per-sample quantile normalization (exploratory, chosen after seeing
  LSO test folds; pooled MAE, LSO test folds, 3 seeds, pilot 2,000-CpG ElasticNet):
  - ElasticNet gained 0.313 and the MLP 0.287. After it: ElasticNet 3.106, MLP 3.847, GCN 4.137.
  - 0.240 of the 0.313 was within-study error, not study bias.
  - GSE147740, the cohort with a shifted beta distribution, got worse for ElasticNet (study MAE
    2.67 to 3.03).
  - Benchmark healthy controls did not confirm the gain for ElasticNet: -0.03 [-0.37, +0.19].
- A crude global-offset removal gave no gain in development (rewired-neighbour subtraction:
  MLP on S 3.71 to 3.80, ElasticNet on S 3.77 to 3.93).
- Local messages are unlikely to beat global factors. A field that is smooth in level and probe
  type is estimated better from thousands of references than from 10 neighbours. In E16,
  graph-local ridge lost to dense ridge and to ElasticNet.
- Most batch-prone probes differ between data sets (Ross et al. 2022), so a rule by probe class
  covers a small part of an offset at best.
- Reviewers' estimates: a gain shared with ElasticNet of 0-0.3 years (most likely 0.1-0.2); a
  gain over a matched ElasticNet with the same inputs of 0-0.05 years; local edges over global
  factors about 0.

What the repo review adds
- Normalization is secondary in the protocol (section 1), because the idea came from LSO test
  folds. W4 is a learned normalization with the same origin, so it can only be labeled
  "secondary: normalization-type input correction; idea informed by LSO test folds".
- It can never be R* or part of H*. With ElasticNet as stage 2 the clock is "ElasticNet on
  reference-corrected inputs", not a GNN clock.
- Our first card had a logic error: with the clock CpG's own value as an input of c, stage 1
  becomes an age regression that can use the references as a study fingerprint.
- The size of the cohort offsets is already on file (section 2): removing each scoring cohort's
  mean residual lowers the ElasticNet's development cohort MAE by 0.68-0.73 years. The open
  question is how much of that is recoverable without ages.

What could reopen it: check C4 (section 8).
What it is still good for: as an input correction for all clocks, if C4 passes. That would lower
every model's error. It would not be a GNN result.

Check outcome (2026-11-14; development units; details in section 8)
- C4 step 1: the split-half ceiling of a cohort offset is 0.556 years for ElasticNet (it uses
  the scoring cohorts' ages). It is above the 0.2-year line, so step 2 ran.
- C4 step 2 says stop. Against the raw ElasticNet at 3.759: nearest references 3.762, random
  references 3.958, 2 and 5 principal components 3.821 and 3.879, stratum means 3.838, dense
  ridge 3.923. The nearest-reference arm is not 0.10 years below the best global arm.
- One cohort, GSE147740, has 18% of the weight of these means. Without it the nearest-reference
  arm gains 0.097 years (still under 0.15) and is 0.147 below the best global arm. So "stop W4"
  stands, and the graph line is not shown either way.
- Stage 1 explains 9-73% of the clock CpGs' variation in left-out cohorts (by arm and unit),
  but taking that part out does not help the clock.
- Per-sample quantile normalization, the comparison arm, gives 3.454 (0.305 lower; by fold seed
  0.747, 0.284, -0.117). It repeats the pilot's finding on the same cohorts. It is not new. Its
  loss in fold seed 2 is the cohort GSE147740, as in the pilot.
- W4 stays closed.

### W6, W7 and W8

- **W6, cohort-level adaptation.** A study node that pools a cohort's unlabeled reference
  deviations is a group mean of features. It adds an input, not a function class: an ElasticNet
  given the same cohort summary spans the same linear correction. The mapping from cohort
  summary to offset is learned from a few dozen cohorts for any model. On the closest public
  regression task (WILDS PovertyMap) methods that use unlabeled target data were at or below
  plain training. As written it also breaks the leakage rule of `AGENTS.md` (normalization and
  graph edges are fitted on the training studies of each fold only), so it needs an amendment and
  can only be a separately labeled transductive side analysis.
- **W7, study-robust objective.** The same penalty goes to all three models and nothing uses the
  graph, so the expected change of the GNN-minus-ElasticNet gap is zero. Theory and an exact
  solver exist only for the linear arm. With 25-34 fitting cohorts and hundreds of CpGs, a zero
  cohort-mean residual can be reached by reading cohort fingerprints. Published gains of such
  penalties are 0-4% of the error. Anchor regression would change the ElasticNet bar itself.
- **W8, module sub-clocks.** Sub-clocks and any linear stack are inside ElasticNet's class. Only
  the per-sample robust readout is not, and it helps only if an offset moves a minority of the
  modules by a lot. The files point to dense, low-rank offsets instead (16 principal components
  hold about 75% of the variance of S; E4). Random modules should do as well, and the design has no
  graph layer. A cheap check exists: split the ElasticNet's cohort bias into module parts and see
  whether a few modules carry most of it.

## 7. The review

How it worked
- Seven idea cards (W1, W2, W3, W4, W6, W7, W8) went to two reviewers each, 14 reviews in all.
- "Repo" reviewer: reads `AGENTS.md`, the protocol, the plan, the grid code, `LOG.md` and Anna's
  reports; asks whether the idea repeats a run, leaks, or conflicts with F1a.
- "Mechanism" reviewer: asks what a linear model with the same inputs can already do, how large
  the gain can be, and what published evidence says. This reviewer could search the web.
- A candidate is recommended only if neither review failed it.

| ID | Repo, leakage, protocol | Mechanism | Outcome |
|---|---|---|---|
| W1 | pass with conditions | fail (high confidence) | not recommended |
| W2 | pass with conditions | pass with conditions | optional hygiene, after C2 |
| W3 | pass with conditions | pass with conditions | recommended, after C1 |
| W4 | pass with conditions | fail (medium confidence) | not recommended |
| W6 | pass with conditions | fail (high confidence) | not recommended |
| W7 | pass with conditions | fail (high confidence) | not recommended |
| W8 | pass with conditions | fail (medium confidence) | not recommended |

What every reviewer said in some form
- A new model class, graph family or ensemble rule cannot enter through F1b. It needs a
  section-8 entry, and under F1a it is secondary at most.
- The plan's "beats" rule cannot detect gains below about 0.15-0.25 years for a blend and
  0.4-0.9 years for a free GNN (their projections; no file measures the SE for these models).
- Small development gains change sign across fold seeds, and the 15 units were inspected many
  times. Development checks can stop an idea; they cannot confirm one.

Errors the reviewers found in our notes and cards (all corrected in this file)
- AltumAge: the paper's "MAE" is the median absolute error, and the text does not say how the
  leave-one-data-set-out values were aggregated. `reports/plan/plan_gnn_push.md` section 1 calls
  them "pooled MAE". That file was not changed here; it is Leonardo's to correct.
- W1: the head is not fitted on "460 x 4,900 pairs"; S as a node set is not new.
- W2: members fit 5/6 of the rows, not 2/3; saved rotation models cannot be reused; the three
  P1 folds with a single-cohort validation group are in fold seeds 2, 6 and 7, not in the
  primary test's lso_s0 and lso_s1.
- W3: "rho below the SD ratio" is not a go rule; the Huber variant is a planned knob.
- W4: the oracle offset check was already computed (E13); "65-73%" describes neighbour means of
  age-screened CpGs and also holds true age differences; functional normalization uses 2
  components by default, which is not a statement about rank; Horvath's "gold standard" step
  could not be verified in the 2013 text.

## 8. Checks before any new run

All checks use the 15 inner development units only, never a test fold. Thresholds are written
down before any number is read. Every check needs Leonardo's OK and a session log. The session
of 2026-11-10 ran none of them. They were run on 2026-11-14 at Leonardo's request; the outcomes
are at the end of this section. A passed check is exploratory: it can stop an idea, not confirm
it.

| ID | For | Check | Stop rule (from the reviews) | Cost |
|---|---|---|---|---|
| C1 | W3 | blend check on saved inner predictions | see below | CPU minutes |
| C2 | W2 | rotation ensemble against 9 seeds | see below | 1-2 GPU-h |
| C3 | W1 | three convex or small versions of the head | see below | CPU + 10 GPU-min |
| C4 | W4 | split-half offset ceiling; linear RefNorm | see below | CPU hours |

C1, blend check (no training)
- Inputs: saved inner predictions of E1-E5 for the native 2,000-CpG ElasticNet (pooled-MAE
  selector), the MLP on S, the GCN on S (both repeats), the MLPs on the top-correlation and
  random panels, the AdamW linear model on S and the ElasticNet refit on S.
- Compute per pair: the error ratio r (RMS); the uncentered error correlation rho on samples and
  on cohort-mean residuals; the share of cohorts whose two cohort-mean residuals have opposite
  signs; the blend's mean-unit cohort MAE at w = 0.25, at w = 0.5 and at a w fitted with one
  fold seed left out.
- Go on only if the blend with the left-out w gains at least 0.15 years on ElasticNet and at
  least 0.05 years on the better single member, in all three fold-seed groups, and a linear
  partner gives less than two thirds of that gain.

C2, rotation check
- Step 0, no training: on E2's saved predictions, compare the cohort-mean MAE of the average of
  the two identical-seed GCN fits with the mean of their single MAEs. A gap under 0.10 years
  means rerun noise adds little.
- Step 1: Anna's E7 layout (score on a cohort group that no member sees) for the native
  ElasticNet, the MLP, the GCN and the no-edge GCN, with 3 seeds per rotation, plus rotation 0
  with 9 seeds. G(model) = mean MAE of the single-rotation clocks minus MAE of the ensemble.
- Stop if G(GNN) - G(ElasticNet) is under 0.10 years, or changes sign between fold-seed groups,
  or if the rotation ensemble is not at least 0.05 years better than the 9-seed ensemble.

C3, anchored-head checks
- K1 (CPU): ridge regression of the leave-cohort-out ElasticNet residual on about 10 pooled
  statistics that span the head, for the real graph, two rewired graphs and no edges.
- K2 (CPU): native ElasticNet on S with a basis expansion per CpG (value, square, hinge).
- K3 (about 10 GPU-minutes): the existing `enet+mlp` restricted to S.
- Stop W1 if none lowers mean-unit cohort MAE below the same-selector ElasticNet by at least 0.05
  years with the same sign in all three fold seeds. A gain in K2 belongs to the ElasticNet bar.
  Stop the graph claim if K1 real minus rewired is under 0.02 years or changes sign.

C4, offset checks
- Step 1, no new fit: estimate each development cohort's mean ElasticNet residual on a random
  half of its samples and subtract it from the other half. Stop under 0.2 years. (The plain
  version is on file: 0.68-0.73 years. It overstates the ceiling for small cohorts.)
- Step 2, one CPU job: native ElasticNet as stage 2 in every arm. Arms: ridge from the nearest
  references, the same with rewired references, 2-5 principal components of the references,
  stratum means by level, dense ridge from all references, per-sample quantile normalization.
  Stage 1 is cross-fitted by cohort.
- Stop the idea if the best reference arm is not at least 0.15 years below the raw ElasticNet
  with the same sign in all three fold seeds. Drop the graph if the nearest-reference arm is not
  at least 0.1 years below the best global arm.

### Outcomes of the checks (run on 2026-11-14)

How they were run
- Rules: the stop rules above. Their details were written into the log before each number was
  read (`log/2026-11-14_lk_gnn_win_checks.md`).
- Data: the 15 inner units. The scoring rows of a unit are one cohort group that no model of
  that unit saw. No outer-test row was used. These are development numbers, not test results.
- Scale: mean-unit cohort MAE in years (per unit, the mean of the scoring cohorts' MAEs; then
  the mean over the 15 units). "By fold seed" gives the mean of the 5 units of each fold seed.
- ElasticNet: always the native 2,000-CpG ElasticNet refit on the inner rows. C1 and C4 step 1
  use Anna's saved fit with alpha chosen by pooled validation MAE (3.694). C2 step 1, C3 and
  C4 step 2 use the in-run fit with alpha chosen by validation MSE (3.759). The two differ only
  in the alpha rule.
- Models "on S" use the CpGs with non-zero weights in the ElasticNet of the same fit.
- Deviations from the text above: C2 step 1 used the models on S (MLP, GCN, rewired GCN, no-edge
  GCN), not the P1 models on 2,000 CpGs. C4 step 2 ran on the GPU.
- Files: `results/win_checks_lk_saved/`, `results/win_checks_lk_fit/`,
  `results/win_checks_lk_refnorm/` and `results/win_checks_lk_enet/` (the post-hoc ElasticNet
  control); scripts `src/win_checks_*_lk.py`.

| Check | Outcome | Main numbers |
|---|---|---|
| C1 | stop, every partner | blend gain with the MLP on S 0.171 (0.304, 0.037, 0.172 by fold seed) |
| C2 step 0 | gap at the 0.10 line | GCN on S 3.887 and 3.897 alone, 3.809 averaged: gap 0.083 |
| C2 step 1 | go on | G difference 0.245 (0.179, 0.339, 0.219); D 0.353 |
| C3 | stop W1 (three stand-ins); no graph claim | best arm K3 3.779 against ElasticNet 3.759 |
| C4 step 1 | go on | ceiling 0.556 (0.740, 0.551, 0.378) |
| C4 step 2 | stop W4; graph line not shown | best reference arm 3.762 against ElasticNet 3.759 |

C2 step 1 in detail (3 rotations x 3 seeds, and 9 seeds of rotation 0)

| Model | Single-rotation clocks | Rotation ensemble | G | 9-seed ensemble | D |
|---|---|---|---|---|---|
| ElasticNet | 3.759, 3.801, 3.622 | 3.547 | 0.180 | | |
| MLP on S | 3.500, 3.847, 3.511 | 3.305 | 0.314 | 3.466 | 0.161 |
| GCN on S | 3.770, 3.874, 3.825 | 3.398 | 0.426 | 3.750 | 0.353 |
| GCN on S, rewired | 3.818, 4.209, 3.866 | 3.446 | 0.518 | 3.772 | 0.326 |
| GCN on S, no edges | 3.773, 3.863, 3.765 | 3.379 | 0.421 | 3.727 | 0.347 |

- Not a fixed rule, read after the run: with rotation ensembles on both sides the networks are
  below ElasticNet by 0.242 (MLP on S; 12 of 15 units), 0.168 (no-edge GCN; 13), 0.150 (GCN on
  S; 11) and 0.102 (rewired GCN; 11), with the same sign in all three fold-seed groups.
- With single-rotation clocks the GCN on S is not below ElasticNet: it is 0.011, 0.073 and
  0.203 above the ElasticNet of rotations 0, 1 and 2. The MLP on S is 0.108 below on average.
- A network has 9 fits in its rotation ensemble and ElasticNet 3. With one seed per rotation
  (3 against 3) the margins are 0.174 (MLP on S; by fold seed 0.319, 0.164, 0.039), 0.057 (GCN
  on S; 0.212, 0.026, -0.069), 0.048 (no-edge GCN) and 0.044 (rewired GCN).
- The margins do not come from one seed or one cohort: without rep 0 of rotation 0 (the seed of
  the earlier work) they are 0.22-0.25 (MLP on S) and 0.12-0.18 (GCN on S); without the cohort
  GSE147740 they are 0.214 and 0.155.
- Post-hoc control with a stronger ElasticNet (alpha by pooled or cohort-mean validation MAE;
  one fit on all five groups with alpha by cross-validation over the rotations):
  - Rotation ensembles: 3.547 (P1 rule), 3.532 and 3.532. One fit on five groups: 3.62.
  - The network rotation ensembles stay below the best form (3.532) in all three fold-seed
    groups: MLP on S 0.226, no-edge GCN 0.152, GCN on S 0.134, rewired GCN 0.086.
  - With 3 fits against 3 only the MLP on S stays below (0.158; by fold seed 0.286, 0.184,
    0.004). The GCN arms are at 0.03-0.04 with mixed signs.
- The seed of the earlier work (rep 0 of rotation 0) is the best of nine for the MLP on S
  (3.579; eight new seeds 3.650-3.861, mean 3.750) and for the GCN on S (3.780; 3.891-4.403).
  A single MLP on S with a new seed is level with a single ElasticNet (3.759). The MLP on S is
  below ElasticNet as a 3-seed clock (0.17-0.26 in rotation 0), not as a single fit.
- Post hoc: a half-half blend of the two rotation ensembles is 0.12-0.22 years below the
  ElasticNet rotation ensemble (13 or 14 of 15 units) and level with the network alone.
- The graph: the GCN on S is 0.018 above the no-edge GCN and 0.048 below the rewired GCN
  (rotation ensembles). In 15 paired single fits it is 0.020 above no edges and 0.111 below
  rewired (unit SD 0.24). Real edges add nothing over no edges; effects under about 0.1 years
  cannot be seen here.
- The earlier single-seed gap between the real graph and no edges (3.88 against 4.17) does not
  repeat: it holds for the seed of the earlier work (0.381 below) and not for eight new seeds
  (0.065 above on average).

Limits
- Development units only. Every scoring cohort is a test cohort of another fold of the same
  fold seed, and the 15 units were inspected many times.
- The models on S were picked on these units (E1-E5), so their level here is optimistic.
- A unit has 1 to 9 scoring cohorts. Unit differences have an SD of 0.2-0.3 years.
- The three fold-seed groups share scoring cohorts (38 distinct cohorts in 74 scorings). One
  cohort, GSE147740, has 18% of the weight of every mean.
- D mixes three things: more cohorts in the fits, different stopping groups and different CpG
  sets.
- Models on S are not rows of the push grid.
- A passed check does not confirm an idea. Only the approved push on outer test folds can.

## 9. What Leonardo needs to decide

1. Accept the review outcome? Then no new family enters the primary grid, and the push runs as
   approved once F1b fixes the ranges.
2. Run C1 (blend check, no training) on Anna's saved inner predictions? It informs the planned
   H* and H_MLP whatever it shows. It needs her prediction files from `origin/ac/enet-support`.
   - Done on 2026-11-14: stop for every partner (section 8). Nothing left to decide here.
3. W2: add the rotation ensemble as a labeled secondary readout (needs a section-8 entry before
   any S1 or S2 result and about 3 times the nested S5 fits), or leave it out?
   - Update of 2026-11-14: C2 did not stop it (section 8). In development it is the largest
     effect of the four checks, and it moves the ElasticNet bar too (3.727 to 3.547). It was
     checked on models on S only, not on the models of the grid. This is still Leonardo's
     decision. If yes, the ElasticNet, the MLP and every graph arm must get the same rotation
     ensemble, and the conditions of section 5 apply.
4. Spend time on C3 and C4? They are optional. Their value is the report's "why" section.
   - Done on 2026-11-14: both say stop (section 8). They can be cited in the "why" section as
     development results.
5. Correct the AltumAge label in `reports/plan/plan_gnn_push.md` section 1 (median absolute
   error; aggregation not stated)? The plan is approved, so the edit needs an OK.
6. Small external files, only if W4, W5 or W9 are ever run: the Illumina manifest with probe
   design type, and the EpiDISH 12-cell reference (GPL-2). Neither is in `Data`.
7. The milestone paragraph: use the reviewed version, and in which draft.

## 10. Answer to the question on organ-specific and cell-type-specific clocks

- Can their structure become a graph? Yes: a bipartite CpG -> module graph with one pooling step
  (W8), or cell-type nodes linked to CpGs by reference methylation (W9).
- Does it avoid the study offset? Not by itself. Module means concentrate what studies differ in
  (limit 2). Systems Age and the organ proteomic clocks report links with disease and mortality,
  and PC clocks report agreement between replicates. None reports a lower chronological-age
  error across studies than one ElasticNet on the same data. The organ clocks remove cohort
  offsets with the test cohort's own ages, which our setting does not allow.
- Does it reach signal that ElasticNet cannot use? The one such mechanism is a per-sample robust
  readout over sub-clocks. It helps only if an offset moves a minority of modules. The W8 review
  found that our offsets look dense and low rank, and failed the idea.
- What our data have: all 7,418 training samples are blood; 13 cell-type labels; three array
  generations (450K, EPIC, EPICv2); six estimated cell fractions for every sample. Systems need
  clinical biomarkers and organ modules need tissue-enriched expression. We have neither.
- What is untested: the naive / memory split of T and B cells (12 cell types). A public 12-type
  reference exists in EpiDISH (GPL-2, 600 CpGs). It is not in `Data`, and its overlap with our
  180,335 CpGs is unknown. ElasticNet already reads this axis from ordinary CpGs, so adding the
  fractions may again change nothing.

## 11. Lecture map (CS224W lectures 1-8)

Pages are PDF page numbers from the readers' page outlines. Each PDF was read in full by one
reader; the pages were not checked by a second reader. "W" numbers point to section 4. The full
list per lecture is in `reports/analysis/lk_gnn_win_ideas_20261110/lecture_techniques.md`.

| Lecture | Technique (PDF pages) | Use here |
|---|---|---|
| 1 Intro | Choice of nodes and edges (37); bipartite and folded graphs (39) | W4, W12 |
| 1 Intro | Heterogeneous graphs (35-36); edge attributes and direction (38) | W4, W5, W9 |
| 1 Intro | Samples and studies as nodes (26-28, 46, 68) | W6 |
| 2 Node emb. | Per-node lookup table (20-23, 65) and its limits (72-74) | W1, W10 |
| 2 Node emb. | Virtual node (61-62); hierarchical pooling preview (63) | W6, W8 |
| 2 Node emb. | Matrix-factorization view of DeepWalk (64-69) | W10 |
| 3 GNN 1 | Neighbour mean plus a separate self term (41-43, 48) | W5 |
| 3 GNN 1 | Matrix form and linear collapse (49-50, 86) | section 13 |
| 3 GNN 1 | Parameter sharing, inductive use (55-60) | W1, W4 |
| 4 GNN 2 | Shared message function (15-16, 21, 35); self message (18-19) | W1, W4 |
| 4 GNN 2 | Aggregators: mean, max, sum, pool (17, 24) | W5 |
| 4 GNN 2 | Over-smoothing and receptive field (45-50) | one layer only |
| 4 GNN 2 | Pre- and post-processing layers (52); skip F(x) + x (53-55) | W1 |
| 5 GNN 3 | Node identity: constant vs one-hot (14-16) | W1, W10 |
| 5 GNN 3 | Input graph is not the computational graph (11-13) | W4, W12 |
| 5 GNN 3 | Virtual node (20, 37); global pooling and its loss (34-36) | W6, W8 |
| 5 GNN 3 | Self-supervised auxiliary tasks (39-42) | W4 (stage 1) |
| 5 GNN 3 | Splits, seed averaging (55-56); transductive vs inductive (57-63) | W2, W6 |
| 6 Theory | Injective sum of f(x) (41-45); what the mean discards (34-37) | W5 |
| 6 Theory | GINConv with a learnable root weight (46, 54-57) | W5 |
| 7 Theory 2 | Tied vs separate self and neighbour weights (16-18, 28-30) | W5 |
| 7 Theory 2 | Spectral view of a layer (31-33, 35, 39, 42) | W5 |
| 7 Theory 2 | Laplacian positional encodings (41-44); one-hot IDs (47-49) | W10 |
| 7 Theory 2 | Anchor sets, position-aware GNN (60-68) | W4 |
| 8 Transformers | Self-attention as message passing on a complete graph (23-28) | W11 |
| 8 Transformers | Laplacian encodings (49-54, 64); sign ambiguity (65-71) | W10 |
| 8 Transformers | Edge features as an attention bias (57-59) | W11 |

Three points from the lectures explain measured facts:
- Every sample has the same nodes in the same order. So weight sharing across nodes is a cost
  here, and the embedding and readout tables exist only to undo it (lecture 1, pages 29-31;
  lecture 5, pages 14-16).
- With a fixed topology and identified nodes, a GNN cannot represent more than an MLP on the
  same inputs. The graph can act only as a prior (lecture 6, page 59, and the readers' reasoning).
- The co-methylation graph is a projection of the same sample-by-CpG matrix that gives the node
  features. It adds no outside information (lecture 1, page 39).

The lecture readers listed 116 techniques and 24 "top ideas". Most top ideas were forms of W1,
W4, W5 and W10. Their own ratings were low: "small or no gain, but a clear answer to whether
the graph matters".

## 12. Papers read

The literature researchers opened each source below (paper, PMC, arXiv or publisher page),
except where marked. Notes with numbers: `reports/analysis/lk_gnn_win_ideas_20261110/lit_*.md`.

Organ, system and module clocks
- Oh et al. 2023, Nature 624:164-172. Organ aging signatures in the plasma proteome.
- Sehgal et al. 2025, Nat Aging 5:1880-1896. Systems Age (11 systems, methylation PCs).
- Higgins-Chen et al. 2022, Nat Aging 2:644-661. PC clocks.
- Ying et al. 2024, Nat Aging 4:231-246. CausAge, DamAge, AdaptAge.
- Levine et al. 2022, bioRxiv 2022.02.13.480245. Clock CpG modules.
- Li et al. 2025, EBioMedicine 118:105829. PathwayAge.
- Prosz et al. 2024, Sci Rep 14:1306. XAI-AGE.

Cell-type clocks and composition
- Buckley et al. 2023, Nat Aging 3:121-137. Cell-type-specific clocks (mouse brain, RNA).
- Tomusiak et al. 2024, Commun Biol 7:934. IntrinClock.
- Tong et al. 2024, Aging 16:13452-13504. Cell-type-specific epigenetic clocks.
- Tong et al. 2024, Nat Aging 4:886-901. The stochastic component of epigenetic clocks.
- Houseman et al. 2012, BMC Bioinformatics 13:86. Teschendorff et al. 2017, BMC Bioinformatics
  18:105 (EpiDISH). Zheng et al. 2018, Nat Methods 15:1059-1066 (CellDMC).
- Salas et al. 2022, Nat Commun 13:761. Luo et al. 2023, Genome Med 15:59 (12 cell types).
- Jonkman et al. 2022, Genome Biol 23:24. Zhang Z et al. 2024, Aging Cell 23:e14071.

Deep and graph clocks against ElasticNet
- de Lima Camillo et al. 2022, npj Aging 8:4. AltumAge (its MAE is the median absolute error).
- Zhang Q et al. 2019, Genome Med 11:54. Accuracy against training size.
- Bernabeu et al. 2023, Genome Med 15:12. cAge: pre-selection, squared terms, log(age).
- Galkin et al. 2021, Aging Dis 12:1252-1262. DeepMAge.
- Ying et al. 2024, bioRxiv 2024.10.29.620782. Biomarkers of Aging Challenge.
- Handl et al. 2019, Bioinformatics 35:i154-i163. wenda (weighted ElasticNet, domain adaptation).
- Ahmed et al. 2025, PNAS Nexus 4:pgaf177. GraphAge. Also arXiv:2605.07175 and arXiv:2605.10541.
- Brouard et al. 2024, Brief Bioinform 25:bbae027. GNNs for transcriptomic prediction.
- Gorishniy et al. 2025, arXiv:2410.24210. TabM.

Study shift
- Rothenhaeusler et al. 2021, arXiv:1801.06229. Anchor regression.
- Krueger et al. 2021, arXiv:2003.00688 (V-REx). Sagawa et al. 2020, arXiv:1911.08731 (group DRO).
- Gulrajani and Lopez-Paz 2021, arXiv:2007.01434 (DomainBed). Koh et al. 2021, arXiv:2012.07421
  (WILDS). Gui et al. 2022, arXiv:2206.08452 (GOOD). Kolesnikov 2023, arXiv:2312.01792 (Wild-Tab).
- Zhang et al. 2021, arXiv:2007.02931. Adaptive risk minimization.
- Zhao et al. 2019, arXiv:1901.09453. Limits of invariant representations under label shift.
- Yao et al. 2022, arXiv:2210.05775. C-Mixup.

Batch effects on methylation arrays
- McEwen et al. 2018, Clin Epigenetics 10:123. Preprocessing and clock outputs.
- Ross et al. 2022, Clin Epigenetics 14:58. Batch-prone probes across five data sets.
- Fortin et al. 2014, Genome Biol 15:503 (functional normalization).
- Maksimovic et al. 2015, Nucleic Acids Res 43:e106 (RUVm).
- Teschendorff et al. 2013, Bioinformatics 29:189-196 (BMIQ).
- Horvath 2013, Genome Biol 14:R115.

Offset-invariant features and graph operators
- Altenbuchinger et al. 2017, Bioinformatics 33:219-226. Zero-sum regression.
- Tan et al. 2005, Bioinformatics 21:3896-3904. k-TSP (pair-order rules).
- Cai et al. 2021, arXiv:2009.03294 (GraphNorm). Wang et al. 2019, arXiv:1801.07829 (EdgeConv).
- Corso et al. 2020, arXiv:2004.05718 (PNA). Luan et al. 2022, arXiv:2210.07606 (ACM-GNN).
- Wu et al. 2021, arXiv:2006.07527 (kriging GNN). You et al. 2020, arXiv:2010.16418 (GRAPE).

Not opened (search snippets only; do not cite numbers from them): the pairwise-learning clock
MAPLE (Nat Comput Sci 2025), Zheng et al. 2018 (HEpiDISH), Hollmann et al. 2025 (TabPFN v2),
Rahmani et al. 2019 (TCA).

## 13. Already tried: do not repeat

From Anna's ledger (E1-E16), the earlier runs in `LOG.md`, and the prior-work inventory:

| Tried | Result (scale and data) |
|---|---|
| Cell fractions (6 types) as inputs | No model improved (pooled MAE, LSO test, 3 seeds) |
| Probe reliability weights and gates | No useful effect (pooled MAE, LSO test, 3 seeds) |
| Graph-smoothed ElasticNet | 3.448 vs 3.419 (pooled, LSO test, 3 seeds); rewired 3.431 |
| Signed graph-Laplacian ElasticNet | 3.351 vs 3.353 (pooled, LSO test, P1) |
| ElasticNet + MLP correction (cross-fitted) | 3.50 vs 3.42 (pooled, LSO test, 3 seeds) |
| ElasticNet + GCN correction (cross-fitted) | 3.84 vs 3.42; "no correction" in 13 of 15 LSO fits |
| Gene / STRING prior GCN | 4.983 +- 0.639 (pooled, LSO test, 3 seeds) |
| E1 gates from outside-S neighbours | Worse than the MLP on S and than rewired (development) |
| E3 GCN on S, on top-correlation and on random panels | No panel passed (development) |
| E4 outside-S principal components | Tiny, selector-sensitive (development) |
| E8-E10, E12 product features along edges | Matched rewires equal or better (development) |
| E11 composition-dependent CpG slopes | Behind scrambled-composition controls (development) |
| E13 graph denoising of inputs | No gain over the MLP on S (development) |
| E14 participant kNN retrieval | Worse than the MLP on S (development) |
| Value minus co-methylation neighbour mean | 3.71 -> 5.66 (cohort-mean, development) |
| Value minus rewired neighbour mean | 3.71 -> 3.80 (cohort-mean, development) |
| E16 missing-probe reconstruction | Real beats rewired by 36.9%; loses to ElasticNet |
| C1: blend of ElasticNet with a network on S | No blend passed the fixed rule (development) |
| C3: ElasticNet-anchored heads K1, K2, K3 on S | 3.78-3.97 vs 3.759 (cohort-mean, development) |
| C4: reference-CpG corrections before ElasticNet | 3.76-3.96 vs 3.759 (cohort-mean, development) |

Exploratory and secondary (chosen after seeing LSO test folds; `LOG.md` sessions 5-6):
- Per-sample quantile normalization changed the 3-seed pilot ElasticNet's pooled LSO MAE from
  3.419 to 3.106. On the benchmark healthy controls the change for ElasticNet was
  -0.03 [-0.37, +0.19] (MAE, 36 studies). The protocol keeps it as a secondary analysis.

Not recommended:
- Removing cell composition from the inputs. It removes useful age signal (Tong et al. 2024).
- Per-cohort centring of clock CpGs. It removes true age differences between cohorts.
- ComBat with age as a covariate. It injects label information into the corrected matrix.
- Pre-trained methylation foundation models (CpGPT, MethylGPT) as blend members. Their
  pre-training data are public GEO studies and very likely include our held-out cohorts.
- Graph out-of-distribution methods that search for invariant subgraphs (DIR, GIL, CIGA, EERM).
  They assume a shift in structure; our shift is in node features on one fixed topology.
