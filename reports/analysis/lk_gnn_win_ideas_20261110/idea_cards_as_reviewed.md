# Idea cards as reviewed (2026-11-10)

These are the seven cards exactly as the reviewers saw them (T1-T7), with long lines wrapped.
They are kept as a record. They contain errors that the reviews found: see `reviews.md`.
The corrected text and the outcome are in `reports/plan/gnn_win_ideas.md`, which uses W IDs:
T1 = W1, T2 = W4, T3 = W3, T4 = W7, T5 = W6, T6 = W8, T7 = W2.

Original title of the cards:

Idea cards (draft for adversarial review, 2026-11-10)

These six cards are the top candidates for "a GNN that beats ElasticNet under leave-study-out".
They are drafts. Each card must survive three checks: (1) it does not repeat what was already
tried (E1-E16 on branch ac/enet-support, the P1-P7 runs, the earlier input-idea runs) or what the
approved push plan already contains; (2) it has no leakage and fits the protocol; (3) it has a real
mechanism by which it could beat ElasticNet.

Shared facts (see the sources named in the review prompt):
- Test (P1, 10 seeds, LSO): same-run 2,000-CpG ElasticNet cohort-mean MAE 3.945, pooled 3.353.
  MLP 4.577 / 4.158, GCN 4.942 / 4.416, GCN without edges 4.913 / 4.576 (cohort-mean / pooled).
- Development (15 inner units, not test): MLP on ElasticNet's support S 3.60 vs ElasticNet 3.69
  (pooled-MAE selector) or 3.73 vs 3.76 (cohort selector). GCN on S without edges 4.16.
- Push plan (F1a, binding): R* = one tuned GCN/GIN/GraphSAGE with a linear skip; primary graph fixed
  to the P1 rule (|r| >= 0.45, at most 10 partners); raw beta values are primary, quantile
  normalization is secondary; other graphs form labeled secondary families; H* = R* blended with the
  matched ElasticNet, compared with H_MLP; nested test on 10 outer folds; F1b (grids) still open;
  F2 on Nov 20.

---

## T1. S-anchored compact GNN (ElasticNet-exact start, shared correction head)

Design
- Nodes: ElasticNet's support S (about 460 CpGs), re-fit inside every inner rotation. Edges: the P1
  rule applied to S (primary arm), with rewired / ER / empty controls.
- Output: y = ElasticNet prediction (native solver, kept exact as an offset)
  + sum over v in S of a_v * delta_v, with a_v the ElasticNet coefficient of CpG v.
- delta_v = g(z_v, m_v, d_v): ONE small network g shared by all nodes; z_v is the standardized beta;
  m_v is the aggregated message from neighbours; d_v are fixed node descriptors computed on fitting
  rows only (ElasticNet coefficient, mean, SD, sign and size of the age correlation, between-study
  variance share). The last layer of g starts at zero, so the model equals ElasticNet at step 0.
- No free per-node embedding table and no per-node readout matrix (today: 2 x 2,000 x 32 values).
- Training target: cross-fitted ElasticNet residuals (the existing "enet+" path), 3 inner rotations,
  3-seed ensemble. The same head without edges is the "no edges" arm; "enet+mlp" on S is the
  same-input MLP control.

Claimed mechanism
- It removes two measured non-graph deficits: (a) Adam-trained linear parts do not reach
  ElasticNet's optimum (E5); (b) the GNN's identity embedding and readout cost accuracy even without
  edges (GCN on S without edges 4.16 vs MLP on S 3.73, development).
- g is fitted on about 460 x 4,900 (CpG, sample) pairs, not on 4,900 rows, so a correction rule that
  is shared across CpGs can be learned with a few thousand parameters.
- Expected size: parity with ElasticNet plus at most the small nonlinear gain seen for the MLP on S.

Known overlap
- "ElasticNet + cross-fitted residual GCN" was tried on 2,000 CpGs with the free-embedding model:
  validation chose "no correction" in 13 of 15 LSO fits. E1 tried per-anchor gates into the MLP on
  S.
- The plan's G3 family already has ElasticNet-offset and skip-initialised rows at k = 1000-5000.
- New here: S as the node set, the shared descriptor-conditioned head, no free identity tables.

Protocol fit: GCN/GIN/SAGE-style layer with the P1 graph rule and the ElasticNet anchor, so it could
be a primary G3 row if F1b accepts "node set = S" and the shared head as grid levels.

---

## T2. Reference-anchor offset graph ("RefNorm"): messages from age-invariant reference CpGs

Design
- Two node types. Clock nodes: S (or the 2,000 screened CpGs). Reference nodes: R CpGs taken from
  the
  180,335-CpG panel OUTSIDE the age screen, chosen on fitting rows only: near-zero within-study age
  correlation, low missingness, spread over the range of mean beta values (and over probe design
  types if the annotation has them).
- Edges: reference -> clock, k nearest references in a "technical" space. Variant (a): descriptors
  (mean beta, SD, design type). Variant (b): similarity of age-adjusted study-mean offsets across
  the fitting cohorts ("co-offset" graph).
- Message: the reference's deviation from its fitting mean, in SD units. Aggregation: mean or
  attention. Update: z~_v = z_v - c(z_v, m_v, d_v), with ONE shared correction function c.
- Two-stage fit. Stage 1 fits c WITHOUT the age loss: it predicts the age-residualized value of
  each clock CpG from its references on fitting rows (a nuisance regression). Stage 2 fits the clock
  (native ElasticNet, the MLP on S, or the T1 head) on the corrected values z~. So the age loss
  cannot use the references as a study fingerprint.
- Single-sample at test time: each test sample is corrected from its own reference values only.

Claimed mechanism
- The main nuisance is a study-level offset shared by technically similar probes. References carry
  the sample's technical state but, by selection, no age signal. Subtracting what they predict
  removes offset from the clock CpGs without removing age signal.
- This avoids the failure of the teammate's test "value minus co-methylation neighbour mean" (MLP on
  S 3.71 -> 5.66), where the neighbours were age-related partners inside the age screen.
- Weight sharing fits the physics: array chemistry acts by probe class, so one shared rule can be
  learned from all CpGs, while age effects stay per-CpG in the readout. ElasticNet cannot share a
  rule across CpGs, and level-dependent (nonlinear) corrections are outside its class.

Evidence offered
- Development: 65-73% of co-methylation neighbour-mean variance is between-study.
- Literature: Horvath (2013) normalizes each sample to a gold standard; RUV methods remove unwanted
  variation with negative-control features; preprocessing changes clock outputs by years.
- Earlier exploratory run (chosen after seeing LSO test folds, so secondary): per-sample quantile
  normalization changed ElasticNet's pooled LSO MAE from 3.419 to 3.106 (3 seeds), but the benchmark
  healthy controls did not confirm it for ElasticNet (-0.03 [-0.37, +0.19]).

Controls
- Rewired reference edges (random references, same count: only a global offset can cancel).
- Global low-rank control: the top 2-5 principal components of the reference deviations given to
  ElasticNet and to the MLP as extra inputs (RUV-style global factors, no graph). Functional
  normalization (Fortin et al. 2014) needs only 2 control-probe components, so technical variation
  may be low rank, and then local messages add nothing over global factors.
- Global quantile normalization. Dense ridge from all references (no graph).
- Same-input ElasticNet and MLP (clock CpGs plus reference summaries). No edges.
- Go / no-go diagnostics first (CPU, inner development units only, never test):
  D1 oracle ceiling: subtract each development cohort's mean ElasticNet residual (uses its ages, so
  it is a ceiling, not a method); if cohort-mean MAE drops by less than about 0.2 years, stop.
  D2 predictability: across cross-fitted cohorts, is the cohort's mean ElasticNet residual predicted
  by a few reference-offset components (leave-cohort-out R^2)? If about zero, stop.
  D3 rank: do 2-5 components explain most of the (cohort x CpG) matrix of age-adjusted cohort means?
  If yes, a global factor model is enough and the graph version is unlikely to add anything.
  D4 between-cohort variance share of S before and after the correction, real vs rewired.

Protocol fit: a new graph family, so "secondary" under F1a unless Leonardo amends the protocol
before
any S2 result. Its motivation overlaps with the test-informed quantile-normalization finding.

---

## T3. Blend by design: a neural partner whose errors differ from ElasticNet's

Design
- Keep H* = w * R* + (1 - w) * matched ElasticNet, w chosen on inner predictions (as planned).
- Make the neural partner different on purpose: (a) fit it on the complement panel (screened CpGs
  that are NOT in S), or (b) fit it with the cohort-balanced Huber loss, or (c) both. Pick the
  variant by the inner blend score, not by the partner's own score.
- First step, no training: on existing inner predictions, compute the error correlation rho between
  ElasticNet and each neural model and the ratio of error SDs; a blend can only help if
  rho < SD(ElasticNet error) / SD(partner error).
- Always report H_MLP built the same way.

Claimed mechanism: variance reduction from averaging two predictors with partly independent errors.
AltumAge reports 3.194 (network) and 3.204 (its ElasticNet) vs 2.934 for their average
(leave-one-dataset-out, pooled MAE, pan-tissue). Errors shared by both models (a cohort offset in
the
inputs) do not cancel.

Known overlap: H* and H_MLP are already in the plan. New: choosing the partner for diversity, and
the
rho check before training. A blend win without a gap to H_MLP is not a graph effect.

---

## T4. Study-robust training objective, given equally to ElasticNet, MLP and GNN

Design
- Neural models: loss = mean over cohorts of the cohort's Huber loss (cohort-balanced, already a
  planned knob) + lambda * variance over cohorts of the cohort mean residual (a V-REx-style penalty
  on cohort bias).
- ElasticNet: anchor regression (Rothenhaeusler et al. 2021). Transform X and y with
  I - (1 - sqrt(gamma)) * P_cohort, then run the native ElasticNet; gamma > 1 penalizes residuals
  that correlate with cohort membership. gamma is chosen on inner validation cohorts.
- Same grid size for all clock types (matched budget).

- The penalty is computed on predictions for cohorts that the main weights did not see
  (cross-fitted, leave-cohort-out), or on a small anchored head. With many more CpGs than rows,
  training residuals of every cohort can be driven to zero, and then a penalty on training residuals
  is empty (Sagawa et al. 2020 make this point for group DRO).

Claimed mechanism: cohort-mean MAE punishes cohort bias. Penalizing cohort-mean residuals across
about 35 training cohorts should favour weights that are less sensitive to study offsets. Anchor
regression has a robustness guarantee for linear models under additive shifts.

Evidence against: WILDS PovertyMap (regression, held-out countries): ERM 0.45, CORAL 0.44, IRM 0.43,
Group DRO 0.39 (worst-group Pearson r). GOOD-ZINC (graph regression): gains of 2-5% of MAE, best
method differs per split. DomainBed and Wild-Tab: ERM is hard to beat. A cohort gives one offset
vector, so there are only about 35 observations of "what an offset looks like".

Known overlap: cohort weights and Huber loss are planned knobs. The cohort-bias penalty and the
anchor-regression ElasticNet are new. Nothing here uses a graph.

---

## T5. Cohort-aware test-time adaptation (transductive): a study node per cohort

Design
- Add one study node per cohort, linked to its samples. The study node pools unlabeled features of
  the cohort's samples: mean deviation of the age-invariant reference CpGs of T2 (not of clock CpGs,
  whose mean depends on the cohort's ages). It sends the pooled state back to each sample, where the
  T2 correction uses it together with the sample's own references.
- For a held-out cohort the study node is built from that cohort's unlabeled test samples.

Claimed mechanism: one sample gives a noisy estimate of the study offset; a cohort gives a precise
one. ElasticNet as used today sees one sample at a time.

Known issues: this is a different deployment setting (cohort-level, transductive). It uses test
features (never test ages). Per-cohort centring of clock CpGs would remove true age differences
between cohorts, so only age-invariant references may be pooled. ElasticNet with the same cohort
summary is the fair control and may capture the whole gain. The closest published design is the
context network of adaptive risk minimization (ARM-CML, Zhang et al. 2021); on its one regression
task (WILDS PovertyMap) the gain was inside the error bars (0.49 vs 0.45 for ERM).

---

## T6. Module graph with sub-clocks and a robust readout (from organ / cell-type clocks)

Design
- Bipartite graph CpG -> module. Modules from annotation or from published clock structure: for
  example Polycomb / PRC2 target islands, cell-type marker sets (EpiDISH / Salas references),
  published clock CpG modules, genes or pathways. A second level module -> system is optional.
- One pooling step CpG -> module gives a module "sub-clock" age (a small ElasticNet per module,
  fitted
  with the native solver). Readout: robust aggregation over modules per sample (weights from each
  module's deviation from the consensus, or a trimmed mean), blended with the full ElasticNet.
- Control: random modules with the same sizes; ElasticNet stacking of the same sub-clock outputs.

Claimed mechanism: if a study offset corrupts only some modules, a per-sample robust readout can
down-weight them. A linear model has fixed weights and cannot do this. Organ-specific and
system-specific clocks (Oh et al. 2023; Sehgal et al. 2025) use the same sub-clock-then-combine
structure, and the teammate's "Direction B" proposes a module bottleneck.

Known issues: sub-clocks are weaker than one joint ElasticNet; STRING and composition structure did
not help in E11-E12; random modules may do as well as real ones. Literature read for this session:
no source shows that module or sub-clock structure lowers chronological-age error across studies
compared with one ElasticNet on the same data. PC clocks improve replicate agreement but their
authors say batch effects that move many CpGs still move them. PathwayAge (two-stage, pathways)
reports MAE 2.11-6.84 years on 15 unseen blood cohorts but has no same-data ElasticNet and no
random-pathway control. XAI-AGE reports 2.83 vs 3.0 years for an ElasticNet on a mixed split, and a
dense network did better. Composition is useful age signal in blood (Tong et al. 2024: about 39% of
R2 with the naive / memory split), so modules that remove it should lose accuracy.

---

## T7. Cohort-rotation ensemble: average base models that were each stopped on a different held-out
cohort group

Design
- Per outer fold, the outer-training cohorts are already split into cohort groups (whole cohorts).
- For each of K rotations (K = 3, as in the plan's inner CV): fit the model on the other groups and
  choose its epoch (or ElasticNet alpha) on the held-out group. Keep that fitted model.
- Final clock = unweighted mean of the predictions of the K rotation models x 3 model seeds
  (averaged in years). No refit on all rows. No weights are learned for the average.
- The same procedure for the ElasticNet (K alpha choices, K models), the MLP and the GNN, so the
  budget stays matched. Config selection (nested) still uses inner scores only.

Claimed mechanism
- Selection noise is large here. P1 chooses the epoch on one cohort group, which holds 1-10 cohorts
  and in 3 of 50 folds is one cohort alone (GSE147740). The teammate's E2 found that validation
  gains
  often reverse on the scoring cohorts. Identical-seed GCN fits differ by 0.16 +- 0.32 years in
  pooled
  MAE and by up to 3.2 years in one fold. Averaging models that were stopped on different cohorts
  and
  started from different seeds removes part of this variance.
- Neural fits have far more fit-to-fit variance than the deterministic ElasticNet, so they should
  gain
  more from the same averaging. This can narrow the gap; alone it need not close it.
- Published support: the winning entry of the Biomarkers of Aging Challenge (chronological age, 500
  unseen blood samples, MAE 2.45 years) was an unweighted mean of small networks with a linear skip,
  each trained with one data set held out. TabM (Gorishniy et al. 2025) ranks MLP ensembles above
  attention and retrieval models on tabular data.

Known overlap
- The plan already makes every clock a 3-model-seed ensemble and uses 3 inner rotations to SELECT
  configs. New here: the rotation models themselves are the final ensemble members, each stopped on
  a
  different held-out cohort group. Each member sees fewer training rows (2/3 of the outer-training
  cohorts with K = 3).
- Not a graph mechanism. The graph controls (rewired, ER, empty) and the MLP get the same ensemble.

Protocol fit: F1a fixes "every clock is a 3-model-seed ensemble" with matched procedures, so
changing
the ensemble definition needs Leonardo's decision before any S2 result is seen. Cost: no extra
training if the inner-rotation models of the chosen config are saved and reused; otherwise the final
stage costs K times more for every arm.
