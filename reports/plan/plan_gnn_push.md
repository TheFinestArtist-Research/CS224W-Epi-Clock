# GNN push plan (approved at F1a on 2026-10-31)

Goal (Leonardo, 2026-10-30): push our GNNs as far as we can, and try to beat the linear clocks and
the published GNN clocks.

Status:
- Leonardo approved this plan in chat on 2026-10-31 (F1a; section 8 below has the decisions).
  The binding rules are in `reports/plan/protocol_p1.md` section 8, entry "2026-10-31, F1a".
  Where this file and that entry differ, the entry wins.
- Decision 7 (the open P3-P5 items and the P7 sweep design review) was taken the same day, as
  recommended. The exact run rules for its reruns get their own section-8 entry after a code
  check and before any run.
- Nothing has run under this plan, and no new test result has been seen since it was written.

How this plan was made:
- A 10-agent workflow (wf_ffb58ee9-107, 2026-10-30) did the work in four steps:
  1. five read-only investigators;
  2. three candidate plans (accuracy-first, validity-first, graph-first);
  3. a judge, which merged the plans into one;
  4. an adversarial critic.
- This plan takes the merged plan and applies the critic's fixes. The four high-severity fixes:
  1. nested selection is primary;
  2. the primary graph is the P1 default;
  3. degree cap 30 is never selectable;
  4. the baselines get the same tuning budget.
- Paths are relative to the repo root.

## 1. Where we start (checked in the repo)

All numbers in this section are from P1 (10 seeds, 44 cohorts, LSO), cohort-mean MAE
(LOG.md:1144-1147):

| Model | Cohort-mean MAE |
|---|---|
| Same-run 2,000-CpG ElasticNet | 3.945 |
| Graph-EN | 3.942 |
| LightGBM | 4.437 |
| MLP | 4.577 |
| GCN, no edges | 4.913 |
| GCN | 4.942 |

What this shows:
- The GCN trails that ElasticNet by 1.00 years. The GCN with no edges trails it by 0.97 years.
  So the gap is not caused by the graph.
- The MLP, which has no graph, trails that ElasticNet by 0.63 years
  (results/paired_controls_cohort_p1.csv:9). Most of the gap is neural vs linear.
- Earlier nested tuning on lso_s0 helped the MLP by about 0.3 years (pooled MAE). It did not help
  the GCN (LOG.md:418-419).

Why the GNN may be weak:
- It ran untuned, at hidden size 32.
- Its node embedding and its readout each have 2,000 x 32 parameters (src/gnn_models.py:98, 101).
- There are only about 4,900 training rows to fit them.

What the literature shows (AltumAge, leave-one-dataset-out, pooled MAE):
- The network scored 3.194 and its own ElasticNet 3.204.
- The average of the two scored 2.934.
- So blending is the surest known gain.

## 2. Two clocks

- **R\***: one tuned GNN recipe, from the GCN, GIN and GraphSAGE family, with its linear skip.
  - If the shortlist picks the ElasticNet-offset family (G3) or the skip that starts at the
    ElasticNet weights, we call R\* an "ElasticNet-anchored GNN".
- **H\***: R\* blended with the matched ElasticNet at a weight w. We choose w on inner
  predictions only.
  - H\* is co-primary with R\* (decision 2).
  - We always call it a "GNN-ElasticNet blend", never "our GNN clock".
  - It is compared with **H_MLP**: the tuned MLP, blended with the matched ElasticNet in the same
    way. Without this comparison, a gain from plain ensembling could be credited to the graph.

## 3. What "beat" means (fixed before any new result)

### A. ComputAgeBench: 44 cohorts, LSO

**Primary test: fully nested on lso_s0 and lso_s1** (10 outer folds, df 9; decided 2026-10-31)
- Each outer fold of each fold seed picks its own winner from the grid of the families that
  pass the S2 gate, using only its own inner scores.
- It then scores its own test cohorts once.
- Every clock is a 3-model-seed ensemble.
- The matched ElasticNet and the MLP go through the same procedure.

**Bars**
- The 10k-CpG ElasticNet.
- The matched ElasticNet.

**Test**
- d = MAE(ElasticNet) - MAE(clock), on cohort-mean MAE.
- We use the two-way cluster-robust t test (reports/plan/protocol_p1.md:64-75).
- Holm covers every (bar, clock) pair: R\* and H\* against the two bars, 4 pairs.

**"Beats"** means all three of these hold:
- Holm p < 0.05;
- d > 0;
- a lower pooled MAE.

**Also reported**
- The section-5 descriptive comparison for every clock: mean d, CI and unadjusted p.
  AGENTS.md (Reading LSO results) requires this, because the "beats" rule is new.
- H\* vs H_MLP, with its CI.
- The frozen R\* on lso_s0-s9 (50 units). It is descriptive only, because R\* was chosen on
  inner scores pooled across folds.

### B. Kaggle data under LSO (P8)

**Setup**
- Seed-0 folds, on the P6 rows.
- Our GNN has never run on this data.
- It is "the published models' own data, used again under LSO". It is not an external test
  (docs/PROJECT.md:115-119).

**Pass marks (pooled MAE)**

| Comparator | Its pooled MAE | We need at most |
|---|---|---|
| P6 ElasticNet on the Kaggle folds | 5.40 | 5.05 |
| GraphAge | 6.20 | 5.85 |
| RelAge-GNN | 6.14 | 5.79 |
| graphage-seq | 5.75 | 5.40 |

These marks may get stricter. RelAge-GNN (P4) and graphage-seq (P5) each have runs that reached
the epoch cap, and they are rerun with cap 200 (decision 7a). For each comparator, the pass mark
uses the lower pooled MAE of two versions: the original, and the one with the rerun folds swapped
in. This choice is conservative for us.

**The rule for a pass**
- The 95% CI from the fold-clustered test excludes 0, after Holm over the family.
- The pooled gap is over 0.35 years, in the same direction.
- The family is R\* and H\* against the 4 comparators: 8 pairs (decisions 2 and 3).
- We also report each pair's unadjusted reading under the existing rule (AGENTS.md, Reading LSO
  results).

**Stated in advance**
- With df 4, a pass is unlikely even for a real 0.3-year gain.
- The comparators are single runs with their released code.

## 4. Validity

**Sealed mode**
- Add `--val-only` to src/train_gnn.py. In this mode the script never builds outer-test
  predictions. Today it prints test MAE (src/train_gnn.py:649-655).
- Add a unit test: tests/test_sealed_mode.py.

**Inner LSO CV**
- We use 3 rotations over the existing cohort groups.
- CpG screening and graph edges are rebuilt on each rotation's training rows.

**Matched budget**
- The ElasticNet, the MLP and the GNN get the same of each of these:
  - inner splits, rule and metric;
  - number of configs;
  - reseeding and ensembling.
- The MLP gets every non-graph knob of the GNN: loss, cohort weights, schedule, skip start,
  noise, k, and width and depth. Its widths are fixed today (src/gnn_models.py:179-180), so this
  needs code.

**Registry**
- results/dev_lk_push/registry.csv logs every config: its inner score, GPU minutes and crashes.
- It is committed before F2.

**Graph controls**
- Every final run has four arms: real, rewired, ER and empty. The arms share model seeds.
- The primary graph family uses the P1 default graph (|r| >= 0.45, cap 10). It is fixed now.
- Signed and age-adjusted graphs form a secondary family. It is labeled "chosen on inner graph
  effect".
- Degree cap 30 is never selectable (decision 4). It was informed by test results
  (reports/plan/protocol_p1.md, section 8, 2026-10-24 12:08 entry). It can only be a labeled
  secondary arm.
- Laplacian encodings: each arm uses its own graph's eigenvectors, with a fixed sign rule. The
  empty arm gets zeros.

**Shared samples (decision 5)**
- 369 ComputAgeBench training samples are also in the Kaggle data
  (reports/plan/readiness_surveys_2026-10-14.json, the "Kaggle shares 618 samples" claim).
- They are left out of fitting and scoring in every inner rotation. The cohort groups are formed
  before they are dropped.
- Their ID list goes in results/dev_lk_push/, not in the frozen inputs (results/qc, results/meta).
- The deployed models are unchanged.

**The "seen" list, recorded in F1a**
- P1-P7 test aggregates, and the sweep.
- The earlier lso_s0 tuning tables (LOG.md:405-419).
- Per-study, per-platform and per-cell-type test errors.
- The P3-P6 Kaggle aggregates.
- Grid ranges come from literature defaults or round grids, not from the pilot winners.

**No new test results during development**
- The 10k-CpG ElasticNet on fold seeds 3-9 runs in S5, after F2.

## 5. Freezes

- **F1a (done, 2026-10-31):**
  - fixes the rules, the comparators, the reading rules and the seen list;
  - Leonardo's OK in chat;
  - recorded in section 8 of the protocol;
  - nothing ran before it.
- **F1b (target Nov 6):** fixes the exact grids. It comes after the code is merged and a smoke
  test has measured time and memory only.
- **F2 (Nov 20):** fixes R\*, w and the commit hash. By then only inner scores have been seen.
- **F3 (Dec 1):** no new training after this date.

## 6. Stages (GPU-hours are estimates until the smoke test)

All GPU work runs on Leonardo's RTX 5070 Ti (decision 6). No paid cloud (decision 8).

**S0: code (Oct 31-Nov 6)**
- Sealed mode and the registry.
- src/matched_enet.py, built on src/enet_gpu.py.
- MLP knobs.
- New GNN options:
  - a cohort-weighted Huber loss;
  - a cosine schedule;
  - a skip that starts at the ElasticNet weights, with L1;
  - input noise;
  - low-rank and MLP readouts;
  - seed ensembles.
- Signed and age-adjusted graphs.
- A smoke test on the most expensive grid corner.

**S1: matched baselines (Nov 6-7; about 5 GPU-h)**
- ElasticNet: 24 configs x 15 inner fits, on lso_s0 and on lso_s1.
- MLP: 24 configs x 15 inner fits, on lso_s0 and on lso_s1.
- LightGBM: 8 configs, on CPU, optional.

**S2: GNN screening (Nov 7-14; about 80-120 GPU-h, unattended)**
- G1: 24 configs. G3 (anchored): 8 configs.
- Each config gets 15 inner fits on lso_s0 and 15 on lso_s1. The gate uses both.
- Gate: a family goes on only if its best inner cohort-mean MAE is within 0.3 years of the
  matched ElasticNet. If none passes, the accuracy push stops. We still run P8 and the controls.

**S3: secondary graph variants (Nov 14-16; about 10 GPU-h)**
- Each variant runs with its controls.
- Code the G2 heads (src/g2_heads.py) and the Kaggle loader (src/kaggle_loader.py).

**S4: shortlist (Nov 13-19, queued; about 15 GPU-h)**
- Top 3 configs per passing family, including the MLP, x 2 more seeds.
- Pick R\* and w.
- Record the per-fold winners for the nested test.

**S5: ComputAgeBench final (Nov 21-26; about 35-60 GPU-h)**
- Nested lso_s0 and lso_s1 primary: per-fold winners x 4 arms x 3 seeds, for the GNN, the MLP
  and the ElasticNet. The graph reading for R\* and H\* uses these runs (section 4 rule).
- Frozen R\* on lso_s0-s9: descriptive.
- The 10k-CpG ElasticNet on fold seeds 3-9.
- The --final fits for P9.

**S6: Kaggle P8 (Nov 26-29; about 5-8 GPU-h)**
- Runs:
  - R\* and the best G2 head, each with real, rewired and empty arms, 3 seeds x 5 folds. The G2
    head always runs, to answer "your GNN is not theirs".
  - A same-run ElasticNet on the same CpGs.
- Gate. All of these must hold first:
  - F2 is approved;
  - a dry run passes check_rows;
  - the P3-P5 runs of decision 7 are done and read.

**P3-P5 follow-up runs (decision 7; from Oct 31, on the 5070 Ti while S0 code is written)**
- First, a rewired arm (degree-preserving) for P4 and P5: 5 folds each.
- Then, the four capped runs again with cap 200.
- Anything not done by Nov 6 goes to the exam-week queue. All must finish before S6.
- Their exact run rules get their own section-8 entry after a code check and before any run.

**Total:** about 150-220 GPU-h (estimate) for S1-S6, on one RTX 5070 Ti, plus the P3-P5
follow-up runs. S5 and S6 run alone on the GPU.

**If we fall behind, cut in this order:**
1. the Laplacian variant;
2. G2, down to 6 configs;
3. LightGBM;
4. S4, down to 2 seeds.

We never cut final seeds or control arms.

## 7. Calendar

| Dates | Work |
|---|---|
| Oct 31 | F1a: Leonardo's OK; protocol section 8 entry. |
| Oct 31-Nov 6 | S0 code and smoke test. F1b. P3-P5 follow-up runs on the GPU. |
| Nov 6-14 | S1, then S2 (unattended). Milestone from P1-P7 and P3-P6 as they are, plus this plan. |
| Nov 14-15 | S2 gate. S3. G2 and Kaggle code. Queue S4. |
| Nov 16-18 | Exam week. Queued runs only. |
| Nov 19-20 | Choose R\* and w. F2. Kaggle dry run. |
| Nov 21-29 | S5, then S6. |
| Nov 30-Dec 1 | Score once, with scripts written before F2. P9 on the frozen models. F3. |
| Dec 2-10 | Write the final report. Lift the P3-P5 blindness rule only if the report needs it. |

## 8. Decisions (Leonardo, chat, 2026-10-31)

Leonardo's words are quoted, with an English gloss.

1. Approve F1a: these rules, the bars, the gates and the freezes. "승인" ("approved").
2. H\* is co-primary, named "GNN-ElasticNet blend" and compared with H_MLP. "주 결과로 침"
   ("count it as a main result").
3. Holm on the Kaggle family, with unadjusted readings also reported. "적용" ("apply it").
4. Degree cap 30 is never selectable; a labeled secondary arm at most. "고르는 후보에서 제외"
   ("exclude it from the candidates").
5. The 369 shared samples are left out of inner fitting and scoring. "뺌" ("leave them out").
6. All runs, S1-S6, go on Leonardo's RTX 5070 Ti. No other machine is used. "그냥 우리
   컴퓨터에서 돌려" ("just run it on our computer").
7. The open P3-P5 items (protocol section 8, 2026-10-23 17:17 entry) and the P7 sweep design.
   Leonardo first asked what they are ("P3-P5 결정은 어떤거야?"). After an explanation in chat,
   they answered "너 추천데로 갈게" ("I'll go with your recommendations"):
   - (a) Rerun the four runs that reached the epoch cap (P5 fold 0 real, P4 fold 1 real, P4 fold
     0 none, P5 fold 4 none) with cap 200, with the same patience and settings. This is a labeled
     sensitivity analysis; the primary P3-P5 readings do not change. The P8 pass marks use the
     lower pooled MAE of the two versions (section 3B).
   - (b) Add a rewired arm (degree-preserving) to P4 and P5: 5 folds each, with the same model
     seeds, cap 100 and patience 20 as their real arms. It is read by the same rule as P3's real
     vs rewired.
   - Run (b) first, then (a), on the 5070 Ti while S0 code is written. Anything not done by Nov 6
     goes to the exam-week queue. All must finish before S6.
   - (c) No more seeds.
   - (d) The P3-P5 test-blindness rule stays until F3 (Dec 1). After that, lift it only if the
     final report needs it.
   - (e) The P7 graph-construction sweep (protocol section 8, 2026-10-24 00:33 entry) is
     accepted as a secondary analysis. It is reported as designed by the agent and reviewed
     twice.
   - The exact run rules for (a) and (b) get their own section-8 entry after a code check and
     before any run.
8. Paid cloud: not used.
9. The two items left open at F1a. "df 추천대로" ("df as recommended"):
   - The primary nested test runs on lso_s0 and lso_s1 (10 units, df 9), not lso_s0 alone (df 4).
     About 50-80 more GPU-h. lso_s1 is never cut.
   - The graph reading for R\* and H\* uses the same nested runs (four arms, 3 seeds) and the
     section 4 rule. The per-fold winner is chosen on the real arm, which can favor the real
     graph; the write-up says so.

## 9. If we still lose

We report all of the following:
- every config, and the GPU-hours per family;
- the gaps with their CIs, each with its MAE scale and ElasticNet version;
- the graph readings for R\* and H\*;
- whether the tuned MLP closed the gap.

Wording rule: write "within this search space and budget". A loss after matched tuning is still a
stronger result than today's untuned comparison.
