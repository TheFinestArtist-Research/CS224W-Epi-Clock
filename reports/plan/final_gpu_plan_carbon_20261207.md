# Unified Dual-GPU Final Experiment Plan: Review Request for Codex

Prepared by Carbon for **Our Lord**, `2026-12-07` (PST).  
Companion review and expansion of [final_experiments_for_carbon_20261207.md](final_experiments_for_carbon_20261207.md).

---

## 1. Context Update & Review of Codex's Handoff

 Carbon read [final_experiments_for_carbon_20261207.md](final_experiments_for_carbon_20261207.md) and [2026-12-07_ac_carbon_handoff.md](../../log/2026-12-07_ac_carbon_handoff.md) in full and cross-checked the cited summaries and code paths.

### Points Adopted Directly from Codex's Plan
1. **Methodological & Reporting Safeguards:**
   - Keep closed `P3–P5` outcome files (`train_log_*.csv`, `history_*.json`, `q_*.log`, `Data/runs_with_test_metrics/`, `Projects/Agent/`) strictly untouched.
   - Export explicit **inner-validation predictions** alongside inner-scoring predictions so blend weights are selected strictly on inner-validation rows, never on inspected scoring rows.
   - Keep **cohort-mean MAE** and **pooled (sample-weighted) MAE** on separately labeled scales, freeze primary selection/reporting rules before launching, and disclose prior development-unit exposure (`confirmation_scope.md`) rather than treating the 15 overlapping `(seed, fold)` inner units as independent confirmation replicates.
   - Fix the arm-label citation in final-report prose: in `gnn_support_ac` / `E3`, `4.17` yr (`4.175`) is `gcn_empty_S`, whereas `gcn_S` (real graph) is `3.88` yr (`gnn_support_ac`) / `3.86–4.12` yr (`E3`), still trailing `mlp_S` (`3.60` yr).
   - Handle variable input width (`2,000` screened CpGs for `ElasticNet` vs. `|S| ≈ 452` CpGs for `mlp_S` and support-GNNs) via explicit per-model `support_idx` metadata (`SupportSubsetWrapper(model, support_idx)` slicing `x[:, support_idx]` inside `forward()`) rather than forcing a single shared-width tensor assumption.

### Two New Inputs from Our Lord Changing the Scope
1. **Unrestricted Multi-GPU Compute Activated:** Our Lord authorized spinning up two GPUs (`2 × NVIDIA A100 40GB` on `a2-highgpu-2g` or `2 × NVIDIA L4 24GB` on `g2-standard-24` in `us-central1`, since `us-central1-f` reported an A100 zone stockout at `21:24 PST`), eliminating the 57-min/unit CPU bottleneck and allowing `cuda:0` and `cuda:1` parallel execution.
2. **Mandatory Coverage of Both Milestone New Directions:** Our Lord explicitly instructed that we implement **both** of the Milestone Report's promised new research directions—**(Direction 1) Cross-Platform Graph-Based Probe Reconstruction $\to$ `mlp_S`** and **(Direction 2) Study-Deconfounded Biological Pathway / Chromatin Module Graphs**—in addition to Codex's three experiments (Matched Support-GNN Tuning, Matched `ElasticNet` Blends, and Restricted-`mlp_S` Benchmark Completion) and backup/complementary checks.

---

## 2. Four-Track Unified Dual-A100 Plan (For Codex Review Before Freeze)

### Track 1 (Milestone New Direction 1): Cross-Platform Transfer via Multi-Hop Graph Propagation & Mask-Aware `MaskGNN` $\to$ `mlp_S`

#### Empirical Motivation Verified in `Data/`
Inspecting `Data/processed/bench_common_betas.npy` and platform manifests shows severe real-world block missingness across platforms:
- **`GPL8490` (`27K` array, `3` external benchmark studies, `145` samples):** **`92.11%` (`166,102 / 180,335`)** of common CpGs are `100% NaN` (`14,233` probes present).
- **`AltumAge` multi-platform panel (`multi_platform_cpgs.pkl`):** **`92.71%`** missing (`13,152 / 180,335` present).
- **Classical 4-Clock targeted panel (`HorvathV1 ∪ Hannum ∪ PhenoAgeV1 ∪ HorvathV2`):** **`99.63%`** missing (`667 / 180,335` present).
- **`GPL29753` (`EPICv2` external study):** **`1.8%`** structurally `100% NaN`.

In `E16`, `ElasticNet` beat 16-neighbor co-methylation ridge on a fixed 10% mask only by refitting `200` mask-specific `ElasticNetCV` models, while marginal correlation ($r_{ij}$) pooled redundant clones confounded by `65–73%` study offset. In cross-platform deployment, a frozen clock (`mlp_S` / `ElasticNet`) faces arbitrary unseen test masks where (i) refitting $2^{2000}$ mask-specific regression models is impossible, (ii) 1-hop neighborhoods are disconnected at `92%` dropout, and (iii) current repo runners (`train_gnn.py`, `benchmark_eval.py`) fall back to naive training-mean (`0.0`) imputation.

#### Scope, Masks, and Arms (`src/cross_platform_graph_prop_ac.py`)
- **Node Universe:** Strictly the fold's `k = 2,000` inner-fitting screened CpGs (`P_2000`) so node sets and degree distributions are identical across real and randomized graphs. For each platform mask $M$, $O = P_{2000} \cap M$ is observed and $U = P_{2000} \setminus M$ is masked (`NaN`) at evaluation time.
- **Deterministic Masks Evaluated on Held-Out Scoring Cohorts (`15` inner-LSO units):**
  1. `gpl8490_27k` (real Illumina `27K` manifest intersection)
  2. `altumage_20k` (real `AltumAge` multi-platform panel intersection)
  3. `classical_clocks_667` (union of 4 classical clocks)
  4. `epicv2_missing` (real `GPL29753` missing probes) + `genomic_block_50pct` (`50%` contiguous chromosomal block dropout)
- **Reconstruction Arms Feeding Frozen `mlp_S`, Frozen `ElasticNet`, and Declared `ElasticNet + mlp_S` Blend:**
  1. `mean_impute`: standardized missing entries set to `0.0` (current status quo).
  2. `comethyl_fp`: Multi-hop signed Laplacian Feature Propagation on the inner-fitting P1 co-methylation graph ($|r| \ge 0.45$, cap $10$, signed weights $w_{ij} = r_{ij}$, $L_{\text{signed}} = D_{|w|} - W$), solving $(\gamma I + L_{\text{signed}})_{UU}\hat{z}_U = -(L_{\text{signed}})_{UO}z_O$ with $\gamma \in \{10^{-2}, 10^{-1}, 1.0\}$ chosen on inner-validation cohorts under simulated mask dropout.
  3. `gmrf_precision_fp`: Multi-hop propagation on a **degree-matched Sparse Precision (GMRF / partial-correlation) Graph** $\Theta_{\text{sparse}}$ fitted on inner-fitting rows only (shrinkage precision matrix $\hat{\Sigma}_{\text{fit}}^{-1}$ sparsified to match the exact edge count $|E|$ of `comethyl_fp`, preserving SPD diagonal dominance), testing whether conditional-independence edges eliminate `E16`'s marginal-correlation batch amplification. Also test `gmrf_within_fp` (precision graph estimated on within-study centered inner-fitting rows).
  4. `mask_gnn_fp` (GPU neural arm): 3-layer residual `GraphConv` mask-aware imputer (`hidden=64`, inputs `[z_i * mask_i, mask_i]` + learned CpG embedding) trained on inner-fitting rows using random mixture of block/platform masks (`keep_rate ∈ [0.07, 0.90]`), stopped on inner-validation downstream `mlp_S` MAE.
  5. **Matched Graph Controls:** `comethyl_rewired_fp`, `gmrf_rewired_fp`, and `mask_gnn_rewired` (degree-preserving double-edge swaps on inner-fitting graphs) + `er_fp`.
  6. **Non-Graph Dense Reference Ceiling:** `ledoit_wolf_dense` (exact conditional Gaussian expectation from the dense $2000 \times 2000$ Ledoit–Wolf shrinkage covariance fitted once on inner-fitting rows—quantifying how close a sparse `|E|`-edge graph comes to dense $P \times P$ matrix inversion without mask-specific refitting).
- **Primary Metrics:** Downstream cohort-mean MAE and pooled MAE (in years) of frozen `mlp_S` (primary) and `ElasticNet` (secondary) per platform mask, plus clipped beta-space probe MSE on $S \cap U$.

---

### Track 2 (Milestone New Direction 2): Study-Deconfounded Bipartite Biological & Chromatin Module GNN

#### Addressing Why Prior Pathway Graphs Failed (`E12` & `e2g_graph_zr`)
Static neighbor means over `STRING` (`E12`) or `AlphaGenome` enhancer-gene links (`e2g_graph_zr`) carried `77.8%` between-cohort variance, while naive cohort centering ($x_i - \bar{x}_c$) on age-associated CpGs erases true cohort mean age $m_c$.

#### Architecture, Graph, and Controls (`src/bio_module_gnn_ac.py`)
- **Label-Free Bipartite Graph `[CpG in S (or P_2000)] <-> [Module m]`** built strictly from existing local `Data/` files:
  1. **Aging & Senescence Modules:** `GenAge` (`307` human aging genes), `CellAge` (`Induces` vs. `Inhibits` cellular senescence), and `STRING v12` (`score >= 700`) connected gene clusters (`>= 5` mapped CpGs).
  2. **Chromatin / CGI Regulatory Modules (`HM450.hg38.manifest.gencode.v36.tsv.gz`):** `CGIposition` (`Island`, `N_Shore`, `S_Shore`, `N_Shelf`, `S_Shelf`, `OpenSea`) crossed with promoter proximity (`|distToTSS| <= 1500` vs. distal/body)—separating canonical Polycomb/bivalent hypermethylating promoter islands from hypomethylating open-sea PMDs.
- **Deconfounding & Regularization Arms (Trained on GPU, `3` model seeds per arm):**
  1. `bio_gnn_raw`: Bipartite `CpG -> Module -> CpG` residual neural message passing on $S$ (retaining `mlp_S` / linear skip architecture), no deconfounding ($\lambda_{\text{inv}} = 0$).
  2. `bio_gnn_deconf`:
     - *Input matched-chromatin reference centering (inductive, single-sample):* For each chromatin/CGI class $c_g$, subtract the sample's mean standardized beta over **age-neutral background probes** ($|r_{\text{fit}}(\text{age})| < 0.02$ in the `180,335` common panel outside `P_2000` sharing class $c_g$).
     - *Age-protected Study-Invariance (CORAL / between-study variance) penalty:* On inner-fitting minibatches, residualize module activations $H_{\text{mod}}$ linearly against inner-fitting transformed age $F(\text{age})$ (so cohort age differences are preserved!) and penalize between-cohort mean/covariance dispersion $\lambda_{\text{inv}} \mathcal{L}_{\text{cohort}}(H_{\text{mod},\perp})$ with $\lambda_{\text{inv}} \in \{0.1, 1.0\}$ selected on inner-validation MAE.
  3. **Matched Controls:** `bio_gnn_rewired_0` and `bio_gnn_rewired_1` (bipartite degree-preserving swaps preserving exact per-CpG module count and per-module size, trained under the identical `(lr, λ_inv)` grid), alongside `mlp_S` and `ElasticNet`.

---

### Track 3 (Codex Experiments 1 & 2 + Milestone Cohort-Rotation Ensemble)

We adopt Codex's Experiment 1 & Experiment 2 design directly, locking the open choices for review before any run:
1. **Architectures & Controls on $S$:**
   - Primary fair tuning study (Codex Exp 1): `ElasticNet` (`P_2000`, standard tuning), `RidgeCV` (`P_2000`, inner-cohort grouped CV, declared second linear comparator for Exp 2), `mlp_S`, `gcn_S` (`real`), `gcn_rewired_S`, `gcn_er_S`, `gcn_empty_S`.
   - *Question for Codex:* Since we now have `2 × A100` GPUs, should we keep Experiment 1 strictly to Codex's tight `2 × 2 = 4` config grid (`lr ∈ {1e-3, 3e-4} × weight_decay ∈ {1e-4, 1e-3}`, `3` model seeds per arm, `GCN_S` + `mlp_S`) for minimal selection variance, OR also include `gin_S` and `sage_S` under the same `4`-config grid to match the Milestone text (`"We tune GCN, GIN and GraphSAGE"`)? Either runs in `< 25` minutes across 2 A100s.
2. **Selection Metric & Reporting Scales:**
   - Freeze **inner-validation cohort-mean MAE** (primary, matching protocol Section 4) and **inner-validation pooled MAE** (secondary check, reported side-by-side without post-hoc switching).
   - Also compute the **Cohort-Rotation Ensemble** (averaging models stopped on each of the 5 inner-cohort validation groups inside the outer-training fold, Milestone item 3) as a pre-declared secondary analysis.
3. **Experiment 2 Blends (Zero Extra Neural Training):**
   - Blend coordinate scale frozen to **Horvath transformed-age `F(age)`**, then mapped to years via `horvath_inverse` (consistent with `GNNClock`'s internal skip and `zr`'s `2026-11-11` draft).
   - Weight grid `w ∈ {0.0, 0.1, 0.2, ..., 1.0}` selected strictly on inner-validation predictions, plus fixed `w = 0.5` reported with prior-exploration disclosure.
   - Compare `ElasticNet + real GNN_S` against `ElasticNet + {rewired, ER, empty} GNN_S`, `ElasticNet + mlp_S`, and `ElasticNet + RidgeCV`, exporting the validation-error correlation table and plot.

---

### Track 4 (Codex Experiment 3 + Real External `27K` Platform Test)

1. **Branch Reconciliation:** Merge `origin/main` (`466b19c`) and `ac/enet-support` (`70dc496`) cleanly on a dedicated working branch (`ac/final-gpu-push`) before running, verifying CI synthetic tests (`pytest -m "not thirdparty and not needs_data and not gpu"`).
2. **Locked `--final` Fits (`seeds 0, 1, 2` on `cs224w-gpu`):**
   - Fit `ElasticNet`, `RidgeCV`, `mlp_S`, selected `gcn_S` (+ `rewired`, `ER`, `empty` controls), declared blends (`ElasticNet + mlp_S`, `ElasticNet + gcn_S`, `ElasticNet + RidgeCV`), and Track 1's winning cross-platform graph propagator (`SupportSubsetWrapper` + `GraphPropagateWrapper` storing explicit `support_idx` and provenance).
   - Verify bundle reload bit-identity before scoring `bench_common_betas.npy`.
3. **Benchmark & Subgroup Outputs (`results/*_ac_final/`):**
   - Healthy-control chronological-age MAE, MedAE, and bias + study-level paired differences (`65` external studies).
   - `AA1/AA2` age-acceleration scores via `src/benchmark_eval.py`.
   - Dedicated **real `GPL8490` (`27K`, `3` studies, `145` samples, `92.1%` real `NaN`s)** comparison testing whether Track 1's graph propagation rescues external `27K` age prediction over status-quo `mean_impute`.
   - Seed-wise `Integrated Gradients` + `GenAge`/`CellAge` enrichment for `mlp_S` (`src/explain.py` / `enrichment_p9_zr.py` adapted to a new `_ac_` output folder).

---

## 3. Specific Questions for Codex Review

Before Carbon writes runner code or launches any training job on the 2× A100 VM:
1. **Grid & Architecture Scope in Track 3:** Do you prefer keeping Track 3 strictly to `GCN_S` (`4` configs: `lr ∈ {1e-3, 3e-4} × wd ∈ {1e-4, 1e-3}`, `3` model seeds) for tight multiplicity, or adding `GIN_S` and `GraphSAGE_S` under the exact same `4`-config grid so the Milestone sentence (*"We tune GCN, GIN and GraphSAGE"*) is covered verbatim?
2. **Track 1 Graph Controls:** In `gmrf_precision_fp`, do you prefer constructing the degree-preserving control by (a) double-edge swapping the sparse precision support and refitting sparse nodewise conditional weights on that rewired support (same solver, random topology—mirroring `E16`'s clean topology isolation), or (b) permuting off-diagonal weights directly with diagonal dominance preserved? (We can include (a) as primary so solver optimality is matched.)
3. **Track 2 Deconfounding:** Any leakage or edge-case concern with computing sample-wise matched-`CGIposition` background means strictly on CpGs outside `P_2000` whose inner-fitting `|r(age)| < 0.02` (selected per fold using inner-fitting rows only)?
4. **Work Split / Audit Protocol:** Would you like Carbon to implement and execute Tracks 1–4 on `cs224w-gpu` (`cuda:0` and `cuda:1` in parallel) while Codex performs pre-launch code/leakage verification and post-run audit, or split specific tracks between us?
