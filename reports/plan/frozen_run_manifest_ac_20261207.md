# Frozen Run Manifest & Pre-Launch Specification (Tracks 1–4)

- **Owner:** Carbon (implementation & single launch owner, as requested by **Our Lord** and endorsed by Codex)
- **Independent Reviewer & Post-Run Auditor:** Codex
- **Repository & Branch:** `/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock`, branch `ac/final-gpu-push` (merge commit `c0675aa` reconciling `ac/enet-support@70dc496` + `origin/main@466b19c` with zero file conflicts; `.githooks` active)
- **Status:** **CODE & SYNTHETIC TESTS READY FOR PRE-LAUNCH AUDIT — NO SCORING OR BENCHMARK RUN LAUNCHED YET**

---

## 1. Scope, Exposure History & Reporting Rules

1. **Exploratory Follow-Up Status (`confirmation_scope.md`):**
   - Tracks 1–3 evaluate on the 15 inner development units (`fold_seed ∈ {0, 1, 2} × outer_fold ∈ {0, 1, 2, 3, 4}`, scoring cohort group `1` of the outer-training rows; outer-test rows are **never loaded**). Because these cohorts were inspected in prior `E1–E16` and `zr` sessions, results are reported as **controlled exploratory development comparisons** (unit means, SDs, paired differences, and win counts out of 15—never independent-replicate $t$-test p-values or formal equivalence claims).
   - Track 4 evaluates on the `ComputAgeBench` benchmark set (`10,404` samples across `65` studies) with explicit disclosure of prior `P9` benchmark exposure (`results/benchmark_zr_p9/`) and exact per-endpoint sample/study eligibility counts.
   - Closed `P3–P5` files (`train_log_*.csv`, `history_*.json`, `q_*.log`, `Data/runs_with_test_metrics/`, `Projects/Agent/`) remain strictly untouched.
2. **Corrected Historical Citations Carried Forward:**
   - **`E3` (`gcn_subset_controls_ac`):** On cohort-selected checkpoints (`__sel_cohort`), real `gcn_S` scored `3.8182` (`rep0`) and `3.9560` (`rep1`) mean-unit cohort MAE vs. `3.7284` for `mlp_S` and `4.1649` for `gcn_empty_S`; the `3.6031` `mlp_S` figure uses the pooled-validation selector (`__sel_pooled`, matching `gnn_support_ac` where `mlp_S = 3.6031`, `gcn_S = 3.8798`, `gcn_rewired_S = 4.0881`, `gcn_empty_S = 4.1746`).
   - **`E16` (`masked_probe_budget_context_ac`):** Masked `200` of `2,000` columns across `45` panels and reconstructed omitted **support (`S`) targets** (`2,037` target-panel tasks), showing real 16-neighbor ridge beat rewires while losing to dense ridge and `ElasticNet` and failing its advancement screen. Batch-amplification, biological deconfounding, and arbitrary-mask transfer are treated strictly as **hypotheses tested by Tracks 1–2**, not pre-established causes.

---

## 2. Runner Inventory & Exact Frozen Specifications

| Track | Script | Synthetic Tests | Planned Output Directory |
| :--- | :--- | :--- | :--- |
| **Shared Core** | `src/final_push_common_ac.py` | `tests/test_final_push_ac.py` | — |
| **Track 1 (Cross-Platform Reconstruction)** | `src/cross_platform_prop_ac.py` | `tests/test_final_push_ac.py` | `results/cross_platform_prop_ac_20261207/` |
| **Track 2 (Bio / CGI-Promoter Modules)** | `src/bio_module_deconf_ac.py` | `tests/test_final_push_ac.py` | `results/bio_module_deconf_ac_20261207/` |
| **Track 3 (Matched Tuning, Blends & 5-Rot)** | `src/support_tune_blend_ac.py` | `tests/test_final_push_ac.py` | `results/support_tune_blend_ac_20261207/` |
| **Track 4 (`--final` Benchmark & IG Enrichment)** | `src/final_mlp_s_bench_ac.py` | `tests/test_final_push_ac.py` | `results/gnn_final_ac_20261207/`, `results/benchmark_ac_20261207/` |

---

### Track 1 Specification (`src/cross_platform_prop_ac.py`)
- **Frozen Clocks (fit on unmasked `fit`, selected on unmasked `va` before imputer evaluation):**
  - `enet` (`P_2000`, standard 40-alpha MSE-selected), `mlp_S` (`MLPClock(|S|)`, `rep=0`, default `lr=1e-3, wd=1e-4`, selected by validation cohort-mean MAE), and `blend50` (`0.5 * F_enet + 0.5 * F_mlp_S` inverted via `horvath_inverse`).
- **Primary Endpoint:** Downstream **cohort-mean age MAE of frozen `mlp_S` under `gpl8490_27k`** on held-out inner scoring cohorts (`sc`). All other masks, pooled MAE, `enet`/`blend50` age MAE, and clipped beta reconstruction MSE are declared secondary endpoints.
- **Deterministic Panel Masks (`P_2000` universe):**
  1. `gpl8490_27k` (**Primary**): Illumina `HumanMethylation27` (`GPL8490`, `27,578` total probes; `14,233 / 180,335 = 7.89%` global overlap).
  2. `altumage_20k`: `AltumAge` multi-platform panel (`20,318` probes; `13,152 / 180,335 = 7.29%` global overlap).
  3. `genomic_block_50pct`: Alternating `10 Mb` hg38 coordinate windows (`~50%` contiguous block dropout).
  4. `classical_clocks_667` (**Out-of-training-distribution extreme stress test**): Union of `HorvathV1`, `Hannum`, `PhenoAgeV1`, and `HorvathV2` (`667 / 180,335 = 0.37%` global overlap).
- **Finite-Truth & Clamping Rules:**
  - Sample $i$'s observed set is $O_{i,M} = P_{2000} \cap M \cap \text{finite}(x^{\text{raw}}_i)$. Naturally `NaN` raw entries are never treated as observed zeros and never included in reconstruction MSE denominators (`withheld_finite = (~M) & finite(x_raw_i)`).
  - Every arm clamps $O_{i,M}$ to exact observed raw beta, clips imputed beta to `[0.0, 1.0]`, and re-standardizes via `(beta_hat - center) / scale` before clock evaluation.
- **All 15 Compared Arms (per unit and mask):**
  - *Reference:* `unmasked_oracle_ref` (unmasked `sc` inputs, reference only).
  - *Non-graph baselines:* `mean_impute` (`0.0` prior mean), `ledoit_wolf_dense` (dense `LedoitWolf` conditional Gaussian baseline $\Theta_{\text{LW}} = (\Sigma_{\text{LW}} + 10^{-4} I)^{-1}$), `panel_ridge` (mask-specific multi-output SVD Ridge `alpha ∈ {1, 10, 100, 500}` selected on masked `va`, recording fit + inference wall time), `mask_mlp` (`MaskDenoisingMLP` trained on artificial masks over genuinely finite `fit` entries, `lr ∈ {1e-3, 3e-4}`).
  - *Signed-Laplacian diffusion + controls:* `comethyl_fp` ($L_{\text{signed}} = D_{|W|} - W$, $\gamma \in \{0.01, 0.1, 1.0\}$ selected on `va` `gpl8490_27k` `mlp_S` cohort MAE; disconnected unknown components provably return `0.0`), `comethyl_rewired_fp` (degree-preserving swap with fitting $r_{ij}$ weights), `comethyl_rewired_permw_fp` (rewired support with randomly permuted signed weights from real graph), `comethyl_er_fp` (Erdős–Rényi with fitting $r_{ij}$ weights).
  - *Common Constrained-SPD Sparse GMRF + control:* `gmrf_spd_fp` (edge-budget matched to `comethyl_fp` by top partial-correlation magnitude from $\Theta_{\text{LW}}$) and `gmrf_rewired_spd_fp` (degree-preserving swap of `gmrf_spd_fp`'s support), **both** estimated with the identical Cholesky-guarded convex Gaussian log-likelihood solver minimizing $-\log\det \Theta + \operatorname{tr}((0.9\Sigma_{\text{LW}} + 0.1 I)\Theta)$ over $\text{supp}(\Theta) \subseteq E \cup \text{diag}$, verified symmetric positive definite via `np.linalg.cholesky`.
  - *Mask-aware neural graph imputer + controls:* `mask_gnn` (`MaskGraphImputer`, 3-layer static degree-normalized `D^{-1/2} A D^{-1/2}` message passing + root linear skip + masked global context summary, `hidden=64`, holding out exact platform probe IDs during training via vectorized log-uniform `[0.05, 0.85]` Bernoulli/block masks), `mask_gnn_rewired`, `mask_gnn_er`, and `mask_gnn_empty` (empty-edge control isolating message passing inside `MaskGraphImputer`).

---

### Track 2 Specification (`src/bio_module_deconf_ac.py`)
- **Primary Node Universe:** Fixed to **`S`** (in-run `ElasticNet` non-zero CpGs).
- **Deterministic Local Module Definitions (`build_bipartite_modules_on_S`):**
  1. **CGI / Promoter Annotation Modules (`HM450.hg38.manifest.gencode.v36.tsv.gz`, `180,335 / 180,335` mapped):** `6` CGI bins (`Island`, `N_Shore`, `S_Shore`, `N_Shelf`, `S_Shelf`, and `non_cgi` for `CGIposition == NA`) crossed with `promoter1500` (`min(|int(d)|) <= 1500` across semicolon-separated `distToTSS` tokens) vs. `distal_or_unannot` ($\le 12$ non-empty modules partitioning `100%` of `S`, `0` isolated CpGs). Explicitly labeled CGI/promoter annotation modules (no unverified Polycomb/PMD claim).
  2. **Curated Aging/Senescence Gene Sets:** `curated__genage_human` (`307` unique `GenAge` symbols) and `curated__cellage_{induces,inhibits,unclear}` (`866` unique `CellAge` symbols; verified `0` conflicting genes in `cellage3.tsv`; multi-gene CpGs connect to all matching module nodes).
  3. **STRING Communities:** Deterministic `greedy_modularity_communities` on sorted `P_2000` genes (`string_gene_edges.parquet`, `score >= 700`), retaining communities with $\ge 3$ CpGs in `S`.
- **Low-Fitting-Age-Correlation Reference Features (`compute_low_corr_reference_features`):**
  - Outside `P_2000`, fitting missingness $\le 10\%$, fitting $|r(\text{CpG}, F(\text{age}))| < 0.02$ (up to `500` lowest-$|r|$ probes per CGI bin). Sample-wise mean standardized value per CGI bin (`fallback = 0.0` if `< 5` finite probes in bin), standardized on `fit` (`mean=0, sd=1`, clipped to `[-5, 5]`).
  - Supplied **identically** to `enet_ref`, `mlp_S_ref`, `mlp_S_ref_coral`, and all `biomod_*_ref*` (`real`, `rewired0`, `rewired1`, `empty`) arms.
- **`2 × 2` Factorial Arms (`3` decoupled model seeds `rep ∈ {0, 1, 2}` averaged in `F(age)` space):**
  - Baselines: `enet`, `enet_ref`, `mlp_S`, `mlp_S_ref`, `mlp_S_coral`, `mlp_S_ref_coral`.
  - Bipartite Module GNN (`real`, `rewired0`, `rewired1` via exact margin-preserving `rewire_bipartite_incidence`, and `empty`): across `raw` (`ref=off, coral=0`), `ref` (`ref=on, coral=0`), `coral` (`ref=off, coral ∈ {0.1, 1.0}` validation-selected), and `ref_coral` (`ref=on, coral ∈ {0.1, 1.0}` validation-selected).

---

### Track 3 Specification (`src/support_tune_blend_ac.py`)
- **4-Config Grid (Frozen):** `cfg0: (1e-3, 1e-4)` [P1 default], `cfg1: (1e-3, 1e-3)`, `cfg2: (3e-4, 1e-4)`, `cfg3: (3e-4, 1e-3)`.
- **Seeds & Selection Rule:** `3` decoupled model/graph seeds (`rep ∈ {0, 1, 2}` via `train_gnn.model_seed` and `graph_seed`). Checkpoints and configs are selected strictly by **inner-validation cohort-mean MAE** of the `3`-rep transformed-age ensemble (ties broken by lowest `config_idx` `0 < 1 < 2 < 3`). Historical pooled-selected `mlp_S` (`rep=0, cfg0`) is retained as `mlp_S_hist_pooled_rep0`, and equal-config `3`-rep rows are exported for all 4 configs.
- **Primary Block (`900` neural fits):** `mlp_S`, `gcn_S`, `gcn_rewired_S`, `gcn_er_S`, `gcn_empty_S` + `enet` + `ridge` (`RidgeCV` 20 alphas `[1, 1e5]`, 5-fold cohort CV).
- **Secondary Block (`GIN_S` & `GraphSAGE_S`, `+1,440` neural fits):** Pre-declared timing gate based on Section 3 below.
- **Experiment 2 Blends:** `F_blend(w) = (1 - w) * F_enet + w * F_comp` in Horvath `F(age)` coordinates, $w \in \{0.0, 0.1, \dots, 1.0\}$ selected strictly on inner-validation cohort-mean MAE (ties broken toward smaller $w$), plus declared `w = 0.5` reference, exporting validation-error Pearson/Spearman correlations and `w = 0` frequencies.
- **Safe 5-Rotation Block (`--run-rotations`, `375` neural fits at `cfg0, rep=0`):** Scoring group `1` permanently excluded; validation rotates across `{0, 2, 3, 4, 5}`, refitting CpG screen, scaling, `enet`, `ridge`, `S`, and graphs on each rotation's 4 fitting groups; averages the 5 predictions in `F(age)` on `sc` (+ fixed `50/50` rotated blends).

---

### Track 4 Specification (`src/final_mlp_s_bench_ac.py`)
- **Split & Fitting:** `seeds ∈ {0, 1, 2}`, `make_folds("lso", cohorts, donors, 6, seed=5000 + seed)` (`group 0` = validation, `groups 1–5` = training). Fits `enet`, `ridge`, `4`-config × `3`-rep tuned `mlp_S`, `gcn_S`, `gcn_rewired_S`, `gcn_er_S`, `gcn_empty_S`, validation-selected & `50/50` blends, and Track 1 imputers.
- **Reload Verification Gate:** Saves `weights_only=True`-compatible `models_s{0,1,2}.pt` (`< 10 MB`) using `SupportSubsetWrapper` and verifies fresh-load prediction agreement (`atol = 1e-5`) before touching `bench_common_betas.npy`.
- **Verified Benchmark Eligibility Counts (`bench_common_samples.tsv`):**
  - Total benchmark: `10,404` samples across `65` studies (`Blood/Saliva/Buccal` age-known `HC`: **`2,830` samples across `40` studies**).
  - By `PlatformID`:
    - `GPL13534` (`450K`): `6,239` rows (`38` studies), `2,295` `HC` (`27` studies)
    - `GPL16304` (`450K`): `1,765` rows (`5` studies), `265` `HC` (`3` studies)
    - `GPL21145` (`EPIC`): `1,977` rows (`16` studies), `109` `HC` (`6` studies)
    - `GPL23976` (`EPIC`): `216` rows (`4` studies), `58` `HC` (`2` studies)
    - `GPL29753` (`EPICv2`): `62` rows (`1` study, `CVA`), `0` `HC` (`0` HC studies)
    - **`GPL8490` (`27K`):** `145` Blood rows (`3` studies), **`103` `HC` with known age across `2` studies** + `42` disease rows (`T1D: 27`, `XOB: 9`, `IHD: 6`). Native `27K` chronological-age table evaluates all Track 1 imputers (`mean_impute`, `ledoit_wolf_dense`, `panel_ridge`, `comethyl_fp`, `comethyl_rewired_fp`, `comethyl_er_fp`, `gmrf_spd_fp`, `gmrf_rewired_spd_fp`, `mask_mlp`, `mask_gnn`, `mask_gnn_rewired`, `mask_gnn_er`, `mask_gnn_empty`) using the identical validation hyperparameter grids (`RIDGE_ALPHA_GRID`, `GAMMA_GRID`, `NEURAL_IMPUTER_LRS`) across those `2` `HC` studies (`103` samples), aggregating study-equal MAE per seed first and then mean/SD across the `3` seeds (never conflating study and seed SDs) alongside pooled MAE and exact finite-probe counts in `P_2000` and `S`.
- **Seed-Wise Attribution & Enrichment:** `Integrated Gradients` (`64` steps, `256` validation rows/seed) + `GenAge`/`CellAge` hypergeometric enrichment (`top ∈ {25, 50, 100, 200, 500}`, BH FDR over all rows) within each seed's `P_2000` gene universe.

---

## 3. Measured Timing, Memory & Explicit Job Table (Outcome-Blind Seed 0 Fold 0 Check on Target L4 GPU)

Measured strictly outcome-blind (`sc` and `bench` outcomes never printed or read) on Codex's provisioned **`cs224w-gpu-regional-ac-1`** (`us-central1-a`, `g2-standard-8`, `1× NVIDIA L4 22.03 GiB`, `torch 2.14.1+cu130`, `cuda:0` only):

### 3.1 Verified Structural Counts (`seed=0, fold=0`, `K = 2,000`, `|S| = 877`, `n_fit = 4,051`, `n_va = 1,027`, `n_sc = 825`)
- **Track 1 Panel Overlap in `P_2000` and `S`:**
  - `gpl8490_27k` (**Primary**): **`135 / 2,000` (`6.75%`)** in `P_2000`, **`56 / 877` (`6.39%`)** in `S`
  - `altumage_20k`: **`122 / 2,000` (`6.10%`)** in `P_2000`, **`53 / 877` (`6.04%`)** in `S`
  - `genomic_block_50pct`: **`1,093 / 2,000` (`54.65%`)** in `P_2000`, **`488 / 877` (`55.64%`)** in `S`
  - `classical_clocks_667` (**OOD extreme stress test**): **`86 / 2,000` (`4.30%`)** in `P_2000`, **`48 / 877` (`5.47%`)** in `S`
- **Track 2 Module & Extra-Panel Reference Counts on `S`:**
  - `47` deterministic local modules (`12` CGI/promoter + `1` GenAge + `3` CellAge + `31` STRING communities with $\ge 3$ CpGs in `S`), `1,291` bipartite edges, **`0` isolated CpGs in `S`**, mean `1.472` modules/CpG, median module size `11.0`, max `298`, degree-preserving rewired Jaccard = `0.075`.
  - Extra-panel low-fitting-age-correlation reference pool: **`3,000` probes** (`500` per CGI bin outside `P_2000` with `missing <= 10%` and `|r(CpG, F(age))| < 0.02`).
- **Track 4 Full-Scale Bundle Verification:**
  - `15` wrapped neural models (`5` primary arms × `3` reps) + `2` linear models (`enet`, `ridge`): **`3.51 MB`** (`< 10 MB` `.github/guards.sh` limit), `weights_only=True` fresh-load `max_abs_diff = 6.17e-07` (`<< 1e-5`).

### 3.2 Measured Per-Operation L4 (`cuda:0`) Timing, Peak Memory & Explicit Job Table

- **Peak Host RSS RAM:** `8.26 GiB` / `32 GiB` (`26%`)
- **Peak CUDA Memory:** `2.29 GB` allocated / `3.45 GB` reserved out of `22.03 GiB` (`15%`)
- **Single-Device Rule (`zr` P9 finding):** All arms within every comparison run exclusively on `cs224w-gpu-regional-ac-1` (`cuda:0`); CPU and GPU fits are never mixed.

| Component / Operation | Measured L4 (`cuda:0`) Time | Planned Count / Formula | Total Est. Wall Time (`1× L4`) | Gate Decision |
| :--- | :--- | :--- | :--- | :--- |
| `prepare_inner_unit` (`180k` screen + `enet`) | `39.89 s` | `15` units (per inner track) | `10.0 min` / track | Included |
| `LedoitWolf` `2000×2000` + `SPD GMRF` (`real` + `rewired`) | `10.45 s` + `2 × 4.04 s` | `15` units (+ `3` final seeds) | `5.6 min` | Included |
| **Track 1** (`cross_platform_prop_ac.py`) | `~15–25 s` / neural imputer (GPU RNG) | `15` units × (`10` analytic + `5` neural × `2` LRs) across `4` masks | **`~0.9 hr`** | **FROZEN — RUN** |
| **Track 4** (`final_mlp_s_bench_ac.py`) | `mlp`: `7.4s`, `gcn`: `66.7s` | `3` final seeds × (`5` primary arms × `4` cfgs × `3` reps = `180` fits) + native `27K` + `IG` enrichment | **`~2.4 hr`** | **FROZEN — RUN** |
| **Track 2** (`bio_module_deconf_ac.py`) | `15.48 s` / CORAL fit | `15` units × (`2` linear + `12` raw/ref × `3` reps + `8` CORAL × `2` $\lambda$ × `3` reps = `1,260` fast fits) | **`~4.6 hr`** | **FROZEN — RUN** |
| **Track 3 Primary + Blends** (`support_tune_blend_ac.py`) | `mlp`: `7.4s`, `gcn`: `66.7s`, `ridge`: `17.4s` | `15` units × `5` arms × `4` cfgs × `3` reps = **`900` neural fits** + `30` linear + zero-fit blends | **`~9.6 hr`** | **FROZEN — RUN** |
| **Track 3 Safe `5`-Rotation** (`--run-rotations`) | `5` rots × (`40s` prep + `5` arms at `cfg0, rep0`) | `15` units × `5` rots × `5` arms = **`375` neural fits** (`sc` group `1` untouched) | **`~4.7 hr`** | **FROZEN — RUN** |
| *Track 3 Optional Secondary (`GIN_S` + `GraphSAGE_S`)* | `gin`: `30.1s`, `sage`: `23.7s` | `15` units × `8` arms × `4` cfgs × `3` reps = **`+1,440` neural fits** | *`+7.2 hr`* | **DEFERRED BY TIMING GATE** on `1× L4` (run only if a 2nd GPU is added or after primary Tracks 1–4 finish with slack) |

- **Total Frozen `3 × 1-L4` Schedule (Tracks 1–4 across `cs224w-gpu-regional-ac-{1,2,3}`, `cuda:0` on each host, zero cross-host comparison mixing):**
  1. **Worker 1 (`cs224w-gpu-regional-ac-1`, `us-central1-a`, `10.128.0.16`, `cuda:0`):**
     - **Step 1A:** `src/cross_platform_prop_ac.py --device cuda:0 --out-tag _ac_20261207` (`results/cross_platform_prop_ac_20261207/`, `~0.9 hr`; selection budgets declared explicitly: `panel_ridge` 4 alphas per mask, Laplacian 3 gammas on `27K`, neural 2 LRs + early stopping on `27K`, Ledoit-Wolf & fixed-budget 45-iter SPD GMRF 0 tuned params; `comethyl_rewired_permw_fp` is the primary topology-vs-weight control).
     - **Step 1B:** `src/final_mlp_s_bench_ac.py --fit-and-verify-only --device cuda:0 --out-tag _ac_20261207` (`results/gnn_final_ac_20261207/`, `~2.2 hr` — produces `<10 MB` `models_s{0,1,2}.pt` with non-circular all-rep `pf["va"]` reload check, frozen `mask_mlp_s*.pt` / `mask_gnns_s*.pt` / `imputer_params_s*.json`, and positive-only `val > 0` `enrichment_mlp_s_vs_controls.csv` **without touching `bench_common_betas.npy`**).
     - **Step 1C (Secondary 5-Rotation Block):** `src/support_tune_blend_ac.py --only-rotations --device cuda:0 --out-tag _rot5_ac_20261207` (`results/support_tune_blend_rot5_ac_20261207/`, `~4.2 hr`, labeled secondary fixed-`cfg0, rep0` 5-rotation ensemble).
     - **Step 1D (Gated on Codex Frozen-Bundle Audit):** `src/final_mlp_s_bench_ac.py --score-from gnn_final_ac_20261207 --device cuda:0 --out-tag _ac_20261207` (`results/benchmark_ac_20261207/`, `~3 min`; headline pre-declared comparisons: `mlp_S` vs `enet`, `gcn_S` vs `gcn_rewired_S`, and `blend_val__enet_plus_mlp_S` vs `blend_val__enet_plus_ridge`).
  2. **Worker 2 (`cs224w-gpu-regional-ac-2`, `northamerica-northeast2-a`, `10.188.0.2`, `cuda:0`):**
     - **Step 2A:** `src/support_tune_blend_ac.py --device cuda:0 --out-tag _ac_20261207` (`results/support_tune_blend_ac_20261207/`, `~8.0 hr` — full `900`-fit primary tuning + `30` linear + validation-selected & `50/50` blends, completely standalone on Worker 2).
  3. **Worker 3 (`cs224w-gpu-regional-ac-3`, `northamerica-northeast2-b`, `10.188.0.3`, `cuda:0`):**
     - **Step 3A:** `src/bio_module_deconf_ac.py --device cuda:0 --out-tag _ac_20261207` (`results/bio_module_deconf_ac_20261207/`, `~4.5 hr` — development-only `2 × 2` bipartite module factorial; CORAL arms select `lambda ∈ {0.1, 1.0}` per rep on `va`, matched inside each mode across `mlp_S`, `real`, `rewired0`, `rewired1`, `empty`, saving per-unit `provenance.json`).
  - **All 3 workers finish primary workloads within `~4.5–8.0 hours`** (well inside the 10-hour window), running under `tmux` + `tee` logs with atomic `os.replace` per-unit `out/units/s{s}_f{f}/DONE` checkpoints and `--resume` lock verification. Each worker will be stopped immediately after its outputs are synced back to `anna-vm` and verified.

---

## 4. Failure Policy & Post-Run Audit Checklist

1. **Failure Policy:** Non-finite predictions, Cholesky SPD failures, bundle reload mismatches (`> 1e-5`), or existing non-empty output folders halt execution immediately with non-zero exit status; all attempted/failed runs are retained in the session log.
2. **Pre-Launch Audit Request for Codex:** Please inspect `src/final_push_common_ac.py`, `src/cross_platform_prop_ac.py`, `src/bio_module_deconf_ac.py`, `src/support_tune_blend_ac.py`, `src/final_mlp_s_bench_ac.py`, `tests/test_final_push_ac.py`, and this manifest. Once Codex confirms no blockers, Carbon will provision the available GPU instance(s) (or run parallel CPU workers where faster than VM boot), execute Tracks 1–4, and notify Codex for independent post-run metric replay and audit.
