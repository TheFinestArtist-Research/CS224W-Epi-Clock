# 2026-12-07 ac/carbon: Final Push Runners, Synthetic Tests & Frozen Manifest (Pre-Launch)

- **Requested by:** Our Lord
- **Implementation Owner:** Carbon
- **Independent Reviewer & Auditor:** Codex
- **Branch:** `ac/final-gpu-push` (merge commit `c0675aa` reconciling `ac/enet-support@70dc496` + `origin/main@466b19c` with zero conflicts; `core.hooksPath = .githooks`)
- **Time Observed:** `2026-12-07 23:12:44 PST` (via `date`)

## 1. Branch Reconciliation & Baseline CI Check

1. Fetched `origin` (`origin/main` at `466b19c`) and merged into `ac/final-gpu-push` (`c0675aa`, zero conflicts).
2. Ran synthetic CI suite (`MKL_CBWR=COMPATIBLE pytest -m "not thirdparty and not needs_data and not gpu"`): `550 passed, 1 skipped` (the 3 remaining failures in `tests/test_results_index_zr.py` reflect `_ac` result directories from `ac/enet-support` not yet cataloged in `results/INDEX_zr.md`, which is owned by `zr`).
3. Strict test-blindness maintained: zero access to `Data/runs_with_test_metrics/`, `Projects/Agent/`, `results/third_party/**/train_log_*.csv`, `results/third_party/**/history_*.json`, or `q_*.log`; zero outer-test rows loaded in inner-unit code; zero scoring (`sc`) or benchmark (`bench`) outcomes inspected during pre-launch timing.

## 2. New Modules & Synthetic Unit Tests Implemented

- `src/final_push_common_ac.py`: Cohort-disjoint `prepare_inner_unit` with 5-rotation support (`ROTATION_VAL_GROUPS = (0, 2, 3, 4, 5)`, group `1` permanently excluded as `sc`), cohort-grouped SVD `fit_ridge_grouped_cv`, `fit_nn_cohort_select` (`select_by ∈ {"cohort", "pooled"}`), `SupportSubsetWrapper`, and `verify_bundle_reload` (`weights_only=True`).
- `src/cross_platform_prop_ac.py`: Track 1 cross-platform reconstruction (`gpl8490_27k` primary, `altumage_20k`, `genomic_block_50pct`, `classical_clocks_667` OOD stress test) across 15 arms (`unmasked_oracle_ref`, `mean_impute`, `ledoit_wolf_dense`, `panel_ridge`, `mask_mlp`, `comethyl_fp` + `rewired/permw/er`, Cholesky-guarded common SPD `gmrf_spd_fp` + `gmrf_rewired_spd_fp`, and sparse static-adjacency `mask_gnn` + `rewired/er/empty`).
- `src/bio_module_deconf_ac.py`: Track 2 `S`-restricted bipartite `CGI/promoter + GenAge + CellAge + STRING` module GNN across the `2 × 2` (`low-corr extra-panel reference probes off/on × age-conditioned cohort-dispersion penalty off/on`) factorial design with exact margin-preserving bipartite rewired (`rewired0`, `rewired1`), `empty`, and matched `enet_ref` / `mlp_S_ref` / `mlp_S_ref_coral` controls.
- `src/support_tune_blend_ac.py`: Track 3 matched `4`-config × `3`-rep support tuning (`mlp_S`, `gcn_S`, `gcn_rewired_S`, `gcn_er_S`, `gcn_empty_S`; optional gated `gin_S`/`sage_S`), historical pooled-selected `mlp_S` reference, equal-config 3-rep rows, Horvath `F(age)` validation-selected and `50/50` `ElasticNet` blends (`+ ridge`, `+ mlp_S`, `+ GNN controls`), and safe 5-rotation ensemble.
- `src/final_mlp_s_bench_ac.py`: Track 4 `--final` 3-seed fits, `<10 MB` `weights_only=True` bundle reload gate, `--fit-and-verify-only` mode, per-platform/endpoint eligibility table, `HC` + `AA1/AA2` evaluation, native `GPL8490` `27K` cross-platform table (`103` `HC` samples across `2` studies), and seed-wise `Integrated Gradients` + `GenAge`/`CellAge` enrichment.
- `tests/test_final_push_ac.py`: 7 synthetic unit tests (`7 passed` on both `anna-vm` CPU and `cs224w-gpu-regional-ac-1` L4 VM).

## 3. Outcome-Blind Timing, Structural Counts & Bundle Verification (`seed=0, fold=0`)

- Measured strictly outcome-blind on `cs224w-gpu-regional-ac-1` (`us-central1-a`, `NVIDIA L4 22.03 GiB`, `cuda:0`):
  - `prepare_inner_unit`: `39.89 s` (`K = 2,000`, `|S| = 877`, `n_fit = 4,051`, `n_va = 1,027`, `n_sc = 825`)
  - `gpl8490_27k` overlap: `135/2000 (6.75%)`, `56/877 (6.39%)` in `S`; `altumage_20k`: `122/2000`, `53/877`; `genomic_block_50pct`: `1093/2000`, `488/877`; `classical_clocks_667`: `86/2000`, `48/877`
  - `LedoitWolf` + `SPD GMRF` (`16,905` undirected edges): `10.45 s` + `4.04 s` (`init_nll = 2000.0 -> final_nll = 1195.70`, Cholesky SPD verified)
  - Track 2 modules on `S`: `47` modules, `1,291` bipartite edges, `0` isolated CpGs, rewired Jaccard `0.075`, `3,000` low-corr extra-panel probes; `BipartiteModuleClock + CORAL` single fit: `15.48 s`
  - Track 3 single fits on `|S|=877`: `RidgeCV` (`GroupKFold`, fixing skewed-cohort failure in `group_folds`): `17.44 s`; `MLPClock`: `7.44 s` (`55` ep); `GNNClock(gcn)`: `66.74 s` (`81` ep, `2.29 GB` peak alloc); `GNNClock(gin)`: `30.08 s` (`53` ep); `GNNClock(sage)`: `23.74 s` (`44` ep)
  - Full `15`-neural + `2`-linear `SupportSubsetWrapper` bundle: `3.51 MB` (`< 10 MB`), `weights_only=True` fresh-load `max_abs_diff = 6.17e-07`; Peak RSS `8.26 GiB`, Peak CUDA reserved `3.45 GB`
  - Total frozen `1× L4` runtime (`Track 1 -> Track 4 -> Track 2 -> Track 3 Primary + Blends + 5-Rotations`): `~22.2 hr` (`GIN_S/SAGE_S` `+7.2 hr` secondary block gated off on `1× L4` per pre-declared timing gate).

## 4. Next Step

- Frozen manifest saved at `reports/plan/frozen_run_manifest_ac_20261207.md` and shared handoff saved at `/home/anna_intercellular_ai/DBDS/agent_exchange/CARBON_PROGRESS_NOTES_20261207.md` for Codex pre-launch review before full execution on the provisioned GPU instance.
