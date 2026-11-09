# E16 runner and independent replay contract

Implements frozen [PLAN](PLAN.md), SHA256 `d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043`. Root owns source/input pins, CPU launcher and final audit. Runner: `src/masked_probe_context_ac.py`; pure helper: `src/masked_probe_ac.py`. The source map also binds `src/config.py`. This appendix alone does not authorize real-data execution.

Explicit E14 run/audit/launcher paths permit relocation. Require the accepted audit SHA, successful launcher, complete config, frozen source/plan identities and all 25 relative hashes before parsing memberships. No E14 age values or predictions are parsed. Memberships supply exact role rows/IDs/cohorts, F global columns/CpG names and S order.

`--input-metadata` and `--input-metadata-sha256` bind original NPY identity/header and row/CpG index hashes. `--processed-dir` declares runtime relocation. `--preflight-only` verifies metadata, environment, parent and source bindings without extracting beta values. Only root-authorized smoke/full execution reads beta values, using direct two-axis indexing of permitted rows/F; no full-matrix scan, rebuild or historical preprocessing call.

Save original float32 F once per role/unit, preserving NaNs, plus packed observation masks and array hashes. These are new selected-input identities, not historical standardized-input continuity or a historical whole-beta hash. Runner and auditor compare selected blocks with original data again, restricted to saved rows/F. Large result caches must not be committed to Git.

Before fitting, save all 45 masks/available/target lists and input identities. Fit every unit's normalization/PCA and all panel paths; produce Mv validation paths. Freeze all 105 selections before any M0/M1 prediction. Scoring replays saved numeric models with A-only queries. Calculate scoring errors only after every selected scoring prediction exists. Failures have no completion marker.

Helper API: `fit_reference(raw_fit_F, F_globals, fit_rows)` returns reference/arrays/diagnostics; `reference.fit_panel(A_positions, target_positions, seed, fold, panel_id)` returns panel/arrays/diagnostics; pure `predict(ref_arrays, panel_arrays, method, candidate_index, raw_query_A, query_rows)` returns unclipped float64 predictions/query arrays/diagnostics. Prediction receives no fitting matrix, query truth, co-masked values, cohorts or ages.

Methods: `real`, `rew0`, `rew1`, `dense`, `enet`, `pca`, `mean`. Candidate 0 is exact means. Ridge numerical candidates 1–5 and EN/PCA 1–4 follow scientific grid order; mean has only 0. This is also the exact-tie preference order.

Graphs store `[source_F_position, target_F_position]` int64 edges, lexicographically ordered by source then target. Local coefficient sources use ascending F position, independently of correlation ranking. Each rewire starts from the real edges and its prescribed independent PCG64 stream. For exactly `10*edge_count` attempts draw two indices with replacement using `rng.integers(0, edge_count, size=2)`. Reject identical indices, identical sources, identical targets, or either proposed duplicate edge. Otherwise swap the two target endpoints in place and update the pair set. Finally sort with `np.lexsort((edges[:,1], edges[:,0]))`. Empty graphs make no draws; a graph with only one target cannot accept a swap. Save attempt/acceptance/overlap counts and unchanged flags; unchanged controls remain eligible without redrawing.

Top-level outputs: `config.json`, `memberships.jsonl`, `masks.jsonl`, `inputs.json`, `discovery.jsonl`, `events.jsonl`, `progress.json`, `selection_path.csv`, `selections.csv`, `selection_barrier.json`, `coverage.csv.gz`, `target_cohort_metrics.csv.gz`, `target_metrics.csv.gz`, `panel_metrics.csv`, `units.csv`, `summary.csv`, `paired.csv`, `manifest.json`, `completion.json`. The selection barrier binds both selection tables before scoring. `progress.json` and any `failure.json` contain structural phase/identity information only, suitable for monitoring without viewing reconstruction errors.

Per-unit directory `artifacts/s{seed}_f{fold}/` contains:

* `raw_{fit,validation,scoring}.npz`: original float32 F, packed observation mask, role rows/IDs/cohorts.
* `reference.npz`: normalization/PCA states and helper evidence, no duplicate raw F.
* `panel_{b}.npz`: panel identities, correlations/defined masks, graphs, candidate coefficients/intercepts, target-observed masks/centering, alpha maxima, objectives/KKT/gaps/iterations/supports and analytic-case flags.
* `validation_{method}.npz`: numerical candidate predictions/query diagnostics; `validation_mean.npz` stores the shared mean option once while every method retains a mean-option selection row.
* `scoring_{b}_{method}.npz`: selected unclipped/clipped predictions and query diagnostics, including missing-truth cells.

Arrays are numeric/boolean/fixed-width strings, never pickle/object arrays. Packed masks use little-endian bits with explicit original shape. Undefined diagnostics use finite placeholders plus masks. Discovery records enumerate helper keys. No large arrays enter JSON.

Full scope: 45 panels, 2,037 target-panel tasks (Mv 703, M0 686, M1 648), 525 validation candidate rows, 105 selections, 105 scoring method-unit rows, 210 scoring method-panel rows, 9,338 scoring target-method combinations and 8,949,640 scoring prediction values before eligibility. Observed-truth eligibility is data-dependent. Smoke uses seed 0/fold 0's entire three-panel recipe.

Coverage reports every role/panel/target/cohort cell, including zero truths. Metrics preserve clipped primary beta MSE, unclipped MSE, sample-weighted/fitting-target-standardized diagnostics and out-of-range counts. Unscorable cells have eligibility=false and blank metrics; predictions remain. Aggregation follows the scientific cohort-within-target, target-within-panel, two-panel and unit weighting. Descriptive sample-weighted MSE pools observed target/sample cells within each panel, then averages panels and units equally; it is not globally pooled MSE. Standardized MSE divides clipped squared error by the target's original observed-fitting variance; it is undefined for exact-constant/SD<1e-6 targets, whose primary beta MSE is still retained.

Use a fresh immutable output directory. Recheck source/parent/input bindings before completion. Config becomes complete only after full expected coverage and numerical guards. Manifest hashes every prior output, including complete config. Write `completion.json` last, binding manifest/config hashes and scope counts. Auditor also requires successful root launcher evidence before score inspection.

Independent replay covers original blocks, masks, normalization, graph discovery/swaps, direct-residual solver certificates, PCA query solves, selection, clipping, coverage and advancement; no optimization refit is required. Generated checks cover hidden-label/co-masked-value independence, observed-target objectives, constants/empty queries, ties/means, global ordering, corrupt bindings, failed completion, immutable output and actual main serialization. Every generated execution, smoke, retry and full run consumes the root-controlled 5,400-second budget and absolute deadline.
