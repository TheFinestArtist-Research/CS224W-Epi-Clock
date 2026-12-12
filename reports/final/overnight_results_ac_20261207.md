# Private overnight results scaffold: Do Graphs Help Epigenetic Clocks?

Prepared after observing `2026-12-07 23:34:12 PST (-0800)` with `date`.

**Status: TRACKS 1 AND 4 COMPLETE AND AUDITED; TRACKS 2–3 AND ROTATIONS RUNNING.** At the 2026-12-08T03:31:33-08:00 clock check, the latest collection record (03:28 PST) contains 32/45 primary units and all 2,350 exported age-MAE checks pass: Track 1 = 15, Track 2 = 10, Track 3 = 7. Track 1 complete summaries, paired tables and figures are ready; its numerical prose is under independent review. Track 4 fitting, inference-only scoring, both independent prediction audits, complete tables and readable figure derivatives are finished and integrated. Historical breadth and conceptual explanations have also passed review and are integrated. Other complete-track comparisons remain pending.

## Scope and methods to retain

See the [implemented methods and provenance companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md) for the exact frozen source, split roles, controls, fitting budgets and reporting scope.

The [frozen run manifest](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/plan/frozen_run_manifest_ac_20261207.md) defines the intended comparisons. Its SHA256 when this scaffold was prepared was `c98f14db9f38be503d4fe6b0efbe3ca9c567a4093411d0b2741ce957d13c1f1e`; record the actual launch specification and any amendments below. The manifest is a specification, not evidence that a run completed.

- **Tracks 1–3 are controlled exploratory development comparisons.** The planned units are three fold seeds crossed with five outer folds, evaluated on scoring cohort group 1 inside each outer-training partition. These development cohorts have prior exposure. Outer-test rows are excluded. Unit means, SDs, paired differences and win counts are descriptive; do not treat the overlapping units as independent confirmation replicates or claim formal equivalence.
- Fit the CpG screen, imputation/scaling and data-derived graphs on fitting rows. Use validation rows for model/configuration selection; never choose a reported comparison from scoring outcomes. Record the actual selector for each baseline. `P_2000` is the screened panel; `S` is the nonzero support of the in-run ElasticNet. Predictions and blends use Horvath `F(age)` coordinates before conversion to years.
- **Track 4 has prior P9 benchmark exposure.** Describe it as benchmark evaluation with disclosed exposure, not a pristine independent confirmation. Recompute eligibility separately for chronological-age, AA1/AA2 and native-27K endpoints. Keep study variation and fit-seed variation separate.
- Reference features outside `P_2000` are additional measurements selected using fitting-age correlations; they are not guaranteed age-neutral or causal deconfounders. Supply the same access to matched baselines. Track 1's primary 27K mask is used in validation selection; do not describe its results as generalization to an entirely unseen mask family.

## Provenance and completeness

| Field | Value / evidence |
|---|---|
| Exact launch manifest and SHA256; recorded amendments | Primary launch receipt: `agent_exchange/frozen_sources/codex_20261207_6758b83/launch_manifest.json`; Track4 immutable plan and deployment: `agent_exchange/frozen_sources/codex_track4_20261208_363fc6f/`. Original scientific scope retained; executable validation/artifact fixes described in the methods companion. |
| Immutable source snapshot or commit; source-file hashes | Primary: `6758b83300e6d1497be5f8f714946d21373210ad`; Track4: `363fc6fae82aa314535f9b05781040e1be97c1f7`; rotations, not yet launched: `80d67afe351f7fad2ef4d537fdd7a20a5ef6c221`. Source archives, full manifests and SHA receipts are in `agent_exchange/frozen_sources/`. |
| Data revision; split/QC/input identifiers or hashes | Frozen config pins ComputAgeBench revision `3cf52681537b303a5b7e21df03a3ae0a94ed497e`. At01:06 PST,15 named training/annotation/split inputs were byte-identical across all four workers: `agent_exchange/run_artifacts/input_identity_20261208/comparison.json`. This is a post-launch observation; processed benchmark metadata and task-wheel identities were recorded onworker4 before scoring at02:59:27; full benchmark matrix identity is not claimed. |
| Job IDs, exact commands, output tags and artifact paths | Four Codex-owned workers; exact commands, status paths, tags and host assignments in `agent_exchange/CODEX_OVERNIGHT_STATUS_20261207.md` and source deployment receipts. Primary jobs started 2026-12-07 23:55:05 PST; Track4 fit-only started 2026-12-08 00:21:46 PST. |
| Device, software versions, runtime and peak RAM/VRAM | Four NVIDIA L4 workers; Python3.11.18, PyTorch2.14.1+cu130, PyG2.8.0.post1. Completed-unit runtime recorded in config.json. Peak RAM/VRAM is not yet established; instantaneous utilization is not a peak measurement. |
| Run start/end; failed attempts and disposition | Track4 fit:00:21:46–02:55:28 PST,153.33 minutes; score:02:59:27–03:03:07 PST,3.5 minutes. Original fit/score outputs preserved. The separate local CPU demonstration had a SIGTERM interruption and an unchanged-settings retry; it contributes no research result. Primary/rotation queues continue. |
| Audit author/date; independent metric replay; bundle reload evidence | Codex collector and pinned replay helper; 29 collected units passed all2,136 exported age-MAE comparisons (90 per Track1 unit,44 per Track2 unit,80 per Track3 unit). Per-file hashes, archive receipts and detailed audits are in `agent_exchange/run_artifacts/codex_20261207_6758b83/collected/`. Track4 fitting and inference-only scoring completed; independent age and AA/composite audits pass. |

| Track / block | Planned scope | Completed and audited | Missing / failed / deferred |
|---|---|---|---|
| 1: masked reconstruction | All15 units, each with all frozen masks/paired arms | 14/15 units; primary-mask age endpoints independently replayed | 1 unit remains; other-mask/reconstruction metrics lack per-sample replay exports |
| 2: biological modules | All15 units with matched references, regularization and graph controls | 9/15 units; all exported age-MAE endpoints replayed | 6 units remain |
| 3: primary tuning and blends | Complete matched configurations, model reps and controls | 6/15 units; selected validation/scoring and blend MAEs replayed | 9 units remain; unselected candidate per-repetition metrics are outside independent replay |
| 3: rotations / secondary architectures | Only the blocks selected by the recorded timing gate | PENDING | PENDING |
| 4: final fits and benchmark | Three fit seeds; all clocks and original13 native-27K imputers saved before benchmark scoring | All 3 fit seeds and scoring completed; age plus AA/composite audits pass; all 19 clocks and 13 native imputers reported | Attribution ranking/universe checks remain separate; no new enrichment claim |

For sharded jobs, retain source tags and unique unit/arm/rep keys when merging. Check duplicates, expected rows, paired comparator coverage and prediction finiteness. Recompute metrics from predictions. Keep incomplete blocks visible; never silently reduce denominators, drop cohorts, or mix partial and complete results. Collection receipts identify each actual completed run folder and file hash. The planned15-unit summary is withheld until all units and three seeds are present. Tables retain the predeclared descriptive SD over15 units; supporting tables also show five-fold means within each seed and SD across the three seed means. These are different descriptive dispersions, neither an independent-replicate confidence interval. Expected filenames below must be reconciled with the pinned launch snapshot.

## Table A: matched clocks and blends (Track 3)

Expected inputs: `selected_units.csv`, `all_candidates.csv`, `blend_units.csv`, `predictions_va_and_sc.csv.gz`, `config.json`; `rotation5_units.csv` only if that block completes. Preserve the three model reps within each unit and the ensemble/selection rule. Include EN, Ridge, `mlp_S`, real/rewired/ER/empty GCN, validation-selected EN blends and fixed 50/50 blends. Keep the historical pooled-selected MLP reference and secondary blocks separately labeled.

| Block / arm | Selector / blend rule | Complete units / planned | Cohort-mean MAE, unit mean ± SD (years) | Pooled MAE, unit mean ± SD (years) | Paired Δ vs named reference / wins | Audit source |
|---|---|---|---|---|---|---|
| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Use `Δ = MAE(arm) − MAE(reference)` throughout this report: negative favors the arm. Compute differences and wins only on explicitly matched complete units; name the reference and denominator. Report blend weights, zero-weight frequency and validation-error correlations in a supporting table. **Interpretation: PENDING AUDIT.**

## Table B: masked-platform transfer (Track 1)

Expected inputs: `units.csv`, `predictions_primary_27k.csv.gz`, `config.json`, and replayed `summary.csv` / `paired.csv`. Primary endpoint: frozen `mlp_S` cohort-mean age MAE under `gpl8490_27k`. Include every frozen non-graph baseline, graph imputer and control; label the unmasked oracle reference separately. Other masks, clocks and reconstruction metrics are secondary.

| Mask / arm | Clock | Complete units | Observed probes in P_2000 / S; finite hidden targets | Cohort-mean age MAE, unit mean ± SD (years) | Paired Δ vs named reference | Beta MSE on S / denominator | Audit source |
|---|---|---|---|---|---|---|---|
| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Report actual fold-specific coverage, not nominal platform size. Naturally missing beta values never supply reconstruction truth. Label classical-clock masks as the declared extreme stress test. Separate cohort-balanced and pooled reconstruction MSE; retain undefined values when no eligible target exists. **Interpretation: PENDING AUDIT.**

## Table C: biological modules and matched feature access (Track 2)

Expected inputs: `units.csv`, `predictions.csv.gz`, `config.json`, and replayed `summary.csv` / `paired.csv`. Compare real, two rewired and empty module graphs within each reference-features × regularization setting, alongside matched EN/MLP arms. Record support size, module/edge counts, reference coverage and selected regularization weights.

| Model / graph | References off/on | Regularization off/on; selection rule | Complete units | Cohort-mean MAE, unit mean ± SD (years) | Paired Δ vs matched reference | Audit source |
|---|---|---|---|---|---|---|
| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Describe this block as development-only unless an explicitly frozen external comparison is actually completed. Reference/regularization effects and topology effects are distinct questions; note differences in tuning budgets. Curated-set enrichment in sets already used to construct the graph is recovery of an injected prior, not independent biological validation. **Interpretation: PENDING AUDIT.**

## Table D: final benchmark and native-27K evaluation (Track 4)

Expected inputs: frozen `models_s*.pt`, `fits.csv`, reload evidence, `bench_predictions.csv.gz`, `eligibility_counts.csv`, `hc_by_study_seed.csv`, `hc_paired_study_diffs.csv`, `scores.csv`, `native_27k_predictions.csv.gz`, `native_27k_hc_by_study.csv`, `native_27k_hc_summary.csv`, and `config.json`. Use the actual frozen model/imputer inventory; identify any omitted control explicitly.

| Endpoint / eligible subset | Model / imputer | Eligible samples / studies | Audited fit seeds | Metric and units; mean ± fit-seed SD | Paired study-level comparison | Audit source |
|---|---|---|---|---|---|---|
| HC chronological age | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| AA1 / AA2, separately | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Native-27K age-known HC | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Show study-equal and pooled age MAE separately. Give the AA score definition and eligible task counts rather than labeling it age MAE. Native-27K conclusions must acknowledge the small number of eligible studies. Seed-wise integrated gradients/enrichment are supplementary only after their own audit; record nonzero ranking size, gene universe, top-N rule and multiplicity adjustment. **Interpretation: PENDING AUDIT.**

## Figure plan

| Figure | Intended content | Required caption evidence | Status |
|---|---|---|---|
| 1: evaluation design | Two-panel primary development and saved-artifact external-transfer schematic; graph formulation explained in prose/snippets | Fit/validation/scoring boundaries, validation-selected support, prior exposure and excluded outer-test rows | READY: figures/ac_overnight_methods_20261208.svg and .png; root visually checked |
| 2: matched graph comparisons | Fixed-order absolute MAEs for Track3 standalone clocks and both blend modes, alongside paired descriptive tables | All3 seed means and descriptive seed-mean SD; exact paired denominator in accompanying table; no independent-replicate CI | Plotter prepared and synthetic layouts checked; real figures require complete audited data |
| 3: robustness panels | Track 1 primary-mask comparisons plus Track 2 matched reference/regularization contrasts; secondary masks remain labeled | Eligible probes/units; matched baselines; selected parameters; explicit exploratory scope | PENDING audited data |

Use one consistent axis/metric within each panel. Store the plotting script, source-table hashes and a complete caption with each final figure. Do not select a panel because it shows a favorable result. Benchmark/attribution figures are optional additions after Tables A–D are audited.

## Private submission handoff

Reusable materials: [existing blog outline](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/blog/zr/outline_zr.md), [synthetic PyG snippets](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/blog/zr/snippets_zr.py), and [existing evaluation pipeline](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/fig_pipeline_zr.png). These older materials need scope and claim updates; this scaffold imports no historical result conclusions.

- Audited findings, remaining limitations and complete figure captions: **PENDING**.
- Final private Medium prose, required author byline, numbered references and account name: **PENDING**.
- Commented Colab with public-data/code access, exact reproduction commands and table/figure rebuilds, checked in a fresh runtime: **PENDING**. Loading saved tables alone is not established as meeting the documented reproduction requirement.
- Team review and course-staff publication process: **PENDING**. Nothing is published by this report.

Submission details and rubric: [project guide](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/docs/PROJECT.md:33). Final conclusions must name the model, graph, data, selector, completed seed/unit scope and metric; no new result claim belongs here until its audit source is filled.

## Audited Track 4 result package — 2026-12-08 03:13 PST

The complete descriptive report is [track4_verified_ac_20261208](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/report_receipt.json), receipt SHA `d26bfadb80870c27beb5267f05cde84febb49aa8d2aca8061049424f2f3f208c`. It retains all19 clocks and13 imputers over3fit seeds. HC has2,830 unique samples/40studies; native HC has103 samples/2studies. The [wording-reviewed result insert](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_results_insert_ac_20261208.md) and [complete Markdown tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_complete_tables_ac_20261208.md) accompany the data tables. Root integrated the exact reviewed corrections into the main draft; no scientific settings changed. Separate full-width image derivatives preserve all rows, seed points and shared axes. Age audit SHA `1f0a4f06b3800458d2a5c39d123e732b6df00c36687ff31b8d7f3666acceed4c`; AA audit SHA `c44d73c43a7f3a298503c2c91d002b602d176a056322a5beafe99db0c4fba509`.
