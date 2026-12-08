# Historical P1 paragraph: provenance and replay

Prepared after observing `Tue Dec 8 00:46:17 PST 2026` with `date`. This note supports only the original P1 paragraph in the [private final draft](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/final_report_draft_ac_20261208.md). No December outcome files, third-party result files, queue/per-epoch logs, closed archives or raw data were opened. No models were fitted and no result files were changed.

## Scope and reading rule

[Protocol sections 1–5](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/plan/protocol_p1.md:11) fix P1's 2,000-CpG panel, fitting-only preprocessing/graph construction, whole-cohort validation, five-fold LSO and seeds 0–9. The saved P1 configuration confirms threshold 0.45, partner cap 10 before symmetrization, hidden size 32, two layers, dropout 0.2, AdamW learning rate 0.001, weight decay 0.0001, batch 128, cap 150 epochs and patience 20. Neural selection uses pooled validation age MAE, including the untrained state as a candidate. P1 ElasticNet uses a 40-alpha path and `l1_ratio=0.5`, selected by validation MSE; it is the `enet` arm of this same run, not a later 10,000-CpG or refit baseline.

[Section 8](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/plan/protocol_p1.md:141) was read in full before writing the result. It records the October 15 02:45 and 03:07 pre-read amendments, including the direction-first rule and two-way clustering. The ±0.3-year margin was retained. The 04:38 entry discloses interruption/resume and diagnostic exposure without changing sections 1–7. Earlier pilot exposure is also disclosed; this note makes no claim that all project cohorts were previously unseen.

The primary statistic is the equal-weight mean over 10 × 44 seed–cohort differences, `MAE(control) − MAE(real)`. The standard error clusters by the 50 seed–fold units and 44 cohorts, with 43 degrees of freedom. Significance is evaluated first, using Holm correction across the three controls. If neither all-positive nor all-negative significance holds, all three 90% intervals must lie strictly inside ±0.3 years for the prescribed equivalence reading. This is distinct from the descriptive December inner-unit summary.

| P1 control, all 44 cohorts | Control − real cohort-mean MAE (years) | Cluster-robust 90% interval | Holm p |
|---|---:|---|---:|
| Degree-preserving rewire | 0.041220090 | [−0.146397176, 0.228837356] | 1.000000000 |
| Erdős–Rényi | 0.110028244 | [−0.039220883, 0.259277372] | 0.665862448 |
| Empty edges | −0.029035683 | [−0.179503028, 0.121431662] | 1.000000000 |

All three intervals satisfy the original margin and neither significance direction is met. The predeclared sensitivity excluding GSE147740 also reproduces the equivalence reading; it does not replace the all-cohort result. The separate pooled sample MAEs, averaged over ten seeds with sample SD, are GCN **4.415532703 ± 0.349250502** and same-run ElasticNet **3.353492459 ± 0.119585667** years. These pooled values are not the cohort-mean estimator used in the graph equivalence test. P7 and third-party comparisons were not newly reconciled for this paragraph.

## Independent check and limits

The [exact Python replay body](/home/anna_intercellular_ai/DBDS/agent_exchange/audit_tools/historical_p1_20261208/replay_p1_ac.py) and [machine-readable receipt](/home/anna_intercellular_ai/DBDS/agent_exchange/audit_tools/historical_p1_20261208/receipt.json) preserve the already recorded successful execution. Packaging did not rerun the replay or reread result inputs. The receipt distinguishes that prior execution from packaging and records the command, source/input hashes, coverage and comparisons.

A read-only Python replay used pandas, NumPy and SciPy directly, without importing or running the project's analysis/training scripts. It checked all 445,080 exported rows: six arms × ten seeds × 7,418 samples, finite ages/predictions, unique sample–seed–arm keys, identical sample coverage, consistent age/study metadata, 46 studies mapped to 44 cohorts, and exact agreement with every `lso_s0`–`lso_s9` fold assignment. It then recomputed all six arms' pooled MAE means/sample SDs, the three primary control means, cluster standard errors, 90%/95% intervals and Holm values, plus the three declared cohort-exclusion sensitivity comparisons. Each checked numeric field matched the saved tables within `1e-10` years or absolute units as appropriate. The small-sample variance factors and nonpositive-variance fallback followed the recorded estimator; no new inferential rule was introduced.

The saved cohort table names a merge with `gnn_pilot_p1_linear`; the reviewed analysis code takes duplicate model names from the first run. All arms used in this paragraph exist in `gnn_pilot_p1` itself and replay directly from its predictions, so no linear-companion outcomes were needed. The three saved P1 config/summary/control-table hashes exactly match the milestone source manifest. The source commit below is that manifest's code anchor, **not an assertion that the P1 execution environment was independently reconstructed**. This check validates exported coverage and reporting arithmetic; it does not rerun fitting or audit all historical data preparation.

## Exact source identities

Every filesystem path below is absolute. The result filenames were named by [the project guide](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/docs/PROJECT.md:237), the [milestone source manifest](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/milestone/zr/sources_zr.json) or the reviewed first-party source. No broad result search was used.

| Source | SHA256 |
|---|---|
| [Protocol](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/plan/protocol_p1.md) | `ae71e54d9b896113bab4d7da9c7bb575cea5c87da3614ebc660a629e4704ce2c` |
| [Project guide](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/docs/PROJECT.md) | `7b0041e92b3f982d63d460078df5751cdcd3f94a71282271ed824aafac7812a1` |
| [Milestone source manifest](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/milestone/zr/sources_zr.json) | `2e97f2525ab3e1a78685c1b886a0ff26d9f40e124450125a0615adc88c78670e` |
| [P1 configuration](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/gnn_pilot_p1/config.json) | `8ea68afbeb90de1aa2e993e5e632c8d348493b1b4624832697c6e3be9e5d8279` |
| [P1 pooled metric summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/gnn_pilot_p1/metrics_summary.csv) | `50301ef477e427226998107ec760363974a20822f2cfaff190939f0d757bc885` |
| [P1 cohort-control table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/paired_controls_cohort_p1.csv) | `ac5ace3033022f33fe241fbb4d1e37886d89b2c0e26cd84b47d2c4ac39a1176b` |
| [P1 final prediction export](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/gnn_pilot_p1/predictions.csv.gz) | `271f1a8c9e033ce20b991a985e4fefedb9b654188f2846ffd389a7b8a4a41a3d` |
| [Cohort map](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/qc/cohorts.json) | `47eb1849b919551c38367c67d1fbc6f4cb44daa276591fa563aa734bf1340fd1` |
| [Frozen folds](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/splits/outer_folds.csv) | `5b9b8b76758e5c9603d1ccbf61cc4f367806b00d48a468ca9388cdc5a9f890fc` |

Source was read with `git show` from the local repository at manifest anchor `e18514d9a3620bd8386a676ef008e9225b750066`, without switching the checkout:

| Git object at that commit | SHA256 of blob bytes | Relevant evidence |
|---|---|---|
| `src/train_gnn.py` | `5972462b05c834bc0ee8cacda719e138a810e43903ec58c79772d87fe722f9aa` | Lines 228–259: ElasticNet selector; 392–420: pooled validation-MAE checkpoint selector; 717–729: pooled-per-seed summary; 1075–1079: final prediction export. |
| `src/analyze_controls.py` | `650e627264d31e9c0b164d7a46cd4dee39fd248dabeb7c625becce7d6f21a432` | Lines 108–142: cohort aggregation and merge; 145–217: Holm/cluster estimator; 253–275: ordered reading rule. |
| `src/data.py` | `0ac372ba2c8d8cd5c3846407954430e2e1c5f42d705e12f941c4d7f515d996e0` | Lines 101–114: explicit `results/qc/cohorts.json` mapping. |
