# Complete-primary-summary plotting helper

[plot_primary_summaries_ac_20261208.py](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/plot_primary_summaries_ac_20261208.py) creates fixed-order absolute-MAE figures only after a full primary track is complete. It reads no raw data, per-sample predictions, models, experiment runners, or unselected candidate table. No real overnight outcomes were read during preparation; all rendered previews and test fixtures remain under `/tmp/codex_primary_plot_fixture_20261208/`.

## Required inputs and gate

Pass an explicit absolute output directory of the pinned primary summarizer. `completeness.json` must report all 15 units complete, no missing units, and scientific summaries written. `provenance.json` must match the frozen scientific commit, all source hashes and fixed configuration, the collector/auditor/summarizer hashes, every expected unit and worker, recorded source/audit-file digest evidence, and a common Torch version. Completeness and provenance are checked before opening scientific CSVs.

Every group and metric in the relevant summary families must be present exactly once, with all three seed rows and five folds per seed. All means/SDs must be finite and nonnegative. Scope, replay status, units and mask labels are checked. The grand mean, recorded seed means and seed-mean SD are recomputed from the three per-seed rows. All plotted endpoints require passed independent-replay labels. Input bytes are hashed before and after plotting. Output uses a fresh directory, created only after input validation; existing output directories and all source files are preserved.

The pinned summarizer SHA256 is `63a40d5e8f223c0bb27e5b06b72b8466c33bbe21fc5f6e210cf5e20fec266662`; scientific source commit is `6758b83300e6d1497be5f8f714946d21373210ad`. The plotter also checks the local summarizer source bytes before reading inputs. Its path is the `SUMMARIZER` constant. A portable wrapper may relocate only that path after verifying the unchanged helper bytes, while retaining the expected hash and recording the actual dependency path in wrapper provenance.

**Provenance limit:** the existing summarizer does not hash its generated CSVs in its own provenance. The plotter records those CSV hashes and checks internal consistency, but cannot authenticate a coordinated edit of both per-seed and summary CSVs. Root will create a separate hash receipt immediately after producing a fresh summary; compare the plotting `source_csv_hashes` with that receipt. The original 15-unit SD cannot be reconstructed from three seed means and is not plotted. This helper does not replace the upstream collection/metric audit.

## Fixed figures

- **Track 1:** primary GPL8490/27K mask, frozen `mlp_S` endpoint, every one of the 14 imputation methods plus the separately shaded unmasked reference. The plotted reference is the audited row's `mlp_S` metric, not the repeated unmasked diagnostic column. No other mask or clock is selected for this primary figure.
- **Track 2:** four reference-access × cohort-penalty panels. Every panel retains real modules, two rewires, empty edges, matched MLP, and an access-matched ElasticNet anchor. `enet` and `enet_ref` are unpenalized and each is reused across its corresponding penalty panels; the title/caption disclose this. The penalty is age-residualized cohort-mean activation dispersion, not generic covariance CORAL or a causal intervention.
- **Track 3:** all eight selected standalone arms, with the historical pooled-validation-selector, one-repetition MLP in a separate panel; all 12 blend rows in validation-selected and fixed 50/50 panels. Components are always Ridge, MLP, real GCN, rewired GCN, ER GCN, empty-edge GCN. `all_candidates` is never opened.

All orderings are fixed in source and never ranked by error. Each row shows all three five-fold seed means, their equal mean, and sample SD (`ddof=1`) across those three means. The main axis is **Fold-mean inner cohort MAE (years)**. Optional pooled companions use **Fold-mean within-unit pooled MAE (years)**; they average unit-specific pooled errors and are never described as global pooled-sample error. SDs are descriptive; overlapping units are not independent replicates and bars are not confidence intervals. No p-values, significance annotations, outcome-selected panels, paired differences, or win counts are produced. Root's planned paired tables are a separate reporting step.

Each output directory contains editable SVGs, 320-dpi PNGs, full captions, and `provenance.json` with exact source CSV hashes, fixed panel/arm inventories, seed coverage, output hashes, plotting-script hash and software version. All text must fit the figure bounds before files are saved.

## Invocation after a complete audited summary exists

Set the two path variables explicitly; `PRIMARY_FIGURE_DIR` must not exist and its parent must already exist. Select the track matching the input summary. `--include-pooled` adds separately labeled companion figures.

```bash
PYTHONDONTWRITEBYTECODE=1 \
/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/.venv/bin/python -B \
  /home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/plot_primary_summaries_ac_20261208.py \
  --summary-dir "$PRIMARY_SUMMARY_DIR" \
  --track t1 \
  --output-dir "$PRIMARY_FIGURE_DIR" \
  --include-pooled
```

The CLI prints `PASS` or `FAIL` and exits 0 or 1. For diagnostic exceptions, the Python API exposes `validate_summary(summary_dir, track)` and `build_plots(summary_dir, output_dir, track, include_pooled=False)`.

## Synthetic verification

[Synthetic tests](/home/anna_intercellular_ai/DBDS/agent_exchange/audit_tools/primary_plotting_20261208/test_plot_primary.py): **76 passed in 31.62 seconds** using the existing project `.venv`, without bytecode or pytest cache. Tests create full synthetic summary tables via the summarizer's pure aggregation function only; collector access and real input loading are not used. Coverage includes all tracks and both scales, exact fixed rosters and seed coverage, corrupted metadata, missing/duplicate groups, changed summary means, nonfinite/negative metrics, validation before CSV access, no candidate reads, input preservation and output overwrite prevention.

Tested plotter SHA256: `7c3a9608af8f6ce783f3edce4bfffb3f44c0d6916fdc65e2d9f425497510269a`.

Test SHA256: `426592bbaea6d536dcf18a538aab0ed21e849c4c5a258d276fade9a5db84b066`.

The four main synthetic layouts were inspected visually; labels, reference separation and three-seed marks are readable and unclipped. Synthetic previews illustrate layout only and must not be used as project findings.

```bash
PYTHONDONTWRITEBYTECODE=1 \
/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/.venv/bin/python -B -m pytest \
  -q -p no:cacheprovider \
  --basetemp=/tmp/codex_primary_plot_fixture_20261208/pytest_check \
  /home/anna_intercellular_ai/DBDS/agent_exchange/audit_tools/primary_plotting_20261208/test_plot_primary.py
```
