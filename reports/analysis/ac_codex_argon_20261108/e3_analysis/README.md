# Completed E3 analysis

The script analyzes the completed E3 full run. It writes findings and advancement decisions to `RESULTS.md` only after the full-run independent audit passes. Preparation used the completed smoke configuration and CSV headers, without reading smoke scores.

The full run and independent audit are now complete: 577,161 predictions and 585 arm/unit records. **No subset passes C017.** See [RESULTS.md](RESULTS.md) for the primary screen, pooled sensitivity, feature-content comparisons, graph metadata, and limitations.

![E3 subset and graph controls](e3_subset_graph_controls.png)

The [SVG figure](e3_subset_graph_controls.svg) retains editable text. `plot_e3.py` reproduces both formats from the verified `arm_means.csv` and `verification.json` beside it:

```bash
MPLCONFIGDIR=/tmp/ac_e3_plot_cache PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reports/analysis/ac_codex_argon_20261108/e3_analysis/plot_e3.py
```

The frozen C017 primary screen uses cohort-selected checkpoints and mean unit cohort-MAE. For a subset to qualify for a proposed frozen rotation check, **both** real-GCN numerical repeats must be lower than their repeat-matched rewired control, that subset's empty control, and `mlp_S__sel_cohort`. Pooled-selected comparisons are sensitivity results. The original pooled MLP-S reference, **3.603146** years on the cohort scale, is also retained as a stronger additional reference without changing C017.

To reproduce the full analysis from the completed result folder and its passing independent audit, choose a new output directory:

```bash
python reports/analysis/ac_codex_argon_20261108/e3_analysis/analyze.py \
  --run results/gcn_subset_controls_ac_argon_codex_e3_20261108 \
  --audit-report reports/analysis/ac_codex_argon_20261108/e3_audit/audit.json \
  --output-dir reports/analysis/ac_codex_argon_20261108/e3_analysis_recomputed
```

The script recomputes errors from predictions and writes `RESULTS.md`, exact paired contrasts with all three fold-seed means, S/T/R feature-content comparisons, numerical-repeat differences, recorded graph degree/isolation statistics, subset overlaps, parameter counts, and the frozen screening decisions. All output files must be new.

There are 39 output arms but 18 neural training trajectories per unit; saving two validation selectors does not create an additional training trajectory. Numerical executions are not independent seeds. The 15 development units overlap, so no independent-unit confidence intervals or p-values are computed. GCN subset comparisons change both feature content and the rebuilt graph; matched MLP comparisons provide the non-graph feature-content comparison.

The `--schema-only` mode reads only a completed smoke configuration and CSV headers, produces no scientific result table, and cannot advance a candidate. Frozen experiment source: `bf3df5af22f0a1301e7f57a855a5fc65290010ee72337fabd06416bf637a527e`.
