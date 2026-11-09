# E2 identical-seed numerical repeats

Only the completed `selection_metric_ac_argon_codex_e2_20261108` run is analyzed. Each graph has two separately fitted executions using the same model seed, fitting inputs, graph object, initialization recipe and training settings. Repeat IDs do not change the seed or graph. The records confirm matching seeds and split/support/graph metadata; the recorded source hash matches the reviewed implementation that reuses `graphs_S[gkind]` across repeats.

All differences below are **repeat 1 minus repeat 0**. Positive MAE differences mean worse repeat 1. MAEs are first computed within each unit and then averaged over its 15 units. Cohort-MAE gives equal weight to scoring cohorts inside each unit. The three seed means are fold-seed summaries, not three new model seeds. Units share cohorts and samples; repeats and selector outputs are not independent replications. No confidence intervals, tests or significance claims are made.

## Error differences (years)

Mean |unit Δ| measures the typical magnitude of execution changes before opposite signs cancel in the overall mean.

| Graph | Selector | Cohort MAE rep 0 | Rep 1 | Δ cohort MAE | Mean absolute unit Δ | Δ pooled MAE | Largest absolute unit cohort Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| real | sel_cohort | 3.8471 | 4.2615 | +0.4144 | 0.6962 | +0.4193 | 4.5657 |
| real | sel_pooled | 3.8869 | 3.8974 | +0.0105 | 0.2902 | +0.1383 | 0.7958 |
| rewired | sel_cohort | 4.1715 | 4.4403 | +0.2688 | 0.5541 | +0.2463 | 3.0901 |
| rewired | sel_pooled | 4.2120 | 4.0645 | -0.1476 | 0.4686 | -0.0742 | 1.0119 |

## Checkpoints and individual predictions

Prediction MAD is the mean across units of that unit's mean absolute prediction difference. The last two columns describe all 14,799 matched sample appearances per pair; repeated SampleIDs in different fitted units remain separate appearances.

| Graph | Selector | Different selected epoch /15 | Different stopping length /15 | Prediction MAD | Appearance 95th percentile abs Δpred | Maximum abs Δpred |
|---|---|---:|---:|---:|---:|---:|
| real | sel_cohort | 11 | 12 | 1.5523 | 5.9594 | 24.6954 |
| real | sel_pooled | 12 | 12 | 1.3931 | 3.6733 | 13.1386 |
| rewired | sel_cohort | 13 | 12 | 2.9076 | 10.0972 | 15.6947 |
| rewired | sel_pooled | 12 | 12 | 2.2102 | 7.4719 | 14.1932 |

## Fold-seed means

Each entry is the average of five paired unit differences, in years.

| Graph | Selector | Cohort Δ seed 0 | Seed 1 | Seed 2 | Pooled Δ seed 0 | Seed 1 | Seed 2 |
|---|---|---:|---:|---:|---:|---:|---:|
| real | sel_cohort | +0.2739 | +1.2658 | -0.2964 | +0.1713 | +1.2701 | -0.1834 |
| real | sel_pooled | +0.1662 | +0.0260 | -0.1608 | +0.1238 | +0.3400 | -0.0489 |
| rewired | sel_cohort | +0.1232 | -0.1941 | +0.8772 | -0.0077 | -0.1868 | +0.9335 |
| rewired | sel_pooled | -0.2686 | -0.1961 | +0.0220 | -0.1251 | -0.0074 | -0.0900 |

## Consequence for the real-versus-rewired contrast

These are separately reported contrasts within each numerical repeat, not extra independent evidence. Negative values favor the real graph.

| Selector | Repeat | Mean real − rewired cohort MAE | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|---:|
| sel_cohort | 0 | -0.3245 | -0.3599 | -0.5239 | -0.0896 |
| sel_cohort | 1 | -0.1788 | -0.2092 | +0.9360 | -1.2632 |
| sel_pooled | 0 | -0.3252 | -0.1417 | -0.4368 | -0.3970 |
| sel_pooled | 1 | -0.1671 | +0.2931 | -0.2147 | -0.5798 |

## Interpretation and scope

The largest unit-level cohort-MAE change is +4.5657 years (real, sel_cohort, seed 1, fold 3): 1024 scoring samples in GSE147740. Its selected epochs change from 50 to 72, training lengths from 71 to 79, and cohort MAE from 2.5128 to 7.0785. This unit contributes +0.3044 years to that pair's overall gap; it remains included in the primary average. Small overall signed differences can conceal larger changes that cancel across units.

No repeat-unit pair has identical predictions. Even when selected epoch numbers match, predictions differ in four real/cohort, three real/pooled, two rewired/cohort and three rewired/pooled units. Those cases establish that checkpoint-number changes alone do not account for all prediction differences; they do not identify the underlying numerical operation.

The outputs establish execution sensitivity under an identical seeded recipe. They do not establish its unique numerical cause. Selected epochs and training lengths can change, so reported differences combine any optimization divergence with checkpoint selection and stopping differences. Saved predictions and unit metadata cannot separate these contributions or attribute all spread to scatter operations. Even matching selected epoch numbers do not imply matching fitted weights. No new fits or per-epoch logs were used.

Configuration: NVIDIA A100-SXM4-40GB; PyTorch 2.14.1+cu130; float32 designs; matmul TF32 disabled; float32 matmul precision `highest`. Source SHA: `acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd`. Complete input hashes and original config are in `provenance.json`.

## Files

- `repeat_summary.csv`: four graph/selector summaries, including signed and absolute MAE changes, checkpoint counts and prediction differences.
- `repeat_units.csv`: all 60 paired unit comparisons, both epochs/stopping lengths and per-unit prediction-disagreement quantiles.
- `repeat_seed_means.csv`: 12 graph/selector/fold-seed summaries.
- `prediction_differences.csv.gz`: 59,196 paired scoring appearances, with both predictions and their signed/absolute differences.
- `graph_contrasts.csv`: real-versus-rewired comparisons reported separately for both repeats and selectors.
- `provenance.json`: hashes, configuration and validation checks.
- `analyze_repeats.py`: reproduces this analysis from the completed E2 outputs only.
