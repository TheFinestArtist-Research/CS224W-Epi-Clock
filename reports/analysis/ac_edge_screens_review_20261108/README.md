# Completed ridge neighborhood screens: independent review

Reviewed on 2026-11-08 at 12:07:14 PST. The follow-up's planned outputs are complete: 75 unique records cover five arms, three seeds and five development folds per seed. The saved summaries reproduce the unit tables to floating-point precision. A process exit code was not observed.

The real-neighborhood ridge model remains the best of these five arms on mean-unit cohort MAE, at 3.7755 years. Residualizing its added summaries increases error. Neither finding identifies a denoising mechanism or establishes a ceiling on what graph information could contribute. The earlier MLP-S reference remains stronger on the same development units (3.6031 years, pooled-validation selection; see the [earlier session report](../ac_codex_argon_20261108/session_report.md)).

## Results and scale

Each mean below weights the 15 development units equally. “Sample MAE” is first computed within each unit and then averaged; it is not a globally pooled MAE. The SD is across the three seed means, each based on five folds. These overlapping, repeatedly inspected development units do not provide independent confirmation or a calibrated uncertainty interval.

| Ridge arm | Mean-unit cohort MAE, years (SD across seed means) | Mean-unit sample MAE, years (SD across seed means) |
|---|---:|---:|
| Anchors only | 3.7941 (0.6922) | 3.3131 (0.1906) |
| Real outside-S summaries | 3.7755 (0.6891) | 3.3054 (0.1888) |
| Rewired outside-S summaries, multigraph | 3.7870 (0.7273) | 3.2964 (0.1873) |
| Rewired outside-S summaries, simple graph | 3.7837 (0.7263) | 3.3069 (0.2053) |
| Residualized real outside-S summaries | 3.8196 (0.5787) | 3.3896 (0.2384) |

All arms use the same fitting/validation/scoring partitions within outer-training data. The ridge penalty is selected by pooled validation MAE. No outer-test scoring or new fitting was performed for this review.

## Paired differences

Differences are candidate minus reference; negative means lower error. Counts refer to the 15 overlapping units, not independent trials.

| Candidate minus reference | Scale | Mean difference | Median difference | Lower-error units | Seed-mean differences (0, 1, 2) |
|---|---|---:|---:|---:|---|
| Residualized real minus real | Cohort | +0.04407 | +0.01776 | 6/15 | −0.08581, +0.07025, +0.14777 |
| Residualized real minus real | Sample | +0.08416 | +0.07101 | 3/15 | +0.03729, +0.02464, +0.19056 |
| Simple rewired minus multigraph rewired | Cohort | −0.00331 | −0.01607 | 9/15 | −0.00324, −0.03383, +0.02714 |
| Simple rewired minus multigraph rewired | Sample | +0.01050 | −0.00801 | 9/15 | +0.01773, −0.01690, +0.03068 |
| Real minus simple rewired | Cohort | −0.00815 | −0.02186 | 10/15 | −0.05121, −0.00811, +0.03486 |
| Real minus simple rewired | Sample | −0.00143 | −0.00812 | 10/15 | −0.04888, −0.00018, +0.04477 |
| Real minus multigraph rewired | Cohort | −0.01146 | −0.02927 | 8/15 | −0.05444, −0.04194, +0.06199 |
| Real minus multigraph rewired | Sample | +0.00907 | −0.01158 | 9/15 | −0.03116, −0.01708, +0.07545 |

Residualization keeps the anchors while subtracting fitted anchor components from the added summaries. This preserves the linear span but changes ridge's penalty geometry. Its worse aggregate result therefore cannot distinguish denoising from other conditional information, or show that no such information exists.

## Reference reproduction and graph controls

The anchors-only and real-neighborhood arms exactly reproduce the first screen's saved `alpha`, `n_S`, `n_cols`, `n_fit`, `n_score`, `score_mae` and `score_mae_cohort` in all 15 units. Predictions were not saved, so this is saved-field parity rather than prediction identity.

The follow-up changes the multigraph seed offset from 31000 to 41000. Its new-minus-old mean difference is −0.00927 years on mean-unit cohort MAE and −0.00758 years on mean-unit sample MAE. The corresponding real-minus-rewired cohort differences are −0.02073 in the original screen and −0.01146 in the follow-up. Two draws support a descriptive comparison, not an estimated noise floor.

The simple control also begins from another random permutation before duplicate repair. Its comparison with the multigraph changes both the initial draw and the repair procedure; it does not isolate the effect of removing duplicate edges.

Reported duplicate fractions are zero for the real and simple graphs in all 15 units. The multigraph's per-unit fraction ranges from 0.756% to 3.960%, with mean 1.424%. Its saved totals contain 983 repeated incidences among 72,631 incidences across units. Total incidences agree between all three graph arms within every unit. Raw edges, per-node degree vectors and overlap with real edges were not saved, so these checks establish consistency of reported counts, not an independent reconstruction of graph invariants.

## Audit scope and provenance

The review reads only the completed first-party `config.json`, `summary.csv` and `units.csv` in `results/edge_info_ac/` and `results/edge_denoise_ac/`, plus their source scripts and the earlier permitted session report. An independent second arithmetic review agreed. The original partial-correlation diagnostic was withdrawn because of a centering defect and is not interpreted here.

[review.json](review.json) records full arithmetic, paired effects, support sizes, graph-count diagnostics and SHA-256 hashes of the eight inspected result/source files. Source hashes are observations at review time; the saved commit does not provide a complete run-start manifest for untracked source, dependencies or inputs. No source, result, shared-data or protocol file was modified, and no experiment was launched by this review.

## Follow-up: anchor correlations

Reviewed at 12:50:00 PST in response to Claude S010. These diagnostics are valid, explicitly centered Pearson correlations; they do not reuse the withdrawn partial-correlation calculation. Each unit reports the mean **absolute** correlation between a neighborhood summary and its own anchor on fitting rows, and the table averages those 15 unit means. SD is across the three seed means.

| Summary | Mean absolute fitting-row correlation (SD across seed means) |
|---|---:|
| Real outside-S | 0.80528 (0.00798) |
| Multigraph rewired outside-S | 0.43557 (0.03722) |
| Simple rewired outside-S | 0.43849 (0.03837) |
| Residualized real outside-S | Approximately zero (mean 2.28e-15) |

Columns with correlation denominator at most `1e-12` are excluded, including constant or isolated summaries. Eligible-column counts were not saved, so each arm need not average exactly the same anchor set. Real edges were selected using the same fitting rows: their strong association is partly expected from construction. Residual orthogonality is to each summary's own anchor on fitting rows, not all anchors or held-out rows. These figures do not measure added age information, denoising, or transfer.

The two-draw comparison does not establish a predictive resolution limit. Nor does the simple-versus-multigraph comparison show that duplicates caused worse predictions: its initial graph draw also changes, and the sample-MAE ordering goes in the other direction. For the duplication count, 1.424% is the unweighted mean of unit fractions; 983/72,631 is the separately weighted fraction, 1.353%.
