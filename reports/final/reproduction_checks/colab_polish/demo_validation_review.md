# Review of the small Colab age-prediction run

## Conclusion

The inspected code has no detected age-unit, target-inversion, graph-cache, or feature-scaling implementation error. A predeclared, fitting/validation-only extension of the training budget does **not** change the selected real-GNN or MLP checkpoints. The current evidence therefore does not support promising that longer training will repair their already-visible held-out scores.

Keep the original held-out study. Selecting a different study because the displayed test scores look bad would turn the demonstration into a result chosen using test outcomes. No test parquet, test target array, or alternative held-out score was used in this review.

## What was checked

The diagnostic uses the exact preprocessing and fitting function definitions from the current notebook, and verifies the frozen first-party clock implementation against SHA-256 `54dbf75a5d329046d5fec3c46cfc795c5b73c318c9251bd89ba9a00dad658086`. It retains the original studies, 68 fitting people, 32 validation people, 4,096 identifier-selected candidate CpGs, 64 fitting-age-selected CpGs, seed 7, graph, architecture, optimizer, dropout, and regularization. The test study is not loaded. This is an implementation diagnostic, not a new research experiment.

- The age transform and inverse agree to a maximum of `3.55e-15` years on fitting/validation ages.
- All standardized inputs are finite. Fitting feature means/scales are reused without refitting.
- The fitting-only correlation graph has the expected 485 undirected edges.
- Degree-preserving rewiring and fresh models reproduce the original validation numbers.
- The clock classes already include trainable linear skip terms; they are initialized randomly rather than initialized from a fitted ElasticNet. That is consistent with the current documented model and is not itself a bug.
- Checkpoint selection uses equal-study validation MAE in years. The training function receives no test inputs.

## A very small example with substantial study differences

The fitting age distributions differ sharply across studies:

| Role | Study | People | Minimum age | Maximum age | Mean age |
|---|---|---:|---:|---:|---:|
| Fitting | GSE120307 | 20 | 19 | 50 | 32.30 |
| Fitting | GSE40005 | 12 | 53 | 68 | 61.08 |
| Fitting | GSE67490 | 36 | 39 | 61 | 50.42 |
| Validation | GSE65638 | 16 | 21 | 32 | 26.25 |
| Validation | GSE78743 | 16 | 44 | 85 | 63.31 |

For the 64 selected CpGs, missingness rises from `0.184%` in fitting data to `7.275%` in validation data. The largest absolute fitting-standardized value is `3.38` in fitting data and `15.35` in validation data; `2.44%` of validation values exceed five fitting standard deviations. These observations establish distribution differences in fitting/validation data. They are not proof of the cause of the held-out errors, and no test-feature diagnostics were used to make this claim.

## The bounded budget comparison

Before fitting, `demo_validation_plan.md` declared exactly two budgets: original maximum 60 epochs/patience 8, and extended maximum 240 epochs/patience 30. No hyperparameter grid or additional candidate was tried after observing these results.

| Model | Original selected epoch | Original validation MAE | Extended selected epoch | Extended validation MAE |
|---|---:|---:|---:|---:|
| GNNClock, real graph | 3 | 9.869060 | 3 | 9.869060 |
| GNNClock, rewired graph | 4 | 11.359401 | 21 | 10.501542 |
| MLPClock | 4 | 13.744507 | 4 | 13.744507 |

The extended rewired run improves the younger validation study from `7.2030` to `4.9375` years while worsening the older validation study from `15.5158` to `16.0656` years. The equal-study average still improves. The selected real-GNN and MLP parameters are unchanged, so extending this budget cannot by itself alter their predictions on any input.

Under the predeclared average-validation criterion the extended budget is eligible as a notebook update, but its benefit is narrow. It should not be described as a solution to the reported generalization problem. It is also reasonable to leave the original example unchanged because the educational conclusion and the main concern remain the same. The root agent should decide before any revised example is scored on the fixed held-out study.

## Recommended presentation

Keep the actual frozen classes, original study split, baseline comparisons, and existing held-out results visible. Present the small run as an executable example of training, validation checkpoint selection, and evaluation under study differences. Reserve claims about graph benefit for the full saved-result comparisons displayed later in the notebook.

Suggested text near the comparison table:

> This small run fits the same model classes used in the project, using only 68 people and 64 CpG sites. Its purpose is to make the fitting and evaluation steps executable in a short session. With so little data, low validation error does not guarantee accurate predictions on another study: here the neural models perform worse than the simple references on the held-out study. The full experiments below use much larger datasets and repeated study splits to answer whether graphs help.

Suggested concise status beside the full-result tables:

> The live example above and the reproduced research results below use different sample sizes and training settings. Use the research tables for the article's conclusions.

If a substantially redesigned demo is desired later, define it as a new exploratory example with a documented development split and untouched evaluation data before running it. Do not replace this study based on its already-observed errors, hide the original comparison, or suggest that a good-looking revised demo independently validates the article.

## Artifacts

- `demo_validation_plan.md`: prefit candidate/decision plan, SHA-256 `95bc7f22e3f2cdd6cf1bf9c0d0b9b635a17f755476ac1b92e17641420ac68e47`.
- `demo_validation_diagnostic.py`: standalone CPU diagnostic, no test scoring call.
- `demo_validation_input_diagnostics.json`: feature and transform checks, notebook/source pins.
- `demo_fit_validation_age_coverage.csv`: fitting and validation study summaries.
- `demo_validation_budget_comparison.csv`: six bounded fits with per-study validation MAEs.
- `demo_validation_histories.json`: fitting loss and validation MAE by epoch only.
- `demo_validation_diagnostic_receipt.json`: script hash, elapsed time, six fits, zero test scoring calls.

All files are external review artifacts under `agent_exchange/reviews/colab_polish_20261208`; no repository files were edited by this review.
