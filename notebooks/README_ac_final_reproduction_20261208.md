# One notebook: live clock fitting and complete result replay

Use [ac_final_reproduction_20261208.ipynb](ac_final_reproduction_20261208.ipynb) as
the submission notebook. Default `RUN_MODE="submission"` combines a small real-data
comparison using the actual frozen `GNNClock` and `MLPClock` classes with the
complete saved-result audit, which checks all 35 reported CSV files.

After replay, six expandable tables show the article's cohort/study-equal endpoints
and two regenerated figures appear inline. Every method/control is retained for
each displayed endpoint; these research results are separate from the small live-run
scores. The display checks each artifact against the completed replay
receipt and formats existing values without recomputing or changing results.

**The shared Drive bundle is configured and verified.** Open the notebook and
Run all; the default path does not ask graders for GitHub credentials or a Drive
mount. To explore without the bundle, select `quick`.

| Mode | Work performed |
|---|---|
| `submission` (default) | Fresh real-graph GNN, rewired GNN and MLP mini-fits plus two simple references, followed by all 35 saved-result CSV checks. |
| `quick` | Public-data run with four standalone small-data GCNs (real, rewired, ER and empty edges) plus two simple references. No bundle or login. |
| `replay` | Complete saved-result audit without fresh training. |
| `full` | Prints a plan, then optionally rebuilds full public data and runs selected complete frozen Track 3 or rotation units on CUDA. |

## Live example and scientific scope

The fixed run uses 112 people and 64 CpGs. Fitting studies
GSE40005/GSE120307/GSE67490 contain 68 people; validation studies
GSE78743/GSE65638 contain 32; held-out GSE145254 contains 12. Roles respect the
existing seed-0 fold assignment but use only a small subset of those folds. Seven
public files total about 251 MB. Their sizes and SHA-256 identities are checked
against fixed pins from ComputAgeBench revision
`3cf52681537b303a5b7e21df03a3ae0a94ed497e`, licensed CC BY-SA 4.0.

Feature screening, imputation, scaling and graph construction use fitting studies
only. All three submission models use the same 64 inputs, study splits, seed,
width 16 and fixed training budget: at most 60 epochs, patience 8, Adam learning
rate 0.003 and weight decay 0.001. Checkpoint selection uses validation-study MAE;
the held-out study is scored once after selection. The MLP has two hidden layers
of width 16. The two GNNs differ only in real versus degree-preserving rewired
edges. The linear skips are trainable and randomly initialized, not pretrained
ElasticNet clocks.

The live comparison also includes the arithmetic mean of fitting ages and a
**64-CpG ElasticNet reference**, separate from the article's full-research
ElasticNet. It uses the same standardized features and transformed target,
`l1_ratio=0.5`, and 40 penalties spanning a fitting-derived maximum down to
one-thousandth of that value. Equal-study validation MAE selects the penalty;
the test study is scored only after selection. Reference metadata and scores
are saved separately from the original three neural results. These checks add
context to the small live run, not evidence to the research comparison.

Submission mode imports the actual classes from the verified frozen
`source_primary/src/gnn_models.py` package member. Its source identity is checked
and recorded. The visible standalone `TeachingGCN` class and the five article
code snippets remain available to explain the computation; quick mode fits those
standalone models. The article snippets match the notebook; their calculations are unchanged.

**The mini-fit scores are excluded from the research results.** One seed, one
held-out study, reduced feature count and small model width cannot reproduce the
article's uncertainty, graph equivalence test, full tuning grid or benchmark
transfer. Saved-result replay checks the article's reporting arithmetic; it does
not refit its model campaign or repeat benchmark inference.

## Drive bundle or private GitHub fallback

The default `ASSET_SOURCE="drive"` uses one separately shared curated ZIP and needs
no GitHub repository access, cookies or Drive mount. It includes exact saved
predictions/results, the frozen first-party source/support needed to reproduce
them, and two verified launchers. It is not the complete repository and contains
no raw methylation matrices or model weights.

Bundle: `cs224w_reproduction_bundle_20261208.zip`, **143,075,437 bytes**, SHA-256
`6d52f31b8d35cc8a21e9d61192d3330cc9063e005c074b0338ce9bbe19757a0b`.
The [shared ZIP](https://drive.google.com/file/d/1zKw2WSNLutovp6ITyw9vd9I5ZOJKbVAt/view?usp=sharing)
is configured in the notebook. Its real anonymous download and full combined run
passed. The [Drive delivery guide](../reports/final/drive_delivery_ac_20261208.md)
records the sharing arrangement and completed Colab verification.

The notebook uses [gdown 6.5.2](https://github.com/wkentaro/gdown/tree/v6.5.2) for
large-file confirmations, disables cookies and retains TLS verification. It caps
download size, checks the outer ZIP hash and all six fixed members, and rejects
unexpected/duplicate names, traversal, links, oversized files and changed hashes.
The inner archives retain their original independent hash checks and safe tar
extraction. Missing dependencies are installed only inside disposable Colab; local
execution needs a prepared environment. An already-imported older gdown requires
a runtime restart before the pinned version can be used.

Explicit `ASSET_SOURCE="github"` remains available for team/reviewer use with read
access to `TheFinestArtist-Research/CS224W-Epi-Clock`. Put a suitable token into
Colab Secrets as `GITHUB_TOKEN` or use the hidden prompt. Tokens are never written
to notebook output or disk and never forwarded to signed asset redirects. Drive
mode does not enter this credential path. Both sources provide identical inner
payload bytes.

## Explicit full frozen GPU training

Only `RUN_MODE="full"` plus `START_FULL_TRAINING=True` launches full data preparation
and research training. Choose a CUDA GPU such as T4; TPU is unsupported. Configure
`FULL_TRACK="t3"` or `"t3-rotations"`, `FULL_SEEDS` and `FULL_FOLDS`. Seed `0`, fold
`0` selects one complete scientific unit. Seeds `0 1 2` and folds `0 1 2 3 4`
select all 15 units for one track. Partial coverage is labeled; even a complete
single-track grid does not reproduce the entire article.

The original settings, inner selection and controls are preserved. This path
downloads about 18.7 GB of public training inputs and needs at least 45 GB free
disk plus sufficient RAM. A full grid can exceed a Colab session. T1, T2 and T4
show prerequisite-only plans and refuse execution because portable provenance
for their external annotation/probe/benchmark resources is absent.

Use a new dedicated `FULL_WORK_DIR`. Completed units are skipped only after their
atomic DONE records and hashes pass verification. Interrupted units restart in a
fresh attempt; there is no epoch-level resume. Preserve the owned folder across
sessions and never use shared team Data or another project directory. See the
[full-training guide](../reports/final/colab_full_training_guide_ac_20261208.md).

## Verification history

The verified Drive extension passed 15 focused transport/ZIP tests and independent
review, including extraction of the real local ZIP and all six member hashes.
Fresh local kernels passed its public run, authenticated GitHub fallback, and
an offline Drive-path full plan. The offline check replaced only the network
transfer with the real local ZIP; it is not evidence of a request to Google Drive.
The full-training helper separately passed 18 plan/ownership/resume tests.

An earlier combined path passed all 16 delivered code cells in a fresh local
Linux kernel in **82.23 seconds**: three actual frozen-class mini-fits and all
35 byte-identical CSV checks, with named package inputs unchanged. The fitting
portion took **0.62 seconds**. This check downloaded the public small-data data,
but substituted the exact local bundle bytes for the still-unconfigured Drive
transfer. It therefore does not measure real Drive download time. The current
quick fallback passed separately in **18.32 seconds** without requesting assets
or credentials. The blank-link guard was checked to stop before creating data
or model runtime state.

After that fresh run, only the frozen-model loader was hardened: it now checks
external manifest/model pins and compiles the exact verified source bytes without
reading or creating bytecode caches. Four focused checks pass for both pin
failures, a deliberately poisoned cache, and no cache creation with ordinary
Python bytecode behavior enabled. The model source, settings and all other cells
are unchanged; the full fit/replay was not repeated for this loader-only change.

The configured notebook before the setup-text cleanup, SHA-256
`606f931804650079d3ae8f13da07e84cb7ee5159916e5e8ab3a33492113f3ff0`, then passed an
unchanged fresh Linux-kernel run using the **real shared Google Drive file** in
**83.46 seconds**. It verified the 143,075,437-byte ZIP, trained all three clocks
(0.63 seconds fitting), reproduced all 35 CSVs exactly, and preserved package inputs.
No network client was replaced, no execution-copy settings were overridden, and no
GitHub credentials, cookies or personal Drive mount were used. The kernel shut down.

The short-run target is not a guarantee for Google Colab cold starts, networks or
hardware. An earlier shared Colab run recorded a successful Drive download and all
three live clock fits. Its saved-result replay passed both Track 4 audits, then
stopped when the strict audit-record comparison found different pandas/SciPy
versions and floating-point residuals. The original numerical tolerances passed;
the corrected baseline subsequently completed successfully in Google Colab (see below). The default link is
already configured; no link-entry step remains.

The current revision removes obsolete setup prose and the Drive-link/source form
fields while preserving the mode selector. Replay subprocess failures now print
their underlying diagnostic output in the notebook. Replay probes its child
interpreter and, when needed in Colab, installs NumPy 2.4.6, pandas 2.3.3 and
SciPy 1.17.1 into a fresh scratch directory used only by that child. It verifies
both the imported versions and their locations. Existing kernel packages are
unchanged, and all original audit tolerances and exact CSV checks remain intact.
The setup-only AST comparison, four focused error-output checks and seven replay
dependency checks are recorded separately from the earlier complete execution.

The exact replay helper subsequently passed a fresh local **Python 3.13.13**
kernel using those pinned versions: all 35 CSVs matched byte for byte in **65.82
seconds**, immutable inputs stayed unchanged and the kernel exited. A separate
execution of the actual notebook dependency-preparation function installed the
real binary wheels in **15.99 seconds**, with the parent retaining Colab's
original pandas 2.2.3 and SciPy 1.16.3. These checks validate the compatibility fix
locally. The user's corrected Colab then completed all 16 code cells and all
35 exact CSV comparisons in **153.1 seconds after runtime imports**, with no errors.
The saved sources match the dependency-fixed baseline; only three Markdown cells
were edited by the user. The [saved Colab receipt](../reports/final/reproduction_checks/shared_colab_success.json)
records the public link, source hashes and completion output. This observed run
exceeds the two-minute target; installation, network and hardware timings vary.

The final revision preserves those user edits, replaces the remaining
reader-facing lesson terminology, and adds the verified inline tables/figures.
It also incorporates Claude's follow-up review: two simple reference models,
cell-specific comments, an explanation of the graph's degree after symmetrization,
and a narrowly scoped TorchScript deprecation filter. The neural settings, cell
layout and replay gates are unchanged. The final revision is now applied to the
shared notebook and its completed outputs are saved.

This exact revision then passed a fresh local CPU kernel with real anonymous
public-data and Drive downloads in **93.11 seconds**. All 16 code cells completed,
including two reference models, six inline tables, two regenerated figures and
35 byte-identical CSV checks. The three neural metrics and prediction vectors
were identical to the earlier local run. The [execution receipt](../reports/final/reproduction_checks/claude_review_execution.json)
separates this local verification from the previously saved Google Colab run.

The [final shared Colab](https://colab.research.google.com/drive/1mZN7dQrcYTFulIE5WSgTJLtsVahThw7I)
then completed all 16 code cells on CUDA in **132.2 seconds after runtime imports**.
All 16 executable cell sources match the current notebook. The saved outputs contain the
three neural fits, two references, all 35 exact CSV checks, six research tables
and two regenerated figures, with no errors. The [final Colab receipt](../reports/final/reproduction_checks/shared_colab_final_success.json)
records anonymous access and the completed user-run output. No upload or rerun
remains pending for this version.


The exact original research notebook remains archived separately for inspection,
SHA-256 `494a4991c140ccc8558f06f4c4a57faa723f51e85bc917f062d66e47ced4495c`; it is not a
second submission notebook. Earlier proof and exact notebook/README backups remain
unchanged in `agent_exchange/notebook_tutorial_revision_20261208/` and
`agent_exchange/notebook_drive_transport_20261208/`. Current combined-mode evidence
is in `agent_exchange/notebook_submission_mode_20261208/`; the final real-Drive
receipt is in `agent_exchange/notebook_actual_drive_execution_20261208/execution1/`.

This format is Anna's approved working interpretation of the course requirement;
separate explicit Colab-specific staff approval is not documented. Scientific
results and frozen research settings are unchanged.

A later local appendix edit changes one relative archive link to plain code text.
It changes no executable cell and requires no rerun of the saved Colab.
