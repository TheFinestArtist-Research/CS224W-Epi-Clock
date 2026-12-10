# Final project: article, notebook and evidence

Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren — Stanford CS224W

For Medium, use the [clean article body](reader_article_medium_body_ac_20261208.md) and [image/paste guide](MEDIUM_PUBLISHING_GUIDE_ac_20261208.md).
The [annotated article](reader_article_tutorial_ac_20261208.md) retains the claim markers for review.
The article includes the experimental findings, explanatory figures, five runnable
PyG examples, and interpretations connected to the course lectures. The
[detailed report](reader_support/final_report_draft_ac_20261208.md) and
[methods](overnight_methods_ac_20261208.md) retain the complete scope and limitations.
The shorter article moves exact test intervals, additional result values and
subgroup details to a [statistical appendix](../../notebooks/ac_article_statistical_appendix_20261208.md).
It is included in the repository notebook and the user's new
[shared appendix cell](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql#scrollTo=n23zrykS7BDL).
Ten article figures now use reader-facing labels; their plotted results and
the article's limitations are unchanged. The user's earlier saved ordinary run
is described below; the latest full-training tools still need delivery to Colab.

## Run the notebook

**There is one notebook to submit:** `ac_final_reproduction_20261208.ipynb`.
Its current source has **29 cells, including 16 code cells**, is **158,562 bytes**,
and has SHA-256
`b22f0c16484db549e317f9278c1ee5a91bf28f6dbb882b5c737cdbd899bbd9b7`.
It preserves all cell IDs and 25 cell sources from the uploaded notebook,
including the separate appendix `n23zrykS7BDL`. Four sources changed: the replay
bootstrap and execution cell, and the full-training introduction and launcher.
Saved outputs and execution metadata were cleared.
Run its cells in order: the live comparison and saved-result replay are always
attempted, with no runner-selection menu. The separately named research archive
preserves the old audit workflow and is not a second submission notebook.

Open the [shared Colab notebook](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql)
or [download its source](../../notebooks/ac_final_reproduction_20261208.ipynb).
The configured Drive ZIP supplies the reproduction assets without access to the
private repository. The [Drive delivery guide](drive_delivery_ac_20261208.md)
records the shared files.

**Current validation:** this exact 29-cell source completed all 16 code cells
and one full Track 3 seed-0/fold-0 unit on our **NVIDIA L4 / Python 3.11** worker in
**59.7 minutes**, with no saved errors. All **35 replay CSVs were byte-identical
on this worker**. The run reused **49 hash-verified inputs through read-only
mounts**, then performed fresh preparation and GPU training. Seven prepared-input
and nine unit-output hashes passed. It did not redownload the full raw dataset.

The harness, notebook kernel and descendants shared a configured **12 GiB memory
limit with swap disabled**; OOM and OOM-kill counters stayed zero. The kernel
recorded a peak of **12,885,217,280 bytes**, **315,392 bytes above** the configured
12,884,901,888-byte limit. This is not evidence of memory headroom or a measured
peak strictly below 12 GiB. The worker was stopped after verified export; its raw
cache and interrupted files remain preserved. The [validation receipt](colab_validation_ac_20261209.json)
pins the source, completed run, memory evidence and exported artifacts.

This verifies one complete unit on our worker, **not an actual Google Colab/T4
full-training run or every research grid**. The [latest saved Colab replay rerun](reproduction_checks/shared_colab_portable_replay_success_20261209.json)
passed: **35 CSVs verified, 34 byte-identical, all 360 correlation checks**, with
six tables, two figures and no saved errors. This is the user's **31-cell variant**,
not a verified fresh Run All or execution of the exact canonical 29-cell source.
Full training is OFF and unexecuted, and its shared launcher is still the older
version. Two reader cleanups remain: replace the final “35 exact” wording with
“35 verified” and remove the empty prior repair cell with stale output.
The earlier uploaded source (`969cb811…`) separately completed its original L4 run in
**63.8 minutes**; that historical result is not the current source's runtime.

**Current normal-run checks:** the exact canonical notebook passed its ordinary
workflow on **Python 3.13 with Haswell CPU dispatch in 90.32 seconds**, with full
training OFF, three frozen-class fits, two references, six tables and two figures.
All **35 CSVs were verified**: 34 result CSVs matched exact bytes, and the
correlation-audit CSV passed all **360 original scientific checks**. Only its two
recomputed diagnostic columns permit **1e-12 absolute roundoff**, with zero
relative tolerance; the largest observed difference was **4.44e-16**. Source
values, row identities, decisions and scientific tolerances remain unchanged.
The **71 focused tests** and required repository CI subset (**701 passed,
1 skipped, 42 deselected; 10 subtests passed**) also passed. These are local
checks, not a current Google Colab execution.

With the verified bundle available, the live comparison fits actual frozen
GNNClock models with real/rewired edges and MLPClock, plus two simple references.
Replay checks all 35 saved-result CSVs; after success, six research tables and two
regenerated figures appear inline. The small live scores remain separate from the
article's research results.

The small live neural fits transfer poorly to the held-out study and score worse
than the fitting-age mean reference. No validation-supported remedy was
established. The original fits, preprocessing and study split are retained, and
these outcomes are explained separately from the research comparisons.

If the bundle download is unavailable, the notebook clearly labels a live
fallback using the existing four inline GCN graph/control models and two
references. Replay retries the download. A successful retry can complete the
research audit; persistent unavailability reports **INCOMPLETE, 0 CSVs verified**.
Pin, archive and audit failures remain hard errors, not fallback successes.

The delivered notebook's only form control defaults to **`START_FULL_TRAINING=False`** in the final cell. That
cell prints **OFF** when unchecked. Checking it enables full GPU training with
the unchanged default: Track 3 tuning, seed 0, fold 0. Advanced `FULL_TRACK`,
`FULL_SEEDS`, `FULL_FOLDS` and `FULL_WORK_DIR` selections are ordinary code
constants. The [full-training guide](colab_full_training_guide_ac_20261208.md)
explains complete tuning/rotation units, completion checks and resume.

Full training requires CUDA, downloads approximately 18.7 GB of public inputs,
and needs at least 45 GB free disk plus sufficient RAM. It can exceed one Colab
session. Tracks 1, 2 and 4 require additional pinned external inputs and refuse
execution. A completed seed/fold grid covers only the selected track.

The revised optional cell streams child output, shows bounded selected-unit log
tails and saves diagnostics outside the training workspace. Setup errors retain
their phase and available subprocess output. The cell embeds a new hash-checked
v3 launcher and bounded-memory preparation adapter, written to a separate tools
directory only when full training is enabled. The helper and preparation
implementation changed; the frozen research sources, settings and article results
remain unchanged. The [full-training guide](colab_full_training_guide_ac_20261208.md)
records the exact tool hashes, preparation provenance and verification scope.

Historical CPU checks of an earlier revision passed: the normal run reproduced all
35 CSVs in 96.00 seconds; simulated bundle unavailability completed the live
fallback and correctly reported incomplete reproduction in 14.70 seconds. The
[revision receipt](reproduction_checks/colab_polish_revision.json) records the evidence. The [earlier user-updated Colab](reproduction_checks/shared_colab_in_place_update.json)
has a successful saved ordinary run: all 16 code cells, 35 exact CSVs, six
tables and two research figures in 148.7 seconds, with full training OFF. An
initial bundle failure used four inline GCN controls rather than the three
frozen-class fits; replay recovered on retry. That 29-cell shared variant keeps
the new appendix in a separate cell and the diagnostic helper in its final cell.
It predates the current embedded full-training tools. All these receipts remain
unchanged historical evidence.

**The earlier simplified workflow passed three local CPU checks.** The normal run
used fresh public-data and real Drive downloads and verified all 35 CSVs in
93.20 seconds. Injected persistent unavailability correctly produced INCOMPLETE
with 0 CSVs in 17.32 seconds; an injected initial failure recovered through a real
Drive retry and verified all 35 in 89.53 seconds. The failure tests reused
hash-verified public data. The [historical receipt](reproduction_checks/notebook_simple_flow.json)
records these outcomes and 20 focused download checks. Full research training
remained OFF.

**An earlier 28-cell Colab completed all 15 ordinary code cells on CUDA in
145.7 seconds after runtime imports**, with three frozen-class fits, two references,
35 exact CSV checks, six research tables and two regenerated research figures.
The [earlier saved-run receipt](reproduction_checks/shared_colab_medium_ready.json)
records those outputs before the optional attempt finished. A
[later saved snapshot](reproduction_checks/shared_colab_optional_attempt.json)
retains all successful ordinary outputs but records a failed optional full-training
attempt with the checkbox True and a child exit status of 2; the underlying cause
is not established. It also predates the current appendix and diagnostic changes.
The user subsequently reported that all ownership/data/completion markers and
selected-unit logs were absent. A reset runtime and an early failure cannot be
distinguished from that report. That historical Colab attempt does not establish
full-training completion.

The earlier version's **132.2-second** CUDA run is preserved in its
[historical saved-run receipt](reproduction_checks/shared_colab_final_success.json).
The [notebook README](../../notebooks/README_ac_final_reproduction_20261208.md)
separates current worker validation, historical ordinary runs and local failure/retry checks.
A completed full training grid on Colab is not claimed.

## Complete comparisons

| Experiment | Complete evidence |
|---|---|
| Historical default GCN and graph controls | [Predeclared equivalence scope and provenance](reader_support/historical_p1_provenance_ac_20261208.md) |
| Historical architectures, graph construction, published models and explanation checks | [Synthesis](reader_support/codex_historical_breadth_insert_20261208.md), [complete tables](reader_support/codex_historical_breadth_tables_20261208.md) |
| Track 1: missing-probe recovery through a frozen age clock | [All methods and paired contrasts](reader_support/track1_results_tables_ac_20261208.md) |
| Track 2: biological modules, reference inputs and cohort penalty | [All 22 arms and 41 contrasts](reader_support/track2_results_tables_ac_20261208.md) |
| Track 3: matched neural tuning and blends | [All methods, weights and contrasts](track3_results_tables_ac_20261208.md) |
| Five fitting/validation rotations | [All arms and contrasts](rotations_results_tables_ac_20261208.md) |
| Track 4: benchmark transfer and native 27K evaluation | [Complete tables](reader_support/track4_complete_tables_ac_20261208.md), [endpoint definitions](reader_support/track4_results_insert_ac_20261208.md) |
| Track 4: secondary age/platform breakdowns | [Audited subgroup tables](track4_subgroups_ac_20261208.md), with their distinct sample-pooled scale |
| Validation-selected blends | [Saved-model weight verification](blend_selection_verified_ac_20261208.md) |

The follow-up development units overlap, and their seed SDs are descriptive.
The benchmark had earlier project exposure. Historical default-GCN equivalence
retains its own predeclared scope. Missing-probe results concern downstream age
error; they do not demonstrate reconstruction accuracy or clinical validity.

## Reproduction assets

The [private release](https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/releases/tag/ac-final-reproduction-20261208)
contains the source-support archive, complete saved-result archive, portable replay
helper and full-training launcher, plus a single ZIP of those files prepared for
Drive delivery. Access to the release follows repository permissions; a separately
shared Drive copy can supply the same verified bytes without repository access. The
notebook checks download sizes and SHA256 hashes before safe extraction and execution.
The archives contain no raw methylation matrices or model weights; live training
downloads its public data separately.

The configured Drive ZIP is unchanged: **143,075,437 bytes**, SHA-256
`6d52f31b8d35cc8a21e9d61192d3330cc9063e005c074b0338ce9bbe19757a0b`.
It still contains its original v2 launcher. The current notebook supplies v3 and
the preparation adapter separately as embedded, verified files, so this notebook
update requires no bundle re-upload or new Drive configuration.

The current notebook separately creates the **49,700-byte** portable replay
helper in fresh scratch storage using an embedded compressed line-delta. It first
verifies the original bundled helper SHA-256
`61b9447c285d95a866f95d9220003be6b02f7c84974fa9a546ac3467fd279de1`
and then requires the reconstructed helper SHA-256
`8bd37b674e7a1eb12ca2f5e9556b2319446ba36cf1475089035d8227852b0f98`.
The original helper, verified ZIP and frozen scientific sources stay unchanged.
No bundle re-upload or new Drive configuration is needed.

Earlier transport, replay and source-loader evidence remains in the
[delivery receipt](reproduction_checks/notebook_delivery.json),
[real-Drive execution receipt](reproduction_checks/actual_drive_execution.json),
and [local combined-run check](reproduction_checks/claude_review_execution.json).
The earlier full-training launcher passed 18 focused plan/ownership/resume tests.
These version-specific records are separate from current worker validation
and do not establish a full Colab GPU training campaign.

The [article source map](reader_article_tutorial_sources_ac_20261208.json) ties the
revised text to the original reviewed claims, result sources, figures, tested snippets,
blend check and verified lecture sections. Browser copies change navigation only;
their [derivation manifest](reader_support/link_derivation_manifest.json) preserves
the original and derived hashes.

These files are prepared for review. No Medium publication, course submission or
merge to `main` has been performed. Course discussion #371 supports explanatory
article snippets; it is not explicit staff approval of the saved-result replay format.

For Medium, replace the two display-math blocks with the [prepared PNG equation cards](medium_cards_ac_20261208/MEDIUM_EXPORT_GUIDE.md).
They preserve the exact equations and include captions, alt text and a reproducible generator.
