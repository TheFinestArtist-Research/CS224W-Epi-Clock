# Share the reproduction bundle through Google Drive

Submit **one Colab notebook**, `ac_final_reproduction_20261208.ipynb`. Running its
cells attempts both the live public-data comparison and saved-result replay;
there is no runner-selection menu. The delivered notebook's only form control
defaults to `START_FULL_TRAINING=False` in the final cell. It prints **OFF** unless checked.
Grader access to the shared notebook and curated ZIP does not require private
GitHub repository access or a personal Drive mount.

The [shared notebook](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql)
was verified as anonymously readable. Its [recorded 29-cell ordinary run](reproduction_checks/shared_colab_in_place_update.json)
completed all 16 code cells on CUDA in **148.7 seconds**, with full training OFF,
all 35 exact CSV comparisons, six research tables and two regenerated figures.
An initial bundle failure used four inline GCN controls and two references;
replay recovered the bundle on retry. This evidence predates the current embedded
full-training tools and is not a saved run of the new source.

The current [source notebook](../../notebooks/ac_final_reproduction_20261208.ipynb)
has **29 cells, including 16 code cells**, is **158,562 bytes**, and has SHA-256
`b22f0c16484db549e317f9278c1ee5a91bf28f6dbb882b5c737cdbd899bbd9b7`.
It retains the user's [statistical appendix cell](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql#scrollTo=n23zrykS7BDL)
and all other cell IDs. Four sources changed from the uploaded notebook: the
replay bootstrap and execution cell, and the full-training introduction and
launcher; the other 25 sources are preserved. Saved outputs and execution
metadata were cleared. The shared 31-cell user variant now has a successful
saved repaired replay, while its full-training launcher remains older. Preserve
the Drive file ID and appendix ID when cleaning up the stale output cell and
success wording. A fresh Run All of the exact canonical source remains unverified;
keep full training unchecked for the ordinary workflow.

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

The [earlier 28-cell saved-run receipt](reproduction_checks/shared_colab_medium_ready.json)
records all 15 ordinary code cells completing in **145.7 seconds after runtime
imports**, with three frozen-class fits, two references, all 35 exact CSV checks,
six tables and two figures. A [later snapshot of that version](reproduction_checks/shared_colab_optional_attempt.json)
retains those outputs but records a failed optional full-training attempt with
the checkbox enabled; its underlying child error was not saved. These historical
receipts remain unchanged and do not establish successful full training.

The **previous version's 132.2-second CUDA run** remains preserved in the
[historical saved-run receipt](reproduction_checks/shared_colab_final_success.json).
Download fallback and retry behavior are additionally covered by three historical
local CPU checks.

## Files to share

Anna has uploaded the [verified reproduction ZIP](https://drive.google.com/file/d/1zKw2WSNLutovp6ITyw9vd9I5ZOJKbVAt/view?usp=sharing)
to the [CS224W Drive folder](https://drive.google.com/drive/folders/1N9DIMCUoH3uA60uOFzA8lRN20FoDgfa7?usp=sharing).
That file URL is already configured in the notebook. Its anonymous download and
complete local run passed in 83.46 seconds for an earlier notebook version. The steps below describe the arrangement
and how to replace the hosting location if needed; they are not remaining upload work.

1. [Download the reproduction ZIP](https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/releases/download/ac-final-reproduction-20261208/cs224w_reproduction_bundle_20261208.zip) from the existing private release. This download requires Anna's repository access; the later Drive download will not.
2. Upload that exact ZIP to a dedicated Google Drive folder. It is **143,075,437 bytes** (about 143 MB), with SHA256 `6d52f31b8d35cc8a21e9d61192d3330cc9063e005c074b0338ce9bbe19757a0b`.
3. On the ZIP, choose **Share → General access → Anyone with the link → Viewer** and leave downloading enabled. This allows anyone holding the link to download this bundle. See [Google's file-sharing instructions](https://support.google.com/drive/answer/7166529).
4. The ZIP's direct file link is already embedded in the notebook. Graders do not supply or configure it. Only a maintainer changing the hosting location would need to edit the internal constant.
5. Upload/open [the main notebook](../../notebooks/ac_final_reproduction_20261208.ipynb) in Colab and share the notebook separately with the graders. [Colab's sharing instructions](https://research.google.com/colaboratory/faq.html) explain the Share button. A notebook share does not automatically share its external data files.

The ZIP contains only these six files:

| File | Purpose |
|---|---|
| `private_source_support_current.tar.gz` | Frozen first-party source and support inputs used by the audited experiments. |
| `private_complete_results.tar.gz` | Saved predictions and result exports for rebuilding the report tables. |
| `replay_saved_results_ac.py` | Original bundled replay helper, retained unchanged; the notebook reconstructs a separately verified CPU-portable helper before replay. |
| `colab_full_training_ac_v2.py` | Original bundled training launcher, retained unchanged; the current notebook's final cell uses its separately embedded v3 launcher. |
| `BUNDLE_MANIFEST.json` | Expected sizes and hashes of the four payload files. |
| `README.txt` | Brief use instructions. |

This is a curated reproduction package, not the complete repository. It contains
no raw methylation matrices or model weights. Live fitting and full training download
their public data separately. Keep the ZIP unchanged: the notebook checks the
outer ZIP and each member against fixed hashes before using them.

The notebook embeds `colab_full_training_ac_v3.py` and
`colab_low_memory_prep_ac.py` separately. Their decoded hashes and sizes are
verified before writing them to a dedicated tools directory, and this happens
only when full training is enabled. The [full-training guide](colab_full_training_guide_ac_20261208.md)
records their exact identities. Neither tool is inserted into or substituted
inside the verified ZIP. No bundle re-upload or new Drive configuration is needed.

The current notebook separately creates the **49,700-byte** portable replay
helper in fresh scratch storage using an embedded compressed line-delta. It first
verifies the original bundled helper SHA-256
`61b9447c285d95a866f95d9220003be6b02f7c84974fa9a546ac3467fd279de1`
and then requires the reconstructed helper SHA-256
`8bd37b674e7a1eb12ca2f5e9556b2319446ba36cf1475089035d8227852b0f98`.
The original helper, verified ZIP and frozen scientific sources stay unchanged.
No bundle re-upload or new Drive configuration is needed.

## Download failure and verification status

If the Drive download is unavailable, the notebook visibly labels a live fallback:
four existing inline GCN models with real, rewired, random and empty edges, plus
two simple references. That is separate from the imported frozen-class comparison.
The replay step retries the download; a later successful download can complete the
35 CSV checks. Continued unavailability is explicitly **INCOMPLETE, 0 CSVs
verified**, even if the live fits succeeded. Changed pins, invalid archives and
audit failures remain hard errors.

With verified assets available, the regular path uses the actual frozen real-graph
and rewired GNNClock models and MLPClock, plus the same two references. Full research
training is separate and stays OFF unless the final checkbox is checked. Its default
is Track 3 tuning, seed 0, fold 0; advanced track, seed/fold and working-directory
settings are code constants, without additional form widgets.

The [historical local receipt](reproduction_checks/notebook_simple_flow.json) records
three passing checks of an earlier source: normal fresh public-data and Drive
downloads with all 35 CSVs exact in 93.20 seconds; injected persistent unavailability
with the expected INCOMPLETE/0-CSV outcome in 17.32 seconds; and an injected initial
failure followed by a real Drive retry with all 35 CSVs exact in 89.53 seconds.
Only the injected-failure tests reused the hash-verified public-data cache. Twenty
focused download checks also passed, and full research training stayed OFF.

The [notebook README](../../notebooks/README_ac_final_reproduction_20261208.md)
distinguishes current worker validation from historical Colab
ordinary runs and local failure/retry checks. A saved full-training start message
does not establish completion of optional research training.

The private GitHub release remains available to repository members. Anna performed
the original Drive upload and sharing; the recorded download checks used the
notebook's normal path without account credentials. Keep the shared ZIP bytes
unchanged when updating the notebook.
