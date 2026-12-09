# Share the reproduction bundle through Google Drive

Submit **one Colab notebook**, `ac_final_reproduction_20261208.ipynb`. Running its
cells attempts both the live public-data comparison and saved-result replay;
there is no runner-selection menu. The delivered notebook's only form control
defaults to `START_FULL_TRAINING=False` in the final cell. It prints **OFF** unless checked.
Grader access to the shared notebook and curated ZIP does not require private
GitHub repository access or a personal Drive mount.

The [current shared notebook](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql)
was verified as anonymously readable. Its 28 cells include a successful saved CUDA
run of all 15 ordinary code cells: three frozen-class fits, two references, all 35
exact CSV comparisons, six research tables and two regenerated research figures
in **145.7 seconds after runtime imports**. The
[earlier saved-run receipt](reproduction_checks/shared_colab_medium_ready.json)
pins this successful ordinary run. A [later snapshot](reproduction_checks/shared_colab_optional_attempt.json)
retains those outputs but records a failed optional full-training attempt with
the checkbox enabled; the underlying cause was not saved. Successful full-training
completion is not claimed.

The local notebook now contains the [article's statistical appendix](../../notebooks/ac_article_statistical_appendix_20261208.md)
in its existing appendix text cell. This Markdown-only update has not been applied
to the shared Drive copy. Paste it above **Advanced workflows and reproduction
evidence** and save, preserving the existing cell and all successful outputs.
No code rerun is needed for this text change. Before submission, separately
uncheck full training, run only that last cell to record **OFF**, and save.

The **previous version's 132.2-second CUDA run** remains preserved in the
[historical saved-run receipt](reproduction_checks/shared_colab_final_success.json).
Download fallback and retry behavior are additionally covered by three fresh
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
| `replay_saved_results_ac.py` | Executes the saved-result checks and verifies all 35 output CSVs. |
| `colab_full_training_ac_v2.py` | Launches selected complete tuning/rotation research units on a CUDA GPU. |
| `BUNDLE_MANIFEST.json` | Expected sizes and hashes of the four payload files. |
| `README.txt` | Brief use instructions. |

This is a curated reproduction package, not the complete repository. It contains
no raw methylation matrices or model weights. Live fitting and full training download
their public data separately. Keep the ZIP unchanged: the notebook checks the
outer ZIP and each member against fixed hashes before using them.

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

The [current local receipt](reproduction_checks/notebook_simple_flow.json) records
three passing checks of the final source: normal fresh public-data and Drive
downloads with all 35 CSVs exact in 93.20 seconds; injected persistent unavailability
with the expected INCOMPLETE/0-CSV outcome in 17.32 seconds; and an injected initial
failure followed by a real Drive retry with all 35 CSVs exact in 89.53 seconds.
Only the injected-failure tests reused the hash-verified public-data cache. Twenty
focused download checks also passed, and full research training stayed OFF.

The [notebook README](../../notebooks/README_ac_final_reproduction_20261208.md)
distinguishes the current successful Colab ordinary workflow from previous-version
evidence and local failure/retry checks. The saved full-training start message
does not establish completion of optional research training.

The private GitHub release remains available to repository members. Anna performed
the original Drive upload and sharing; the recorded download checks used the
notebook's normal path without account credentials. Keep the shared ZIP bytes
unchanged when updating the notebook.
