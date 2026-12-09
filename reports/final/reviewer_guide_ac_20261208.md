# Final project: article, notebook and evidence

Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren — Stanford CS224W

Start with [Do Graphs Help Epigenetic Clocks?](reader_article_tutorial_ac_20261208.md).
The article includes the experimental findings, explanatory figures, five runnable
PyG examples, and interpretations connected to the course lectures. The
[detailed report](reader_support/final_report_draft_ac_20261208.md) and
[methods](overnight_methods_ac_20261208.md) retain the complete scope and limitations.

## Run the notebook

**There is one notebook to submit:** `ac_final_reproduction_20261208.ipynb`.
Its four modes are choices inside that notebook. The separately named research
archive preserves the old audit workflow and is not a second submission notebook.

Open the [shared Colab notebook](https://colab.research.google.com/drive/1RfVzIFRP0OfIGpByB5IFtDIHse1fz4_i)
or [download its source](../../notebooks/ac_final_reproduction_20261208.ipynb).
The shared notebook is readable without repository or Drive account credentials,
and its original 28 cells matched the tested `606f9318` notebook at the first
[access check](reproduction_checks/shared_colab_access.json). The repository copy
now has simpler setup instructions and improved replay error output; replacing
the shared copy requires an authenticated Colab/Drive editor. Its default submission mode and standalone quick lesson
do not need a GitHub token.

For grading without repository access, share the notebook through Colab and the
curated reproduction ZIP through Google Drive. The [Drive delivery guide](drive_delivery_ac_20261208.md)
provides the shared ZIP and sharing instructions. The real anonymous Drive download
and complete local workflow are verified. The saved Colab run completed the live
fits but stopped at the final replay audit-record comparison; its package-version
mismatch is documented in the [runtime check](reproduction_checks/shared_colab_execution.json). The
current notebook isolates the verified scientific dependency versions for replay
without changing the existing kernel or relaxing result checks. Its
[Python 3.13 replay check](reproduction_checks/python313_compatibility.json)
reproduced all 35 CSVs exactly, and the real dependency installer preserved the
parent environment. A successful rerun in Google Colab remains to be saved.

| Runner selection | What it does |
|---|---|
| `submission` (default) | Uses the configured shared Drive file, fits small actual frozen GNNClock (real/rewired) and MLPClock models, then checks all 35 saved-result CSVs. These live teaching results remain separate from the research findings. |
| `quick` | Downloads six small public studies and metadata, fits four small GCN graph/control models, and scores a held-out study without any reproduction assets. |
| `replay` | Downloads verified assets from the configured source and recomputes all 35 research result CSVs from saved outputs. It does not refit the research models. |
| `full` | Previews and optionally launches complete frozen Track 3 tuning or five-rotation seed/fold units on a CUDA GPU such as a T4. A single unit is a subset; all 15 units cover the selected track. |

Full training downloads approximately 18.7 GB of public training inputs and needs
additional space for preprocessing and outputs. It can exceed one Colab session.
The [full-training guide](colab_full_training_guide_ac_20261208.md) explains selection,
completion checks and resume. Tracks 1, 2 and 4 require additional pinned external
inputs and are explicitly unavailable in this launcher.

The [notebook README](../../notebooks/README_ac_final_reproduction_20261208.md)
records the current validation results and environment requirements. A fresh Linux
Jupyter execution is distinct from an actual Google Colab execution; the latter
has not yet completed successfully. Full-grid training has not been repeated on a Colab T4.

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

The exact portable replay helper passed a fresh Linux kernel: 17 archived code cells
plus verification, all 35 CSVs byte-identical, all package inputs unchanged, in
62.1 seconds. The full-training launcher passed 18 focused tests and import/source
integrity checks against both frozen source snapshots. These checks do not establish
Google Colab runtime compatibility or T4 training duration.

The earlier three-mode notebook also passed fresh Linux kernels: the live lesson took
19.80 seconds, authenticated private-asset download and complete replay took
76.38 seconds, and the corrected full-training preview took 6.72 seconds.
The [earlier delivery receipt](reproduction_checks/notebook_three_mode_delivery.json) and
[helper-pin change receipt](reproduction_checks/notebook_pin_change.json)
record those exact tested versions. That revision changed only the full-training
helper pin after the quick/replay checks; its updated full mode was checked again.

The later combined submission path completed locally in **82.23 seconds**, including
public teaching-data downloads, three actual frozen-model fits and all 35 replay
checks. That run substituted the exact local ZIP for the pending Drive download;
it does not establish Google Colab timing. The final source-loader change verifies
the manifest and model-module hashes before compiling those exact bytes; its narrow
regression checks are recorded separately from the earlier complete execution.
The [current delivery receipt](reproduction_checks/notebook_delivery.json) records
the final hashes and exact scope of these checks.
The configured `606f9318` notebook passed with the **real shared Drive file in 83.46 seconds**,
without execution-copy overrides or a substituted network client. The downloaded
ZIP matched its pinned size/hash, three actual clock fits completed, all 35 CSVs
matched exactly, and package inputs remained unchanged. The [real-Drive execution
receipt](reproduction_checks/actual_drive_execution.json) records this final run.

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
