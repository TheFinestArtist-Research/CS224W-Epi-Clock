# Final article and Colab delivery revision

Author: Codex for Anna Chukaeva. Recorded after clock check
2026-12-08 23:35:05 UTC (15:35:05 PST). Work is on Anna's explicitly requested
`ac/final-gpu-push` branch; `main` is not a publication target for this change.

Applied both Claude Science briefs to a separate tutorial article, preserving
the original reviewed article and scientific source files. The revision has
2,795 prose words, five runnable PyG examples, ten approved figures and 23 mapped
claim blocks covering all 37 original blocks. It adds scoped lecture-based
interpretations and historical explanation checks without new scientific results.
Independent review verified 59 source pins and the figure/snippet identities.

Created one submission notebook with a combined live-demo/result-replay submission
mode, separate quick/replay choices and selected full GPU training. The original research notebook is retained as
an exact audit archive, not another submission requirement. Full training supports
the frozen matched-tuning and five-rotation units; Tracks 1/2/4 explicitly refuse
execution without their missing pinned external inputs. No new research training
or GPU resource changes were made for this revision.

Verified all three final fitting seeds assign neural blend weight 1.0 to the MLP
and real GCN. Their validation-weight blends therefore exactly reproduce the
standalone predictions. Fixed 50/50 blends remain separate comparisons. The
reviewer-facing receipt records the saved-model checks.

The portable replay helper passed 13 focused tests and a fresh Linux kernel,
reproducing all 35 research result CSVs exactly. The training launcher passed
18 focused tests, including recovery from an interrupted receipt write. Actual
authenticated release downloads, public-data fits and full-training plans were
also tested through the notebook; detailed receipts are retained under
`reports/final/reproduction_checks/` and `agent_exchange/`.

Repository validation: `MKL_CBWR=COMPATIBLE` with the CI marker subset passed
**601 tests, 8 subtests; 1 skipped and 42 deselected**, in 361.40 seconds. The 41
warnings are recorded framework deprecation and convergence warnings. Existing
test tolerances, golden artifacts, scientific settings and guard scripts were
not changed. `git pull --no-rebase origin main` reported already up to date.

New final-report CSVs are explicitly exempt from Git text normalization because
their audited hashes include their original line endings. Staged-byte comparison
checks that every selected file matches its on-disk audited bytes. No raw matrices,
model weights, credentials, closed training logs or files over 10 MB are committed.
Large saved-result packages remain separate private release assets.

Anna explicitly approved the two archives, replay helper and private release.
The release was finalized at
https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/releases/tag/ac-final-reproduction-20261208.
The requested full-training launcher and a single ZIP of those approved assets
were also uploaded to that same private release. The ZIP is prepared for Anna's
requested Google Drive delivery: sharing only curated reproduction files avoids
requiring grader access to the complete private repository. No Drive tool is
connected in this session, so actual Drive upload, share URL and access verification
remain pending. The notebook's optional Drive transport has separate validation
evidence; no actual Drive download or Google Colab execution is represented as done.

Course discussion #371 concerns article snippets. Anna authorized proceeding
with live teaching plus saved-result replay as a working interpretation; explicit
course-staff approval of that Colab format is not claimed. Medium publication,
course submission and merge to main remain unperformed.

## Verified shared Drive delivery

Recorded after clock check 2026-12-08 23:56:46 UTC (15:56:46 PST). Anna uploaded the
exact curated ZIP to her shared CS224W Drive folder. The notebook now contains
the direct file URL, and an unchanged fresh local kernel completed its real
anonymous Drive download, three actual frozen-clock fits and all 35 exact CSV
checks in 83.46 seconds. Package inputs remained unchanged and the kernel exited.
The final notebook SHA256 is
`606f931804650079d3ae8f13da07e84cb7ee5159916e5e8ab3a33492113f3ff0`.
No substituted network client, GitHub credential or personal Drive mount was used.
The new receipt is `reports/final/reproduction_checks/actual_drive_execution.json`.

The preceding deliverables commit `dde51e1823fdc06bb6b4d3862ea7cd0f22babaed`
passed GitHub push CI at
https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/actions/runs/48190352308.
This follow-up changes the configured file URL and delivery evidence/docs, not
scientific source, results or model settings. An actual Google Colab execution and
final shared Colab/Medium submission links remain outstanding.

Before the configured-URL follow-up push, the required CPU subset passed again:
601 tests and 8 subtests, 1 skipped, 42 deselected, in 356.00 seconds. No scientific
source or test tolerance changed. The notebook itself also remains exactly the
65,106-byte file used by the successful real-Drive execution.


## Shared Colab access and setup cleanup

Recorded after the 2026-12-08 16:08:47 PST clock check. Anna shared the Colab
notebook, then requested removal of obsolete instructions requiring a Drive URL.
The file link was already configured. Removed that prose and the Drive/source
form fields while retaining the mode selector. An AST comparison confirms the
setup revision changed only comments and three diagnostic strings in code.
A separate focused change captures replay child-process output so Colab saves
underlying errors; four real tiny subprocess cases pass.

Anonymous reads of the shared notebook verified its original 28 sources against
`606f9318`. Later saved outputs show the real Drive download and all three clock
fits succeeded, but the replay failed at exact Track 4 audit-record comparison.
Anna ran a read-only diagnostic: the age audit matches; AA audit differences are
only floating-point residuals and pandas/SciPy versions. Both audits passed their
original tolerances. No scientific checks or result values have been relaxed.
The session has no Google editing connector, so editable sharing alone cannot
apply local changes to the live Colab copy.

The replay now probes its actual child interpreter and isolates the previously
verified NumPy 2.4.6, pandas 2.3.3 and SciPy 1.17.1 versions when Colab differs.
Installation is restricted to a fresh scratch directory; current kernel imports,
shared environments, result tolerances, frozen helper and archive pins remain
unchanged. Seven focused environment tests pass, including package mismatch,
installer failure, incorrect wheels and imports escaping the isolated directory.

The unmodified pinned replay helper then passed under isolated local Python
3.13.13: all 17 archived cells plus verification completed, all 35 CSVs matched
byte for byte, all inputs remained unchanged and the kernel exited (65.82s helper
runtime). The notebook's exact dependency function separately installed real
binary wheels in 15.99s while retaining the parent Colab-version imports. This
is local compatibility proof; the user-shared Colab still needs the corrected
notebook and a saved successful rerun. No new GPU experiments were performed.

Before pushing the Colab correction, the required CPU subset passed: 601 tests,
8 subtests, 1 skipped, 42 deselected and 41 warnings, in 368.30 seconds. The
corrected notebook is 67,191 bytes, SHA256
`1f5ea6a9fc0c3094a8200f0556002d5fa55ecbc2fe7414c014ea92698cd5cc3b`.
The private release preserves the previous notebook under a separate filename.


## Inline research results

Applied the forwarded Carbon display recommendation to the same 28-cell notebook:
six expandable CSV previews (T1, T2, T3, rotations, T4 HC and native 27K/MLP) and
two regenerated figures now appear after successful replay. File-order controls,
mean/seed-SD definitions and cohort/study-equal endpoints remain intact; every
displayed file is checked against the replay receipt before rendering. Carbon's
illustrative numeric examples do not match the current audited headline tables,
so the display reads the verified files directly. Independent review confirmed
the endpoints and captions. The exact new function rendered six tables (15, 22,
8, 13, 19 and 13 rows) and two PNGs in 0.042s on existing verified outputs. The
original replay/submission statements and all layout metadata are unchanged.

Replaced the dated appendix sentence with a request to save completed outputs;
no successful Google Colab run is inferred from that wording. The current user
link is 1Vw11KAisCYu6pFq92i2hZG1CZ1JvO1m9 and requires Google sign-in at the read
check, so its saved run cannot yet be inspected anonymously. The prior public
link still contains the old failure. Medium equation-card hashes and provenance
remain current; the main article has no Markdown tables to convert. No new GPU
experiments, replay rerun or scientific-result edits were performed.


The subsequent public read of the new Colab URL verified a successful saved run:
16/16 code cells, no errors, all 35 CSVs exactly reproduced, and 153.1 seconds after
runtime imports. Its code matches the corrected `1f5ea6a9` baseline; the user
edited three Markdown cells. Those exact edits were merged, duplicated whitespace
was cleaned up, and remaining reader-facing lesson/teaching language was replaced
with run/reproduction terms. Numerical logic, class identifiers, filenames,
protocol scopes and layout remain unchanged. The article's model snippet follows
the same two comment/docstring edits; all five snippets still match. Its Colab
link now points to the successful current notebook. Medium card images are byte
identical and their provenance now matches the current article hash.

The final display function rendered all six tables and both figures against the
existing verified outputs; the code change beyond that display is limited to
comments, docstrings and explicit display/scope strings. Full scientific reruns
and another broad CPU suite were unnecessary for these presentation changes.
Prior CPU regression and local Python3.13 replay checks remain recorded.
