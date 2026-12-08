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
