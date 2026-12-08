# 2026-12-08 ac: Push the final GPU branch

- Author: Anna Chukaeva (ac), assisted by Codex.
- Branch: `ac/final-gpu-push`.
- Observed start: 2026-12-08 14:57:05 PST; verification update: 15:05:34 PST, from `date`.
- Starting commit: `f764b15f7800b58803aa595b80ef8fc0e098958a`.
- Remote main: `466b19cd7cb03f9e912e935a1e6d3a9843d0c780`.

## Scope

Anna requested pushing this existing branch to GitHub. The remote branch did not yet exist.
The eight pending commits passed the repository guards and a review of committed file types,
sizes, and permitted text. The pre-push hook remains enabled through `.githooks`.

The final report, notebook, and overnight figures remain untracked and are not part of this
push. The independently frozen production checkouts and private reproduction archives also
remain separate; pushing this branch does not publish those source snapshots or packages.

## Checks and narrow repair

- Initial required CPU suite: 566 passed, 4 failed, 1 skipped, 42 deselected, and 8 subtests
  passed in 374.28 seconds. This invocation omitted CI's `MKL_CBWR=COMPATIBLE` setting and
  the VM did not have `rg` on PATH.
- The synthetic `fold_plain` golden-fixture test passed in 37.60 seconds with the existing
  CI compatibility setting. No scientific code, fixture, assertion, or tolerance changed.
- Downloaded Debian ripgrep 13.0.0-4+b2 into `/tmp/cs224w-push-tools.C7nMAm` and extracted
  it there. No shared environment or system installation changed. Package SHA256:
  `feba1aea6022d84c67293686fe82132f7283d3c485a2cbd5af5c0e210615ecc2`.
- Added explicit navigation mappings for 24 existing ac result directories to
  `src/build_results_index_zr.py`, then refreshed its three generated index files.
  Preserved all 75 previous entries, 286 previous claims, and 127 previous source hashes
  exactly. Two already tracked root CSVs gained record-count citations only. No new MAE
  claim, result file, experimental setting, safety-filter change, or test change was made.
- Focused index tests: 10 passed, with 8 subtests passed. Existing checks cover missing
  directories, source hashes, numeric citations, closed-path exclusions, and rendering.
- Root independently verified preservation of the old entries, claims and hashes, and
  checked that the only added numeric citations are record counts. `git diff --check` passed.
- `git pull --no-rebase origin main` reported `Already up to date`.

The index update and this log will be committed before the requested ordinary branch push.
GitHub Actions will provide a fresh full-suite run; the local checks above are reported
separately rather than represented as a second full-suite run.
