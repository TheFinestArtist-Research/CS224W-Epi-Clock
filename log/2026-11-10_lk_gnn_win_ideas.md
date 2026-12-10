# 2026-11-10 lk: ideas for a GNN that beats ElasticNet, and their review

- Author: Leonardo (Taehwan) Kim (lk)
- Agent: Claude Code, Claude Fable 5.2
- Branch: `ideas-gnn-win` (new, from `origin/main` at deb6614; local only, not pushed)
- Commits: two local commits on this branch. The first adds the main document, the milestone
  paragraph and this log. The second adds the supporting notes folder, so it can be left out.
- Time: 20:40-21:33 PST on 2026-11-10 (start: creation time of the worktree folder from `ls`;
  end: `date` when this log was written)

## What changed
- `reports/plan/gnn_win_ideas.md` (new): 13 candidates for a GNN that beats ElasticNet, the
  outcome of an adversarial review of the 7 strongest, the checks to run before any new run, a
  lecture map (CS224W lectures 1-8), the papers read, and a "do not repeat" list.
- `reports/analysis/lk_gnn_win_ideas_20261110/` (new): the supporting notes. Five literature
  notes, the lecture techniques with PDF pages, the idea cards as reviewed, the 14 reviews, and a
  README.
- `reports/milestone/lk/proposed_directions.md` (new): the paragraph "Proposed directions toward
  a GNN that beats ElasticNet" for the milestone report (294 words), with the source of each
  number. The team Google Doc was not edited on 2026-11-10 (see the follow-up of 2026-11-11).
- This log.

## How it was done
- Reading only: `AGENTS.md`, `README.md`, the protocol, the push plan, `LOG.md`, the grid and
  model code on `origin/main`; the markdown reports of `origin/ac/enet-support` (70dc496), read
  with `git show`; the two milestone drafts; eight lecture PDFs; public papers.
- Four agent workflows: 8 lecture readers, 5 literature researchers, 14 reviewers (two per
  reviewed idea: one for repeats, leakage and protocol; one for the mechanism).

## Checks
- Every new file has lines of at most 100 characters (checked with `awk`).
- The CI test subset was not run: this commit adds markdown files only. Run it before a push.
- Audit of the 27 agent transcripts: no Glob, Bash or PowerShell call; every Grep named one
  file; no tool input matched a closed pattern (`train_log_*.csv`, `history_*.json`, `q_*.log`,
  `runs_with_test_metrics`) or the `Projects/Agent` archive; no web query held a project name or
  a person's name.

## Runs
- None. No experiment, training, GPU job or data download.

## Results
- No new result. The outcome of the review (a judgment, not a measurement):
  - Passed both reviews with conditions: W3 (GNN-ElasticNet blend with a check before training)
    and W2 (cohort-rotation ensemble, as variance reduction).
  - Failed the mechanism review: W1 (ElasticNet-anchored GNN with a shared head), W4
    (reference-anchor offset graph), W6 (cohort-level adaptation), W7 (study-robust objective),
    W8 (module sub-clocks).
  - No reviewed candidate has a credible mechanism by which the graph itself makes a GNN beat a
    matched ElasticNet.
- Numbers quoted in the new files are existing ones: test numbers from `LOG.md` (P1: same-run
  2,000-CpG ElasticNet, cohort-mean MAE 3.945, pooled 3.353, LSO, 10 seeds) and development
  numbers from Anna's reports (15 inner units, mean-unit cohort MAE, not test results).

## Open questions (for Leonardo)
- Accept the review outcome, so that no new family enters the primary grid?
- Run check C1 (blend check on Anna's saved inner predictions, no training)?
- W2 as a labeled secondary readout (needs a section-8 entry before any S1 or S2 result)?
- The AltumAge numbers in `reports/plan/plan_gnn_push.md` section 1 are median absolute errors;
  the plan calls them "pooled MAE". Correct the plan?
- Push this branch, or merge it to `main`?

## Next steps
- After Leonardo's answers: C1 first; then F1b and the approved push, unchanged.

## Protocol notes
- No per-epoch test number and no closed file was seen. No protocol rule was changed.
- The session started in the closed Drive archive `Projects/Agent`. Nothing there was opened,
  listed or searched; all work used absolute paths to the clone, to this worktree and to the
  session's scratch folder.
- Read from the shared Data folder: `Data/README.md`, and the file names and the first three
  lines of the two Zhou manifests in `Data/external/infinium/`. Nothing was written there.
- Git: `git fetch origin`; a new worktree and the new branch `ideas-gnn-win` from `origin/main`.
  The checked-out branch `p10-results`, the `s0-*` branches and the other worktrees were not
  touched.
- Several candidates are informed by test results that F1a lists as seen (the
  quantile-normalization runs, per-study test errors). The main document labels them.

## Follow-up on 2026-11-11 (same session)

- Time: 18:34-18:42 PST (both from `date`).
- Leonardo asked where the milestone draft changes, which items are proposals, and whether a new
  method was found.
- Read again, read only: the two milestone drafts in Google Docs (not edited; last changed
  2026-11-09 and 2026-11-07) and, for one table row, Anna's logs exported from
  `origin/ac/enet-support`.
- `reports/milestone/lk/proposed_directions.md` changed: where the paragraph goes (end of
  section 3 of `CS224W_Milestone_Report_AC`), a version for that section that names the three
  proposed steps (275 words), a table of what is approved and what is new, and two places in the
  draft to check with Anna. The 294-word version stays in the file as the long version.
- 18:59 PST (from `date`): Leonardo pointed out that the two "new directions" of the draft are
  proposals too. The same file now says so: section 3 would hold five proposals in two groups,
  the paragraph opens with "Besides the two directions above" (281 words), and the list of places
  to check has two more items, one for each new direction.
- 19:21 PST (from `date`): Leonardo asked whether the Google Doc was updated. It was not; its
  last change was still the one of 2026-11-09.
- 19:24 PST (from `date`): Leonardo then asked for a direct insert. The agent appended the
  paragraph to the end of section 3 of `CS224W_Milestone_Report_AC` with the Google Docs
  connector, in one batch guarded by the revision id: one text insert and three style requests.
  - Checks, done by 19:25 PST: the paragraph in the Doc equals the repo text (1,755 characters,
    with the title as a bold lead and a colon); the outline before the insert point is unchanged;
    the paragraph style equals that of the draft's lead paragraphs; the PDF export has 3 pages
    before and after.
  - Nothing else in the Doc was changed. The four places to check with Anna are still open.
  - This is the only edit of a shared Google Doc in this session. Leonardo's OK was for this
    insert only.
- No run and no new result. No closed file was opened.
