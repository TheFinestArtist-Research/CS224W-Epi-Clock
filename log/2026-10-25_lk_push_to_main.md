# 2026-10-25 lk: everyone pushes to main

- Author: Leonardo (Taehwan) Kim (lk)
- Agent: Claude Code, Claude Opus 5.5
- Branch: main
- Commits: the commit that adds this file
- Time: 14:29-14:58 PDT (from `date`)

## Decision
- Leonardo's decision (chat, 2026-10-25): everyone, people and agents, commits to `main` and
  pushes it. It replaces the rule of 2026-10-23 that teammates work on `<initials>/<topic>`
  branches and open PRs that another person reviews. Branches and PRs stay optional.
- What the PR rule also gave: review by a second person (now optional), and the CI guard checks,
  which ran only on PRs. With direct pushes they would not run, and a large file or a changed
  test log that reaches GitHub stays in the history (it cannot be removed without a force-push).
  So the checks now run before each push (a hook) and again in CI on every push.

## What changed
- `.github/guards.sh` (new): the guard checks, moved out of the CI file so the hook and CI share
  them. On the commits between BASE and HEAD (the end result and each commit on its own) it fails
  if one of the six hashed `third_party/` modules changes, if an existing `train_log_*.csv`,
  `history_*.json` or `q_*.log` under `results/third_party/` changes in any way (edit, delete,
  type change such as a symlink) or if a file over 10 MB is added. It also fails if a commit
  message has `[skip ci]` or a similar marker, since GitHub then skips the whole CI run. It warns
  when the guard files themselves change. It prints file names only.
- Fixed on the way: the old CI check used `--diff-filter=MD`, so turning a test log into a symlink
  (status T) passed. It now uses `--diff-filter=a` (everything except added).
- `.githooks/pre-push` (new): runs the guards on the commits a push sends (for a new branch or tag,
  on what it adds to `origin/main`) and refuses a push that would rewrite a branch on GitHub. It
  runs `guards.sh` as it is in the commit the push starts from, so a push cannot weaken its own
  check. Each clone turns it on once with `git config core.hooksPath .githooks`; it is on in
  Leonardo's clone.
- `.github/workflows/tests.yml`: the guards job runs on every branch push, tag push and PR (not
  only on PRs), with the base commit's `guards.sh`. For a push it checks the commits between the
  old and new tip, fails if the old tip is not in the new history (a force-push), and checks a
  new branch or tag against `origin/main`.
- `tests/test_push_guards.py` (new, 13 tests, in the CI subset): pushes from a scratch clone to a
  bare repo with the hook on. A clean push, a new test log and a change to `guards.sh` (with a
  warning) go through. Refused, with the remote unchanged: a changed hashed module, an edited,
  deleted or symlinked test log, a file over 10 MB (also one deleted again before a merge), a
  hashed-module edit undone in the same push, a `[skip ci]` message, a push that weakens
  `guards.sh` and breaks a rule at once, a bad new branch and a force-push. With the old
  `--diff-filter=MD` and no message check, the symlink and `[skip ci]` tests fail.
- `AGENTS.md` (Git, Results, GPU runs), `README.md` (first day, Colab cell, section 3 counts,
  section 6, layout), `docs/PROJECT.md` (section 8 header), `log/README.md`, the PR and GPU-run
  templates and the superseded `reports/plan/github_migration_plan.md` (status note): the new
  rule. Also: the hook runs only in a checkout that has it (merge `origin/main` into older
  branches first); the guard files change only with Leonardo's OK; no CI skip markers; do not
  delete a pushed branch to push a rewritten one; commit a run's per-epoch logs only after the
  run has finished. Frozen inputs now need Leonardo's OK in the team chat before the commit
  (there is no PR to approve). GPU-run results go to `main`, not to a `lk/gpu-<issue#>` branch.
- README Colab cell: works on `main`, turns on the hook, and pulls before it pushes. The token
  goes only into an HTTP header through environment variables (`GIT_CONFIG_COUNT`,
  `http.https://github.com/.extraheader`). A pull from a URL with the token would have written
  the token into `.git/logs`. Checked here with a read-only `git ls-remote` of the repo: it works
  with the header and fails without it.
- `docs/PROJECT.md` section 8: Zhiyun (zr) took the subset figures and the pipeline diagram (team
  chat, 2026-10-25). Her three commits are on the branch `zr` (only new files); they are not
  merged.

## Checks
- `python -m pytest -m "not thirdparty and not needs_data and not gpu" -q` (CI subset, empty data
  folder): 294 passed, 42 deselected.
- `python -m pytest -m "not thirdparty" -q` with the data folder: 305 passed, 31 deselected.
- Review workflow wf_c912c8f4-5df (3 reviewers, 7 checkers): CI file, hook and guards, docs. Its
  confirmed findings are fixed above (the symlink bypass, the self-weakening push, `[skip ci]`,
  the old-branch gap, the token in the reflog, stale test counts, wording).

## Next steps
- Zhiyun and Anna: run `git config core.hooksPath .githooks` once in their clones. Zhiyun can merge
  her branch into `main` (`git checkout main`, `git pull --no-rebase origin main`,
  `git merge --no-ff zr`, run the tests, push). After that she may delete the branch `zr`
  (`git push origin --delete zr`), because a branch named `zr` blocks names such as `zr/<topic>`.
- What no check can stop: a clone without the hook can push a change that CI only reports
  afterwards, and someone can change the guard files on purpose. Without branch protection (not
  available on this free private repo) this rests on the team agreement.
