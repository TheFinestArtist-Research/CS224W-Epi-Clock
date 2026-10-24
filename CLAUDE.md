@AGENTS.md

# Notes for Claude Code only

- The team rules are in `AGENTS.md`, imported above. Personal settings go in your own
  `CLAUDE.local.md` (gitignored), never in this file.
- At the start of a session, read `docs/PROJECT.md` and the newest files in `log/`. `LOG.md` is
  frozen and long (about 2,000 lines), so search it with Grep instead of reading it whole.
- Check substantive work before you call it done: new numbers, figures, protocol text and
  write-ups. For example, recompute the key numbers without the repo code. Extra review agents are
  optional; if you use them, keep their number small.
- Closed files and searches: follow "Test blindness" in `AGENTS.md`. In Claude Code:
  - The Grep tool reads `.ignore`, but a positive `glob` such as `*.csv` overrides it and reaches
    the third-party train logs. Start at the repo root. Never start a search inside `results/`
    without the exclusions. When a search can reach `results/` and has a glob, put the exclusions
    after the positive glob in the same field:
    `glob: "*.csv !**/train_log_*.csv !**/history_*.json !**/q_*.log"`. Use
    `output_mode: "files_with_matches"` first when you are not sure what a search will hit.
  - The Glob tool does not read `.ignore` and cannot exclude anything. Never use it on `results/`,
    on the Drive folders, or with a pattern that can match inside `results/` (for example any
    pattern that starts with `**` at the repo root). Use it only on fixed folders such as
    `log/*.md` or `src/*.py`; otherwise use the Grep tool with the exclusions.
  - On Drive, search with the Grep tool from the Data folder with
    `glob: "!**/runs_with_test_metrics/third_party_runs/**"` (after any positive glob in the same
    field). `Data/runs_with_test_metrics/.ignore` also hides `third_party_runs/` from the Grep tool.
  - The deny rules in `.claude/settings.json` block the Read tool on the three closed patterns at
    any path, on `runs_with_test_metrics/third_party_runs/` and on the Drive archive
    `Projects/Agent/`, on any drive. Start Claude Code at the repo root, so that they load and the
    `/results/...` rules anchor there. They also block `cat`, `head`,
    `tail` and `sed` in Bash when the command names the file. Claude Code applies them to Grep and
    Glob only as a best effort, and not at all to `grep -r`, `find`, git or scripts. Do not rely
    on them.
  - Never use `git grep -a` (or `--text`) or `git show <rev>:<path>` on closed paths.
- Commit attribution lines (such as `Co-Authored-By:`) are each person's own tool setting. Do not
  add them to this file, and do not change them in someone else's commits.
