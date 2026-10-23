@AGENTS.md

# Notes for Claude Code only

- The team rules are in `AGENTS.md`, imported above. Personal settings go in your own
  `CLAUDE.local.md` (gitignored), never in this file.
- At the start of a session, read `docs/PROJECT.md` and the newest files in `log/`. `LOG.md` is
  frozen and long (about 2,000 lines), so search it with Grep instead of reading it whole.
- Check substantive work before you call it done: new numbers, figures, protocol text and
  write-ups. For example, recompute the key numbers without the repo code. Extra review agents are
  optional; if you use them, keep their number small.
- `.ignore` and the deny rules in `.claude/settings.json` do not protect a Grep call that has a
  `glob`: a positive glob such as `*.csv` reaches the third-party train logs. When a search can
  reach `results/`, use the Grep tool's `type` filter or a narrower `path`, or put the exclusions
  after the positive glob in the same field, for example
  `glob: "*.csv !**/train_log_*.csv !**/history_*.json !**/q_*.log"`. Use
  `output_mode: "files_with_matches"` first when you are not sure what a search will hit.
- Commit attribution lines (such as `Co-Authored-By:`) are each person's own tool setting. Do not
  add them to this file, and do not change them in someone else's commits.
