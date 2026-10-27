# Session logs

Each work session adds one new file here. `LOG.md` in the repo root holds the history up to
2026-10-20 and is frozen: read it (or search it), but do not add to it.

## Convention

- File name: `log/YYYY-MM-DD_<initials>_<topic>.md`, for example
  `log/2026-10-24_ac_cell_mix_baselines.md`. The date is the day the session starts. Initials:
  `ac` (Anna Chukaeva), `lk` (Taehwan (Leonardo) Kim), `zr` (Zhiyun Ren). The topic is a few words
  in snake_case.
- One file per session. If a session runs long, add a dated `## Continued (...)` section to the
  same file. A second session on the same day gets its own file with another topic.
- Commit the log file with the work it describes, in the same push.
- Write only in your own log files. To correct an older entry, write the correction in your new
  file and point to the old one.
- Run `date` in its own command and read the output before you write any date or time. Never
  guess a time.
- Give results with numbers. For each number, say the model, the data, the protocol (random or
  LSO), the number of seeds, the MAE scale (pooled or cohort-mean) and the results folder. Use the
  reading rules in `AGENTS.md`.
- For each new run, write what the scripts' `config.json` does not record yet: the results folder
  (`--out-tag _<initials>_<topic>`), the commit, the exact command, who ran it and when (from
  `date`), and the machine (your CPU, Colab or Leonardo's GPU).
- Never copy per-epoch test metrics into a log. If you saw them by accident, say so under
  "Protocol notes".
- Turn open questions that need someone else into GitHub Issues, and link them.

## Template

```markdown
# YYYY-MM-DD <initials>: <topic>

- Author: <name> (<initials>)
- Agent: <Claude Code / Codex / none>, <model if known>
- Branch: main (or your branch, if you used one)
- Commits: <short hashes, or "none yet">
- Time: <start>-<end> <time zone> (from `date`)

## What changed
- <files and what changed in them, one line each>

## Checks
- `<command>`: <summary line, for example "270 passed, 31 deselected">

## Runs
- results/<folder>: commit <hash>, `<exact command>`, run by <initials> on <machine>, <date and
  time>, <run time in minutes>

## Results
- <number, model, data, protocol, seeds, MAE scale, results folder>

## Open questions
- <question> (Issue #<n>)

## Next steps
- <step>

## Protocol notes (only if needed)
- <rule changes proposed or approved; anything test-related seen by accident: file, what kind of
  numbers (never the values), time>
```
