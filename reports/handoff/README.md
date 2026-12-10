# Quota, handoff and periodic Git maintenance

The user requests actual account-wide Codex300-minute quota monitoring, frequent portable handoff below10percent remaining, checkpoint-boundary shutdown below2percent, and regular CI/commit/normal push to `zr`.

Canonical live files are in `C:\Users\zyren\cs224w_ri_runs\handoff`: `HANDOFF_CONTEXT_LATEST.md`, `HANDOFF_PROMPT.md`, `runtime_state.json`, `quota_latest.json`, `policy.json`, and `maintenance_state.json`. The context combines a complete human handoff with current live process, checkpoint, Git, quota and maintenance observations. Scoped pending source patches/copies are kept beside it. No credentials, model weights or data are copied into Git.

An app heartbeat checks native quota every5 minutes, increases to every1 minute below10percent, refreshes handoff, and checks due CI/Git work every30 minutes. Automation ID: `923955cd-e47b-48cc-82dc-738dd06b8f66`. It is attached to the current chat and can be found under Scheduled on this device. Only `mcp__codex_app__get_usage_limits` supplies actual quota; unknown values are not zero. Quota is shared across the account.

The local `scripts/ri_handoff_zr.py` exporter performs no AI/API call and cannot independently query account quota. It reads the native-tool snapshot written by the heartbeat, refreshes runtime/context every5 minutes or every1 minute below10percent, and checks the stop condition every15 seconds. Below2percent it latches a research STOP and never removes it automatically, including after quota reset. It never kills processes or shuts down the computer. The existing supervised workers exit at their checkpoint boundaries; final quiescence is recorded only after actual registered actor processes exit.

The exporter is run from a private control copy outside cloud-synced execution folders, using the existing environment. It observes only this Run's registered script names and exact Run argument. It dynamically reloads the metadata collector so newly admitted families appear. Its strict threshold and stop-latch tests use only a temporary synthetic Run, never the real STOP.

Before each due source commit, run full current CI/guards, explicitly stage reviewed files, commit to the original repo's `zr`, inspect remote main/zr, and normal push `origin zr` through the existing pre-push hook. Preserve concurrent tasks and active source/input pins. No empty commits, force-pushes, main pushes or secret/model/data commits. Test/source changes still require actual validation; a dynamic handoff snapshot is not a green CI receipt.

After quota shutdown, hand the saved prompt to the next authorized ChatGPT account or Claude on the same computer. They must inspect real process state and latest snapshots, verify adequate quota, and receive the user's resumption instruction before clearing STOP/shutdown latch or starting exactly one supervisor. The exporter never switches accounts or carries credentials.
