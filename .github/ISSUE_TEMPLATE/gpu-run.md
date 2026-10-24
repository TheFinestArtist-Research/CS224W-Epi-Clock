---
name: GPU run
about: Ask Leonardo's machine to run a full job on the GPU (see "GPU runs" in AGENTS.md)
title: "GPU run: <topic>"
labels: gpu-run
assignees: ''
---

<!--
Fill in every line. Push your branch first. Leonardo says when the run can start: the machine
has about 10-13 GB of RAM free for jobs. His agent runs the exact commit
below, writes log/YYYY-MM-DD_lk_gpu_<issue#>.md, pushes the results folder and the log to a new
branch lk/gpu-<issue#>, and comments here. You then merge that branch into your own branch.
-->

## Run

- Branch (`<initials>/<topic>`, pushed):
- Full commit hash (40 characters):
- Exact command, with `--out-tag _<initials>_<topic>` (one line, copy-paste ready):

```
python src/...
```

- Results folder it writes (must not exist yet):
- What the run is for (one or two sentences; link the plan step or PR if there is one):

## Size

- Peak RAM from a 1-fold smoke run (for `src/train_gnn.py`: `--folds 0 --seeds 0` with its own `--out-tag`), in GB:
- Peak VRAM from the same smoke run, in GB (for example `torch.cuda.max_memory_allocated()` on a Colab GPU; write "no GPU smoke run" if you had none):
- Expected GPU-hours for the full run, and how you estimated them:
- Needed by (date):

## Checks

- [ ] The smoke run finished without errors on this commit.
- [ ] The command writes only to a new results folder of my own.
- [ ] Nothing in the run chooses a setting, an epoch or a threshold on a test fold.
