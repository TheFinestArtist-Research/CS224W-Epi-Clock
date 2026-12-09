# 2026-12-08 ac: simplify the final Colab workflow

- Agent: Codex, for Anna Chukaeva (ac).
- Branch: `ac/final-gpu-push`; starting commit `e5751eba74ba935fc35518e5402e6159153a0204`.
- Date checked in the terminal: December 8, 2026, America/Los_Angeles.
- Notebook bytes: SHA256 `e841f2873df23d339604587ec1321ebc909e5cc8b6c13873ad68b217a56755e3`.

## Changes

Removed the run-mode selector. The live public-data comparison and saved-result
replay now always run in sequence. The sole form control is
`START_FULL_TRAINING=False` in the last cell, which explicitly prints OFF.
Enabling it retains the frozen Track 3, seed 0, fold 0 default; advanced choices
are ordinary code constants.

An unavailable Drive download produces a visible fallback to four inline GCN
controls plus two references. Replay retries the download; a continued outage
is explicitly incomplete with zero CSVs verified. If the retry succeeds, the
receipt preserves the inline model provenance. The normal path still fits the
three frozen classes plus two references. Malformed archives, wrong hashes,
TLS errors and failed scientific audits remain hard errors. The download
fallback recognizes the precise interrupted-stream error from pinned gdown
6.5.2 without accepting other download/integrity errors.

The research article, author byline, scientific numbers, frozen packages and
shared Drive ZIP are unchanged. The documentation and source ledger distinguish
the new local checks from the previous successful 132.2-second saved Colab run.

## Validation

Three fresh CPU kernels on anna-vm executed the exact notebook. The controller
and exact receipt hashes are recorded in
[the consolidated receipt](../reports/final/reproduction_checks/notebook_simple_flow.json).
The normal case freshly downloaded the public Hugging Face files and Drive ZIP;
the injected outage cases used the hash-verified public-data cache. Their model,
training, replay and validation code was unchanged.

| Case | Live comparison | Research replay | Seconds |
|---|---|---|---:|
| Real public downloads | Three frozen models and two references | 35/35 exact CSVs | 93.20 |
| Persistent bundle outage | Four inline GCNs and two references | Incomplete, zero CSVs | 17.32 |
| Initial outage, real retry succeeds | Four inline GCNs and two references | 35/35 exact CSVs; inline provenance retained | 89.53 |

Twenty focused download checks passed, including actual pinned-gdown stream
handling for early EOF and chunked interruption, plus hard integrity failures.
All 16 code cells compile. Full research training was OFF and no GPU was used.

The first final-source harness attempt used `nbformat.from_dict`, which did not
normalize legal list-valued cell sources. It stopped before model fitting. The
controller was corrected to `nbformat.reads`; all 28 cell texts were verified
identical. Those failed harness receipts were retained separately from the three
successful runs.

The required repository CPU subset passed: 601 tests, with 1 skipped,
42 deselected and 8 subtests passed in 392.12 seconds. Its command and result are recorded in
[the CI receipt](../reports/final/reproduction_checks/repository_ci_simple_flow.json).

Commands, using the repo Python and isolated `/tmp` Jupyter/download dependencies:

```bash
/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/.venv/bin/python /home/anna_intercellular_ai/DBDS/agent_exchange/notebook_simple_flow_20261208/run_simple_flow.py --scenario real --run-name real2_retry --execute
/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/.venv/bin/python /home/anna_intercellular_ai/DBDS/agent_exchange/notebook_simple_flow_20261208/run_simple_flow.py --scenario persistent --run-name persistent2_retry --execute
/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/.venv/bin/python /home/anna_intercellular_ai/DBDS/agent_exchange/notebook_simple_flow_20261208/run_simple_flow.py --scenario transient --run-name transient2_retry --execute
MKL_CBWR=COMPATIBLE .venv/bin/python -m pytest -m 'not thirdparty and not needs_data and not gpu' -q
```

## Delivery

The revised notebook was uploaded to the existing private release as asset
`853167587` (82,313 bytes). The previous executed notebook is preserved as
`ac_final_reproduction_20261208_before_simple_flow.ipynb`, asset `853039366`.
The user has authorized private notebook delivery and temporary download links.
The existing draft PR is updated on the same branch; nothing is merged to main.

A new saved Google Colab run is still pending. Codex can read the public notebook
but has no connected tool to edit its Drive file or control the Colab runtime.
Carbon was asked whether an authenticated browser session is available. No new
Colab execution, Medium publication or course submission is claimed.
