# Private reproduction packages

The two archives contain the exact source and saved-result members used for the complete relocated notebook check. They share the directory name `cs224w_private_reproduction/` and have no overlapping payload paths. Keep them private. They exclude raw methylation matrices, model weights, unlicensed authors' code, closed training logs, credentials and Python environments.

| Package | Contents | Compressed size |
|---|---|---:|
| [Source support](/home/anna_intercellular_ai/DBDS/agent_exchange/reproduction_bundle_v3_20261208/private_source_support_current.tar.gz) | 838 source/support files plus the support manifest | 5,434,952 bytes |
| [Complete saved results](/home/anna_intercellular_ai/DBDS/agent_exchange/portable_result_package_v2_20261208/private_complete_results.tar.gz) | 977 result/evidence files plus the result manifest | 137,572,006 bytes |

Source archive SHA256: `bb213e3ed986d0ad26c6112f96492282813d52aa78aabdd6ef41f17af1359b66`.

Result archive SHA256: `ec5623d454743455296dfa7d1b9107b511d4effa36548872aaa83890daf2d538`.

Verify these external hashes before extracting both archives into the same fresh directory, then verify each file against its archive's manifest. The [source guide](/home/anna_intercellular_ai/DBDS/agent_exchange/reproduction_bundle_v3_20261208/README_PRIVATE_SUPPORT.md) explains the four project/source/artifact path overrides and frozen source commits. A dependency environment is separate. Avoid refreshing packaged Git indexes when checking repository state; `GIT_OPTIONAL_LOCKS=0` preserves their packaged bytes.

The [final verification note](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/reproduction_verified_ac_20261208.md) supersedes the earlier validation status preserved in the source archive. The complete saved-result workflow passed a fresh Linux Jupyter kernel in 62.70 seconds, matching all 35 CSV outputs exactly. The [execution-copy notebook](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/execution1/final_configured_input.ipynb) and [executed notebook](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/execution1/executed_notebook.ipynb) document the tested settings and outputs. Their paths identify the tested staging directory; they are evidence, not a one-click launcher for an arbitrary host. The delivered notebook exposes path/flag settings and refuses overwriting output directories.

Rotation manifest relocation changed directory paths only. Benchmark report manifests were derived only after fresh age and AA audits matched all original content except input path maps. Preserve the original receipts and apply the documented derivation when relocating; changing a manifest hash alone does not validate its scientific contents. The [reviewed replay controller](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/run_complete_replay.py) and [exact approval configuration](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/complete_staged_approval.json) record the tested procedure on anna-vm.

The source package and result package were each checked against their inventories. The final result archive verification checked all 978 regular members, their sizes, modes and SHA256 values: [archive verification](/home/anna_intercellular_ai/DBDS/agent_exchange/portable_result_package_v2_20261208/final_archive_verification.json).

These packages support review and saved-result reproduction. They do not establish a fresh Colab training run, staff acceptance of the course reproduction format, an uploaded Medium draft or a completed submission.
