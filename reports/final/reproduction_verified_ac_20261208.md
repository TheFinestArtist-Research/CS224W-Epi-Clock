# Reproduction verification — 8 December 2026

The complete saved-result workflow passed in a fresh Linux Jupyter kernel using a separately staged copy of the source and results. All 17 delivered notebook code cells ran in order, followed by one verification cell. Execution took 62.70 seconds. All 35 regenerated CSV files were byte-identical to their approved originals.

This is the latest validation status. Earlier notebook/package notes are preserved as snapshots of the checks available when those files were built.

| Check | Result |
|---|---|
| Original P1 inference and historical breadth | Passed; 76 historical inputs and 2,486 scalar comparisons, including 2,088 numeric values, with zero numerical difference. |
| Primary Tracks 1–3 | All 45 units included; summaries, paired tables and figures regenerated. |
| Track 3 validation-error correlations | All 360 coefficient comparisons passed. |
| Five-allocation rotations | All 15 units and 390 MAE checks passed; all 13 arms and 29 contrasts per scale retained. |
| Benchmark age and AA/composite audits | Passed; regenerated audit contents matched exactly apart from relocated input paths. All nine report CSVs matched. |
| Source and result integrity | All 838 source members and 977 result members unchanged after execution; shared notebook unchanged. |
| Kernel shutdown | The owned fresh kernel exited successfully. |

The [execution receipt](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/execution1/execution_receipt.json) has SHA256 `cc02b1c0159b63cbc95db82c5b9f90d2926273f955f3152d3b2903a848fb395d`. The [executed notebook](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/execution1/executed_notebook.ipynb) records every cell and output. The [comparison record](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/execution1/csv_comparisons.json) identifies all 35 reference files. Only documented configuration assignments changed in the execution copy; the delivered notebook stayed unchanged.

The separate public-data demonstration also completed download, common-CpG construction and one ElasticNet/GCN fold on Linux. Fitting took 111.03 minutes on four logical CPUs; all 13 required artifacts were verified. It used public ComputAgeBench revision `3cf52681537b303a5b7e21df03a3ae0a94ed497e`, and its numeric training matrix matched the production matrix byte for byte. This teaching run was excluded from the research summaries. See the [public execution summary](/home/anna_intercellular_ai/DBDS/agent_exchange/public_reproduction_20261208/execution_summary.json).

The saved-result replay does not refit models or repeat benchmark inference. It uses the existing project scientific environment and a separately prepared scratch Jupyter layer. It is not a fresh Colab installation or a demonstration that every training run fits Colab's resource limits. Course acceptance of the live-fold plus saved-heavy-results approach, a fresh Colab check, Medium/Colab links and submission remain separate work. Nothing was published or uploaded by these checks.
