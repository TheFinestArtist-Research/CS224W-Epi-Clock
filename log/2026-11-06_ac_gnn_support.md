# 2026-11-06 ac: GCN on the CpGs that ElasticNet keeps

- Author: Anna Chukaeva (ac)
- Agent: Cursor, Grok 4.7
- Branch: ac/enet-support (local, not pushed)
- Commit of the code around the run: 803b7d9. `src/gnn_support_ac.py` is still uncommitted.
- Time: 15:27-16:06 PST (from `date` and the GPU log)

## Question
`enet_support_ac` found that an MLP on S (CpGs with non-zero ElasticNet weights) matched ElasticNet
on inner scoring rows. Does the P1 GCN on those same CpGs, with the P1 graph rule among them, do
better?

## What changed
- `src/gnn_support_ac.py` (new, uncommitted): same units as `enet_support_ac.py`. Arms: ElasticNet
  on the 2,000 screened CpGs, the P1 MLP on S, the P1 GCN on the 2,000 CpGs, and the P1 GCN on S
  with the real graph, that graph rewired, and no edges. The three GCN-on-S arms share a model seed.

## Checks
- Cohort-mean MAE recomputed from `predictions.csv.gz` with separate code. It matches `summary.csv`
  on all six arms (3.759, 3.603, 4.947, 3.880, 4.088, 4.175).

## Runs
- results/gnn_support_ac: `python src/gnn_support_ac.py --seeds 0 1 2 --arms enet mlp_S gcn gcn_S gcn_rewired_S gcn_empty_S --out-tag _ac`
  on `cs224w-gpu` (a2-highgpu-1g, one A100 40GB, torch 2.14.1+cu130), 2026-11-06 15:27-16:05 PST,
  38.0 min. A P1 replication (`train_gnn.py`, seeds 0-2, tag `_ac_p1_s012`) was already using that
  GPU, so the two jobs shared it.
- results/gnn_support_ac_timing (not committed): seed 0 fold 0 on anna-vm CPU, 57 min. The GCN
  scores there do not match this GPU run (different early-stopping epochs). ElasticNet matches.

## Results
Exploratory, inner rows only, not a protocol test. ComputAgeBench, 3 fold seeds x 5 folds = 15
units. Scoring rows are cohort group 1 of the outer-training rows. No outer-test row was loaded.
|S| was 54 to 877 (mean 452). The graph on S had a mean of 3,638 edges. Mean over units:

| Arm | Pooled MAE | Cohort-mean MAE |
|---|---|---|
| enet (2,000 CpGs) | 3.25 | 3.76 |
| mlp_S | 3.22 | 3.60 |
| gcn (2,000 CpGs, real graph) | 4.44 | 4.95 |
| gcn_S (real graph) | 3.46 | 3.88 |
| gcn_rewired_S | 3.60 | 4.09 |
| gcn_empty_S | 3.70 | 4.17 |

Cohort-mean differences (arm minus reference; SD over the 15 units; count of units where the arm is lower):

- gcn_S - mlp_S: +0.28 (SD 0.50; gcn_S lower in 4 of 15).
- gcn_S - gcn_rewired_S: -0.21 (SD 0.74; 7 of 15).
- gcn_S - gcn_empty_S: -0.29 (SD 0.96; 10 of 15).
- mlp_S - enet: -0.16 (SD 0.41; 10 of 15).

Reading: restricting the GCN to S removes most of the gap between the 2,000-CpG GCN and ElasticNet,
and the real graph is a bit ahead of the no-edge GCN. It does not beat the MLP on the same CpGs,
and the edge over the rewired graph is small next to its spread across units. The MLP on S is the
best of these arms on the cohort-mean scale. The units are not independent, so no p-value is given.
The one-split GPU timing had the real-graph GCN best; the 15 units do not support that.

## Not done
- Nothing pushed. The P1 job on `cs224w-gpu` was still running at 16:06 PST, so the VM was left on.
