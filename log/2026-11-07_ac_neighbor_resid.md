# 2026-11-07 ac: subtract the neighbor average, then predict age

- Author: Anna Chukaeva (ac)
- Agent: Cursor, Grok 4.7
- Branch: ac/enet-support (local, not pushed)
- Commit of the surrounding code: 803b7d9. `src/neighbor_resid_ac.py` is untracked.
- Time: 13:51-14:59 PST (from `date` and the run log)

## Question
P1 edges join CpGs that move together across studies. Does removing that shared piece help?
For each screened CpG, subtract the mean of its P1-graph neighbors (fitting rows only), keep
ElasticNet's CpGs S, restandardize on the fitting rows, and predict age. The same subtraction
on the degree-preserving rewired graph is the control.

## What changed
- `src/neighbor_resid_ac.py` (new): the 15 units of `enet_support_ac.py`. Arms are ElasticNet on
  the 2,000 screened CpGs, ElasticNet and the P1 MLP on raw S, and both models after the real-graph
  subtraction and after the rewired subtraction.

## Checks
- Toy graph: a node minus the mean of two neighbors, and an isolated node left unchanged.
- Cohort-mean MAE recomputed from `predictions.csv.gz` matches `summary.csv` on all seven arms.
- `mlp_S` and `enet` match the CPU run in `results/enet_support_ac` (cohort-mean 3.71 and 3.77).

## Runs
- results/neighbor_resid_ac_smoke (not for the reading): seed 0 fold 0, 4.0 min, to check the script.
  On that one split the rewired subtraction looked better. The 15 splits do not say that.
- results/neighbor_resid_ac:
  `python src/neighbor_resid_ac.py --seeds 0 1 2 --device cpu --out-tag _ac`,
  ac on anna-vm (CPU), 2026-11-07 13:55-14:59 PST, 63.6 min.
  `gcloud` login had expired, so `cs224w-gpu` was not used. The models here are ElasticNet and
  the MLP.

## Results
Exploratory, inner rows only. ComputAgeBench, 3 fold seeds x 5 folds. Scoring rows are cohort
group 1 of the outer-training rows. No outer-test row was loaded. |S| mean 451. A kept CpG has
mean degree 15.0 in the 2,000-CpG graph, 0.7% are isolated, and 73% of its neighbors lie outside S.

Cohort-mean MAE, mean over the 15 units (pooled MAE in parentheses):

| Arm | Cohort-mean | Pooled |
|---|---|---|
| enet | 3.77 | 3.26 |
| enet_S | 3.77 | 3.26 |
| mlp_S | 3.71 | 3.33 |
| mlp_sub_rewired | 3.80 | 3.28 |
| enet_sub_rewired | 3.93 | 3.49 |
| mlp_sub (real graph) | 5.66 | 5.22 |
| enet_sub (real graph) | 5.69 | 5.28 |

Cohort-mean differences (arm minus reference; SD over units; units where the arm is lower):

- mlp_sub - mlp_S: +1.95 (SD 1.29; lower in 0 of 15).
- enet_sub - enet_S: +1.92 (SD 1.43; 1 of 15).
- mlp_sub - mlp_sub_rewired: +1.87 (SD 1.24; 0 of 15).
- mlp_sub_rewired - mlp_S: +0.08 (SD 0.36; 7 of 15).
- enet_sub_rewired - enet_S: +0.17 (SD 0.56; 6 of 15).

Reading: subtracting the real neighbors removes signal the age model uses. The same subtraction
on a rewired graph, whose neighbors are not the co-methylated copies, leaves the error about
where the raw-S models were. The shared piece along a P1 edge is not a shift one can throw away.

## Not done
- Nothing pushed. The GPU VM was left running.
