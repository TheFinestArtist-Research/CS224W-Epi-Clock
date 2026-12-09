# 2026-12-04 lk: dev-only graph checks (path products, virtual node, other graphs)

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Claude Opus 5.5
- Branch: `lk/dev-graph-checks-20261206` (from main 466b19c)
- Commits: the commit that adds this file
- Time: work started 2026-12-04; runs finished 2026-12-05 00:15 to 2026-12-06 04:55 PST (result
  file times); this log was written on 2026-12-08 from 21:07 PST (from `date`)

## What changed
- `reports/analysis/lk_dev_graph_checks_20261206/`: the scripts, result tables, printouts and a
  README for the checks below. Nothing in `src/`, `results/` or `tests/` changed.
- This log.

## Rows, models and how to read the numbers
- Exploratory and dev-only. 15 units = 3 split seeds (0-2) x 5 ComputAgeBench LSO folds.
- In each unit: inner-train and validation rows inside the outer-training studies (validation =
  group 0 of `make_folds("lso", ..., 6, seed=2000+1000*seed+fold)`, as in `train_gnn.run_fold`).
- Outer-test rows are dropped right after the data matrix is read (`build_cache.py`). They are not
  used for CpG choice, scaling, graphs, fitting or scoring. No test number was computed or seen.
- Input: top 2000 CpGs by inner-train |r| with age, mean-imputed and standardized on inner-train
  rows (16000 CpGs for item 3).
- "enet" = ElasticNetCVGPU (l1_ratio 0.5, 20 alphas, tol 1e-3, max_iter 3000) with 5-fold
  cohort-grouped inner CV on all inner-train rows; target = Horvath-transformed age.
  This is the native 2,000-CpG ElasticNet, not the main 10,000-CpG baseline.
- GNN arms (items 5-7): GNNClock GCN (hidden 32, 2 layers, dropout 0.2), trained as
  `train_gnn.fit_nn` (AdamW lr 1e-3, wd 1e-4, batch 128, up to 150 epochs, patience 20) on inner
  LSO folds 1-4 of the inner-train rows (about 80%); epoch chosen on inner fold 0; scored on the
  validation rows. Every arm of a unit uses the same torch seed. enet fits on all inner-train
  rows, so GNN-vs-enet gaps are not like for like.
- Graphs: "real" = co-methylation `CorrelationGraph(0.45, 10)` on inner-train rows; "rew" = its
  degree-preserving rewiring; "none" = no edges.
- Numbers are validation MAE in years, mean over the 15 units, pooled over rows unless marked
  "cohort-mean". Reference: enet 3.271 pooled, 3.457 cohort-mean.
- "d" = paired difference (first arm minus second; negative = first arm better), mean +- SE over
  units, then the units the first arm won. Units share rows, so they are not independent. These
  are descriptive readings; no decision rule was set before the runs.

## Runs
- All on Leonardo's PC (RTX 5070 Ti), run by Claude Code for lk. Repo code at bb61bcf (local
  branch `p10-results`); every `src/` module the scripts import is the same on main 466b19c.
- Commands: see the usage line in each script's docstring. Most take
  `<repo> <cache> <out or out_prefix> [units] [arms]`; the analyze scripts take only CSV names.
- The 683 MB input cache is not committed. `pathprod/build_cache.py <repo> <cache>` rebuilds it;
  item 3 needs `pathprod/build_cache_big.py <repo> <cache16k> 16000`.
- Results finished (file times, PST): `full.csv` 12-05 00:15, `more_cpgs.csv` 12-05 10:18,
  `formulas.csv` 12-05 10:25, `repair.csv` 12-05 19:24, `vn.csv` 12-06 01:41, `vn2.csv` 02:34,
  `nm.csv` 04:08, `mg.csv` 04:55.
- Printouts: `pathprod/analyze2_out.txt`, `vn/analyze_vn_out.txt`, `vn/proximity_check_out.txt`
  and `extra_contrasts_out.txt` (item 1 pairs, item 4 contrasts, item 6 paired medians).

## Results

### 1. Path products along the co-methylation graph (`path_product.py`, `full.csv`)
- Leonardo's idea, on raw beta values: add A*B^e with one weight per edge A-B, and
  A*B^e*mean_C(C^f) with the same weight (C averaged over B's other neighbors).
  root: e = 0.5, f = 0.25; sq: e = 2, f = 4; "_r" = terms scaled by |r|.
- Best real arm: path_real_root_r 3.246 (d vs enet -0.025 +- 0.021, 9/15). Its rewired control is
  better: path_rewired_root_r 3.211 (-0.060 +- 0.024, 13/15); real - rewired +0.035 +- 0.020
  (real won 3/15).
- In all 8 real/rewired pairs (per-edge path_* and per-CpG nbr_* terms, root and sq, with and
  without |r|), the rewired graph had the lower mean MAE.
- Squared powers were worse than root powers in every pair; worst: self_sq 3.587, path_real_sq
  3.494.
- A possible reason (not tested): real partners are highly correlated with A (edge |r| median
  about 0.8), so A*sqrt(B) may add little beyond the self control A^1.5 (self_root 3.271).

### 2. Follow-up formulas (`formulas.py`, `formulas*.csv`)
- Disorder columns: glob_real 3.295; vs no-graph glob_none +0.025 +- 0.014 (4/15), vs rewired
  -0.010 +- 0.021 (7/15).
- Logit partner contrasts: logit_c_real 3.278; vs rewired -0.006 +- 0.033 (6/15), vs level-matched
  partners -0.017 +- 0.040 (5/15). They cut the share of column variance explained by cohort
  (eta^2, inner-train rows) to 0.18 (rewired 0.48, logit z-scores 0.56), but the MAE did not
  clearly improve.
- Squared discordance: disc_real 3.325; vs self +0.028 +- 0.023, vs rewired +0.043 +- 0.032.
- No arm here is more than 0.001 below enet in pooled MAE. On cohort-mean MAE, glob_none and the
  logit_c arms are 0.008-0.023 below enet (each within about 1.5 SE).

### 3. More CpGs, no graph (`more_cpgs.py`, `more_cpgs.csv`)
- Plain enet on the top 4000 / 8000 / 16000 CpGs: 3.246 / 3.178 / 3.147 (16000 vs enet -0.124 +-
  0.037, 12/15). The 16000-CpG enet has a lower mean than every graph arm in this log (vs the best,
  path_rewired_root_r: -0.064 +- 0.040, 9/15).
- `log/2026-11-19_zr_graph_limits.md` also saw ElasticNet gain from more CpGs (5,000).

### 4. Repair of off-partner values (`repair.py`, `repair.csv`)
- For each CpG, a ridge on its graph partners predicts it; values whose residual is beyond
  k x 1.4826 x MAD are clipped to the prediction +- that limit.
- Flagged share at k = 2.5: 5.2% of inner-train entries (Gaussian tails 1.2%), 6.7% of validation
  entries; 23 of the 40 validation cohorts (pooled over units) are more than 0.5 percentage
  points above the inner-train share.
- rep_real_k2.5 3.245 (-0.026 +- 0.026 vs enet, 8/15); vs rewired partners -0.089 +- 0.034
  (11/15); vs self-winsorizing -0.133 +- 0.054 (11/15).
- A no-graph repair (ridge on all 1,999 other CpGs) is better: 3.216 (-0.055 +- 0.022 vs enet,
  12/15); real - dense +0.028 +- 0.012 (real won 3/15).

### 5. Virtual node on the GCN clock (`vn.py`, `vn.csv`, `vn2.csv`)
- OGB-style virtual node: a per-sample state added to every node before each layer and updated
  from the pooled node states after it. Readouts: node (GNNClock), vn (state only), skip (linear).

| arm | pooled | arm | pooled |
|---|---|---|---|
| vnattread_none (attention pool, no edges) | 4.096 | gcn_rew | 4.427 |
| vnread_none (no edges) | 4.105 | gcn_real | 4.442 |
| vnattread_real | 4.184 | vn_none | 4.464 |
| skip (linear, trained the same way) | 4.199 | gcn_none | 4.668 |
| vnattread_rew | 4.259 | vn_real | 4.693 |
| vnread_real | 4.261 | vnbn_none (BatchNorm MLP) | 5.060 |
| vnread_rew | 4.263 | vnbn_real | 5.258 |
| | | vn_rew | 5.297 |
| | | vnbn_rew | 5.314 |

- vn_real - gcn_real +0.251 +- 0.259 (6/15); gcn_real - gcn_rew +0.015 +- 0.208 (7/15);
  vnread_real - vnread_none +0.156 +- 0.137 (6/15); vnattread_real - vnattread_none +0.088 +-
  0.109 (5/15); vnbn_real - gcn_real +0.816 +- 0.536 (3/15).
- The best arms read out a pooled state and use no edges; adding real edges to them raised the
  mean MAE. They beat the linear skip arm by about 0.1 year (vnattread_none -0.102 +- 0.075, 11/15).
- These neural arms are 0.8-2.0 years behind enet on these rows (pooled).

### 6. Graphs from other data (`nmgraph.py`, `nm.csv`, `nm_graphs.csv`)
- Graphs on the same 2000 CpGs (means over the 15 units):

| graph | undirected edges | nodes with an edge | edges also in co-methylation |
|---|---|---|---|
| gene (same gene + STRING >= 700, at most 10 partners) | 2751 | 0.62 | 0.10 |
| region (+-1 kb, 10 nearest) | 451 | 0.28 | 0.49 |
| seqknn (10 nearest by sequence context) | 13631 | 1.00 | 0.04 |
| e2g (shared blood E2G gene, 10 nearest) | 159 | 0.08 | 0.48 |
| nm (union of the four) | 16143 | 1.00 | 0.04 |
| all (nm + co-methylation) | 33267 | 1.00 | 0.53 |
| real (co-methylation) | 17746 | 1.00 | 1.00 |

- GCN: gcn_nm 4.683; vs none +0.015 +- 0.183 (7/15); vs its rewired control (4.271) +0.411 +-
  0.217 (4/15); vs real +0.241 +- 0.218. gcn_all 4.918, vs real +0.476 +- 0.451.
- Single graphs vs none: seqknn -0.049 +- 0.171, e2g +0.013 +- 0.170, region +0.535 +- 0.799,
  gene +1.106 +- 0.858.
- Some fits collapsed (unit MAE 11.8-16.2 years: gene twice, region, all and all_rew once each),
  so these means are noisy. Paired medians (graph minus none): gene -0.002, region -0.108, e2g
  -0.114, nm +0.013; nm minus nm rewired +0.152. Without the collapses, no graph is clearly
  better or worse than no edges.
- enet with one extra column per CpG (standardized mean of its neighbors): nm 3.272 (+0.001 +-
  0.006 vs enet, 6/15), nm rewired 3.260, real 3.281, all 3.266. All within 0.015 of enet.

### 7. Merged close CpGs and a within-cohort graph (`mergegraph.py`, `mg.csv`)
- Merge: CpGs on the same chromosome within 1 kb become one node (sign-aligned mean,
  re-standardized); 1527-1788 nodes are left of 2000 (mean 1674).
  - enet_merged 3.298 (+0.027 +- 0.017 vs enet, 6/15).
  - m_gcn_none 4.461, m_gcn_rew 4.555, m_gcn_real 4.631. Real vs rewired +0.076 +- 0.275 (real
    won 11/15 units but lost on the mean); real vs none +0.170 +- 0.323 (9/15).
  - m_gcn_none vs gcn_none -0.207 +- 0.277 (9/15): lower mean with merged inputs, but the spread
    is wide.
- Within-cohort graph: `CorrelationGraph(0.45, 10)` on inner-train values with each cohort's
  mean removed (about half of its edges are in the usual graph). gcn_within 4.589; vs its
  rewired control (4.519) +0.070 +- 0.269 (8/15); vs none -0.079 +- 0.249 (6/15).

### 8. Where the co-methylation edges sit (`proximity_check.py`, units s0_f0, s1_f2, s2_f4)
- 92% of edges join CpGs on different chromosomes; 1.1-1.4% are within 1 kb.
- Mean pair |r|: 0.69 within 1 kb (40% at >= 0.8) against 0.38 on different chromosomes.
- Edge |r| median 0.80-0.83 falls to 0.51-0.56 when each inner-train cohort's mean is removed;
  the share of edges at |r| >= 0.8 falls from 50-65% to 1-3%. Cohort means also carry age
  differences between cohorts, so this does not show that the edges are batch effects.

### Overall
- On these dev validation rows (pooled MAE, 2,000-CpG enet 3.271), no gain needed the real
  co-methylation graph. The real graph clearly beat its rewired control only in the repair check
  (item 4: -0.089 +- 0.034, 11/15), and a no-graph repair did better still.
- Gains over enet came from more CpGs (16000: -0.124), rewired path products (-0.060) and the
  no-graph dense repair (-0.055). Every GNN arm stayed far behind enet.

## Next steps
- None planned. These are dev-only ablations for the write-up.

## Protocol notes
- No test number was computed or seen, and no closed file was opened.
