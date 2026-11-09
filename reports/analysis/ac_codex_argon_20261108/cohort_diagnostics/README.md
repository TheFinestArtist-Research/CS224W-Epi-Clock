# Paired scoring-cohort diagnostics

Exploratory inner scoring only: three fold seeds × five units per run. All comparisons below pair predictions inside one completed run. No training, outside metadata, outer-test predictions, confidence intervals, or significance tests were used.

The deficits are uneven across cohorts. The support-GCN repeat is worse than its MLP on 21 of 38 conditional cohort means and better on 17; the MLP-head graph arm is worse on 24 and better on 14; E1's cold outside gate is worse on 21 and better on 17. These counts do not replace the weighted primary statistic.

GSE147740 carries 18.33% of the target's weight: four scoring appearances, including two units where it is the only scoring cohort. For the original-readout `gcn_S` versus `mlp_S`, its contribution is +0.0588 years in the support-repeat run (overall gap +0.2318) and +0.1916 in the separate `gcn_S` rerun inside the MLP-head experiment (overall gap +0.3400). The adapted `mlphead_S` arm is a distinct model: its GSE147740 contribution is +0.0842 years and its overall gap versus `mlp_S` is +0.1970. These comparisons identify sensitive parts of each result without treating GCN fits from different runs as paired or omitting that cohort. GSE147740's individual appearances have mixed signs even when its seed-aggregated signs agree.

In E1, the largest contributor to the cold outside gate's +0.0686-year deficit is GSE112696: six scored samples aged 22–27, one appearance, +0.0274 years of contribution. Other prominent contributors span different ages, so the tables do not support a single age-range explanation. The warm within-S gate's −0.0197-year gap against the original cold MLP reverses direction between fold seeds; its separate −0.0399-year gap against continued MLP training is negative in all three seeds, with eight of fifteen units tied. These are descriptive observations, not evidence of a reliable graph gain.

## Target and repeated appearances

For unit u with C_u scoring cohorts, d_uc is candidate MAE minus reference MAE within cohort c. The reported gap is D = (1/15) Σ_u [(1/C_u) Σ_c d_uc]. The contribution of cohort c is K_c = Σ_{u containing c} d_uc/(15 C_u), and Σ_c K_c = D. A cohort's conditional weighted gap is K_c / Σ_{u containing c} 1/(15 C_u). Positive gaps mean worse predictions from the candidate.

Each run has 38 scoring cohorts, 7,002 distinct scored SampleIDs and 14,799 sample appearances per arm. Cohorts repeat across fitted units; a scoring unit has between one and nine cohorts. Appearance counts and seed signs are descriptive, not independent replications. Age summaries use distinct scored SampleIDs within each cohort, read only from predictions. No cohort is removed or downweighted beyond the original target.

## Within-run gaps (years)

The SD is across the three fold-seed means, not an uncertainty interval.

| Run | Candidate − reference | Overall | Seed 0 | Seed 1 | Seed 2 | Seed SD |
|---|---|---:|---:|---:|---:|---:|
| Support GCN repeat 2 | enet minus mlp_S | +0.1560 | +0.4422 | +0.0075 | +0.0184 | 0.2479 |
| Support GCN repeat 2 | gcn_S minus mlp_S | +0.2318 | +0.5389 | -0.0949 | +0.2516 | 0.3174 |
| MLP-head experiment | enet minus mlp_S | +0.1560 | +0.4422 | +0.0075 | +0.0184 | 0.2479 |
| MLP-head experiment | gcn_S minus mlp_S | +0.3400 | +0.2759 | +0.3473 | +0.3968 | 0.0608 |
| MLP-head experiment | mlphead_S minus mlp_S | +0.1970 | +0.3680 | +0.0476 | +0.1754 | 0.1613 |
| E1 scalar gates | enet minus mlp_S | +0.1560 | +0.4422 | +0.0075 | +0.0184 | 0.2479 |
| E1 scalar gates | gate_out_S minus mlp_S | +0.0686 | +0.0828 | +0.0175 | +0.1055 | 0.0457 |
| E1 scalar gates | gate_in_S minus mlp_S | +0.0684 | +0.0843 | +0.0176 | +0.1032 | 0.0450 |
| E1 scalar gates | mlp_S_warm minus mlp_S | +0.0202 | +0.1426 | -0.1608 | +0.0790 | 0.1600 |
| E1 scalar gates | gate_out_S_warm minus mlp_S | +0.0109 | +0.0181 | +0.0145 | +0.0000 | 0.0096 |
| E1 scalar gates | gate_in_S_warm minus mlp_S | -0.0197 | +0.0821 | -0.1774 | +0.0363 | 0.1385 |
| E1 scalar gates | gate_out_S_warm minus mlp_S_warm | -0.0094 | -0.1245 | +0.1754 | -0.0790 | 0.1616 |
| E1 scalar gates | gate_in_S_warm minus mlp_S_warm | -0.0399 | -0.0605 | -0.0165 | -0.0427 | 0.0221 |

## Cohorts contributing most

For each comparison: three largest positive contributions and two largest negative contributions. Δ is the cohort's conditional weighted MAE difference; K is its contribution to the overall mean-of-unit gap. Seed signs list the conditional gap in seeds 0/1/2; · means the cohort was not scored in that seed. Ages are median [minimum, maximum]. These are error locations, not evidence about biological or technical causes.

### Support GCN repeat 2: gcn_S − mlp_S

Overall +0.2318 years; gross positive contributions +0.3221, gross negative contributions -0.0902. The three largest positive contributors account for 43.5% of the positive total (not of the net gap).

| Cohort | Unique n | Ages | Appearances (worse/better/tied) | Seed signs | Δ years | K years |
|---|---:|---|---:|---|---:|---:|
| GSE147740 | 1024 | 42 [26, 59] | 4 (3/1/0) | ·/+/+ | +0.321 | +0.0588 |
| GSE130748 | 37 | 76 [70, 83] | 3 (2/1/0) | +/−/· | +1.431 | +0.0477 |
| GSE152026 | 519 | 37 [18, 64] | 2 (2/0/0) | +/·/· | +1.010 | +0.0337 |
| GSE53740 | 193 | 69 [37, 93] | 1 (0/1/0) | −/·/· | -0.999 | -0.0167 |
| GSE196696 | 570 | 26.8942 [18.5955, 39.9808] | 2 (1/1/0) | +/−/· | -0.259 | -0.0108 |

### MLP-head experiment: gcn_S − mlp_S

Overall +0.3400 years; gross positive contributions +0.4332, gross negative contributions -0.0932. The three largest positive contributors account for 62.2% of the positive total (not of the net gap).

| Cohort | Unique n | Ages | Appearances (worse/better/tied) | Seed signs | Δ years | K years |
|---|---:|---|---:|---|---:|---:|
| GSE147740 | 1024 | 42 [26, 59] | 4 (2/2/0) | ·/+/+ | +1.045 | +0.1916 |
| GSE152026 | 519 | 37 [18, 64] | 2 (2/0/0) | +/·/· | +1.283 | +0.0428 |
| GSE234461 | 245 | 66.44 [11.64, 101.6] | 1 (1/0/0) | +/·/· | +2.115 | +0.0352 |
| GSE53740 | 193 | 69 [37, 93] | 1 (0/1/0) | −/·/· | -0.966 | -0.0161 |
| GSE56105 | 614 | 14 [10, 75] | 2 (0/2/0) | −/−/· | -0.266 | -0.0124 |

### MLP-head experiment: mlphead_S − mlp_S

Overall +0.1970 years; gross positive contributions +0.3119, gross negative contributions -0.1149. The three largest positive contributors account for 54.5% of the positive total (not of the net gap).

| Cohort | Unique n | Ages | Appearances (worse/better/tied) | Seed signs | Δ years | K years |
|---|---:|---|---:|---|---:|---:|
| GSE147740 | 1024 | 42 [26, 59] | 4 (3/1/0) | ·/+/+ | +0.459 | +0.0842 |
| GSE130748 | 37 | 76 [70, 83] | 3 (2/1/0) | +/−/· | +1.881 | +0.0627 |
| GSE51388 | 60 | 31 [23, 74] | 4 (3/1/0) | ·/+/+ | +0.613 | +0.0229 |
| GSE85311 | 38 | 55.5 [20, 68] | 1 (0/1/0) | ·/−/· | -1.181 | -0.0394 |
| GSE40005 | 12 | 61 [53, 68] | 3 (1/2/0) | −/−/+ | -0.714 | -0.0309 |

### E1 scalar gates: gate_out_S − mlp_S

Overall +0.0686 years; gross positive contributions +0.1235, gross negative contributions -0.0549. The three largest positive contributors account for 52.1% of the positive total (not of the net gap).

| Cohort | Unique n | Ages | Appearances (worse/better/tied) | Seed signs | Δ years | K years |
|---|---:|---|---:|---|---:|---:|
| GSE112696 | 6 | 26 [22, 27] | 1 (1/0/0) | ·/+/· | +1.644 | +0.0274 |
| GSE147740 | 1024 | 42 [26, 59] | 4 (3/1/0) | ·/+/+ | +0.121 | +0.0222 |
| GSE89093 | 46 | 61.1 [38.1, 78.7] | 3 (3/0/0) | ·/+/+ | +0.455 | +0.0147 |
| GSE40005 | 12 | 61 [53, 68] | 3 (1/2/0) | −/−/+ | -0.323 | -0.0140 |
| GSE85311 | 38 | 55.5 [20, 68] | 1 (0/1/0) | ·/−/· | -0.206 | -0.0069 |

### E1 scalar gates: gate_in_S_warm − mlp_S_warm

Overall -0.0399 years; gross positive contributions +0.0289, gross negative contributions -0.0688. The three largest positive contributors account for 62.6% of the positive total (not of the net gap).

| Cohort | Unique n | Ages | Appearances (worse/better/tied) | Seed signs | Δ years | K years |
|---|---:|---|---:|---|---:|---:|
| GSE40005 | 12 | 61 [53, 68] | 3 (2/0/1) | +/+/0 | +0.167 | +0.0072 |
| GSE85311 | 38 | 55.5 [20, 68] | 1 (1/0/0) | ·/+/· | +0.209 | +0.0070 |
| GSE167202 | 296 | 59 [17, 96] | 1 (1/0/0) | ·/+/· | +0.464 | +0.0039 |
| GSE147740 | 1024 | 42 [26, 59] | 4 (0/3/1) | ·/−/− | -0.136 | -0.0250 |
| GSE130748 | 37 | 76 [70, 83] | 3 (1/1/1) | −/+/· | -0.408 | -0.0136 |

## Provenance and interpretation limits

The first two runs record CUDA, PyTorch 2.14.1+cu130 and commit 803b7d9c3501137afb2c48880cc3dff24cbf6b6b; their GPU model and script hash are absent from config. E1 records NVIDIA A100-SXM4-40GB, the same PyTorch version, TF32 matmul disabled, and script hash b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac. Although E1's config commit field is unknown, its [frozen source manifest](../e1_provenance/source_manifest.json) records base commit `803b7d9c3501137afb2c48880cc3dff24cbf6b6b` and the verified frozen source/input hashes. Provenance is therefore available separately from config. These records do not establish identical execution environments or GCN optimization trajectories. Therefore no predictions, runs or same-named GCN arms were pooled or contrasted across runs.

Warm gate comparisons use both the original cold MLP and the continued-training MLP in the CSVs; these answer different questions. Rewired and empty graph controls are included within their own runs. Cohort age patterns are descriptive composition only: the predictions contain no tissue, assay, disease or batch metadata with which to attribute causes. Repeated inner analyses remain exploratory and do not become confirmatory by accumulating appearances.

## Files

- `pair_summary.csv`: original mean-of-unit gaps, three seed means, descriptive sign counts and gross-contribution concentration.
- `cohort_drivers.csv`: every cohort for every within-run pair, with exact target weights, contributions, repeated-appearance signs, seed signs and ages.
- `cohort_seed_differences.csv`: each observed cohort/seed contrast and its contribution to that seed's mean.
- `cohort_unit_differences.csv`: each paired cohort appearance, including MAE, signed error, weight and contribution.
- `unit_differences.csv`: paired unit-level gaps, preserving the reported metric.
- `scoring_cohort_ages.csv`: deduplicated age profiles from the predictions only.
- `provenance.json`: source hashes, original configurations and validation checks.
- `analyze_cohorts.py`: reproducible analysis; reads only the three named runs and writes only this directory.
