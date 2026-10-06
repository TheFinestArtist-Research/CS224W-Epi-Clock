# Common-CpG set and missing-value report (ComputAgeBench training data)

- Samples: 7,418 from 46 studies (excluded: GSM2126406 (implausible age (891 years))).
- CpG probes seen in at least one study: 899,647.
- Array-level common set (union per platform, then intersect 450K/EPIC/EPICv2): 450,161.
- **Strict common set (present in all 46 studies): 193,571 CpGs.**
- Present in >= 45 studies: 320,228; >= 44: 366,152; >= 40: 397,396.
- Matrix: 7,418 samples x 193,571 CpGs, float32, 5.74 GB.
- NaN fraction in the matrix: 1.94e-03. CpGs with no NaN: 86,052; > 1% NaN: 17,645; > 5%: 75; > 10%: 10; all-NaN in at least one study: 0.
- Samples with > 1% NaN: 409; > 5%: 13; worst sample: 7.24%.
- Values outside [0, 1]: 0; infinite values: 0.

## Studies that limit the strict intersection

`n_cpg_blocking_common` = CpGs present in every other study but missing in this one.

| DatasetID | platform | n_samples | n_cpg_present | n_cpg_blocking_common |
|---|---|---|---|---|
| GSE147740 | EPIC | 1024 | 758814 | 38220 |
| GSE51388 | 450K | 60 | 381689 | 28329 |
| GSE59065 | 450K | 296 | 396819 | 24107 |
| GSE142512 | 450K+EPIC | 199 | 707166 | 12004 |
| GSE77445 | 450K | 85 | 383567 | 10096 |
| GSE125105 | 450K | 210 | 474239 | 3274 |
| GSE78743 | 450K | 16 | 437646 | 3111 |
| GSE113725 | 450K | 48 | 429388 | 2879 |

## Studies with the most missing values inside the common set

| DatasetID | platform | n_samples | nan_frac_common | n_common_nan_gt_10pct | n_common_all_nan | max_sample_nan_frac_common |
|---|---|---|---|---|---|---|
| GSE142512 | 450K+EPIC | 199 | 0.0345219700332515 | 13236 | 0 | 0.0402126351571258 |
| GSE51057 | 450K | 177 | 0.0253744469065453 | 11885 | 0 | 0.0724230385749931 |
| GSE51388 | 450K | 60 | 0.0200205609311312 | 7244 | 0 | 0.0252568824875627 |
| GSE120307 | 450K | 20 | 0.0074554039603039 | 1435 | 0 | 0.0112981799959704 |
| GSE56105 | 450K | 614 | 0.0013635966582269 | 27 | 0 | 0.0038125545665414 |
| GSE53128 | 450K | 43 | 0.0012363710545244 | 19 | 0 | 0.0042413378036999 |
| GSE235717 | EPIC | 35 | 0.0012042831091138 | 46 | 0 | 0.0021852446905786 |
| GSE65638 | 450K | 16 | 0.000934411662904 | 193 | 0 | 0.0016531401914542 |

## Per-CpG NaN fraction (common set)

| nan_frac_bin | n_cpgs_by_overall_nan | n_cpgs_by_worst_study_nan |
|---|---|---|
| 0 | 86052 | 86052 |
| (0, 0.001] | 70046 | 576 |
| (0.001, 0.01] | 19828 | 33221 |
| (0.01, 0.05] | 17570 | 32258 |
| (0.05, 0.1] | 65 | 10641 |
| (0.1, 0.2] | 10 | 4539 |
| (0.2, 0.5] | 0 | 11129 |
| (0.5, 1] | 0 | 15155 |
