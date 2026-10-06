# Common-CpG set and missing-value report (ComputAgeBench training data)

- Samples: 7,418 from 46 studies (excluded: GSM2126406 (implausible age (891 years))).
- CpGs measured in at least one study: 899,647.
- 'Measured' = the file has a row for the CpG and every platform in the study has at least one non-NaN value for it.
- Array-level common set (union per platform, then intersect 450K/EPIC/EPICv2): 450,161.
- **Strict common set (measured in all 46 studies): 180,335 CpGs.**
- For comparison, CpGs with a row in every file: 193,571. Rows that exist but are all-NaN for one platform of a study: GSE142512 (376,906), GSE147740 (122), GSE235717 (206), GSE40005 (1), GSE51057 (13).
- Present in >= 45 studies: 309,681; >= 44: 361,820; >= 40: 397,313.
- Matrix: 7,418 samples x 180,335 CpGs, float32, 5.35 GB.
- NaN fraction in the matrix: 9.44e-04. CpGs with no NaN: 86,052; > 1% NaN: 4,409; > 5%: 1; > 10%: 0; all-NaN in at least one study: 0.
- Samples with > 1% NaN: 211; > 5%: 9; worst sample: 6.92%.
- Values outside [0, 1]: 0; infinite values: 0.

## Studies that limit the strict intersection

`n_cpg_blocking_common` = CpGs present in every other study but missing in this one.

| DatasetID | platform | n_samples | n_cpg_present | n_cpg_blocking_common |
|---|---|---|---|---|
| GSE147740 | EPIC | 1024 | 758692 | 35119 |
| GSE51388 | 450K | 60 | 381689 | 26368 |
| GSE142512 | 450K+EPIC | 199 | 330260 | 25240 |
| GSE59065 | 450K | 296 | 396819 | 22435 |
| GSE77445 | 450K | 85 | 383567 | 8989 |
| GSE125105 | 450K | 210 | 474239 | 3057 |
| GSE113725 | 450K | 48 | 429388 | 2631 |
| GSE179325 | EPIC | 101 | 765569 | 1806 |

## Studies with the most missing values inside the common set

| DatasetID | platform | n_samples | nan_frac_common | n_common_nan_gt_10pct | n_common_all_nan | max_sample_nan_frac_common |
|---|---|---|---|---|---|---|
| GSE51057 | 450K | 177 | 0.0250378650280339 | 10730 | 0 | 0.0691823550614134 |
| GSE51388 | 450K | 60 | 0.0194859566917126 | 6574 | 0 | 0.0245210303047106 |
| GSE120307 | 450K | 20 | 0.0073615770649069 | 1305 | 0 | 0.0111736490420606 |
| GSE56105 | 450K | 614 | 0.0013614546001022 | 25 | 0 | 0.0037929409155183 |
| GSE53128 | 450K | 43 | 0.0012298815963313 | 17 | 0 | 0.0043696453822053 |
| GSE235717 | EPIC | 35 | 0.0011217218747648 | 39 | 0 | 0.0020461918096875 |
| GSE65638 | 450K | 16 | 0.0009208556298 | 174 | 0 | 0.0016469348712119 |
| GSE67490 | 450K | 36 | 0.0008593574304612 | 5 | 0 | 0.0015304849308231 |

## Per-CpG NaN fraction (common set)

| nan_frac_bin | n_cpgs_by_overall_nan | n_cpgs_by_worst_study_nan |
|---|---|---|
| 0 | 86052 | 86052 |
| (0, 0.001] | 70046 | 576 |
| (0.001, 0.01] | 19828 | 33221 |
| (0.01, 0.05] | 4408 | 32258 |
| (0.05, 0.1] | 1 | 10641 |
| (0.1, 0.2] | 0 | 4539 |
| (0.2, 0.5] | 0 | 6011 |
| (0.5, 1] | 0 | 7037 |
