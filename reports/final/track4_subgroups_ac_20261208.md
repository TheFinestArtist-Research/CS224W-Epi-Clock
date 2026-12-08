# Track 4: secondary benchmark subgroup tables

These are exact byte copies of the completed Track 4 healthy-control age and
platform tables. The existing independent age audit verified their sample and
study counts, MAE means and SDs, median absolute errors, and signed-error summaries
against the saved predictions. This delivery performs no new scoring, model
fitting, statistical comparison, or subgroup selection.

| Table | Complete audited output |
|---|---|
| Age groups: 76 rows, all 19 clocks | [hc_by_age_group.csv](track4_subgroups_verified_ac_20261208/hc_by_age_group.csv) |
| Platform IDs: 95 rows, all 19 clocks | [hc_by_platform.csv](track4_subgroups_verified_ac_20261208/hc_by_platform.csv) |
| Source hashes and existing audit checks | [Provenance receipt](track4_subgroups_verified_ac_20261208/provenance.json) |

**Metric:** MAE is sample-pooled within each age or platform subgroup separately
for each fitting seed. The CSVs then report its mean and sample SD across the
three fitting seeds (0, 1, 2). This differs from the headline study-equal MAE,
which first combines platform cells within each study and then weights studies
equally. Keep the scales separate when comparing numbers. The tables also retain
sample and study counts; `bias_mean` averages each seed's median signed error
(predicted age minus chronological age).

These are secondary descriptive breakdowns of the same previously exposed
benchmark. Seed SDs describe fitting variability, not confidence intervals or
independent benchmark replications. They add no new graph-effect decision or
causal interpretation. The [complete primary benchmark tables](reader_support/track4_complete_tables_ac_20261208.md)
retain the study-equal and pooled endpoints and the fixed paired comparisons.

This audit covers prediction aggregation and eligibility consistency. It does
not validate Integrated Gradients, gene rankings, annotation mappings, or
enrichment. The article's historical P9 explanation checks remain separate
from these Track 4 subgroup tables.
