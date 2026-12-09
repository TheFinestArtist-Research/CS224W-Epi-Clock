# 2026-12-08 ac: concise article results and statistical appendix

- Author: Anna Chukaeva (ac), with Codex.
- Branch: `ac/final-gpu-push`; existing draft PR #1.
- Baseline commit: `d5ebd571ee66e569c0e2440fe7055c8168573e8c`.
- Clock checked with `date`: Tue Dec 8 19:45:03 PST 2026.

## Changes

Applied the user's requested shortening and subsequent seven specific editorial
suggestions. The article is 2,738 prose words including captions, down from 3,351
under the same counting method (613 removed). Both the published-clock and
biological-module strands remain. The clearer first half is unchanged except
for the specified development-evaluation paragraph. The complete Limitations
section is unchanged.

The article now gives rounded same-run original-clock and rotation comparisons,
rounded subgroup trends, and two plain explanation sentences. The uncertainty
statement still concerns differences in cohort-mean error, and equivalence
still requires the predeclared margin. The 27K range is restricted to ElasticNet,
MLP and real GCN; the enrichment statement means no significant enrichment,
not absence of aging genes or biology. Blend identity is restricted to MLP and
real GCN, not generalized to the controls.

Exact original-test intervals, published-clock decision criteria, rotation
statistics, additional figure values, subgroup details, model-selection rules
and the failed GNNExplainer attempts remain in
`notebooks/ac_article_statistical_appendix_20261208.md`. The local notebook
prepends that text to its existing `research-appendix` Markdown cell. The other
27 cell dictionaries and all 16 executable code cells remain exact.

The live Drive notebook and Medium editor were not changed by Codex. The user
can paste the appendix above the existing Advanced workflows text in that same
Colab cell and save, preserving its URL, cell target and successful outputs.
This Markdown edit requires no rerun. Delivery guides explicitly record this
pending step.

## Checks

- Independent scientific review: all 23 blocks, associated figures and the
  appendix passed; no unresolved findings.
- All 31 original mean/SD pairs remain: eight in the article and 23 in the
  appendix. All original decimal values survive across the two documents.
- Nineteen rounded comparisons checked against retained exact values.
- Five Python snippets, two example outputs, two equations, 12 ordered image
  files, author byline and reference list unchanged.
- Only one existing notebook Markdown-cell source changed. All executable
  code, metadata and outputs remain unchanged; no notebook execution was needed.
- Existing CPU regression receipt remains applicable: 601 passed, one skipped,
  42 deselected and eight subtests passed. No repeat test run or research
  experiment was performed for this editorial revision.
- Current checks are in `reports/final/reproduction_checks/concise_results_revision.json`.
  Historical scientific and execution receipts remain immutable.

## Delivery and saved Colab state

The updated notebook was uploaded to the previously authorized private release
as asset `853575335`, 89,588 bytes, SHA-256
`b17da0115c98a44abf8fc716a202778886487f96b8391b2e92b738144a8426c4`.
The prior asset `853167587` retains its exact bytes under
`ac_final_reproduction_20261208_before_statistical_appendix.ipynb`.
The reproduction ZIP and research assets were not changed.

The separate `shared_colab_optional_attempt.json` receipt records the later
public snapshot checked in the preceding turn: all ordinary code cells and
35 result CSV checks succeeded, but the enabled optional full-training cell
failed. Its underlying cause was not saved. That observation is separate from
the earlier successful ordinary-run receipt and does not claim the new appendix
has reached the live notebook. No training was started or stopped by Codex.
