# 2026-12-08 ac: plain-language article revision

- Author: Anna Chukaeva (ac), with Codex.
- Branch: `ac/final-gpu-push`; existing draft PR #1.
- Baseline commit: `f06ce2773db2b6635cf1f660774f47e8e66063ef`.
- Clock checked with `date`: Tue Dec 8 19:10:43 PST 2026.

## Changes

The user requested a reading level appropriate for basic ML/PyTorch readers
without much biology or graph knowledge, informed by other CS224W posts. We read
the complete accessible text/code/captions of four original posts: protein
networks/Alzheimer's diagnosis, drug interactions, book recommendations, and graph
explainability. This was an editorial comparison, not a survey or visual audit.
The source links and decisions are in
`reports/final/plain_language_editorial_review_ac_20261208.md`.

The article now defines methylation, CpGs, ElasticNet, MLP, graph objects and MAE;
explains fitting, validation and scoring; introduces message-passing intuition
before its equations; and leads result paragraphs with rounded comparisons.
NHGRI glossaries support the biological definitions. Exact results remain in
captions/details. The default GCN equivalence scope, inconclusive broader tests,
neutral published-model comparisons, downstream-age endpoint for imputation,
subgroup overlap and saved-ranking enrichment limits remain explicit.

Regenerated the clean Medium body, equation-card source provenance, body manifest
and source ledger. Image bytes and notebook code are unchanged. No publication or
course submission was performed.

## Checks

- Independent scientific review: all 23 claim blocks and ten figure associations
  passed, with no unresolved findings.
- All 31 exact mean/SD pairs preserved; 22 now in captions and nine in labeled
  original-test, rotation or subgroup details. Ten rounded headline values were
  checked against their retained exact values.
- Five Python snippets, two example outputs, two equations, ten original image
  Markdown lines, all 12 ordered image paths/bytes, required byline, reference list
  and current Colab link preserved.
- Medium rendering checks: no audit comments, raw display equations, Markdown
  tables or private document links in the clean body.
- Revised count: 3,351 prose whitespace tokens including captions/details;
  2,585 excluding captions and the labeled detail paragraphs. The revision adds
  explanations rather than claiming a shorter total article.
- Existing CPU regression receipt remains applicable: 601 passed, one skipped,
  42 deselected, eight subtests passed. No executable project code changed in
  this editorial revision, so these tests were not rerun.
- Exact artifact hashes, unchanged scientific source pins, review receipt and
  rounding checks are in
  `reports/final/reproduction_checks/plain_language_revision.json`.

## Runs

No new research experiment, model fitting, GPU work or notebook execution.
Only the existing equation-card and clean-copy generators were rerun; their
rendered image bytes match the baseline exactly.
