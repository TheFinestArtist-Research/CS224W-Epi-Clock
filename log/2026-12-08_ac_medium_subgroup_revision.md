# 2026-12-08 ac: clarify the Medium subgroup and enrichment results

- Agent: Codex, for Anna Chukaeva (ac).
- Branch: `ac/final-gpu-push`; starting commit `2818a648f62be9c99e022ce78c6d9ea00dcdfaef`.
- Date checked in the terminal: December 8, 2026, America/Los_Angeles.

Applied the audited Claude/Carbon comments to T21 of the annotated article and
regenerated the clean Medium body. The final-fit real GCN has higher
subgroup-pooled mean MAE than the MLP in eight of nine overlapping age/platform
subgroups. The text reports the three-seed mean differences, the mixed real-vs-rewired
differences and the absolute platform-error ranges for ElasticNet, MLP and real
GCN specifically. Per-model SDs are not presented as SDs of paired gaps. These
are descriptive summaries, not independent replications, interaction tests or
causal estimates of a platform effect.

The historical 540-test GenAge/CellAge paragraph now uses plain language and
retains "on those saved rankings." It does not substitute the separate
180-test final-fit enrichment export or claim that the null result establishes
absence of aging biology. No experiment or saved result was changed.

Only T21 prose and the T01 Colab URL changed. The exact course byline, all five
Python snippets, both equations, all twelve image files, limitations paragraph
and all other article prose are unchanged. The generated article has 2,792 prose
tokens under the manifest's defined whitespace-count method. Equation PNGs were
regenerated to refresh provenance and remained byte-identical.

The [numeric and publication audit](../reports/final/reproduction_checks/medium_subgroup_comments.json)
pins the existing source CSVs and exact comparisons. Two independent checks
confirmed the claims and their scope. The generator also verified all 23 claim
blocks, the original scientific source pins and the exact notebook snippets.
The sole changed editorial-brief hash is proven to be one "Anna" to "Our Lord"
replacement; the historical pin is preserved.

The article and four reproduction guides now point to the latest user-shared
Colab, `1pNmT0EARobpF7h2VfuGbyPLo8N2OJAwn`. Its
[saved-run receipt](../reports/final/reproduction_checks/shared_colab_simple_flow.json)
verifies 15 ordinary code cells, three frozen model fits, two references, all 35
exact CSV comparisons, six research tables and two research figures in 155.5
seconds after imports on CUDA. The first 27 cell sources match the delivered
notebook exactly. Only the final checkbox changed from False to True; its output
contains a full-training start message but no completion. This does not establish
full research training completion. The local notebook remains unchanged with the
default checkbox False. Earlier saved runs retain their separate receipts.

Validation commands:

```bash
/home/anna_intercellular_ai/miniconda3/envs/decipher/bin/python reports/final/medium_cards_ac_20261208/generate_equation_cards.py
python3 reports/final/prepare_medium_copy_ac_20261208.py
python3 /tmp/cs224w_verify_medium_subgroup_revision.py
python3 ../agent_exchange/reviews/final_delivery_20261208/build_article_ledger.py
python3 ../agent_exchange/reviews/final_delivery_20261208/audit_delivery.py
git diff --check
```

No executable project code or notebook cells changed. The existing required
CPU regression receipt remains applicable: 601 passed, one skipped, 42 deselected
and eight subtests passed. No additional model fits or GPU work were run for this
editorial revision. The work updates the existing draft PR; no main merge,
Medium publication or course submission is performed.
