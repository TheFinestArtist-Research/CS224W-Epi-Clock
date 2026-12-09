# 2026-12-08 ac: verify the final Colab link for the Medium draft

- Agent: Codex, for Anna Chukaeva (ac).
- Branch: `ac/final-gpu-push`; starting commit `4981d828fd52e207a922c18330a1aaee54324b61`.
- Date checked in the terminal: December 8, 2026, America/Los_Angeles.

The user supplied Colab `1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql` as the latest link.
An anonymous read of its saved notebook verified 28 cells, with the first 27
sources identical to the delivered notebook. All 15 ordinary code cells have
saved successful status: three frozen-class fits, two references, 35 exact CSVs,
six research tables, two research figures and a validation plot. The saved CUDA
run reports 145.7 seconds after imports and no errors. The only source difference
is the final full-training checkbox changed from False to True. That optional
cell contains only a start message, so its completion remains unverified.

The new immutable [Colab receipt](../reports/final/reproduction_checks/shared_colab_medium_ready.json)
records this scope. The earlier 155.5-second and 132.2-second snapshots and
receipts remain unchanged. No notebook code was executed or edited by Codex.

Updated the article, its clean Medium copy and four reproduction guides to the
new link. The [link-change check](../reports/final/reproduction_checks/medium_colab_link_update.json)
proves that both article files differ only by that URL; all scientific wording,
numbers, five snippets, twelve images and equations are unchanged. The ledger
verifies the earlier subgroup audit by reversing the exact URL replacement
before checking its recorded hashes. Equation-card provenance and the body
manifest were regenerated; all image bytes remained identical.

An independent readiness review found no blockers to starting a Medium draft:
the required title/byline, five snippets, twelve assets and captions are present,
with no raw LaTeX, HTML audit comments, pipe tables or private document links in
the clean body. The local notebook still defaults full training to False. The
shared submission copy should also use that default after any optional run.

Validation used the card/body generators, exact URL-difference assertions,
source-ledger checks and curated delivery audit. No executable code changed;
the existing 601-pass CPU regression receipt remains applicable. No further
model fits, GPU experiments, Medium publication or course submission occurred.
