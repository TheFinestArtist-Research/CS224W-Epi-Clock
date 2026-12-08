# Equation cards for Medium

These cards replace only the two display-math blocks under **A clock that exchanges
messages** in `reader_article_tutorial_ac_20261208.md`. They preserve both equations
exactly; a horizontal spacer becomes a line break for readability. The source article
and scientific results remain unchanged.

1. Paste the article into Medium. At the first display equation, upload
   `equation_01_node_update.png` in place of the raw `$$ … $$` block.
2. At the second display equation, upload `equation_02_readout_age.png` in place of its
   raw math block. Keep the surrounding explanatory paragraphs and the model code.
3. Use the corresponding `.caption.md` text for the image caption and alt text.
   Preview the article at its normal reading width and check both equations before posting.

Both PNGs are **3,600 × 1,200 pixels at 300 dpi**, with white backgrounds and no cropped
glyphs. The companion SVGs preserve vector outlines for editing or another export workflow;
the PNGs are the intended Medium uploads. The main article contains no Markdown tables,
so no results table was introduced for this export.

## Reproduce the cards

The existing `decipher` environment on anna-vm already provides matplotlib and Pillow:

```bash
/home/anna_intercellular_ai/miniconda3/envs/decipher/bin/python \
  reports/final/medium_cards_ac_20261208/generate_equation_cards.py
```

Run that command from the repository root. Alternatively, use a Python environment with
the exact matplotlib, Pillow and font versions recorded in `provenance.json`. Rendering
uses the CPU-only Agg backend and reads the article, without loading data or training a model.

The generator verifies both source-equation hashes, writes PNG/SVG/LaTeX/caption files,
checks every text bounding box against the card margins, and decodes both PNGs to check
their dimensions. A changed equation makes generation fail until its source is reviewed.
Source article lines and hashes, fonts, generator version and output hashes are recorded
in `provenance.json`. The `.tex` files retain the exact source blocks plus a final newline.

For a reproduction check without replacing the submitted cards:

```bash
/home/anna_intercellular_ai/miniconda3/envs/decipher/bin/python \
  reports/final/medium_cards_ac_20261208/generate_equation_cards.py \
  --output-dir /tmp/cs224w-equation-card-reproduction
```

Compare the regenerated PNG and SVG SHA-256 values with `provenance.json`. A different
font or matplotlib build may change pixels while leaving the source equation unchanged.
No upload or Medium publication is performed by this generator.
