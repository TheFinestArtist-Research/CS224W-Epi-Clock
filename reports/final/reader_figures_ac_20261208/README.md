# Reader-facing article figures

These are display-text derivatives of the 12 article assets pinned in
`source_asset_manifest.json`. Ten assets needed clearer labels; the two equation
cards are byte-identical copies. The original scientific figures, source CSVs,
and their provenance files remain unchanged.

`reader_figure_provenance.json` maps every original path and SHA-256 to its
replacement and SHA-256. It records every exact text substitution, the input
hashes, and before/after geometry hashes. The generator imports only existing
first-party figure renderers, authenticates their sources, reads their approved
summary tables, and changes display text. It does not fit models or recompute
scientific metrics. The three-frame animation uses the original saved synthetic
solution. Its frame timing, node values, edges, and observation clamping are
unchanged.

Regenerate from the repository root with the existing scientific environment:

```bash
python reports/final/reader_figures_ac_20261208/render_reader_figures.py
```

The optional `--output-dir` argument writes a review copy elsewhere. Numerical
plot geometry, axis limits, ticks, fixed method order, and error bars must match
the unmodified renderer's in-memory figure exactly before and after text edits.
The two equations are copied directly, never rendered again.

Two original workspace-only dependencies are delivered as exact frozen copies:
`concept_source_provenance.json` supplies the saved synthetic solution, and
`frozen_primary_summarizer.py` satisfies the original plot validator's source
hash check. The latter is never imported or executed. Their original paths,
delivered paths, roles, and identical SHA-256 values are recorded under
`frozen_inputs` in both the source manifest and rendering receipt. All other
required inputs are tracked repository files. Rendering does not require the
original author's workspace or the untracked original concept-provenance file.

Integration needs only asset-path changes and one caption adjustment. In the
biological-module caption, replace the reference to the old label “Unpenalized
EN anchor” with: “The ElasticNet comparison has no added cohort penalty; it
retains its own L1/L2 penalties and is reused across penalty settings.” All
numeric results and substantive scope statements can stay unchanged. The
animation's old implementation filenames and commit hashes remain available
through its pinned original provenance, rather than inside the reader image.

See `visual_review.md` for the completed visual checks.
