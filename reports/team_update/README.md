# Team update page

`team_site.html` is the source of the team-update web page (a claude.ai Artifact, private to Leonardo
until shared): https://claude.ai/artifact/68s1HRxtY8ozrDRiE44W9H

- It is a page fragment: the Artifact host adds the `<html>`/`<head>` skeleton and renders the
  Mermaid pipeline diagram. The charts are drawn by the inline script from numbers in `LOG.md` and
  `results/` (status 12-13 Oct 2026).
- Images are published next to the page as `fig/<name>.png`; they are copies of `figures/<name>.png`
  (fig_meta_overview, fig_elasticnet_baseline, fig_graph_controls, fig_input_ideas,
  fig_benchmark_qnorm_parts, fig_graphage_seq_retrain, fig_graphage_split).
- To update: edit the file, then publish it again to the same Artifact URL with the same `fig/` files.
