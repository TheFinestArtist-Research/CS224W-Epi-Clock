# Prepare the Medium article

Use **Do Graphs Help Epigenetic Clocks?** in Medium's title field.

Use [the clean article body](reader_article_medium_body_ac_20261208.md) for the body.
Its first line is the required course/team byline. It preserves all five Python
snippets, uses the verified current public Colab link, and contains no audit
comments or links to private repository documents. The [annotated source](reader_article_tutorial_ac_20261208.md)
and [source ledger](reader_article_tutorial_sources_ac_20261208.json) remain available for review.

The body now introduces the biology and model names before the technical walkthrough.
Rounded comparisons lead the result paragraphs; exact values and their interpretation
remain in the [statistical appendix](../../notebooks/ac_article_statistical_appendix_20261208.md).
Keep the captions and appendix link when copying the article. The [editorial review](plain_language_editorial_review_ac_20261208.md)
records the four CS224W examples used to choose this reading level.

The current clarity pass explains seeds, evaluation rounds, prediction blends and
fixed model weights. It distinguishes the notebook's research-class and fallback
fits, and states that optional retraining of selected experiments remains
unverified end-to-end on Colab. The [revision receipt](reproduction_checks/article_clarity_revision_20261208.json)
checks that numerical tokens, code, equations, images, references and the
Limitations section are unchanged.

The user applied the notebook updates in place. The saved Colab run now completes
with full training OFF and all 35 research CSVs reproduced exactly. Its first
bundle download failed, so the live comparison used four inline GCN controls;
the replay retry recovered the bundle. The [saved-run receipt](reproduction_checks/shared_colab_in_place_update.json)
records this distinction. The article now links directly to the new
[statistical appendix cell](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql#scrollTo=n23zrykS7BDL).

Update the Medium draft's text and the ten relabeled figures. The five Python
snippets and the two equation cards are unchanged. No result, plotted value,
error bar or method ordering changed; the [figure provenance](reader_figures_ac_20261208/reader_figure_provenance.json)
records the original and reader-facing image hashes.

Upload the 12 images below in body order. The two equations are already represented
as PNG placeholders in the clean body; do not paste the raw LaTeX from the annotated
source. The remaining ten figures use clearer reader-facing labels, including the
animated diffusion example. The original audited assets are preserved. Keep each figure's following caption and each code
block intact. Image paths in the Markdown identify upload assets, not reader-facing
links to the private repository.

| Order | Image | File |
|---:|---|---|
| 1 | On the benchmark, ElasticNet and the MLP have lower mean age errors than the real-graph GCN. | [hc_study_equal_mae_standalone.png](reader_figures_ac_20261208/hc_study_equal_mae_standalone.png) |
| 2 | Each person supplies different values on the same CpG graph; the second panel shows the biological-module alternative. | [ac_graph_concept_ab_codex_20261208.png](reader_figures_ac_20261208/ac_graph_concept_ab_codex_20261208.png) |
| 3 | Residual GCN node update | [equation_01_node_update.png](medium_cards_ac_20261208/equation_01_node_update.png) |
| 4 | CpG readout and inverse age transform | [equation_02_readout_age.png](medium_cards_ac_20261208/equation_02_readout_age.png) |
| 5 | Rewiring preserves node degrees, random graphs preserve expected density, and empty graphs remove inter-CpG connections. | [ac_graph_concept_controls_codex_20261208.png](reader_figures_ac_20261208/ac_graph_concept_controls_codex_20261208.png) |
| 6 | Fitting, validation, development scoring and benchmark evaluation have separate roles. | [ac_overnight_methods_20261208.png](reader_figures_ac_20261208/ac_overnight_methods_20261208.png) |
| 7 | The tuned MLP has lower mean development error than the real GCN, with every graph control retained. | [track3_standalone_cohort.png](reader_figures_ac_20261208/track3_standalone_cohort.png) |
| 8 | Real biological modules show no consistent advantage across the four reference-feature and penalty settings. | [track2_cohort.png](reader_figures_ac_20261208/track2_cohort.png) |
| 9 | Signed correlations provide information for missing CpGs while observed values remain fixed. | [ac_graph_diffusion_teaching_codex_20261208.gif](reader_figures_ac_20261208/ac_graph_diffusion_teaching_codex_20261208.gif) |
| 10 | Real graph methods improve on their controls under the primary mask, while dense alternatives have lower age errors. | [track1_cohort.png](reader_figures_ac_20261208/track1_cohort.png) |
| 11 | The fixed ElasticNet–MLP blend has a small mean benchmark-error gap to ElasticNet. | [hc_study_equal_mae_fixed_blends.png](reader_figures_ac_20261208/hc_study_equal_mae_fixed_blends.png) |
| 12 | On the two native-27K studies, the real graph imputers improve on controls while nongraph alternatives have lower mean error. | [native_study_equal_mae_mlp_S.png](reader_figures_ac_20261208/native_study_equal_mae_mlp_S.png) |

The article retains the published-model decision rule, P2/P7 inconclusive wording,
neutral P3–P6 comparisons and all existing numerical results. Its two added
quantitative summaries use the audited Track 4 subgroup tables and the historical
P9 gene-set analysis already present in the shared reproduction package. The
final-fit enrichment export is excluded because it is not in that package.

The [body manifest](medium_body_manifest_ac_20261208.json) records exact source,
body and image hashes. Regenerate this clean copy after changing the annotated
article or equation cards:

```bash
python3 reports/final/prepare_medium_copy_ac_20261208.py
```

This package prepares the article for editing and review. No Medium publication
or course submission has been performed.
