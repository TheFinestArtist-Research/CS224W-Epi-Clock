# Article reading level and editorial choices

The intended reader knows basic machine learning and Python/PyTorch but does not
need prior biology or graph-ML knowledge. This follows the audience specified in
`docs/PROJECT.md`. The revision explains the problem and terminology first, then
uses the course's equations, vocabulary and PyG code.

We read the complete accessible text, code and captions of four original CS224W
posts. Images were not visually audited for this editorial comparison. This is a
small, deliberately varied sample, not a survey of the publication.

| Example | Useful writing choice |
|---|---|
| [Protein networks and Alzheimer's diagnosis](https://medium.com/stanford-cs224w/using-gnns-and-protein-expression-networks-to-predict-alzheimers-disease-diagnosis-72c229efeb49) | Explains the measurements and what one patient's graph represents before describing the architecture. |
| [Drug–drug interactions](https://medium.com/stanford-cs224w/predicting-drug-drug-interactions-using-graph-neural-networks-6a093cc59a33) | Introduces nodes, edges and embeddings in context; gives intuition before equations and an example for its metric. |
| [Book recommendations with PyG](https://medium.com/stanford-cs224w/using-pyg-to-get-book-recommendations-a7a65ddb0e12) | Starts with a familiar problem, maps it to graph objects, then builds the implementation. |
| [Graph neural networks and explainability](https://medium.com/stanford-cs224w/gnn-explainability-11e4edba7341) | Retains substantial mathematics and code while explaining message passing before its formal notation. |

Our editorial inference is to make the entrance easier without removing the
technical substance. The revised article defines methylation, CpGs, the three
model families and the error metric; explains study-level evaluation in everyday
terms; and gives message-passing intuition before equations. NHGRI's
[methylation](https://www.genome.gov/genetics-glossary/Methylation) and
[epigenetics](https://www.genome.gov/genetics-glossary/Epigenetics) glossaries support
the added biological definitions. The example posts inform presentation only,
not our scientific conclusions. No wording, code or figures were copied from them.

Result paragraphs lead with rounded comparisons. Exact means, SDs, evaluation
scales and run counts remain in nearby figure captions or labeled detail
paragraphs. Results absent from a figure are explicitly identified as separate;
the rotation results are not attributed to the tuning figure. All existing
mean/SD pairs, code snippets, equations, outputs and image bytes are preserved.

The rewrite does not say that all DNA tags change steadily, that all graphs fail
at age prediction, or that a small observed difference establishes equivalence.
The default GCN's uncertainty intervals and predeclared scope remain explicit.
Broader architecture/graph tests remain inconclusive, comparisons with published
models remain neutral, and missing-value comparisons still measure downstream
age error rather than reconstruction accuracy.

The exact revision and preservation checks are recorded in
[the revision receipt](reproduction_checks/plain_language_revision.json).
The [clean article](reader_article_medium_body_ac_20261208.md) is the Medium body;
the [publishing guide](MEDIUM_PUBLISHING_GUIDE_ac_20261208.md) identifies its assets.
