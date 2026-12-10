# PyG contribution ideas and provenance

Recorded on 2026-12-09. Idea identifiers below are independent of document headings and of the age-prediction experiment register.

This note distinguishes two documented project proposals from one later bugfix candidate. It is not evidence that a PR has been opened, accepted or merged. Historical observations must be rechecked against current PyG before implementation.

| ID | Idea | Recorded status |
|---|---|---|
| PYG-01 | Fitted feature-correlation graph transform | Primary proposal in the project plan and proposal |
| PYG-02 | Degree-preserving edge-rewiring transform | Optional second contribution in the project plan |
| PYG-CAND-03 | RGCN edge-mask explanation compatibility | Candidate motivated by a recorded P9 issue; not an approved PR plan |

## PYG-01 — Fitted feature-correlation graph transform

Build a reusable graph constructor for a samples-by-features matrix: samples are observations, features become graph nodes. Fit correlations using training observations only, then reuse the fitted topology for subsequent samples through a fit/transform-style interface.

The historically proposed scope includes Pearson or Spearman correlations; threshold or top-k selection; optional absolute-correlation selection while retaining the relevant signed weights; edge_index and edge_weight outputs; and per-sample PyG Data objects that initially share one fitted topology. Explicitly document the distinction between partner selection before symmetrization and final undirected degree. Sharing topology at construction does not by itself guarantee that standard PyG batching avoids edge replication.

Important checks include held-data perturbation leaving the fitted graph unchanged, reuse without refitting, constant features and missing-value policy, edge/weight alignment, dtype/device behavior, isolated nodes, symmetry and batching compatibility. The existing project CorrelationGraph is a starting point, not the complete proposed API: a future transform interface or Spearman support must not be described as already implemented.

Sources: [Project plan, section5](../../docs/PROJECT.md#5-pyg-pull-request-extra-credit), [proposal wording](../proposal/gdoc_build/proposal_text.md), and [existing graph builder](../../src/graphs.py).

## PYG-02 — Degree-preserving edge-rewiring transform

Package double-edge swaps as a reusable PyG transform or utility for structural controls. On a simple undirected graph, preserve the node set, every node's unweighted degree and the exact undirected edge count while randomizing connections. Support reproducible randomness, prevent duplicate edges/self loops and handle cases where the requested swaps cannot be achieved with a finite attempt budget.

The existing project helper rewire_degree_preserving is a starting point. A contribution needs a clearly defined directed/multigraph policy and explicit edge-attribute handling; preserving graph degree does not automatically preserve per-relation degree or give old attributes a valid new interpretation. These API questions require design work rather than assumptions. Tests should cover exact degrees, counts, isolated nodes, reproducibility and degenerate graphs.

Sources: the optional second contribution in [Project plan, section5](../../docs/PROJECT.md#5-pyg-pull-request-extra-credit) and [the existing helper](../../src/graphs.py).

## PYG-CAND-03 — RGCN explanation-mask compatibility

The P9 session record says that RGCN propagates relation by relation and the PyG explanation-mask hook failed a size check in that project version. This suggests investigating whether an edge mask needs alignment to the relation-specific subset used by each propagation call.

This is a recorded problem and possible bugfix direction, not proof of a defect in the latest PyG or an already agreed contribution. First produce a minimal synthetic reproduction against the current release and master, inspect existing issues/PRs and establish the intended Explainer support contract. Any patch should verify mask length/order, relation subsets, empty relations, finite gradients and unchanged ordinary inference. Do not infer a concrete patch or upstream acceptance from the historical failure alone.

Source: [P9 session record](../../log/2026-11-29_zr_p9_start.md).

## Submission scope

Keep the two transforms separable so maintainers can review a small, focused contribution. Confirm that the functionality is still missing or needs improvement before starting. The project's recorded process calls for scope agreement with a TA, following the PyG contribution guide, tests/docs, and team approval before public submission. This commit records ideas only and does not initiate a public PR.
