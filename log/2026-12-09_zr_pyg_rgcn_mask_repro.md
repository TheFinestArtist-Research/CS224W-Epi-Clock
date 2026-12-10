# 2026-12-09 zr: PYG-CAND-03 reproduction (RGCN edge-mask explanation)

- Author: Zhiyun Ren (zr)
- Agent: Claude Code, Claude Opus 5.5
- Branch: zr
- Commits: none yet
- Time: start not recorded; end 17:52 PST (from `date`)

## What changed

- Forked `pyg-team/pytorch_geometric` to the GitHub account `abcnet` (public fork) and cloned it
  outside this repo, to `Project/PyG PR/pytorch_geometric` (`origin` = fork, `upstream` =
  pyg-team). Checked commit: upstream `master` `d1f2f864` (2026-11-05).
- Two synthetic reproduction scripts in `Project/PyG PR/repro/` (outside this repo, no project
  data): `repro_rgcn_mask.py` and `repro_order.py`.
- Nothing in this repo changed except this log. No PR, issue or branch was opened upstream.

## Environment

- `C:\Users\zyren\venvs\cs224w-cuda` (Python 3.11.9, torch 2.14.1+cu130), with
  `PYTHONPATH` set to the clone, so `torch_geometric` 2.9.0 was imported from the clone (checked
  by printing `torch_geometric.__file__`). Nothing was installed. pyg-lib is not installed
  (`WITH_SEGMM` False), so the `segment_matmul` path of `RGCNConv` was not run.
- The default Python 3.15 with its pip PyG 2.8.1 fails at import of any conv in explain mode
  (`_eval_type() missing ... 'type_params'` in `inspector.py`); not used.

## Findings (PyG master d1f2f864, CPU)

1. **RGCNConv fails with edge masks (reproduced).** With `set_masks` on an `RGCNConv` and with
   `Explainer` + `GNNExplainer(edge_mask_type="object")` on a 2-layer RGCN, the forward pass
   raises `AssertionError` at `message_passing.py:768` (`explain_message`). Same for
   `num_bases=2`, `num_blocks=2` and featureless (index) input. Cause: the relation loop calls
   `propagate` on the subset `masked_edge_index(edge_index, edge_type == i)`, while the mask has
   one entry per edge of the full graph. The size mismatch sends `explain_message` into its
   self-loop branch, which then fails its size assert. An empty relation fails the same way.
   Controls that pass: `GCNConv` (mask 1 = unmasked output, mask 0 = output with no edges), and
   `RGCNConv` with one relation (the subset is the whole edge list).
   - Not tested: the `segment_matmul` path sorts edges by type (`edge_index[:, perm]`) when
     `is_sorted=False`. There the message count equals the mask length, so no error is
     expected, but the mask would be applied in the permuted order. This needs pyg-lib to check.
2. **FastRGCNConv explanation depends on construction order (new, not reported upstream as far
   as the search found).** In a fresh process, `FastRGCNConv` with masks works (mask 1 and 0 both
   match their references). If an `RGCNConv` was built first, explaining `FastRGCNConv` raises
   `TypeError: propagate() got an unexpected keyword argument 'edge_type'`. Cause in
   `MessagePassing._set_jittable_templates`: building `RGCNConv` replaces the class attribute
   `RGCNConv.propagate` with its jinja version; building `FastRGCNConv` afterwards stores the
   inherited attribute as `FastRGCNConv._orig_propagate`, so explain mode (which switches to
   `_orig_propagate`) runs RGCN's generated propagate, whose signature has `edge_type_ptr`, not
   `edge_type`. The same path is used for `decomposed_layers > 1`. Built-in classes that subclass
   another conv: `FastRGCNConv(RGCNConv)` and `FusedGATConv(GATConv)`; user subclasses of any
   conv can be affected too.

## Upstream search (GitHub, 2026-12-09)

- No issue or PR about RGCNConv with edge masks. Closest: #5658 and #7303 (FiLMConv
  explainability fails; FiLMConv also loops over relations). In #5658 a maintainer agreed that
  the per-relation `propagate` loop is the cause and suggested removing the loop (for example
  with `HeteroLinear`). Both are open.
- Open PR #10838 edits the `RGCNConv` relation loop (output dtype); a fix in the same lines
  would need to be rebased on it if it merges first.
- No report found for finding 2 (searched `_orig_propagate`, `_jinja_propagate`, "FastRGCNConv
  explain", "explain subclass propagate"). #9772 and #10137 are about `propagate_type` comments,
  and #8994 is about parallel template writes; both are different causes.

## Open questions

- Which to propose upstream: finding 2 is small and self-contained (store
  `_orig_propagate` from `MessagePassing.propagate` or the class's own `__dict__`, not the
  inherited attribute). Finding 1 needs an API decision (slice the mask per relation inside
  `RGCNConv`, or remove the loop as suggested in #5658). Scope still to agree with a TA, and
  Leonardo's OK is needed before anything is posted upstream (`docs/PROJECT.md` section 5).

## Protocol notes

- No project data, results or test metrics were opened. Only synthetic tensors.
