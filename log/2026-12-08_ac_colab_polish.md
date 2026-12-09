# 2026-12-08 ac: notebook diagnostics and final article presentation

- Author: Anna Chukaeva (ac), with Codex.
- Branch: `ac/final-gpu-push`; draft PR #1.
- Baseline commit: `f8a55031c9469458ddf5de7d43e7cb258fa6c2c8`.
- Clock observed with `date`: Tue Dec 8 20:06:35 PST 2026.

## Notebook

The optional full-training launcher now streams child stdout/stderr, displays
bounded selected-unit failure logs and saves diagnostics outside the owned
training directory. Setup failures record the failed phase and available
subprocess output. The frozen helper and research settings are unchanged.
The default checkbox remains OFF. Full training is explicitly unverified
end-to-end on Colab: the previous saved attempt ended with a generic exit 2,
and the user reports no ownership/data markers or unit logs in their runtime.
A reset runtime and a failure before setup cannot be distinguished from that
evidence; no specific root cause is claimed.

The original live example's study split, preprocessing, classes, initialization,
optimizer, budget and scoring remain unchanged. Validation-only CPU diagnostics
found no implementation fault; extending training did not change the chosen real
GNN or MLP, and ElasticNet initialization worsened validation for all three
models. Neither proposal was adopted based on observed test scores. The notebook
now explains its poor study transfer and directs readers to the full research
results, keeping the original small comparison and simple references visible.
The long download/verification cell is collapsed in Colab. All five article code
snippets remain exact notebook snippets.

Fresh local CPU verification passed: real public/Drive downloads, all 16 code
cells, three frozen-class fits, two references, 35 byte-identical research CSVs,
six inline tables, two research figures and full training OFF in 96.00 seconds.
A simulated unavailable bundle passed its expected fallback behavior in 14.70
seconds, explicitly reporting incomplete reproduction with zero checked CSVs.
These executions took place on anna-vm, not Google Colab. Eight synthetic tests
extracted from the delivered notebook verify failure diagnostics and setup
reporting, with two subtests. No full research training or new GPU run occurred.

## Article

The article is 2,715 prose words. Its first result starts with the graph-control
experiment and outcome. Captions use a consistent level of detail, with all 31
exact mean/SD pairs retained in the statistical appendix. The notebook embeds
that appendix in the existing `research-appendix` cell. Ten reader-facing figure
derivatives replace internal labels while preserving every plotted value,
geometry, uncertainty bar and method order. Both equation cards are unchanged.
Original assets and scientific source pins remain intact.

## Delivery scope

Private release asset 853630029 contains the tested notebook: 104,162 bytes,
SHA-256 `42ee7431d902323e679eb65950c4488a2ce570d9171616075108b2db9e3a62ac`.
The previous source is retained as `ac_final_reproduction_20261208_before_diagnostics.ipynb`.
The shared Drive notebook has not been modified by Codex. Existing Google
authorization here cannot write it; Carbon was sent the tested source and an
explicit request to update only that file if their existing authenticated tools
allow it. No successful live update or current Colab run is claimed.
No Medium publication, course submission, main merge or sharing change occurred.

## Repository checks

The required CPU subset first reported 600 passed, one skipped, 42 deselected,
one failed synthetic golden-fixture comparison and eight passed subtests.
That invocation omitted the existing CI setting `MKL_CBWR=COMPATIBLE`.
Rerunning the failed fixture under that setting together with the eight new
notebook diagnostic tests passed all nine tests and two subtests in 39.95 seconds.
No model code, fixture or comparison tolerance was changed. The exact two
commands and outcomes are retained in `repository_cpu_checks.json`; a second
full-suite run is not claimed.

The final presentation audit verifies 43 scientific source pins, all 31 exact
mean/SD pairs, five unchanged snippets, both fresh CPU scenarios and all figure
derivatives. The reader-figure generator also passes an isolated-copy render
with access to the original workspace blocked and all 12 image hashes identical.
Its two previously workspace-only inputs are delivered as exact frozen copies;
original untracked Carbon files remain untouched.

A read-only fetch/ancestry check found zero main commits missing from this
branch. No merge or branch-history change was needed.

## User-applied shared notebook verified

Clock observed with `date`: Tue Dec 8 20:20:54 PST 2026. The user pasted
the replacements into the existing Colab rather than uploading the canonical
notebook. Read-only anonymous snapshots captured its progression and the final
saved success (SHA-256 `ce5dda6276fc1ff27a4377d569736832143d5b58b3cf6982efab78d1958ab8fd`).
All 16 code cells completed with execution counts 19–34, zero saved errors,
35 CSVs reproduced exactly, six research tables, two research figures and
full training OFF in 148.7 seconds.

The first bundle download failed, so the live run used four inline GCN controls
and two references, not three frozen-class fits. The subsequent replay retry
recovered the bundle. This is recorded explicitly in the new saved-run receipt;
full training remains unverified. The 29-cell user variant is not byte-identical
to the 28-cell canonical source, but its scientific definitions and combined
diagnostic launcher match after excluding formatting and docstrings.

The user added the 31-statistic appendix as a new cell, `n23zrykS7BDL`. Both
article appendix links now target that cell. Only those two URLs changed in the
article/body. Scientific text, code, 12 images, all source pins and canonical
notebook bytes are unchanged. The source ledger and delivery guides distinguish
the verified shared variant from the locally verified canonical source.
No additional training, downloads of research inputs or repeated test suite was
needed for this read-only verification and link edit. GitHub's two configured
CI runs for cfc0617 both completed successfully.
