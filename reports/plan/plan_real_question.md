<!-- Written by a 9-agent workflow on 2026-10-14 (run wf_f667e56f-130): 4 surveys (our pipeline, GraphAge/graphage-seq port, RelAge-GNN code, data inventory), each re-checked by a skeptic; the skeptics' corrections are applied. Full survey and verdict JSON: reports/plan/readiness_surveys_2026-10-14.json. Not yet reviewed by Leonardo. -->

# Plan: answering the real question (2026-10-14)

> **Status 2026-10-24:** P0-P6 done; P7 done except matched tuning and edge-type ablations; the
> RGCN with its controls and the GCN graph-construction sweep (threshold and degree cap, three
> graphs) are done (`docs/PROJECT.md` section 7). The dates and status lines below are history.
> Section 5: items 2-5 are fixed by the protocol; item 6 was decided with D12 on 2026-10-23 and
> item 7 is open (`docs/PROJECT.md` section 9).

## 1. Short answer

Yes, we can proceed now. Every input is already on disk, including the RelAge-GNN code (Data/external/code/RelAge-GNN/manifest.json). The Data folder uses 55.7 of its 100 GB. The missing items are files we build on CPU or optional extras, so none of them blocks the question. What limits us is code and GPU time. The code we still need is LSO hooks for the published code and fixes for PNA. On GPU time, one published-model fit costs 4-12 GPU-h, so the full LSO × control × seed grid (500+ GPU-h) is out of reach. We run a smaller design that we fix in advance. So far no neural model beats ElasticNet under LSO: ElasticNet 3.419, MLP 4.228, GCN 4.889 (results/gnn_pilot/metrics_summary.csv).

## 2. Data

| Item | Status | Size | Source / license | Needed for |
|---|---|---|---|---|
| ComputAgeBench raw (46 train, 65 benchmark studies) + common-CpG matrices | present | 38.6 + 13.0 GB | HF computage_bench @3cf5268; CC BY-SA 4.0 | All ComputAgeBench runs, AA1/AA2 |
| Kaggle all-organs4 (37 studies, 3,707 samples) | present | 1.3 GB | Kaggle salehsakibahmed/all-organs4; MIT as listed on Kaggle | R1 |
| 27K manifest GPL8490 + AltumAge 20,318 CpGs | present | 22 MB | Kaggle cpgsite-info; AltumAge (MIT) | Node features, graph rules, sequence features |
| RelAge-GNN code + deg.pt | present | 1 MB | anonymous.4open.science/r/RelAge-GNN-F1E3; no commit ID; retrieved 2026-10-15 06:16 UTC; sha256 in manifest.json; no license | R1 RelAge |
| STRING v12, hg38 CpG-gene map, GenAge, CellAge | present | ~130 MB | CC BY 4.0; Zhou lab; senescence.info | Prior graphs, enrichment tests |
| Kaggle platform table; edge counts per fold | build on CPU | small | NCBI/BioStudies; blocked make_graph | Reporting; GPU scheduling |
| RelAge checkpoint; ComputAgeBench × 20,318 CpG matrix | optional | 42.5 MB; 1.45 GB | RelAge repo; raw parquet | Re-scoring; full R2 port (cut) |

## 3. Experiments (priority order)

GPU-h assume an unshared GPU; sharing makes runs 1.9-2.2x slower.

Status 2026-10-15 04:50 PDT: GraphAge r2 finished; P0 is done (reports/plan/protocol_p1.md). P1 started at 02:43, was stopped at 04:38 (low memory) and resumed at 04:48 with `--resume`. P3 smoke runs, then P2 next to the P3 queue, start when P1 ends (about 4-5 days earlier than the dates below). P6 runs on CPU now (`src/baselines_graphage_lso.py`). The P4 and P5 runners are written and reviewed (`third_party/run_relage.py`, `third_party/run_graphage_seq_lso.py`). Queued (10:10): P3 (15 runs) -> P4 (10) -> P5 (init reference, smoke, 10 runs), one at a time; P2 then P7 (GAT/GIN/GraphSAGE) next to them. P3's first run stalled because of an RNG bug in our runner (fixed; LOG.md session 10).

P1 result (06:40; LOG.md session 10): the pre-registered test gives **no useful graph effect** for the GCN (mean d vs rewired / ER / empty +0.04 / +0.11 / -0.03 years, all 90% CIs inside +-0.3); ElasticNet stays best (cohort-mean MAE 3.945 vs GCN 4.942).

| # | Experiment | Answers | Code work | GPU-h (basis) | Dates |
|---|---|---|---|---|---|
| P0 | Fix the protocol in advance: raw input, validation-only selection, seed counts. Study-level paired test over 44 cohorts, with and without GSE147740 | Avoids choosing after seeing results; correct statistical unit | analyze_controls.py | 0 | Oct 15-17 |
| P1 | GCN with real, rewired, ER and empty graphs, same initial weights, 10 seeds. ElasticNet, Graph-EN, LightGBM and MLP on the same folds | Clean graph-control test | Seeds beyond 3 | ~3.5 (0.84 s/epoch) | Oct 15-16 |
| P2 | PNA × 4 graphs × 3 seeds, after a VRAM smoke test | Missing architecture | Fix NaN output on the empty graph; smaller evaluation batch | 3-11 (1-3x GAT) | Oct 16-19 |
| P3 | R1 GraphAge on Kaggle LSO: real, rewired, no edges; 5 folds, 1 seed | Does it beat ElasticNet on the same folds (seed-0 folds: 6.246; the 5.815 in results/graphage_split/metrics_cv_summary.csv is the mean over three fold seeds) and the P6 baselines? Does the graph matter? | Split and grouped-KFold hooks, validation-only stop, degree fix for no edges, seed hook | ~48 (4.5 h/run, 187-207 s/epoch) | Oct 20-23 |
| P4 | R1 RelAge: full model vs no edges | Same question | third_party/run_relage.py with a blocked builder for the 3 graphs | ~31 (cap of 100 epochs at ~200 s/epoch; timing run first) | Oct 24-26 |
| P5 | R1 graphage-seq: real vs no edges | Same question | Hooks in run_graphage_seq.py | 33-43 (329-381 s/epoch) | Oct 27-Nov 1 |
| P6 | R1 baselines (ElasticNet, LightGBM, AltumAge-style MLP; Graph-EN later) on the same folds and inner-train rows | Fair comparison for P3-P5 | baselines_graphage_lso.py (new) | ~2 h on CPU | Oct 15 (running) |
| P7 | GAT, GIN, SAGE and RGCN: 3 seeds with ER and empty controls; matched tuning; edge-type ablations; degree-cap sweep | Does the result hold across models? | New graph kinds | 20-30 (folds.csv; tuning cost unknown) | Nov 2-8 |
| P8 | R2-lite: GraphAge-style and RelAge-style heads in our pipeline, on the top 2,000 of the 13,152 AltumAge CpGs in our common set | Answers "your GNN is not theirs" | edge_attr support, MLP readout | 2-8 | Nov 3-9 |
| P9 | AA1/AA2 for the new GNNs; integrated gradients and GNNExplainer for each GNN and its controls; subset tables | Explainability, subsets | GNNExplainer; PNA in explain.py | <3 | Nov 19-Dec 1 |
| P10 | Optional: second R1 seed, R1 ER control, rewired graphs for RelAge and graphage-seq, RelAge G1-only | Robustness | ER sampler for 20k nodes | 25-70 | Nov 11-30 |

P1-P9 total about 145-185 GPU-h, or 300-400 h of wall time if the GPU is shared. That fits the calendar. The R1 jobs need 9.5 GB RAM each, so they run one at a time from Oct 20 to Nov 1. Our own jobs (2.3 GB) fill the gaps. The milestone can show P1-P6 and part of P7. Dec 4-10 is for writing only.

The full R2 port with 20,318 nodes is cut: it costs 135-190 GPU-h per seed. If we fall behind, cut in this order: P10, the degree-cap sweep, P5, then the heterogeneous and gene-level graphs.

## 4. Risks and open questions

- **Noise.** Two identical GCN runs in the same job differ by an SD of 0.32 years (LOG.md 601-620). Detecting a 0.3-year effect needs about 10 seeds. With one seed, R1 can only show large gaps.
- **A few studies dominate the error.** On ComputAgeBench it is GSE147740. On Kaggle, four batch-shifted studies carry 29% of ElasticNet's LSO error (predictions_cv.csv.gz).
- **PNA memory.** Evaluation at batch 512 may need 11-14 GB of VRAM (an estimate, not measured).
- **Control edge attributes.** If r is recomputed on random pairs it is near 0, so the model can tell fake edges from real ones. We should fix in advance that controls use permuted attributes.
- **Kaggle data quality.** A third party imputed the data. It may include about 670 disease cases (GSE41037, GSE19711), and it shares 618 samples with ComputAgeBench. That is fine inside R1 but rules it out as an external test.
- **RelAge ambiguities.** The released checkpoint does not match the released model class, and the paper and the code define G2 differently. We follow the code's definitions.
- **RelAge learning rate.** RelAge trains at a constant learning rate, so stopping at 100 epochs may cut its training short.
- **Tuning mismatch.** ElasticNet is tuned in every fold, while most GNNs run at default settings.

## 5. Decisions for Leonardo

1. **GraphAge r2.** Default: let it finish (about 03:00). Its learning rate is already 8e-9.
2. **Primary input.** Default: raw values. Quantile normalization was chosen after seeing LSO test folds (LOG.md 666-671), so it stays secondary.
3. **Seeds, fixed in advance.** Default: 10 for GCN, 3 for the other GNNs, 1 for R1.
4. **R1 epoch selection.** Default: the validation-chosen epoch, patience 20, cap 100, the same for all arms.
5. **Kaggle folds.** Default: reuse group_folds seed 0 (the folds ElasticNet used) and report results per study.
6. **Colab and unlicensed code.** Default: the Colab downloads the original GraphAge and RelAge code from their public URLs and applies our patches. We redistribute no code or weights.
7. **Emailing the authors about RelAge's file order.** Default: not needed for the question.