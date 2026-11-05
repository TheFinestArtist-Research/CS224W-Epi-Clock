# Third-party code: GraphAge, graphage-seq and RelAge-GNN

This folder holds our small scripts that run the original code of two GNN
epigenetic-clock papers on this machine. The authors' notebooks and scripts are
**not copied into this repo**. Their repos are cloned to `../Data/external/code/`
(outside git), and the patched working copies we run are written next to the
clones. One exception: `local_patches.make_graph_blocked` is a short adaptation
of the authors' `make_graph` edge rule (same rule, evaluated in row blocks), used
with the authors' permission. `relage_patches.make_relage_graphs_blocked` does the
same for RelAge-GNN's three graphs (used per Leonardo's 2026-10-14 decision; see below).
The test fixtures listed next also hold short excerpts of the authors' notebook cells.

**Test fixtures that excerpt the authors' notebooks.** Some string fixtures in our tests are
abridged excerpts of the authors' notebook cells. The tests use them to check that our hooks find
and patch the right statements:
- `tests/test_relage_lso.py`: `CELL77_LIKE`, `CELL189_RELAGE_LIKE` and `TOY_CELL77` (with the
  shorter `TOY_CELL103` and `TOY_CELL123`, which keep the authors' function signatures).
  `CELL189_RELAGE_LIKE` is the longest: the privacy review of 2026-10-23 counted 25 of its 36
  lines as verbatim from RelAge-GNN cell 189.
- `tests/test_graphage_lso.py`: `CELL73_LIKE` and `CELL189_LIKE` (GraphAge cells 73 and 189).

The RelAge-GNN and GraphAge code has no license, so these fixtures are team-internal, like the
authors' code. They never go into a public copy of this repo, the blog or the Colab. Before any
public copy, remove them or shrink them to the statements the hooks match, with renamed variables.

## Provenance and permission

| | GraphAge | graphage-seq (Li et al.) |
|---|---|---|
| Paper | Ahmed et al., PNAS Nexus 2025 | Li et al. 2026, arXiv 2605.10541 |
| Repo | https://github.com/bojack-horseman91/GraphAge | https://github.com/yaoli2022/graphage-seq |
| Commit cloned (HEAD, 2026-10-10) | `0dd3f373ead947e771ad7e66d4a68838c73d57f5` | `f65fb8c3943cf5743ceb5cc0ac233fe41047e83f` |
| Main code | `graphage-final-version-for-result-and-explanation.ipynb` | `graphagewithseq_no_cnn.py` |
| Result files used | notebook outputs (cells 86, 163, 166, 168, 182); `graph-age-exaplanation-analysis.ipynb` cells 28 and 30 | commit `7dd72fe3e22e67ec317b1de81d1651f08ad99223` (`checkpoint_seq_no_CNN/*`, `baselines/*_predictions.csv`, `inference_original_graphage.py`) |
| License file | none | none in the repo we ran. Since 2026-10-12 the authors' cleaned-up copy https://github.com/anonymous-26-coder/seq-graph-aging has an MIT license (commit `f3b3f1c79bd5d4b9a3056cb1d014ddc64d7a907b`; cloned to `../Data/external/code/seq-graph-aging`) |
| Permission | Both authors agreed by email to Leonardo on 2026-10-10 (per Leonardo) that we may use, run and test their code. | same |
| Trained weights | Kaggle `sakibahmedthesis/checkpoint` (license unknown) | the authors' fold-2 checkpoint, shared by Yao Li by email on 2026-10-12: `../Data/external/graphage_seq_authors_checkpoint/` (see its `manifest.json`); not covered by the MIT repo, so ask before redistributing |

GraphAge has no license, so we keep its code out of our repo and our reports
(except the short `make_graph` adaptation above, used with permission) and only
describe and cite it. For graphage-seq the MIT copy can be reused with its
copyright and license notice; the code we ran and the authors' released results
(commit 7dd72fe) are still in the unlicensed repo, so we keep reading those from
the clone.

**RelAge-GNN** (Qing et al., arXiv 2605.07175v1; not run yet). The paper's only code link is
https://anonymous.4open.science/r/RelAge-GNN-F1E3/. That site does not expose the underlying
GitHub repo or a commit, and no other copy was found (GitHub and web search, 2026-10-14). The
repo was not cloned: on 2026-10-15 06:16 UTC its 7 files that are not stored in Git LFS were
downloaded one by one through the site's file API to `../Data/external/code/RelAge-GNN/`, with
a `manifest.json` (URL, size and sha256 of each file): the notebook
`relagegnn-final-version-for-result-and-explanation.ipynb`, `README.md`, `conda.yaml` and
`environment.yaml` (identical), `.gitattributes`, `kaggle/input/Graph Age/4th lteration/README.txt`
and `deg/deg.pt` (652 kB; not code but a `torch.save` file with the three PNA degree histograms,
so scan it like the GraphAge `.pth` files before loading). Nothing was executed. The file API
also serves the Git LFS files (data and the 42.5 MB checkpoint
`kaggle/input/checkpoint/best_model_fold_2_thre_0.7.pth`), so they can be fetched when needed;
they were not saved. No license file. Per Leonardo (2026-10-14) we proceed as if the
authors allowed us to use, run, modify and port the code, without waiting for a reply. That is
not a license: before anything public, list what would be redistributed and ask Leonardo.
The working copy we run is `../Data/external/code/RelAge-GNN_local/relage_local.py`
(`make_local_copies.py --only relage`; see "RelAge-GNN under leave-study-out" below). There is
no commit to pin, so the notebook's sha256 (`561535e5...98ef5`) is pinned in
`make_local_copies.py` and checked against `manifest.json` before the copy is written.
`deg/deg.pt` is still not loaded by anything.

Kaggle inputs of the GraphAge notebook (public datasets, no login), in
`../Data/external/`, each with a `manifest.json` (url, Kaggle dataset/version id,
size, sha256 of the zip, and sha256 of every extracted file, date):

| Notebook input `/kaggle/input/...` | Kaggle dataset | Kaggle ids (dataset/version) | Local folder |
|---|---|---|---|
| `all-organs4` | salehsakibahmed/all-organs4 | 4928220 (1 version) | `kaggle_all_organs4/` (downloaded earlier) |
| `checkpoint` | sakibahmedthesis/checkpoint | 5202985 / 8828066 | `graphage_kaggle/checkpoint/` (zip removed) |
| `cpgsite-info` | salehsakibahmed/cpgsite-info | 4700988 / 7986168 | `graphage_kaggle/cpgsite-info/` (zip removed) |
| `graph-age` | sakibahmed91/graph-age | 4426545 / 7603571 | `graphage_kaggle/graph-age/` (zip removed) |
| `graph-age-images` | sakibahmed91/graph-age-images | 5330362 / 8855084 | `graphage_kaggle/graph-age-images/` |

All dataset/version ids match the notebook's own `metadata.kaggle.dataSources`.
A zip is removed only after its sha256 matches the manifest and every member
equals its extracted file (`fetch_graphage_kaggle.py`). Every `.pkl` and `.pth`
file (127 files, including the 94 study files in `kaggle_all_organs4/all_organs`)
was scanned with `scan_graphage_pickles.py` before loading. The scan uses an
exact allowlist of globals: the 13 pandas/numpy data classes and `builtins.slice`
seen in these files, a few closely related data classes (numpy 2 names, older
pandas index classes, protocol-2 spellings), `builtins.set/frozenset/complex`,
and, inside `.pth` zips only, `collections.OrderedDict` and the torch storage /
tensor rebuild helpers. Anything else fails. Both checkpoints load with
`torch.load(..., weights_only=True)`. Not available: `unhelathy-dataset`
(case-study samples) and `check-point-for-cv`; they are not among the authors'
public Kaggle datasets.

## Files

| File | What it does |
|---|---|
| `graphage_seq_history_metrics.py` | Reads Li et al.'s released predictions and per-epoch log from commit 7dd72fe (`git show`), recomputes the metrics, and finds the epoch picked by each selection rule. |
| `fetch_graphage_kaggle.py` | Downloads the Kaggle inputs above, writes the manifests (with per-file sha256), checks and removes duplicate zips. |
| `scan_graphage_pickles.py` | Lists the globals each downloaded pickle would import, without unpickling; fails on anything off the exact allowlist. |
| `recover_file_orders.py` | Recovers the study-file order each original run used (see "File order" below). |
| `search_graphage_order.py` | Tries to recover GraphAge's Kaggle file order from the training-graph fingerprint (see "Order search"). |
| `make_local_copies.py` | Writes the working copies and their `CHANGES.json` from the pinned clones (`--only graphage/seq/relage/all`; default: GraphAge and graphage-seq, as before). |
| `local_patches.py` | Runtime helpers: row-blocked `make_graph`, `gc.collect` after graph builds, `os.listdir` order, `plt.show` that saves figures, safe `torch.load`, atomic checkpoint saves, RAM checks, peak RAM, edge digest. |
| `relage_patches.py` | RelAge-only runtime helpers (kept apart so the P3 runs never see `local_patches.py` change): row-blocked three-graph `make_graph`, `plt.show` that saves only the first figures, PNA degree buffers. |
| `run_graphage.py` | Runs the GraphAge working copy cell by cell (`--mode infer`, `train`, `train-timing`, or `lso` for leave-study-out with graph controls). |
| `run_relage.py` | Runs the RelAge-GNN working copy cell by cell under leave-study-out (P4; `--arm real/none/rewired`). Reuses `run_graphage.py` and `local_patches.py` without changing them. |
| `run_graphage_seq.py` | Runs the graphage-seq script as written (`--mode train` or `train-timing`); `--mode infer` gets per-sample predictions of a finished training run's checkpoints with the authors' evaluation function. |
| `run_graphage_seq_lso.py` | Runs the graphage-seq script under leave-study-out (P5; `--arm real/none/rewired`), and `--init-check within` writes the initial-weight reference. Reuses the P3/P4 runners and the patch modules without changing them. |
| `run_cap200.py` | P10: reruns the four P4/P5 runs that reached the 100-epoch cap with cap 200 (`relage_lso` or `graphage_seq_lso`, then the runner's arguments with `--tag _cap200 --max-epochs 200`; protocol section 8, "P10 run rules"). It changes the runner's cap, loop length and possibly-capped threshold in its own process only, so the hashed runners stay as they are. |
| `graphage_seq_retrain_compare.py` | Our graphage-seq training run next to the authors' (per-epoch logs, selection rules, learning-rate schedule, per-sample test predictions, our baselines on the same rows); writes `figures/fig_graphage_seq_retrain.png`. |
| `graphage_seq_runs_paired.py` | Our two graphage-seq reruns compared sample by sample (paired MAE differences, error correlation), and the authors' checkpoint through our code vs their released predictions. |
| `compare_graphage_runs.py` | Puts the GraphAge inference runs (one per file order) side by side: edges, edge overlap, metrics, prediction shifts, edge digests. |
| `../tests/test_graphage_lso.py` | The leave-study-out mode of `run_graphage.py` on toy data: split, study-grouped validation, rewiring, degree histogram, early stopping, resume, final scoring. |
| `../tests/test_third_party_graph.py` | Blocked `make_graph` == authors' function (both codes); `os.listdir` hook; order recovery; pickle allowlist; fast fingerprint == `np.corrcoef`; edge digest; training resume == uninterrupted run; the authors' loops still match the hooks' assumptions. |
| `../tests/test_relage_lso.py` | `run_relage.py` on toy data: blocked three-graph builder == the authors' cell 59; degree stand-in == cell 109; the authors' gated model on real and empty graphs; per-relation rewiring; a toy LSO run; val/test labels by function; resume == uninterrupted run; stop/resume/stop; `main()` on a toy copy; the real copy still matches the hooks. |
| `../tests/test_graphage_seq_lso.py` | `run_graphage_seq_lso.py`: the real (pinned) copy run end to end on toy inputs; the within-study reference and the real/none/rewired runs start from identical weights (and not without the loader draw); degree stand-in == the authors' function; PNA buffers; the authors' loop with scripted metrics (patience, cap, labels, their rule); stall rule and the queue's log checks; resume == uninterrupted run; guards; final scoring. |
| `../tests/test_run_cap200.py` | `run_cap200.py` on toy data: only the four runs take the tag; cap 200 is a protocol run in the mode and a smoke run without it; the authors' loops end at the cap stop after epoch 200; P5 summary at cap 200; P4 end to end on a toy copy; P5's lock. |

Outputs go to `results/third_party/` (small CSV/JSON). Files the authors' code
writes to its working directory (checkpoints, `ytest.npy`, `edge_index.npy`,
figures, logs) go to a run folder outside Drive (`--run-dir`; default
`<session scratchpad>/third_party_runs/<model>_<mode>_<order>/`, set by
`local_patches.DEFAULT_RUNS_ROOT`, override with the environment variable
`CS224W_THIRD_PARTY_RUNS`).

## Changes in the working copies

Working copies (outside git):
`../Data/external/code/GraphAge_local/graphage_local.py` and
`../Data/external/code/graphage-seq_local/graphagewithseq_no_cnn_local.py`.
The full machine-readable list is in `CHANGES.json` next to each copy.
Data selection (`select`), the per-study split (`train_test_split(test_size=0.2,
random_state=42)` per file), `KFold(5, shuffle=True, random_state=42)` fold 2,
the graph rule, the model, the training loop and the evaluation are **not edited**.

GraphAge notebook (cell numbers are 0-based notebook positions):

1. Input paths: every `/kaggle/input/<name>/` becomes the local folder (24 places;
   some are in comments or in branches that do not run).
2. Shell magics commented out (8 lines): `!pwd`, `!ls`, `!pip install rapidfuzz`,
   `!pip install -q torch_geometric`, `!echo ... > test.txt`, `!zip`.
3. Dropped cells:
   * 16, 34: `rapidfuzz` import and one sanity print (package not installed;
     not used by the pipeline).
   * 217-262 (24 cells): the AltumAge comparison, which needs TensorFlow/Keras.
     The pure-pandas and GraphAge-only cells in that section (222, 227, 252, 255,
     261, ...) are kept.
   * 171-179, 202-204 (9 cells): the "unhealthy" case study (input not available).
   * 200, 209: the GNNExplainer resume prompt (`input()`) and its test loader.
     The explanation run itself is not started in this phase.
4. Cell 161: `torch.load(save_path)` -> `torch.load(save_path, map_location=device,
   weights_only=True)` (device and safe loading).

graphage-seq script: four path edits (27K manifest, CpG list, study folder,
`CHECKPOINT_DIR` -> `$GRAPHAGE_SEQ_CHECKPOINT_DIR`, outside Drive). Nothing else.

RelAge-GNN notebook (`RelAge-GNN_local/relage_local.py`; 279 cells, 0-based positions,
markdown included; 122 code cells kept, all at or before cell 190):

1. Input paths (22 places in 19 cells; the expected count per cell is checked): the notebook's
   relative `kaggle/input/...` paths and the absolute `/kaggle/input/...` ones of its image cells
   become our local folders. `kaggle/input/Graph Age/` is `graphage_kaggle/graph-age/` here; the
   released checkpoint path (cell 162, not used) points at `RelAge-GNN/kaggle/input/checkpoint/`,
   which has no checkpoint, so it can never pick up GraphAge's. `deg/deg.pt` is left as is
   (relative to the run folder, where it does not exist).
2. Shell magics commented out (7 lines: `!conda`, `!pwd`, `!ls`, `!pip install`, `!echo`).
3. Dropped cells: 20 and 38 (`rapidfuzz` import and one sanity print); 172-180 except the
   empty 174 and the markdown 177 (the "unhealthy Normalized" case study, input not available);
   every code cell after 190 (78 cells: the explainer, the TensorFlow AltumAge comparison, cell
   220's raw `pickle.load` of untrusted AltumAge weights, xlsx output). The copy is not written if
   a kept cell contains `pickle.load(`, `tensorflow` or `unhealthy Normalized`.
4. Cell 103 (`data_loader_maker`): `num_workers=4` -> `0`, `pin_memory=True` -> `False`,
   `prefetch_factor=2` -> `None`. On Windows each loader would spawn 4 workers per epoch and
   pickle the ~2 GB data list to each; torch rejects `prefetch_factor` without workers; pinning
   would copy the shared edge tensors every step. `shuffle=False`, so the batch order is the same.
   A text edit, not a runtime wrapper, because cell 141 rebinds `DataLoader`.
5. Cells 160 and 162: `torch.load(...)` gets `weights_only=True` (162 also `map_location=device`).
   Both are replaced or unused at run time; this is for safety only.

Runtime hooks added by the runners (no source edits; see `local_patches.py`):

* `make_graph` -> row-blocked version, then `gc.collect()`. The original builds
  five dense 20,318 x 20,318 matrices at once (about 17 GB peak); the blocked
  version uses the same `np.corrcoef` call and the same edge rule on 1,024 rows at
  a time (about 5 GB). The test in `tests/test_third_party_graph.py` runs the
  authors' original function (read from the clones) and checks identical
  `edge_index` and `edge_attr`. `--graph original` runs the authors' function
  instead (needs ~20 GB free).
* `os.listdir(all_organs)` returns a chosen order while the data-loading code runs.
* `plt.show()` saves and closes the figures (stands in for Jupyter's inline backend).
* Every `torch.load` in the process uses `weights_only=True` (graphage-seq's own
  resume code calls `torch.load` without it).
* GraphAge runs as cells in one namespace. `--mode infer` frees cell 163's graph
  (`Organ_edge`, `Organ_attr`) and runs `gc.collect()` before cell 166 builds the
  same graph again. `--mode train`/`train-timing` set the notebook's own flags
  `I_want_to_train=True`, `I_want_to_see_the_best=False` and skip the
  inference-only cells 166, 168, 169, 181, 182.
* Training hooks (`--mode train`) are listed under "Full training runs".
* Timing only: `train`/`test` (GraphAge) and `train_hierarchical`/`test_hierarchical`
  (graphage-seq) run on the first 200 / 100 samples of epoch 1, then the run stops.

## File order (important for exact reproduction)

Both codes read the 94 study files with `os.listdir`. The per-study 80/20 split
does not depend on the order, so the 756 test samples are the same on every
machine. But the order decides which training rows land in KFold fold 2, and so
the validation set and the rows used to build the co-methylation graph.

* Windows (this machine): alphabetical, saved as `file_orders/windows_listdir.txt`
  (`--order windows` loads this file; `--order live` uses `os.listdir` at run time).
* Spartan (Li et al.): recovered exactly from the sample IDs in their released
  prediction files -> `results/third_party/file_orders/spartan_graphage_seq.txt`.
* Kaggle (GraphAge): only the first study (E-GEOD-53740) and the last study
  (E-GEOD-56553) are known, from the printed test IDs in notebook cell 86. The
  rest is not known (and the order search below did not recover it).
  `kaggle_like_<i>.txt` are three random orders with that first and last study.
  The graph changes a lot with the order (next section).

**Graph fingerprint.** The authors' explanation notebook
(`graph-age-exaplanation-analysis.ipynb`) loads the exact training graph of the
released checkpoint (`edge_index (1).npy`, `edge_attr (1).npy` from a Kaggle
dataset that is not public). Cell 28 prints its size, 4,558,878 edges (the same
count that cells 163 and 166 of the main notebook print), and cell 30 prints its
first and last 5 edges with their co-methylation r (`edge_attr[:, 0]`, float32,
shown with 6 decimals):

| src -> dst | r | same chr | | src -> dst | r | same chr |
|---|---|---|---|---|---|---|
| 0 -> 4 | 0.781274 | 0 | | 20317 -> 16199 | 0.699960 | 1 |
| 0 -> 28 | 0.709163 | 0 | | 20317 -> 18213 | 0.711353 | 0 |
| 0 -> 46 | 0.799524 | 0 | | 20317 -> 19288 | 0.744301 | 0 |
| 0 -> 112 | 0.702216 | 0 | | 20317 -> 19507 | 0.715972 | 0 |
| 0 -> 125 | 0.757843 | 0 | | 20317 -> 19711 | 0.706599 | 0 |

These 10 values plus the edge count are our main fingerprint of the authors'
graph. Each r depends on exactly which fold-2 training rows were used, so a
correct order must reproduce all 10 to 6 decimals. (The same-chromosome flags
agree with our node annotation.)

The checkpoint also stores the PNA degree buffers (`avg_deg_lin` = 10126.249023,
`avg_deg_log` = 8.913267). They are a weak check. The notebook's
`compute_max_in_degree_and_histogram` (cell 111) adds up
`torch.bincount(edge_index[1])` over the training graphs, which gives the
in-degree of each node (indexed by node), not a histogram of degrees (indexed by
degree); `max_degree` is the largest node index. PNA reads the vector as a degree
histogram, so `avg_deg_lin` becomes the in-degree-weighted mean node index (about
N/2 = 10,159 for any graph; 10,118-10,159 over our orders) and `avg_deg_log`
the weighted mean of log(node index + 1), about 8.9. With the real degrees the
values would be about 224 (4,558,878 / 20,318) and log(225) = 5.4. So in this
model the amplification and attenuation scalers use 8.9 where PNA's definition
gives 5.4; this is a constant factor on those features, which the following
linear layers can absorb. The same function is used in graphage-seq.

## Order search (2026-10-10): GraphAge's Kaggle order was not recovered

`search_graphage_order.py` -> `results/third_party/file_orders/order_search_*.json`
(`order_search_summary.json` is the overview).

* Method. For a candidate order of the 35 middle studies, the fold-2 training
  rows are fixed, and the 10 fingerprint correlations need only sums over 12 CpG
  columns of those rows. We precompute, for each study and each possible offset in
  `train_combined`, the sums over its rows that fall in the validation fold, so one
  candidate costs 37 table lookups (about 170,000 candidates per second). Simulated
  annealing (1,024 chains; swap, insertion and block moves) minimises the squared
  difference to the 10 printed values.
* Checks. The fast r equals `np.corrcoef` (max difference 1.3e-15) and equals the
  `edge_attr` saved by our 5 inference runs (max 2.8e-8, float32); the full edge
  list of node 0 from our edge rule equals each run's graph
  (`order_search_validation.json`). `graphstats` (full edge rule, ~1 GB RAM)
  reproduces the Spartan run's 4,635,140 edges and its `avg_deg_lin`.
* Controls. With the target set to the fingerprint of a random known order, the
  search finds that order exactly within 1 minute in all 4 tries (3 with the
  first/last study fixed, 1 with both free).
* Real target. No exact match in 9 runs (4-15 min each, 30-128 M candidates;
  about 60 CPU-minutes in total).
  Every run stops at a near-solution with log10(squared error) -6.5 to -6.9
  (largest single difference 2.2e-4 to 3.5e-4). The same happens if we assume
  KFold fold 0, 1, 3 or 4, a free first/last study, or the rows of the cell-73
  `train_test_split` instead of KFold. The best near-solutions are not the
  authors' graph: they have 4.69 M-4.75 M edges (authors: 4,558,878).
* Why it may be impossible. Since planted orders are found quickly, the authors'
  fingerprint is most likely not reachable from these 37 files with this
  preprocessing: something about the rows or values differed in the authors'
  Kaggle session (for example a different copy of a study file or an extra
  processing step) that the public notebook and data do not show. Some other
  checks agree with the public data: total samples (3,707), training rows
  (2,360 after the cell-73 split), the set of 37 studies (cell 75), the test IDs
  of the first and last study (cell 86), the printed `train_index` of KFold, the
  column order (cells 106 and 144). Asking the authors for the two graph files
  (or the file order) would settle it.

## How to rerun

From the repo root (Leonardo's clone `C:\Users\Leonardo\Documents\CS224W-Epi-Clock`, never the Drive
`Agent` archive), with `PY=C:/venvs/cs224w/Scripts/python.exe`:

```
# clones (outside git; full history for graphage-seq)
git clone https://github.com/yaoli2022/graphage-seq.git ../Data/external/code/graphage-seq
git -c core.longpaths=true clone https://github.com/bojack-horseman91/GraphAge.git ../Data/external/code/GraphAge
#   (on Google Drive, clone GraphAge to a local folder first and copy it: Drive's desktop.ini
#    files in .git/refs break the clone; delete .git/**/desktop.ini if git complains)

$PY third_party/graphage_seq_history_metrics.py        # graphage-seq numbers from git history
$PY third_party/fetch_graphage_kaggle.py               # Kaggle inputs + manifests (+ zip check/removal)
$PY -I third_party/scan_graphage_pickles.py            # pickle scan (must print 0 failed)
$PY third_party/recover_file_orders.py                 # file orders
$PY third_party/make_local_copies.py                   # working copies + CHANGES.json
$PY third_party/make_local_copies.py --only relage     # RelAge-GNN copy only (safe while P3 runs)
$PY -m pytest -q tests/test_third_party_graph.py       # blocked graph == original graph, hooks, ...
$PY -m pytest -q tests/test_relage_lso.py              # RelAge: blocked graphs == cell 59, hooks, toy runs
$PY third_party/run_graphage.py --mode infer --order windows      # ~4 min each, ~8.5 GB RAM
$PY third_party/run_graphage.py --mode infer --order spartan
for i in 0 1 2; do $PY third_party/run_graphage.py --mode infer --order results/third_party/file_orders/kaggle_like_$i.txt; done
$PY third_party/compare_graphage_runs.py               # needs the 5 run folders (edge files)
$PY third_party/run_graphage.py --mode train-timing --order windows
$PY third_party/run_graphage_seq.py --mode train-timing
# order search (CPU, < 1.5 GB RAM; cache of training rows outside Drive)
C=<scratchpad>/order_search
$PY -I third_party/search_graphage_order.py extract --cache $C
$PY -I third_party/search_graphage_order.py validate --cache $C
$PY -I third_party/search_graphage_order.py search --synthetic --minutes 5 --seed 1 --cache $C
$PY -I third_party/search_graphage_order.py search --minutes 15 --seed 1 --cache $C
$PY -I third_party/search_graphage_order.py graphstats results/third_party/file_orders/order_search_kaggle_seed1.json --cache $C
```

The inference runs whose graphs `compare_graphage_runs.py` read (run folders,
2026-10-10, under `C:\Users\Leonardo\AppData\Local\Temp\claude\G--My-Drive-Education-Stanford-CS224W---Machine-Learning-with-Graphs-Projects-Agent\69d62b77-5614-4c4b-999e-1350c3f6b80d\scratchpad\runs\`):
`graphage_infer_windows`, `graphage_infer_spartan`, `graphage_infer_kaggle_like_0`,
`graphage_infer_kaggle_like_1`, `graphage_infer_kaggle_like_2`. Their edge
digests (sha256 of the sorted int64 keys `src * 20318 + dst`, edge count,
first/last edges, fingerprint r) are in `results/third_party/graphage/edge_digests.json`.
These runs used the old `--order windows` (live `os.listdir`), which listed the
files alphabetically, the same order as `windows_listdir.txt` (checked: the first
test ID of the windows run is the first test ID of the first study in that file).

## Full training runs

Both runners execute the authors' training loops unchanged: their epochs (150),
optimizer, scheduler, split (fold 2), loss, batch size 1 and checkpoint save rule.
Runner-level additions only:

* a per-epoch CSV with train loss, validation MAE, test MAE, lr, epoch time and
  peak RAM/GPU (`results/third_party/<model>/train_log_<order>.csv`), so we can
  report both the authors' selection rule and a validation-only choice;
* checkpoints in the run folder outside Drive. GraphAge: the authors'
  `best_model_fold_2_thre_0.7.pth` (their rule: validation MAE improves AND test
  MAE < 5.5), our `ours_best_val.pth` (validation MAE only) and `ours_last.pth`
  (model, optimizer, scheduler, epoch, history, RNG states; written atomically
  every epoch). The authors' every-4-epochs `checkpoint_fold2_thres_0.7.pth` is
  not written (`--keep-periodic` keeps it). graphage-seq: the authors'
  `cv_fold2_checkpoint.pth` (every epoch; their resume point),
  `cv_fold2_best_model.pth` (their rule), `cv_fold2_best_test_model.pth` (lowest
  test MAE; their released predictions come from this file), their
  `cv_fold2_all_metrics.csv`, and our `ours_best_val.pth`. Disk: about 0.45 GB
  (GraphAge) and 0.55 GB (graphage-seq) per run;
* resume after a stop with `--resume` (same command and run folder). GraphAge:
  the finished epochs are replayed from the stored history without compute or
  saves (so the authors' best-val bookkeeping is rebuilt exactly), then model,
  optimizer, scheduler and RNG states are restored. A test checks that a resumed
  run equals an uninterrupted one. graphage-seq resumes with its own code (model,
  optimizer, scheduler, epoch, history and `deg` from `cv_fold2_checkpoint.pth`;
  it does not restore RNG states);
* a summary JSON (`train_<order>.json`) with the epoch, val MAE and test MAE of
  each selection rule (authors' rule, validation-only, lowest test for reference,
  last), peak RAM (`peak_wset`), peak GPU memory and wall time.

GraphAge uses the **Spartan order** (Li et al.'s order: the order under which Li
et al. ran the released checkpoint), because the Kaggle order was not recovered.
Its graph has 4,635,140 edges, not the authors' 4,558,878, so this run trains
the authors' code on a different (but valid) fold-2 split and graph.

Commands (from the repo root; run one at a time; check first that at least 12 GB RAM
is free and the GPU has at least 4 GB free):

```
# GraphAge, 150 epochs: ~9.0 h on the RTX 5070 Ti (217 s/epoch measured with a shared GPU) + ~2 min setup
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan
#   resume after a stop:
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan --resume

# graphage-seq, 150 epochs: ~14.0 h (336 s/epoch) + ~2 min setup
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode train
#   resume after a stop:
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode train --resume
#   afterwards: per-sample predictions of its checkpoints (~4 min, ~9.5 GB peak RAM), then the comparison
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode infer
C:/venvs/cs224w/Scripts/python.exe third_party/graphage_seq_retrain_compare.py
```

Run folders: `<scratchpad>/third_party_runs/graphage_train_spartan/` and
`<scratchpad>/third_party_runs/graphage_seq_train_spartan/`. Expected resources
(from the timing runs): process RAM about 8.3 GB at steady state plus about 5 GB
during the one graph build at the start (the runner waits until 7 GB are free
before it), GPU about 2.3 GB allocated / 2.8 GB reserved (GraphAge) and 2.6 / 3.2
GB (graphage-seq). The new runs record the real peak RAM in their JSON.

Smoke test (2-3 min each; outputs stay in the run folder, delete it afterwards):

```
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan --max-epochs 1 --max-steps 50 --max-eval 100
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode train --max-epochs 1 --max-steps 50 --max-eval 100
```

## Results (2026-10-10)

### graphage-seq (Li et al.): numbers from their git history

`graphage_seq_history_metrics.py` -> `results/third_party/graphage_seq/`.

* Released test predictions (756 samples, commit 7dd72fe): **MAE 3.1486**
  (paper 3.149), MSE 26.23, MedAE 1.935, R2 0.962, Pearson r 0.981.
* The file comes from `cv_fold2_best_test_model.pth`, the epoch with the lowest
  **test** MAE (epoch 84). The epoch with the lowest validation MAE (epoch 56,
  also the one their training rule saves) gives **test MAE 3.1918** (paper 3.192).
* The choice of epoch hardly matters: after the learning rate decays, test MAE
  is flat (epochs 101-150: 3.1505-3.1522), so picking the epoch on the test set
  changes the number by at most about 0.04 years.
* 151 of the 756 test samples are newborns (age 0); their mean absolute error is
  0.17 years (the paper's age-group-0 MAE is 0.173). Without them, MAE is 3.89.
* Other models in the same commit, same 756 rows: GraphAge-seq + CNN 3.27,
  DeepMAge (reimplemented) 3.22, AltumAge 3.71, ResnetAge 5.55, Horvath 5.82.

### GraphAge: released checkpoint on its own 756-sample test set

`run_graphage.py --mode infer` -> `results/third_party/graphage/`. Checkpoint
`best_model_fold_2_thre_0.7 cur best 3.pth`; the notebook reports test MAE
3.2074, MedAE 2.087, val MAE 3.282, and 4,558,878 edges.

| Study-file order | Edges | Test MAE | MedAE | R2 | Median bias | MAE (age > 0) |
|---|---|---|---|---|---|---|
| windows (alphabetical) | 4,734,312 | 4.347 | 2.934 | 0.941 | -1.79 | 5.27 |
| spartan (Li et al.'s order) | 4,635,140 | 3.845 | 2.369 | 0.949 | -0.94 | 4.75 |
| kaggle_like_0 | 3,950,900 | 3.905 | 2.963 | 0.954 | +0.31 | 4.80 |
| kaggle_like_1 | 4,540,744 | 4.146 | 3.264 | 0.949 | +1.69 | 5.10 |
| kaggle_like_2 | 4,733,808 | 3.431 | 2.258 | 0.961 | +0.05 | 4.22 |
| **mean +/- SD over 5 orders** | | **3.935 +/- 0.345** | | | | |

* The test samples are the same in every run; only the graph changes (it is
  built from the fold-2 training rows, which depend on the file order). No order
  reproduces the training graph: the edge count and the 10 fingerprint r values
  differ (see `edge_digests.json`), and so do the PNA buffers (`avg_deg_lin`
  10118-10159 vs 10126.249).
* The graphs differ a lot between orders: two valid orders share 58-91% of their
  edges (Jaccard index), and the edge count ranges from 3.95 M to 4.73 M.
* The model is very sensitive to the graph: the same checkpoint's predictions
  for the same sample move by 1.2-5.9 years on average between orders, and test
  MAE ranges 3.43-4.35. Edge overlap and prediction shift are separate measures:
  `kaggle_like_2` and `windows` share 91% of edges, yet predictions move by 3.1
  years on average; `kaggle_like_0` and `kaggle_like_1` share only 58% and move by
  1.3 years. The most likely reason we do not get 3.207 is that it needs the exact
  Kaggle graph, which we could not rebuild. The `PNAConv` and degree-scaler
  source is identical in PyG 2.5.3 (the latest release when the notebook ran, Aug
  2024) and 2.8 (here), and all inputs match the notebook's Kaggle dataset
  versions, so we found no other difference.
* **Match with Li et al.** Our Spartan-order run gives MAE 3.8450, MSE 35.035 and
  R2 0.9491. Li et al.'s Table 2 lists "PNA-GNN [9, 19]" (their sequence-agnostic
  baseline) with exactly MAE 3.845, MSE 35.035 and R2 0.9491. Their repo has
  `inference_original_graphage.py` (commit 7dd72fe), which loads the released
  checkpoint `best_model_fold_2_thre_0.7 cur best 3.pth`, rebuilds the graph from
  fold 2 with `os.listdir` on Spartan, and evaluates on the 756 test samples. The
  match of all three metrics indicates that this table row is the released
  GraphAge checkpoint evaluated on the graph rebuilt with the Spartan order
  (the paper text does not say whether the row was retrained).
* Our "val MAE" is not comparable to the notebook's: with another order, most of
  our fold-2 validation rows were training rows of the original run.

### GraphAge: full training with the authors' code (2026-10-11)

`run_graphage.py --mode train --order spartan` -> `results/third_party/graphage/train_spartan.json`
and `train_log_spartan.csv`. The authors' training loop, 150 epochs, fold 2, one run with
their seed (42; GPU kernels are not deterministic, so a rerun can differ). Graph of the Spartan
order (4,635,140 edges; the same sha256 as the Spartan inference graph). Wall time 7.95 h
(median 187 s per epoch), peak RAM 9.5 GB.

| Epoch chosen by | Epoch | Val MAE | Test MAE |
|---|---|---|---|
| authors' rule (val improves and test < 5.5) | 50 | 3.197 | **3.258** |
| validation only | 50 | 3.197 | **3.258** |
| lowest test MAE (reference only) | 88 | 3.204 | 3.139 |
| last epoch | 150 | 3.207 | 3.141 |
| GraphAge notebook (released checkpoint, authors' graph) | | 3.282* | 3.207 |

\* The notebook's validation rows are another fold-2 split (other file order), so its val MAE
is not comparable with ours.

* One retraining run with the authors' code comes close to the paper's 3.207: 3.258 at the
  validation-chosen epoch and 3.141 at the last epoch, on a different fold-2 split and graph.
  The validation choice is a near-tie (epoch 65: val 3.198, test 3.172).
* The two rules pick the same epoch here, because test MAE is below 5.5 from epoch 6 on.
* The learning rate goes from 8e-5 to 8.4e-9 at epoch 95, where the scheduler stops (the next
  step would be below its eps of 1e-8). Test MAE is flat from about epoch 86 (3.139-3.141).
  Validation MAE stays at 3.205-3.207 after epoch 100, above its epoch-50 value, so the
  validation choice stops early. Over epochs 20-150, val and test MAE correlate (r = 0.95).
* On the same graph and test rows, the released checkpoint gives 3.845 (previous section) and
  the retrained weights 3.14-3.26. This points to the checkpoint-graph pairing as the most likely
  reason for the 3.43-4.35 range; the code and the public data can reach about 3.2. A direct
  check needs the authors' training graph.
* Same test set, our baselines (`baselines_graphage_split.py`): AltumAge-style MLP 3-seed
  ensemble 3.156 (all training rows) and 3.305 +- 0.083 (80% subsets, about GraphAge's training
  size); single MLP seeds 3.384 and 3.434 on average; ElasticNet 3.420 and 3.564 +- 0.045. With
  our model-family paired SE (0.09-0.11) as a guide, one GraphAge run is within about 1-2 SE of
  the MLP either way. GraphAge's per-sample predictions are not compared yet, and the training
  rows differ (Spartan fold 2 vs our subsets).

### GraphAge: second training run (2026-10-13 to 10-15)

`run_graphage.py --mode train --order spartan --tag _r2` -> `train_spartan_r2.json` and
`train_log_spartan_r2.csv`. Same code, seed (42), splits (`random_state=42`) and graph (same
sha256) as the first run. A reboot on 2026-10-13 stopped it after epoch 86; on 2026-10-14
`--resume` restored the model, optimizer, scheduler and random states from `ours_last.pth` and
continued with epoch 87. (`train_spartan_r2.json`'s wall time, 3.4 h, covers only the resumed
epochs.) Median
207 s per epoch (the GPU was shared at times), peak RAM 9.6 GB, GPU 2.27 GB allocated.

| Epoch chosen by | Run 1: epoch, val, test | Run 2: epoch, val, test |
|---|---|---|
| authors' rule (= validation only in both runs) | 50, 3.197, **3.258** | 71, 3.086, **3.083** |
| lowest test MAE (reference only) | 88, 3.204, 3.139 | 88, 3.092, 3.078 |
| last epoch | 150, 3.207, 3.141 | 150, 3.098, 3.080 |
| first learning-rate cut | epoch 48 | epoch 35 |

* The runs differ from epoch 1 (validation MAE 8.023 vs 8.043), because GPU kernels are not
  deterministic. From epoch 20 on, run 2 has the lower validation MAE in 120 of 131 epochs and the
  lower test MAE in 121; over epochs 100-150 it is lower by 0.11 (validation) and 0.06 (test).
  The gap opens around epochs 35-48, when run 2's learning rate is cut first (epoch 48: test
  3.140 vs 3.326).
* Run 2's validation choice (epoch 71) comes before the restart, so the restart cannot explain it.
* Same code, data, split, graph and seed: the validation-chosen test MAE is 3.258 in one run and
  3.083 in the other, and the last-epoch MAE 3.141 and 3.080. The paper's 3.207 lies inside this
  range. So run-to-run variation alone changed the test MAE by 0.17 years at the
  validation-chosen epoch and by 0.06 at the last and lowest-test epochs. Two runs give one
  difference per rule and cannot bound the spread; at a fixed epoch the test MAE differs by as
  much as 0.49 (epoch 46, before run 1's first learning-rate cut).
* Against our baselines on the same test rows (previous section), at the validation-chosen
  epoch: run 2 is 0.07 below the MLP ensemble (3.156) and run 1 is 0.10 above it (at the last
  epoch, 3.080 and 3.141: both below it). With the paired SE of 0.09-0.11 cited there, each gap
  is about 1 SE or less. We
  did not run inference with the retrained GraphAge checkpoints, so there is no per-sample paired
  comparison. The checkpoints of both runs are only in the session scratchpad
  (`third_party_runs/graphage_train_spartan{,_r2}`, about 0.43 GB each).

### graphage-seq: full training with the authors' code (2026-10-12)

`run_graphage_seq.py --mode train` -> `results/third_party/graphage_seq/train_spartan.json`,
`train_log_spartan.csv` and `train_log_spartan_authors_metrics.csv` (the authors' own per-epoch
CSV). Then `--mode infer` -> `retrain_predictions_spartan.csv.gz` and `retrain_infer_spartan.json`,
and `graphage_seq_retrain_compare.py` -> `retrain_vs_authors_epochs.csv`,
`retrain_vs_authors_test.csv` and `figures/fig_graphage_seq_retrain.png`.

The authors' script, unchanged: 150 epochs, fold 2, the script's seeds (global seed 0 for random,
NumPy and torch; random_state 42 for its train/test, train/val and KFold splits and the fold
shuffle), their split (the 756 test rows come out in the order of their released prediction
files) and graph (4,635,140 edges). One run, from epoch 1 without a restart (`train_spartan.json`
shows `resume: true` only because the job was started with `--resume`; no checkpoint existed, and
`log.txt` shows one start from epoch 1). The process was paused once for 3.7 h during epoch 30 (suspended and
resumed in place); this does not change the computation, and the runs differ well before that
epoch. Wall time 21.9 h including the pause (median 381 s per epoch, slower than the 336 s timing
estimate because other jobs shared the machine at times, probably through GPU contention:
nvidia-smi spot checks showed the GPU at 98-100%; the first 10 and last 12 epochs took 311-321 s); peak RAM 9.5 GB, GPU 2.64 GB allocated / 3.20 GB
reserved. The inference run reproduces the logged validation and test MAE of every checkpoint
to within 6e-7 years.

| Epoch chosen by | Authors' run: epoch, val, test | Our run: epoch, val, test |
|---|---|---|
| authors' rule (val improves and test < 5.5) | 56, 3.258, **3.192** | 37, 3.373, **3.471** |
| validation only | 56, 3.258, 3.192 | 37, 3.373, 3.471 |
| lowest test MAE (their released predictions; reference only) | 84, 3.283, **3.149** | 54, 3.435, 3.300 |
| last epoch | 150, 3.291, 3.152 | 150, 3.421, 3.305 |

* The two runs start almost the same (epoch-1 training loss: authors 788.553, ours 788.606; the
  first epoch's data order and initialization are fixed by the script) and then drift apart; GPU
  arithmetic is not bit-reproducible, and our hardware and library versions differ from the
  authors'. From epoch 5 on, single-epoch validation MAE often differs by 0.1-0.3 years between
  the runs (0.41 at epoch 8), and both curves are noisy (after epoch 30, one-epoch spikes up to
  4.39 in the authors' run). From epoch 56 on our validation MAE is above theirs in every epoch
  (by 0.02-0.17; 0.13 from epoch 100 on).
* The learning-rate scheduler (ReduceLROnPlateau on validation MAE, patience 4, factor 0.4)
  reacts to that noise. In our run validation MAE stayed above its epoch-26 value (3.492) for
  epochs 27-31, so the first cut came at epoch 31; in the authors' run it came at epoch 54.
  Training MAE levelled off once the rate was down to about 2e-6 (from about epoch 55 in ours
  and 75-80 in theirs): final training MAE 2.87 vs 1.85 years. The rate stopped falling at 8.4e-9
  at epoch 82 in ours and 101 in theirs (min_lr is 1e-11, but a further cut would be smaller than
  the scheduler's eps of 1e-8). Test MAE is flat after that in both runs (epochs 101-150: ours
  3.305-3.307, theirs 3.150-3.152).
* Per-sample comparison on the 756 test rows (`retrain_vs_authors_test.csv`): our last epoch vs
  their released predictions, MAE +0.157 (paired bootstrap SE 0.061 over rows, 0.077 over
  studies); the predictions for the same sample differ by 1.32 years on average (error
  correlation 0.91). Without the 151 test samples aged 0 or below (118 at age 0 and 33 with small
  negative, prenatal ages; 605 rows left): 4.075 vs 3.891.
* Same test rows, our baselines (trained on all 2,951 training rows, more than the 2,361 fold-2
  rows graphage-seq uses): AltumAge-style MLP 3-seed ensemble 3.156, single seeds 3.207-3.515
  (mean 3.384), ElasticNet 3.420, LightGBM 3.703. On 80% subsets (2,360-2,361 rows, about
  graphage-seq's training size): MLP ensemble 3.305 +- 0.083, ElasticNet 3.564 +- 0.045.
* So one rerun of the authors' code gives 3.30-3.47 here, against 3.15-3.19 in their run. The
  second rerun (next section) estimates the run-to-run spread.

### graphage-seq: second rerun (2026-10-13)

`run_graphage_seq.py --mode train --tag _r2`, then `--mode infer --tag _r2`,
`graphage_seq_retrain_compare.py --tag _r2` (`retrain_vs_authors_epochs_r2.csv`,
`retrain_vs_authors_test_r2.csv`, `figures/fig_graphage_seq_retrain_r2.png`) and
`graphage_seq_runs_paired.py` (`retrain_runs_paired.csv`). Same script, seeds, split and graph as
the first rerun. Wall time 16.7 h, including a pause of about 2.7 h in epoch 88 (median 329 s per
epoch); peak RAM 9.5 GB. The inference run reproduces the logged MAEs to within 1.3e-6 years.

| Epoch chosen by | Authors' run: epoch, test | Our run 1 | Our run 2 |
|---|---|---|---|
| authors' rule (= validation only in all three runs) | 56, **3.192** | 37, **3.471** | 41, **3.416** |
| lowest test MAE (reference only) | 84, 3.149 | 54, 3.300 | 73, 3.323 |
| last epoch | 150, 3.152 | 150, 3.305 | 150, 3.333 |
| first learning-rate cut | epoch 54 | epoch 31 | epoch 30 |

* Our two reruns agree closely (`retrain_runs_paired.csv`, the same 756 test rows). Run 2 minus
  run 1: -0.056 at the validation-chosen epoch (bootstrap SE 0.025 over rows, 0.026 over
  studies), +0.022 at the lowest-test epoch (0.028 / 0.039) and +0.028 at the last epoch
  (0.026 / 0.038). Their errors correlate at 0.992-0.994, and their predictions for the same
  sample differ by 0.45-0.58 years on average.
* Each rerun against the authors' checkpoint chosen by the same rule (their epochs 56 / 84 / 150,
  scored with our code; `retrain_runs_paired.csv`): errors correlate at 0.90-0.92, predictions
  differ by 1.30-1.46 years on average, and MAE is 0.15-0.28 years higher. Changing only the
  checkpoint inside one run already lowers the error correlation to 0.96-0.98.
* At the end of training our two runs are much closer to each other than to the authors' run.
  This does not show that the gap is systematic:
  (1) All three runs use the same seeds (global seed 0, random_state 42), so seed-to-seed
  variation was never sampled; our two runs differ only through GPU nondeterminism.
  (2) Up to the first learning-rate cut our two runs are no closer to each other than to the
  authors' run: mean |difference| in validation MAE over epochs 5-30 is 0.141 (run 1 vs run 2),
  0.121 (run 1 vs authors) and 0.140 (run 2 vs authors). Our runs converge only after both cut
  the rate, at epochs 31 and 30.
  (3) The authors' run missed the same cut narrowly: its validation MAE stayed above its epoch-26
  value (3.517) in epochs 27-30 and came in at 3.506 in epoch 31, 0.011 below it. The cut timing,
  which the scheduler takes from the noisy validation MAE, sets how long each run trains at the
  full rate (final training MAE 2.87 and 2.75 vs 1.85). GraphAge's two same-seed runs on this
  machine also cut first at different epochs (35 vs 48).
  (4) The 0.02-0.06 spread between our runs is one pair, a single draw.
  So the gap may come from the setup (hardware, library versions, or run conditions not
  recorded in the released files), or from chance in when the learning rate was first cut. More
  runs are needed to tell. The checks in the next section rule out our evaluation code.

### graphage-seq: the MIT copy and the authors' checkpoint (2026-10-12)

**Is `seq-graph-aging` (MIT) the code we ran?** Checked by a workflow (static AST diff of every
shared file, a run of both versions' functions on synthetic data, and one skeptic per part; the
synthetic test script is in the session scratchpad, not in git). Its initial commit (2026-05-07)
came 1.5 h after the last commit of `yaoli2022/graphage-seq`; the only later commit adds LICENSE.
It has the same 16 `.py` files, with input paths taken from `GRAPHAGE_BASE_DIR`, about 450 print
lines and the comments removed, small refactors, and the final call under
`if __name__ == '__main__':`. Data selection, splits, sequence features, graph rule and thresholds,
degree histogram, model, loss, optimizer, scheduler, train/test functions, checkpoint rules and
output files are the same: started from the same random state, both versions give byte-identical
metrics CSVs and state_dicts on synthetic data. Two differences:

* **Random stream.** The original script runs shape-check code at module level (a
  `DNASequenceEncoder` test with dropout in train mode, a small `HierarchicalNet`, `torch.randn` /
  `randint` calls and a mock DataLoader) between seeding and building the fold-2 model. The MIT
  copy drops it, so the same seed gives other initial weights (and, on a GPU, a shifted dropout
  stream). Retraining with the MIT copy is therefore like a different seed (on a GPU, bit-level
  reproduction is not possible with either version: our two runs of the original already differ at
  epoch 1, 788.606 vs 788.637). The authors very likely trained with the original text: the script
  last changed in commit 7dd72fe, which also holds their released per-epoch log, and the MIT copy
  appeared afterwards.
* **History lists.** `train_losses = val_maes = test_maes = []` makes one shared list, so the
  histories saved in `cv_fold2_checkpoint.pth` are interleaved. The metrics CSV, the selection
  rules and the weights are unaffected, but our training hooks read `val_maes`, so
  `run_graphage_seq.py --source seq-graph-aging` refuses every mode except `infer`.

None of our reported numbers changes: they all come from the original code. A caveat present in
both versions: `best_test_mae_only` is not saved in the per-epoch checkpoint, so after a resume
the first resumed epoch overwrites `cv_fold2_best_test_model.pth`; our first run did not restart
(`retrain_infer_spartan.json` matches epoch 54 to about 1e-7), so nothing reported is affected.

**The authors' checkpoint** (`../Data/external/graphage_seq_authors_checkpoint/`): the authors'
rule / lowest-validation model (epoch 56), the lowest-test model (epoch 84) and the epoch-150
checkpoint with the optimizer state removed (the original was 260 MB). All load with
`weights_only=True`, have the same 34 tensors and shapes as our model (21,690,373 parameters), and
the degree histogram stored in the checkpoint equals the one of our rebuilt graph, so our rerun
used their graph. Its metrics CSVs and training-curve figure equal the files in commit 7dd72fe.
Two GraphAge files in the shared folder were byte-identical to the Kaggle checkpoint and were not kept.

Two checks (2026-10-13, `run_graphage_seq.py --mode infer`), both passed:

* `--tag _mitcode --source seq-graph-aging --from-run <first run>`: our first rerun's checkpoints
  scored with the MIT copy give 3.471 / 3.300 / 3.305 (authors' rule / lowest test / last), the
  same as with the original code (`retrain_infer_spartan_mitcode.json`).
* `--tag _authorsckpt --from-run <staged copy of the authors' checkpoint>`: the authors'
  checkpoints scored with our copy of their code give 3.192 / 3.149 / 3.152 and validation MAE
  3.258 at epoch 56, as in their log, and the epoch-84 predictions equal their released test
  predictions row by row (max difference 2.0e-5 years; `graphage_seq_runs_paired.py`).

So the gap between their run and ours comes from training, not from how we evaluate.

### GraphAge under leave-study-out (P3; code ready, not run yet)

`run_graphage.py --mode lso --lso-fold F --arm {real,rewired,none}` runs the authors' training
code on the Kaggle data with whole studies held out, as fixed in `reports/plan/protocol_p1.md`
section 6. Runner-level hooks only; the authors' cells are unchanged:

* **Split.** After cell 73 loads the studies (Spartan order, fixed for this mode), the rows are
  regrouped: test = the studies of outer fold F in ElasticNet's seed-0 LSO folds
  (`results/graphage_split/predictions_cv.csv.gz`; 3,707 samples, 37 studies, folds of 719 /
  755 / 763 / 782 / 688). The sample IDs and study labels are checked against that file.
* **Validation.** The authors' `KFold` is replaced by `StudyKFold`: the outer-training studies
  go into 5 groups with `splits.group_folds` (seed 0), and the authors' fold 2 makes group 2 the
  validation set. Sizes per outer fold: 569 rows / 8 studies, 634 / 3, 719 / 1 (GSE41037 alone),
  582 / 10, 607 / 4.
* **Graph arms.** `make_graph` builds the authors' graph on the inner-train rows; *rewired*
  applies a vectorized double-edge swap to its undirected pairs (10 accepted swaps per edge, seed
  0; degrees kept exactly, no self-loops or multi-edges, both directions listed) and gives each
  pair a permuted real attribute row; *none* has no edges. Every arm uses the real graph's degree
  histogram (the authors' function crashes with no edges; it returns the in-degree count indexed
  by node ID times the number of training samples, which we reproduce as is). On a synthetic graph
  of the real size (20,318 nodes, 2.32M pairs) the rewiring takes about 29 s.
* **Stopping.** At most 100 epochs, or 20 epochs without a strict improvement of validation MAE;
  `ours_best_val.pth` (validation only) is scored. The authors' "test < 5.5" flag is logged, not
  used.
* **Outputs** in `results/third_party/graphage_lso/`: `predictions_f<F>_<arm>.csv.gz` (sample,
  dataset, age, prediction, split for every validation and test row), `train_log_f<F>_<arm>.csv`
  and `summary_f<F>_<arm>.json` (chosen epoch, stop reason, recomputed vs logged MAE, edges,
  degree check, timing, peak RAM/GPU). Any non-protocol setting makes a smoke run whose outputs
  stay in the run folder; a finished full run is not overwritten.
* Tests: `tests/test_graphage_lso.py` (toy data). A review workflow (wf_5e8aec55-892, 4 agents)
  found no leakage and no protocol mismatch; its low-severity points were applied (fixed order,
  NaN-safe epoch choice, smoke routing by value, overwrite guard).
* Cost: about 10 GB RAM per run (one at a time), 190-210 s per epoch, up to about 5.8 h per run;
  15 runs (5 folds x 3 arms) about 50-85 GPU-h.

### RelAge-GNN under leave-study-out (P4; code ready, not run yet)

`run_relage.py --lso-fold F --arm {real,none,rewired}` runs the released RelAge-GNN notebook
(Qing et al., arXiv 2605.07175v1) on the Kaggle data with whole studies held out. The rules are
in `reports/plan/protocol_p1.md` (section 6 and the P4 entry of section 8, fixed before any P4
code). The runner executes the kept cells of the working copy up to the training call (cell
190) in one namespace and imports the P3 pieces from `run_graphage.py` and `local_patches.py`
without changing them (outer folds, `StudyKFold`, rewiring, the degree function, early stop,
resume). Runtime hooks only; the authors' cells are as listed above:

* **Model.** The released gated `MultiGraphNet` (cell 116: three PNA branches, a per-node gate,
  a 20,318 -> 512 -> ... -> 1 head), trained from scratch. The released checkpoint has no gate and
  does not fit this class; it is not used.
* **Rows.** As in P3: cell 77 loads the 94 Kaggle files in the Spartan order (`os.listdir` hook;
  the list must be a permutation of the folder's `.pkl` files), then the rows are regrouped into
  test = the studies of outer fold F and outer-training rows. Validation = study group 2 of 5
  (`StudyKFold` replaces `KFold`; cell 189's `desired_fold=4` is set to 2 after the cell runs).
  These are the same rows as P3 and P6.
* **Graphs** (cell 59, as released, not as in the paper): G1 = |r| > 0.70 (attribute r);
  G2 = same chromosome AND |r| > 0.7 (a literal, so G2 is G1's same-chromosome part; attribute
  1); G3 = same gene symbol, a missing symbol never matching (attribute 1). No self-loops, both
  directions, correlations from the shuffled inner-train rows. The row-blocked builder
  (`relage_patches.py`) gives the same edges, order and attributes as the authors' function
  (tested on toy data for 3 block sizes); the authors' dense version needs about 17-20 GB and is
  only behind `--graph original` (a smoke setting). The runner checks that the CpG columns and
  the annotation rows are in the same order (G1 uses one, G2/G3 and the features the other).
* **Arms.** `real`; `none` = three empty edge lists (`edge_attr` of shape [0, 1]; `None` would
  crash); `rewired` (optional, P10) = each relation rewired on its own with P3's double-edge swap
  (10 swaps per edge, seed 0, attribute rows permuted), so G2 is no longer a subset of G1.
* **PNA degrees.** `deg/deg.pt` is never loaded (its rows include our LSO test studies, it comes
  from an older graph definition, and it feeds the branches in another order).
  `load_degree_info_torch('deg/deg.pt')` is replaced by the authors' own degree function (cell
  109; the commented-out call in cell 189) on the REAL G1, G2, G3 and the inner-train rows; conv k
  gets G_k, in every arm. The summary records our PNA constants per fold, checks that the trained
  model's buffers equal them, and lists deg.pt's constants for reference only.
* **Training** as released: Adam (lr 3.2e-5, weight decay 6e-4), MSE, batch size 1, gradient
  accumulation over 4 samples. The `ReduceLROnPlateau` is created but never stepped, so the
  learning rate is constant. Stopping: cap 100 epochs (the code runs 200) or 20 epochs without a
  better validation MAE. Validation is `test2()` (cell 123) and test is `test()` (cell 122); the
  hooks label them by function, not by call order, and end the epoch after `test()` (the P3
  hooks rely on the scheduler step, which RelAge never calls). The authors' save rule (test MAE
  improves) is logged as `their_rule_saved` and its checkpoint goes to `Ablation_G1/` in the run
  folder, never read. `ours_best_val.pth` (validation only) is scored at the end. A best epoch of
  90 or later is flagged `possibly_capped`.
* **Skipped cells** (kept in the copy, not run): 158 (display), 167 (a top-level fold-2 graph
  and loaders), 169/182 (inference), 170/183 (NameError), 185 (top-level `get_X_Y`). So the NumPy
  sequence is seed 42 (cell 131), then cell 189's shuffle; the initial weights are the same in
  every arm. Figures: the first 6 are saved, later ones only closed (`train()` opens one per
  epoch).
* **Outputs** in `results/third_party/relage_lso/`, with P3's file names:
  * `predictions_f<F>_<arm><tag>.csv.gz`: the same columns as P3 (fold, arm, sample, dataset,
    age, pred, split in {val, test}, epoch).
  * `train_log_f<F>_<arm><tag>.csv`: P3's columns (epoch, train loss, val/test MAE, lr, epoch
    seconds, the authors' rule flag, peak RAM/GPU) plus `train_s`, `val_s`, `test_s`.
  * `summary_f<F>_<arm><tag>.json`: P3's keys (chosen epoch, stop reason, recomputed vs logged
    MAE, `graph.real.n_edges` and `graph.arm.n_edges`, here the sum over G1-G3, ...). It differs
    in the graph block, which also has one record per relation (`graph.real.G1`...`G3`: edge
    count, digest, isolated nodes; G1's cross-chromosome share; G2's subset-of-G1 flag), and it
    adds the PNA degree constants and buffer check, the checked file order (`file_order`, with its
    sha256), the best checkpoint's epoch and sha256, timing, and the working copy's sha256.

  Run folders: `<scratchpad>/third_party_runs/relage_lso[_smoke]_f<F>_<arm><tag>/` (`log.txt`
  also gets warnings and the traceback of any error). Any non-protocol setting makes a smoke run
  whose outputs stay in its run folder; a smoke run prints a timing estimate (seconds per
  training and per eval sample, a full epoch, 100 epochs).
* **Guards.** A finished run is not overwritten (`--tag` for another); `--resume` on a finished
  run only prints "already finished", and `--resume --rescore` scores it again, keeping the old
  timing and RAM numbers under `previous_run`. A folder with checkpoints but no summary needs
  `--resume` (or `--tag`), also for smoke runs. A `.lock` file with the PID keeps a second
  process out of a run folder. `ours_last.pth` records the epoch and sha256 of
  `ours_best_val.pth`; a resume refuses a best file that does not match (a stop between the two
  saves), and a protocol run refuses to write outputs if the rescored MAE of the chosen epoch
  differs from the logged one by more than 0.01 years. The runner also refuses a working copy
  whose sha256 differs from its `CHANGES.json`, a file order other than the requested one (the
  studies must first appear in the order file's order), a `deg/deg.pt` in the run folder, and a
  protocol run without CUDA.
* Tests: `tests/test_relage_lso.py` (toy data, CPU). Not yet run on the real data.
* Expected cost (design estimate; the timing smoke run will replace it): about 10 GB RAM at peak
  (graph build, then ~3 GB of loaders), one run at a time and never next to P3 or P5;
  170-300 s per epoch for `real` (4.7-8.3 h per 100 epochs) and 1-1.5 min for `none`; 10 runs
  (5 folds x real/none) about 33-55 GPU-h unshared.

Commands (from the repo root). The runner waits (up to 15 min each, then stops) for 11 GB of free RAM
before it loads the data in cell 77, while the process still holds almost nothing
(`--need-ram-start`, default `--need-ram` + 4), and again for 7 GB before the graph build in
cell 190 (`--need-ram`):

```
C:/venvs/cs224w/Scripts/python.exe third_party/make_local_copies.py --only relage
# smoke + timing (outputs in the run folder only), then the resume check on the same folder
C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real --max-epochs 1 --max-steps 300 --max-eval 150
C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real --max-epochs 2 --max-steps 300 --max-eval 150 --resume
C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm none --max-epochs 1 --max-steps 300 --max-eval 150
# full runs, one at a time: f0 real, f0 none, f1 real, ...
C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real
C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real --resume   # after a stop
C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real --resume --rescore   # score again
```

### graphage-seq under leave-study-out (P5; code ready, not run yet)

`run_graphage_seq_lso.py --lso-fold F --arm {real,none,rewired}` trains Li et al.'s
`HierarchicalNet` (`graphagewithseq_no_cnn.py` at f65fb8c) from scratch on the Kaggle data with
whole studies held out. The rules are in `reports/plan/protocol_p1.md` (section 6; section 8 at
08:01 and 08:51). The runner imports `run_graphage.py`, `run_relage.py`, `run_graphage_seq.py`,
`local_patches.py` and `relage_patches.py` without changing them, and refuses (exit code 5) a working
copy whose sha256 is not the pinned one (the copy's `CHANGES.json` has no copy hash, so it is pinned in
the runner). Every pin hashes the text with CRLF turned into LF, so a checkout that only changes line
endings still matches (the copy as written today is CRLF; raw sha256 `3b7aa582...c30c8`, LF sha256
`073014cc...c064a`). The MIT copy is not used for training (it changes the random stream).

The copy is a plain script, so it runs in four text pieces in one namespace, each compiled with the
copy's own line numbers (tracebacks point at the copy):

* **A (L1-310)** imports, seed 0, annotation, function definitions. Protocol runs need `device` = cuda.
* **B (L311-333)** loads the 94 files in the Spartan order (`os.listdir` hook) while every file read
  is recorded. Then: the within-study split must be the authors' (2,951 + 756 rows, test rows in the
  order of their released predictions); the rows are regrouped into outer-training rows and the test
  studies of fold F (P3's `lso_split`, same folds as P3, P4, P6); the file and study order is checked
  (P4's check). The per-file frames are deleted (never read again; about 0.6 GB).
* **C (L334-1504)** within-study frames, the authors' module-level shape checks, the model and loop
  definitions. The shape checks draw from the RNG, but nothing there depends on the data, so the
  random state after C is the same in every run. The unused frames (`X_train`, ..., `variables_check`)
  are deleted afterwards (about 0.9 GB). A test checks that no later code reads any deleted name.
* **F** the final `cross_validation_training(...)` call, with runtime hooks:
  * `KFold` -> `StudyKFold`: validation = study group 2 of 5 (the copy's `DESIRED_FOLD = 2`; no
    override needed). The final scoring also checks these rows against P6's `group_folds` rule.
  * `make_graph` (once, inner-train rows): node-order check first (the CpG columns, the annotation
    rows and the `x_seq` rows must be one order), RAM wait, then the row-blocked builder (same edges).
    Arms: `real`, `none` (no edges), `rewired` (optional, P3's double-edge swap).
  * The degree function -> P3's stand-in: one pass start over the training loader (the authors'
    function does this, and it draws from the torch RNG), then the authors' degree vector of the REAL
    graph. Every arm gets the same PNA constants (the authors' function fails on an empty graph).
  * `HierarchicalNet`: before construction the torch RNG state must equal the state after C plus one
    DataLoader draw (the P3 bug of 08:01 cannot recur); the float64 sum and sha256 of the initial
    parameters and the RNG hashes are logged and, in protocol runs, must equal `init_reference.json`.
    The class's `__init__` calls `super(HierarchicalNet, self)`, which reads the global name, so the
    wrapper puts the real class back under that name while it builds the model.
  * Training as released: Adam (lr 8e-5, weight decay 6e-4), MSE, batch size 1, `ReduceLROnPlateau`
    on validation MAE (factor 0.4, patience 4). Stop at 100 epochs or after 20 epochs without a better
    validation MAE (the code runs 150). Validation and test are labelled by loader identity. The
    authors' rule (validation improves and test < 5.5) is logged as `their_rule_saved`; their file
    `cv_fold2_best_model.pth` is written but never read; their lowest-test file and their resume file
    `cv_fold2_checkpoint.pth` are never written. A best epoch of 90 or later is flagged `possibly_capped`.
  * Stall rule (P5: 10 epochs): training R2 <= 0 in each of epochs 1-10 stops the run before epoch 11
    with exit code 3 and `stalled_f<F>_<arm><tag>.json` (the R2 history; no predictions). A stalled run
    is not resumed (exit 3 again); a rerun covers every arm of that fold, is recorded in section 8, and
    uses `--tag`.
  * Every new epoch prints `[local] epoch k: train loss ... train R2 ... val MAE ... test MAE ...` and
    `Epoch k/1000, Loss: ..., MAE: ..., MSE: ..., R2: ...`, both with the training R2 at full
    precision (3e-05 must not print as 0.0000). The second one is the format the queue's existing stall
    check reads (GraphAge and RelAge print it; graphage-seq prints `  Train - Loss: ...`). Replayed
    epochs print neither, so a resumed run never repeats a line in the queue's log. stdout is line
    buffered.
* **Interrupted loop.** The authors' loop catches `KeyboardInterrupt` (L1473-1475) and returns. If it
  returns before the runner's stop (and before its 150 epochs), the runner raises an error: no
  predictions, no summary, and `ours_last.pth` stays the resume point (`--resume` continues). Protocol
  runs without a stop reason are never scored.
* **Resume.** Our `ours_last.pth` (model, optimizer, scheduler, epoch, history, RNG states including
  CUDA, best epoch and its sha256, one record per process) replaces the authors' resume, which restores
  no RNG state and would bring its own `deg`. `--resume` replays finished epochs from the stored history
  (no compute, no loader pass, no saves), then restores everything at the next epoch; toy test: 4 + 3
  epochs == 7. A new best is written as `ours_best_val.next.pth`, then `ours_last.pth` (with its sha256),
  then renamed over `ours_best_val.pth`; a resume finishes a pending rename when the staged file is the
  recorded one and deletes it otherwise, so a stop between the saves no longer leaves an unresumable
  pair. Each process (PID, start time, copy and module hashes, versions, epochs it trained) is listed
  under `processes` in `ours_last.pth` and in the summary.
* **Final scoring.** `ours_best_val.pth` (first minimum of validation MAE) is scored with the authors'
  own `test_hierarchical`, validation then test; the returned truths must equal the captured ages, the
  PNA buffers must be the stand-in's, and in protocol runs the rescored MAE must be within 0.01 years of
  the logged one.

**The init reference (once, before any protocol run).** `--init-check within` runs the authors'
within-study path unchanged (their `KFold` fold 2, their degree function, the real graph), stopped at
model creation. It checks P3's stand-in against the authors' degree function on the real training
loader (same result, same RNG state afterwards), the 4,635,140 edges and the released test order, and
writes `results/third_party/graphage_seq_lso/init_reference.json`: parameter sum and sha256, sha256 of
the post-C CPU RNG state and of the CUDA RNG state, device, versions, and the sha256 of the copy and
the six modules (LF). Initial weights depend only on the CPU stream, but on a GPU the encoder check in
C draws dropout from CUDA, so the reference must be recorded on this GPU (a CPU run differs). Protocol
runs stop (exit code 4) if the reference is missing, if the copy or a module changed since it was
written, if the torch, PyG or CUDA version differs, or if the initial weights or RNG hashes differ;
smoke runs only log the comparison. It refuses to overwrite an existing reference; a regenerated
reference goes in section 8.

**Outputs** in `results/third_party/graphage_seq_lso/` with P3's names and columns:
`predictions_f<F>_<arm><tag>.csv.gz` (fold, arm, sample, dataset, age, pred, split in {val, test},
epoch), `train_log_f<F>_<arm><tag>.csv` (P3's columns, then train MAE/MSE/R2, validation and test
MSE/R2, train/val/test seconds), `summary_f<F>_<arm><tag>.json` (P3's keys plus `within_split_check`,
`init_check`, `degree`, `pna_buffers`, `file_order`, `provenance`, `stall_rule`, `possibly_capped`,
`frames_deleted`, `best_checkpoint`, `processes`, `timing`). Run folders:
`<scratchpad>/third_party_runs/graphage_seq_lso[_smoke]_f<F>_<arm><tag>/` (checkpoints, the authors'
CSVs, `log.txt` with warnings and tracebacks). Guards as P4: no overwrite of a finished run (`--resume`
only reports it, `--resume --rescore` scores it again), `--resume` needed for a folder with
checkpoints, a refused `cv_fold2_checkpoint.pth`, RAM gates (11 GB before the data, 7 GB before the
graph), CUDA for protocol runs. The `.lock` file counts as held only if its PID is a live python
process running this runner for the same fold and arm (or `--init-check`); any other lock is removed
as stale (a PID can be reused after a reboot). Any non-protocol setting makes a smoke run whose
outputs stay in its run folder (nothing goes to `results/`); a smoke run prints a timing estimate.

Exit codes: 0 done (or already finished); 3 stalled; 4 init check failed (missing or different
reference, copy/module/version drift); 5 a condition a retry cannot fix (no CUDA or the wrong device,
a copy that is not the pinned one, an unresumable best/last checkpoint pair, a rescored MAE more than
0.01 years off the log). Other non-zero codes are errors that `--resume` may fix (an interrupted loop,
a RAM wait that timed out).

Tests: `tests/test_graphage_seq_lso.py` (22 tests, CPU, about 45 s; the queue's two log checks are
tested as the README defines them, in Git Bash when it is there). The end-to-end tests run the real
pinned copy, unchanged, on toy inputs written by the test (the copy reads its input folders from
`GRAPHAGE_KAGGLE_INPUT` and `GRAPHAGE_ALL_ORGANS4`). Expected cost (design estimate): about 10 GB RAM,
one run at a time and never next to P3 or P4; about 340 s per `real` epoch (about 6 h per run, 10.6 h
at the cap), 1-2.5 min per `none` epoch; 10 runs about 35-75 GPU-h.

Commands (from the repo root):

```
# once, on the GPU (about 3 min, about 10 GB): the init reference
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --init-check within
# smoke + timing (outputs in the run folders only): init hashes must match the reference, PNA constants equal
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm real --max-epochs 1 --max-steps 300 --max-eval 150
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm none --max-epochs 1 --max-steps 300 --max-eval 150
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm real --max-epochs 2 --max-steps 300 --max-eval 150 --resume
# protocol runs, one at a time: f0 real, f0 none, f1 real, ...
C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm real --resume
```

Queue: a self-contained bash script (save it, for example, as `<scratchpad>/run_queue_p5.sh` and start
it after the P4 queue has ended; P5 never runs next to P3 or P4). The runner applies the stall rule
itself: exit code 3 and `stalled_*.json` are the signal. The two log checks are only a backup, used
if a run were still training more than about 10 minutes after its first 10 epoch lines all showed
R2 <= 0. Exit codes 3, 4 and 5 stop the queue; other failures are retried with `--resume` after 10
minutes (3 tries per run).

```
#!/bin/bash
S="/c/Users/Leonardo/AppData/Local/Temp/claude/G--My-Drive-Education-Stanford-CS224W---Machine-Learning-with-Graphs-Projects-Agent/69d62b77-5614-4c4b-999e-1350c3f6b80d/scratchpad"
# the clone, never the Drive Agent archive (a read-only archive since 2026-10-23)
cd "/c/Users/Leonardo/Documents/CS224W-Epi-Clock" || exit 1
PY=C:/venvs/cs224w/Scripts/python.exe
OUT=results/third_party/graphage_seq_lso
export PYTHONUNBUFFERED=1
free_gb() { powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" | tr -d '\r'; }
wait_ram() { while [ "$(free_gb)" -lt "$1" ]; do echo "$(date +%T) free $(free_gb) GB < $1, waiting 10 min"; sleep 600; done; }
# backup log checks: exit 0 if the first N such lines exist and every R2 is <= 0
stalled() {
  grep -aE "^Epoch [0-9]+/1000, Loss" "$1" 2>/dev/null | head -"$2" | sed -E 's/.*R2: (-?[0-9.eE+-]+).*/\1/' |
    awk -v N="$2" 'BEGIN{n=0; pos=0} {n++; if ($1 > 0) pos=1} END{exit (n>=N && pos==0) ? 0 : 1}'
}
stalled_p5() {
  grep -aE '^\[local\] epoch [0-9]+: ' "$1" 2>/dev/null | head -"$2" | sed -E 's/.*train R2 (-?[0-9.eE+-]+).*/\1/' |
    awk -v N="$2" 'BEGIN{n=0; pos=0} {n++; if ($1 > 0) pos=1} END{exit (n>=N && pos==0) ? 0 : 1}'
}
kill_run() {
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'run_graphage_seq_lso.py --lso-fold $1 --arm $2' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
}
run_p5() {  # fold arm -> 0 done, 1 failed 3 times, 2 stalled, 3 init check failed, 4 fatal (exit 5)
  local f=$1 arm=$2 summary="$OUT/summary_f$1_$2.json" stall="$OUT/stalled_f$1_$2.json" log="$S/q_p5_f$1_$2.log"
  for try in 1 2 3; do
    [ -f "$summary" ] && return 0
    [ -f "$stall" ] && { echo "STALL: $stall exists"; return 2; }
    wait_ram 12
    echo "P5 f$f $arm try $try start $(date) (free $(free_gb) GB)"
    $PY third_party/run_graphage_seq_lso.py --lso-fold $f --arm $arm --resume >> "$log" 2>&1 &
    local pid=$! backup=0
    while kill -0 $pid 2>/dev/null; do
      sleep 120
      if stalled "$log" 10 || stalled_p5 "$log" 10; then
        backup=$((backup + 1))
        if [ $backup -ge 5 ] && kill -0 $pid 2>/dev/null && [ ! -f "$stall" ]; then
          echo "STALL (log backup; the runner did not stop itself): P5 f$f $arm $(date)"; kill_run $f $arm; return 2
        fi
      fi
    done
    wait $pid; local rc=$?
    echo "P5 f$f $arm try $try exit $rc $(date)"
    case $rc in
      3) echo "STALL: P5 f$f $arm $(date)"; return 2 ;;
      4) echo "INIT CHECK FAILED: P5 f$f $arm $(date)"; return 3 ;;
      5) echo "FATAL (a retry cannot fix it): P5 f$f $arm $(date)"; return 4 ;;
    esac
    [ -f "$summary" ] && return 0
    [ -f "$stall" ] && return 2
    sleep 600
  done
  return 1
}
echo "P5 queue start $(date)"
for f in 0 1 2 3 4; do
  for arm in real none; do
    run_p5 $f $arm; rc=$?
    [ $rc -ge 2 ] && { echo "P5 queue stopped (rc $rc) $(date)"; exit $rc; }
    [ $rc -eq 1 ] && echo "P5 f$f $arm failed 3 times $(date)"
  done
done
echo "P5 queue done $(date)"
```

### Training time on this machine (not run to the end)

`run_graphage.py --mode train-timing` and `run_graphage_seq.py --mode train-timing`:
200 training steps of epoch 1 and 100 samples of each evaluation, batch size 1 as
in the originals. The GPU was shared with other jobs, so these are upper-end numbers.

| | GraphAge | graphage-seq |
|---|---|---|
| Train step (median) | 0.074 s | 0.117 s |
| Eval per sample | 0.031 s | 0.045 s |
| Epoch (2,361 train + 1,346 eval) | ~3.6 min | ~5.6 min |
| 150 epochs (original setting) | **~9.0 h** | **~14.0 h** |
| Setup (graph, loaders, degree) | ~1 min | ~1 min |
| GPU memory, peak allocated / reserved | 2.31 / 2.76 GB | 2.64 / 3.20 GB |
| Process RAM at end | ~8.3 GB | ~8.0 GB |

graphage-seq split check: with the recovered Spartan order, the 756 test rows
come out in exactly the order of the authors' released prediction files, so a
full run here would use their exact split and graph (4,635,140 edges).

### Open issues

* GraphAge's exact training graph could not be rebuilt (Kaggle file order not
  recovered; see "Order search"). Their analysis notebook loads it from a Kaggle
  dataset that is not public (`explanation-of-threshold-0-7-fold-2/edge_index (1).npy`,
  `edge_attr (1).npy`); asking the authors for these two files would allow an
  exact check. Otherwise the retrained GraphAge (~9 h, Spartan order) gives a
  self-consistent number on a known graph.
* Each run's process reaches about 8.0-8.3 GB RAM (three loaders of 20,318-node
  graphs plus the data frames), slightly above our 8 GB guideline. The runners now
  record the peak working set.
* The `--graph original` path (authors' dense `make_graph`, ~20 GB RAM) was not
  run on the full data; equality with the blocked version is tested on toy data
  with the authors' own function.
* The unhealthy case study and GNNExplainer parts of the notebook were not run.
