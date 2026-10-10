# Third-party code: GraphAge and graphage-seq

This folder holds our small scripts that run the original code of two GNN
epigenetic-clock papers on this machine. **The authors' code is not copied into
this repo.** Their repos are cloned to `../Data/external/code/` (outside git),
and the patched working copies we run are written next to the clones.

## Provenance and permission

| | GraphAge | graphage-seq (Li et al.) |
|---|---|---|
| Paper | Ahmed et al., PNAS Nexus 2025 | Li et al. 2026, arXiv 2605.10541 |
| Repo | https://github.com/bojack-horseman91/GraphAge | https://github.com/yaoli2022/graphage-seq |
| Commit cloned (HEAD, 2026-10-10) | `0dd3f373ead947e771ad7e66d4a68838c73d57f5` | `f65fb8c3943cf5743ceb5cc0ac233fe41047e83f` |
| Main code | `graphage-final-version-for-result-and-explanation.ipynb` | `graphagewithseq_no_cnn.py` |
| Result files used | notebook outputs (cells 86, 163, 166, 168, 182) | commit `7dd72fe3e22e67ec317b1de81d1651f08ad99223` (`checkpoint_seq_no_CNN/*`, `baselines/*_predictions.csv`) |
| License file | none | none |
| Permission | Both authors agreed by email to Leonardo on 2026-10-10 (per Leonardo) that we may run and test their code. | same |

Because neither repo has a license, we keep their code out of our repo and our
reports, and only describe and cite it.

Kaggle inputs of the GraphAge notebook (public datasets, no login), in
`../Data/external/`, each with a `manifest.json` (url, Kaggle dataset/version id,
size, sha256, date):

| Notebook input `/kaggle/input/...` | Kaggle dataset | Kaggle ids (dataset/version) | Local folder |
|---|---|---|---|
| `all-organs4` | salehsakibahmed/all-organs4 | 4928220 (1 version) | `kaggle_all_organs4/` (downloaded earlier) |
| `checkpoint` | sakibahmedthesis/checkpoint | 5202985 / 8828066 | `graphage_kaggle/checkpoint/` (zip removed, weights kept) |
| `cpgsite-info` | salehsakibahmed/cpgsite-info | 4700988 / 7986168 | `graphage_kaggle/cpgsite-info/` |
| `graph-age` | sakibahmed91/graph-age | 4426545 / 7603571 | `graphage_kaggle/graph-age/` |
| `graph-age-images` | sakibahmed91/graph-age-images | 5330362 / 8855084 | `graphage_kaggle/graph-age-images/` |

All dataset/version ids match the notebook's own `metadata.kaggle.dataSources`.
Every `.pkl` and `.pth` file was scanned with `scan_graphage_pickles.py` before
loading (globals: only pandas/numpy data classes, and torch tensor rebuild
helpers for the checkpoints), and both checkpoints load with
`torch.load(..., weights_only=True)`. Not available: `unhelathy-dataset`
(case-study samples) and `check-point-for-cv`; they are not among the authors'
public Kaggle datasets.

## Files

| File | What it does |
|---|---|
| `graphage_seq_history_metrics.py` | Reads Li et al.'s released predictions and per-epoch log from commit 7dd72fe (`git show`), recomputes the metrics, and finds the epoch picked by each selection rule. |
| `fetch_graphage_kaggle.py` | Downloads the Kaggle inputs above and writes the manifests. |
| `scan_graphage_pickles.py` | Lists the globals each downloaded pickle would import, without unpickling. |
| `recover_file_orders.py` | Recovers the study-file order each original run used (see "File order" below). |
| `make_local_copies.py` | Writes the working copies and their `CHANGES.json` from the pinned clones. |
| `local_patches.py` | Runtime helpers: row-blocked `make_graph`, `os.listdir` order, `plt.show` that saves figures, RAM checks. |
| `run_graphage.py` | Runs the GraphAge working copy cell by cell (`--mode infer` or `--mode train-timing`). |
| `run_graphage_seq.py` | Starts the graphage-seq training run as written, times 200 steps, stops. |
| `compare_graphage_runs.py` | Puts the GraphAge inference runs (one per file order) side by side: edges, edge overlap, metrics, prediction shifts. |
| `../tests/test_third_party_graph.py` | Checks that the blocked `make_graph` gives exactly the authors' edges (order and attributes), for both codes. |

Outputs go to `results/third_party/` (small CSV/JSON). Files the authors' code
writes to its working directory (checkpoints, `ytest.npy`, `edge_index.npy`,
figures, logs) go to a run folder outside Drive (`--run-dir`, default
`%TEMP%/cs224w_third_party/`).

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

Runtime hooks added by the runners (no source edits; see `local_patches.py`):

* `make_graph` -> row-blocked version. The original builds five dense
  20,318 x 20,318 matrices at once (about 17 GB peak); the blocked version uses
  the same `np.corrcoef` call and the same edge rule on 1,024 rows at a time
  (about 5 GB). The test in `tests/test_third_party_graph.py` runs the authors'
  original function (read from the clones) and checks identical `edge_index` and
  `edge_attr`. `--graph original` runs the authors' function instead (needs ~20 GB free).
* `os.listdir(all_organs)` returns a chosen order while the data-loading code runs.
* `plt.show()` saves and closes the figures (stands in for Jupyter's inline backend).
* GraphAge runs as cells in one namespace; `--mode train-timing` sets the
  notebook's own flags `I_want_to_train=True`, `I_want_to_see_the_best=False` and
  skips the inference-only cells 166, 168, 169, 181, 182.
* Timing only: `train`/`test` (GraphAge) and `train_hierarchical`/`test_hierarchical`
  (graphage-seq) run on the first 200 / 100 samples of epoch 1, then the run stops.

## File order (important for exact reproduction)

Both codes read the 94 study files with `os.listdir`. The per-study 80/20 split
does not depend on the order, so the 756 test samples are the same on every
machine. But the order decides which training rows land in KFold fold 2, and so
the validation set and the rows used to build the co-methylation graph.

* Windows (this machine): alphabetical.
* Spartan (Li et al.): recovered exactly from the sample IDs in their released
  prediction files -> `results/third_party/file_orders/spartan_graphage_seq.txt`.
* Kaggle (GraphAge): only the first study (E-GEOD-53740) and the last study
  (E-GEOD-56553) are known, from the printed test IDs in notebook cell 86. The
  rest is not recoverable (Kaggle mounts list files in hash order).
  `kaggle_like_<i>.txt` are three random orders with that first and last study. So our
  GraphAge graph can differ slightly from theirs. Two checks show how close it is:
  the edge count (notebook: 4,558,878) and the PNA degree buffers stored in the
  checkpoint (`avg_deg_lin` = 10126.249023, a fingerprint of the training graph).

## How to rerun

From the repo root (`Agent/`), with `PY=C:/venvs/cs224w/Scripts/python.exe`:

```
# clones (outside git; full history for graphage-seq)
git clone https://github.com/yaoli2022/graphage-seq.git ../Data/external/code/graphage-seq
git -c core.longpaths=true clone https://github.com/bojack-horseman91/GraphAge.git ../Data/external/code/GraphAge
#   (on Google Drive, clone GraphAge to a local folder first and copy it: Drive's desktop.ini
#    files in .git/refs break the clone; delete .git/**/desktop.ini if git complains)

$PY third_party/graphage_seq_history_metrics.py        # graphage-seq numbers from git history
$PY third_party/fetch_graphage_kaggle.py               # Kaggle inputs + manifests
$PY -I third_party/scan_graphage_pickles.py            # pickle scan (must print 0 failed)
$PY third_party/recover_file_orders.py                 # file orders
$PY third_party/make_local_copies.py                   # working copies + CHANGES.json
$PY -m pytest -q tests/test_third_party_graph.py       # blocked graph == original graph
$PY third_party/run_graphage.py --mode infer --order windows      # ~4 min each
$PY third_party/run_graphage.py --mode infer --order spartan
for i in 0 1 2; do $PY third_party/run_graphage.py --mode infer --order results/third_party/file_orders/kaggle_like_$i.txt; done
$PY third_party/compare_graphage_runs.py
$PY third_party/run_graphage.py --mode train-timing --order windows
$PY third_party/run_graphage_seq.py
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
* 151 of the 756 test samples are newborns (age 0) with errors near 0.1 years.
  Without them, MAE is 3.89.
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
  reproduces the training graph: the PNA degree buffers never match the
  checkpoint's (`avg_deg_lin` 10118-10159 vs 10126.249).
* The graph is unstable: edge sets from two valid orders share only 58-91% of
  edges (Jaccard), and the edge count ranges from 3.95 M to 4.73 M.
* The model is very sensitive to the graph: the same checkpoint's predictions
  for the same sample move by 1.2-5.9 years on average between orders, and
  test MAE ranges 3.43-4.35. The most likely reason we do not get 3.207 is that
  it needs the exact Kaggle graph, which cannot be rebuilt. The `PNAConv` and
  degree-scaler source is identical in PyG 2.5.3 (the latest release when the
  notebook ran, Aug 2024) and 2.8 (here), and all inputs match the notebook's
  Kaggle dataset versions, so we found no other difference.
* Our "val MAE" is not comparable to the notebook's: with another order, most of
  our fold-2 validation rows were training rows of the original run.

### Training time on this machine (not run to the end)

`run_graphage.py --mode train-timing` and `run_graphage_seq.py`: 200 training
steps of epoch 1 and 100 samples of each evaluation, batch size 1 as in the
originals. The GPU was shared with other jobs, so these are upper-end numbers.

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

* GraphAge's exact training graph cannot be rebuilt (Kaggle file order unknown).
  Their analysis notebook loads it from a private Kaggle dataset
  (`explanation-of-threshold-0-7-fold-2/edge_index (1).npy`, `edge_attr (1).npy`);
  asking the authors for these two files would allow an exact check. Otherwise a
  retrained GraphAge (~9 h) gives a self-consistent number on our graph.
* Each run's process reaches about 8.0-8.3 GB RAM (three loaders of 20,318-node
  graphs plus the data frames), slightly above our 8 GB guideline.
* The `--graph original` path (authors' dense `make_graph`, ~20 GB RAM) was not
  run on the full data; equality with the blocked version is tested on toy data
  with the authors' own function.
* The unhealthy case study and GNNExplainer parts of the notebook were not run.
