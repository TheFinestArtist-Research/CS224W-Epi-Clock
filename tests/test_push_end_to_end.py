"""End-to-end test of the GNN push (S0): every component in order, on the toy world.

One test runs the real code of each S0 component on the golden toy world of tests/golden_c0.py
(15 cohorts x 16 samples, 300 CpGs, lso_s0 and lso_s1 with 5 outer folds each). The data are
synthetic, everything runs on the CPU, and every path is in a temporary folder:

1. C9: ``push_grid.py`` writes a tiny grid in its real format. Its range table and family sizes
   are cut down (``TOY_SIZES``, ``toy_nn_ranges``): G1 3 + G3 2 = 5 GNN configs, 5 MLP and 5
   matched ElasticNet configs, 1 LightGBM config and 3 rows per sec_ family. Every push knob
   has a non-default value in some config, and every config runs with it.
2. C4: sealed inner runs of ``train_gnn.py --val-only``: the MLP (S1), G1 and G3 with the four
   primary graph arms (S2), LightGBM (S2) and sec_signed (S3, --label-secondary), 2 or 3 epochs.
   The primary families run on lso_s0 and lso_s1, folds 0-4, rotations 0-2. LightGBM and
   sec_signed run on fold 0 of both fold seeds only: neither gives a clock of the nested test.
3. C8: ``matched_enet.py`` (S1) on the same units (the same va rows, bitwise).
4. C3 and C10: ``push_registry.py collect`` and ``push_select.py``: the gate (with the real
   0.30 margin, G1 fails and the ElasticNet-anchored G3 passes, so the push goes), the nested
   candidates and the winners, checked by hand from scores_unit.csv and gate.csv. S4: the
   --fold-models files of ``push_select.py --write-fold-models s4`` (reps 1-2 of each GNN and
   MLP per-fold winner on its own fold unit and of each shortlisted config on every fold unit),
   one run per file with the command line it printed. The registry and the selection are written
   again (the winners stay), every fold unit gets its w, checked by hand from the inner
   predictions, and the frozen R* and its w are chosen.
5. F2: the S5 --fold-models files of ``push_select.py --write-fold-models s5`` (each GNN winner
   with its four arms, each MLP winner, the frozen R* with its four arms), then the
   ``push_select.py --freeze`` command it printed writes freeze_F2.json through push_io's writer.
6. C4 and C8 S5 runs (--outer-after-f2) of the frozen winners and of the frozen R*, with the
   command lines that step 5 printed. The frozen R* runs on lso_s0 and lso_s1 here (the toy
   world has no other fold seeds; lso_s0-s9 in the push).
7. C11: ``push_score.py`` on the S5 runs and a synthetic 10k-CpG ElasticNet bar: the primary
   test on all 10 (fold seed, fold) units, df 9, and the descriptive frozen R* (--frozen-run).
8. C12: the queue runs every job of steps 2-6 with a fake runner (no training). Each command
   line it builds (with its own flags, an exit-6 and an exit-5 retry, and an S5 exit 6 that is
   not retried) parses with the real parser of its script and gives the arguments of the run
   above.

It also checks that no file written before the freeze holds an outer-test column or a SampleID
of its unit's outer test fold, that the rotation-0 va predictions of every S5 run equal those of
the inner runs (bitwise on the CPU), that every fit row has val_mae_cohort_xsel (finite where va
has two cohorts), and that the grid has the same number of configs per clock type.

Toy settings: garbage collection after each fit and fsync are skipped (speed only; they change no
output).
Git is replaced by its test seams (``push_io.git_state``, ``train_gnn.s5_git_facts``,
``matched_enet.git_tracked``, ``push_score``'s
``code_changed_since`` and ``uncommitted``, ``push_queue``'s worktree checks).

Run from the repo root (CUDA hidden)::

    python -m pytest tests/test_push_end_to_end.py -q
"""

import contextlib
import gc
import gzip
import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import golden_c0  # noqa: E402
import sealed_toy as st  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:The given NumPy array is not writable",
                                        "ignore:`torch.jit.script` is deprecated",
                                        "ignore:results/qc/cohorts.json not found")

COMMIT = st.FAKE_GIT["commit"]
SEEDS, FOLDS = ("0", "1"), ("0", "1", "2", "3", "4")
UNITS = ["--seeds", *SEEDS, "--folds", *FOLDS]
FEW = ["--seeds", *SEEDS, "--folds", "0"]                 # LightGBM and the sec_ family
COMMON = ["--device", "cpu"]
# Family sizes of the toy grid: 5 configs per clock type of the nested test.
TOY_SIZES = {"G1": 3, "G3": 2, "mlp": 5, "enet": 5, "lgbm": 1, "sec_signed": 3, "sec_ageadj": 3}
TOY_READOUTS = {"full": (0, 0), "rank2": (2, 0), "mlp4": (0, 4)}
# Knobs that must have a non-default value in some config of the runs.
PUSH_KNOBS = ("huber", "cohort_weight", "cosine", "noise", "skip_l1", "skip_wd", "skip_init", "rank",
              "readout_hidden", "mlp_width", "mlp_depth", "lap_pe", "lgbm_leaves", "lgbm_lr", "lgbm_colsample",
              "lgbm_rounds")
# The family of each inner run of steps 2-3 (by the key of its --out-tag, _xx_<key>).
FAMILY_OF = {"s1_enet": "enet", "s1_mlp": "mlp", "s2_g1": "G1", "s2_g3": "G3", "s2_lgbm": "lgbm",
             "s3_signed": "sec_signed"}
REAL_ARM = {"gnn": "comethyl", "mlp": "none", "enet": "none"}
BLEND_ARM = {"H_star": "comethyl", "H_MLP": "none"}

# The fake queue job: it records its argv and exits with the planned code of its --out-tag.
FAKE_JOB = '''"""Fake push job (tests/test_push_end_to_end.py): records argv, exits as planned."""
import json
import os
import sys
from pathlib import Path

argv = sys.argv[1:]
tag = argv[argv.index("--out-tag") + 1]
calls = Path(os.environ["E2E_CALLS"])
n = len(list(calls.glob(tag + "__*.json")))
plan = json.loads(Path(os.environ["E2E_PLAN"]).read_text()).get(tag, [0])
(calls / f"{tag}__{n + 1}.json").write_text(json.dumps({"script": sys.argv[0], "argv": argv}))
sys.exit(plan[min(n, len(plan) - 1)])
'''


# ---------------------------------------------------------------------------------------------
# The toy grid (C9)


def toy_nn_ranges(pg) -> dict:
    """push_grid's network range table with toy levels: few epochs, k 30, hidden 8, and a
    non-default level of every knob (cosine is always on, so patience = epochs)."""
    levels = {"anchor": ("residual", "skip_init"), "arch": pg.GNN_ARCHS, "k": (30,), "hidden": (8,),
              "layers": (2, 3), "readout": ("rank2", "mlp4"), "lap_pe": (2,), "lr": (1e-3, 3e-3),
              "weight_decay": (1e-4,), "res_lr": (1e-3,), "res_weight_decay": (1e-2,), "dropout": (0.2,),
              "batch": (64,), "cosine": (1,), "epochs": (2, 3), "patience": (2,), "res_patience": (2,),
              "huber": (1.0,), "cohort_weight": (0.5, 1.0), "noise": (0.1,), "skip_l1": (1e-3,), "skip_wd": (0.0,)}
    assert set(levels) == set(pg.NN_RANGES)
    return {key: pg.Range(levels[key], r.rows, "toy") for key, r in pg.NN_RANGES.items()}


def patch_grid(monkeypatch) -> None:
    """Cut push_grid's range table and family sizes down to the toy grid (fixed at F1b)."""
    import push_grid as pg

    R = pg.Range
    monkeypatch.setattr(pg, "PROVISIONAL", False)
    monkeypatch.setattr(pg, "FAMILY_SIZE", dict(TOY_SIZES))
    monkeypatch.setattr(pg, "CONFIGS_PER_CLOCK", 5)
    monkeypatch.setattr(pg, "READOUTS", dict(TOY_READOUTS))
    monkeypatch.setattr(pg, "NN_RANGES", toy_nn_ranges(pg))
    monkeypatch.setattr(pg, "ENET_RANGES", {"k": R((30,), "enet", "toy"),
                                            "l1_ratio": R((0.1, 0.5, 0.7, 0.9, 0.99), "enet", "toy"),
                                            "max_iter": R((2000,), "enet", "toy"), "n_alphas": R((10,), "enet", "toy")})
    monkeypatch.setattr(pg, "LGBM_RANGES", {"k": R((30,), "lgbm", "toy"), "lgbm_leaves": R((4,), "lgbm", "toy"),
                                            "lgbm_lr": R((0.1,), "lgbm", "toy"),
                                            "lgbm_colsample": R((0.5,), "lgbm", "toy"),
                                            "lgbm_rounds": R((30,), "lgbm", "toy")})


def arm_models(row) -> list[str]:
    """The model names of every arm of a grid row (``push_grid.arm_models``), the real arm first."""
    import push_grid as pg

    cfg = pg.Config(row.family, row.arch, bool(row.residual), row.graph, dict(row.settings), float(row.threshold),
                    int(row.max_degree), row.mirror_of)
    names = pg.arm_models(cfg)
    assert names[0] == row.model
    return names


def check_grid(grids: dict) -> None:
    """Equal config counts per clock type; every push knob non-default in some config that runs;
    cosine rows have patience = epochs; G3 has an enet+ row and a skip_init row."""
    import push_grid as pg
    import train_gnn

    per_clock = {}
    for family, G in grids.items():
        per_clock[pg.CLOCK_OF[family]] = per_clock.get(pg.CLOCK_OF[family], 0) + len(G)
        assert len(G) == TOY_SIZES[family] and G.config_id.is_unique and G.model.is_unique
    assert {c: per_clock[c] for c in pg.NESTED_CLOCKS} == {"gnn": 5, "mlp": 5, "enet": 5}
    ran = pd.concat([grids[f] for f in FAMILY_OF.values()], ignore_index=True)
    defaults = {**train_gnn.PUSH_KNOBS, "lgbm_rounds": train_gnn.build_parser().get_default("lgbm_rounds")}
    for key in PUSH_KNOBS:
        assert any(s.get(key, defaults[key]) != defaults[key] for s in ran.settings), key
    for s in ran.settings:
        if s.get("cosine") == 1:
            assert s["res_patience" if "res_patience" in s else "patience"] == s["epochs"]
    assert {(r.residual, r.settings.get("skip_init", 0)) for r in grids["G3"].itertuples()} == {(True, 0), (False, 1)}


# ---------------------------------------------------------------------------------------------
# Running the components


def s5_facts(frozen_commit, paths) -> dict:
    """train_gnn.s5_git_facts' test seam: HEAD is the frozen commit, clean, every file committed."""
    return {"head": COMMIT, "clean": True, "frozen": frozen_commit, "tracked": {str(p): True for p in paths},
            "ancestor": True, "changed": []}


def train(toy, args: list) -> str:
    """``train_gnn.main()`` with ``args`` on the toy world; returns its stdout."""
    import train_gnn

    pairs = [(train_gnn, "free_gpu_memory", lambda device: None), (train_gnn, "s5_git_facts", s5_facts)]
    return st.run_main(toy.world, toy.tmp, list(args), pairs).stdout


def enet(args: list) -> str:
    """``matched_enet.main(args)`` on the toy world (patched by the ``toy`` fixture); its stdout."""
    import matched_enet

    out = io.StringIO()
    try:
        with golden_c0.one_thread(), contextlib.redirect_stdout(out):
            matched_enet.main(list(args))
    finally:
        gc.collect()                                   # close the memory map of X
    return out.getvalue()


def quiet(fn, *args):
    """Run ``fn(*args)`` without its console output; return its result."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def job(toy, job_id: str, script: str, args: list) -> str:
    """Run one job in this process and keep it for the queue (step 8); returns its stdout."""
    toy.jobs.append((job_id, [f"src/{script}.py", *args]))
    return train(toy, args) if script == "train_gnn" else enet(args)


def select(*args) -> str:
    """push_registry collect, then push_select with ``args``; returns what push_select printed."""
    import push_registry
    import push_select

    quiet(push_registry.main, ["collect"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        push_select.main(list(args))
    return out.getvalue()


def fold_models(stage: str) -> list[tuple[str, list, Path]]:
    """C10 writes the --fold-models files of ``stage`` (``push_select.py --write-fold-models``).
    Returns the runs it prints, as (script, flags, --fold-models file); in S5 its last line is the
    --freeze command with the train_gnn files."""
    import push_select

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        push_select.main(["--write-fold-models", stage])
    lines = out.getvalue().splitlines()
    runs = []
    for line in lines:
        _, found, command = line.partition("python src/")
        if found and not command.startswith("push_select.py"):
            script, _, rest = command.partition(".py ")
            flags, _, path = rest.partition(" --fold-models ")
            runs.append((script, flags.split(), Path(path)))
    if stage == "s5":
        files = [str(p) for script, _, p in runs if script == "train_gnn"]
        assert lines[-1] == "  python src/push_select.py --freeze --fold-models " + " ".join(files)
    return runs


def run_key(script: str, path: Path) -> str:
    """The job key of a run that C10 printed: s4_<family>, s5_<family>, s5_rstar or s5_enet."""
    return "s5_enet" if script == "matched_enet" else path.stem.removeprefix("fold_models_")


def write_enet10k(results: Path, world) -> Path:
    """A synthetic 10k-CpG ElasticNet bar: lso predictions of every sample, fold seeds 0 and 1."""
    rng = np.random.default_rng(7)
    S = world["samples"]
    parts = [pd.DataFrame({"SampleID": S.index, "protocol": "lso", "seed": s, "fold": world["folds"][f"lso_s{s}"],
                           "pred": S.Age.to_numpy() + rng.normal(0, 6, len(S)), "age": S.Age.to_numpy()})
             for s in (0, 1)]
    folder = results / "elasticnet"
    folder.mkdir(parents=True)
    pd.concat(parts).to_csv(folder / "predictions.csv.gz", index=False)
    (folder / "config.json").write_text(json.dumps({"top_k": 10000, "quick": False}))
    return folder / "predictions.csv.gz"


# ---------------------------------------------------------------------------------------------
# Checks


def read_csv_text(path: Path) -> pd.DataFrame:
    """A CSV or CSV.gz file as strings (the written text)."""
    with (gzip.open(path, "rt") if path.name.endswith(".gz") else open(path)) as fh:
        return pd.read_csv(fh, dtype=str, keep_default_na=False)


def check_sealed(root: Path, world) -> int:
    """No file under ``root`` holds a test-like column or a SampleID of its unit's outer test
    fold (every file with SampleIDs is a per-unit file). Returns the number of CSV files."""
    import push_io

    F = world["folds"]
    te = {(s, f): set(F.index[F[f"lso_s{s}"] == f]) for s in (0, 1) for f in range(5)}
    n = 0
    assert not (root / "outer").exists() and not (root / "score").exists()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        assert not p.name.startswith(("outer_", "predictions")), p
        if not p.name.endswith((".csv", ".csv.gz")):
            continue
        T = read_csv_text(p)
        push_io.check_columns(T.columns)
        if "SampleID" in T.columns:
            m = push_io.UNIT_RE.match(p.name.split(".")[0])
            assert m is not None, p
            assert not set(T.SampleID) & te[(int(m[1]), int(m[2]))], p
        n += 1
    return n


def inner_table(folders) -> pd.DataFrame:
    """Every inner prediction of some run folders as text, with its unit."""
    import push_io

    parts = []
    for d in folders:
        for p in sorted((d / "inner").glob("*.csv.gz")):
            s, f, r = map(int, push_io.UNIT_RE.match(p.name.split(".")[0]).groups())
            parts.append(read_csv_text(p).assign(fold_seed=s, fold=f, rotation=r, run=d.name))
    return pd.concat(parts, ignore_index=True)


def check_xsel(fits: pd.DataFrame) -> None:
    """Every ok fit row has val_mae_cohort_xsel: finite where its va rows have two cohorts or
    more, NaN (no half to choose on) otherwise."""
    ok = fits[fits.status == "ok"]
    two = pd.to_numeric(ok.n_val_cohorts) >= 2
    xsel = pd.to_numeric(ok.val_mae_cohort_xsel)
    assert two.any()
    bad = ok[two & ~np.isfinite(xsel)]
    assert bad.empty, sorted(set(bad.model))
    assert xsel[~two].isna().all()


def check_winners(sel: Path) -> None:
    """winners.csv by hand from scores_unit.csv and gate.csv: per fold unit and clock, the rep-0
    real-arm config with the lowest unit score (then pooled MAE, then config_id) among the configs
    complete there; GNN configs only of the families that pass the per-unit gate there, or of
    every GNN family where gate.csv flags the gate fallback."""
    U = pd.read_csv(sel / "scores_unit.csv", dtype={"config_id": str, "reps": str})
    G = pd.read_csv(sel / "gate.csv")
    W = pd.read_csv(sel / "winners.csv", dtype={"config_id": str})
    for w in W.itertuples():
        g = G[(G.gate == "per_unit") & G.family.isin(["G1", "G3"]) & (G.fold_seed == w.fold_seed) & (G.fold == w.fold)]
        assert len(g) == 2 and set(g.decides) == {"nested_candidates"}
        fallback = bool(g.gate_fallback.any())
        c = U[(U.clock == w.clock) & (U.arm == REAL_ARM[w.clock]) & (U.reps == "0") & U.complete
              & (U.fold_seed == w.fold_seed) & (U.fold == w.fold)]
        if w.clock == "gnn":
            c = c[c.family.isin(set(g.family) if fallback else set(g[g.passes].family))]
        best = c.sort_values(["val_mae_cohort", "val_mae_pooled", "config_id", "family"]).iloc[0]
        assert (w.config_id, w.family, w.n_candidates) == (best.config_id, best.family, len(c))
        assert bool(w.gate_fallback) == (fallback and w.clock == "gnn") and w.status == "ok"


def check_blend(sel: Path, inner: pd.DataFrame, rows_dir: Path) -> None:
    """blend_w.csv by hand from the inner predictions: at each fold unit, H(w) = w x clock (the
    mean of reps 0-2 in years) + (1 - w) x the matched ElasticNet winner (rep 0); its unit score
    (the mean over the unit's cohorts of their MAE) at the chosen w is the lowest of the w grid."""
    import push_select

    B = pd.read_csv(sel / "blend_w.csv", dtype={"clock_config_id": str, "enet_config_id": str})
    P = inner.assign(pred=inner.pred.astype(float), rep=inner.rep.astype(int))
    for b in B.itertuples():
        unit = P[(P.fold_seed == b.fold_seed) & (P.fold == b.fold)]
        c = unit[(unit.config_id == b.clock_config_id) & (unit.arm == BLEND_ARM[b.blend])]
        assert c.groupby(["rotation", "SampleID"]).rep.apply(lambda r: sorted(r) == [0, 1, 2]).all()
        c = c.groupby(["rotation", "SampleID"]).pred.mean()
        e = unit[(unit.config_id == b.enet_config_id) & (unit.arm == "none") & (unit.rep == 0)]
        e = e.set_index(["rotation", "SampleID"]).pred
        rows = pd.concat([read_csv_text(rows_dir / f"s{b.fold_seed}_f{b.fold}_r{r}.csv").assign(rotation=r)
                          for r in (0, 1, 2)]).set_index(["rotation", "SampleID"])
        assert set(c.index) == set(e.index) == set(rows.index)
        e, rows = e.loc[c.index].to_numpy(), rows.loc[c.index]
        age = rows.age.astype(float).to_numpy()
        scores = [pd.Series(np.abs(w * c.to_numpy() + (1 - w) * e - age)).groupby(rows.cohort.to_numpy()).mean().mean()
                  for w in push_select.W_GRID]
        chosen = scores[push_select.W_GRID.index(b.w)]
        assert chosen <= min(scores) + 1e-9 and abs(chosen - b.val_mae_cohort) < 1e-9 and b.status == "ok"


def check_queue(toy, monkeypatch) -> None:
    """Run every job through push_queue with a fake runner and parse its command lines.

    The fake worktree holds the frozen F2 files (the queue checks them for the S5 jobs). One
    inner job stops with exit 6 (retried with --resume and half the eval batch), one with exit 5
    (retried with --resume), and one S5 job with exit 6 (not retried: F2 froze its predictions).
    """
    import matched_enet
    import push_queue as pq
    import push_registry
    import train_gnn

    wt, calls = toy.tmp / "wt", toy.tmp / "calls"
    for d in (wt / "src", calls):
        d.mkdir(parents=True)
    for name in ("train_gnn.py", "matched_enet.py"):
        (wt / "src" / name).write_text(FAKE_JOB)
    dst = wt / "results" / "dev_lk_push"
    dst.mkdir(parents=True)
    for name in ("freeze_F2.json", "registry.csv"):
        shutil.copy2(toy.root / name, dst / name)
    shutil.copytree(toy.root / "selection", dst / "selection")
    s5_gnn = next(a[a.index("--out-tag") + 1] for _, a in toy.jobs if "--outer-after-f2" in a and "train_gnn" in a[0])
    plan = {"_xx_s2_g1": [6, 0], "_xx_s1_mlp": [5, 0], s5_gnn: [6, 0]}
    (toy.tmp / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setenv("E2E_CALLS", str(calls))
    monkeypatch.setenv("E2E_PLAN", str(toy.tmp / "plan.json"))
    jobs_file = toy.tmp / "jobs.csv"
    pd.DataFrame([{"job_id": j, "lane": "A", "argv": json.dumps(a)} for j, a in toy.jobs]).to_csv(
        jobs_file, index=False, lineterminator="\n")
    q = pq.Queue(jobs_file, wt, COMMIT, toy.tmp / "logs", name="e2e", poll=0.01, start_gap=0, allow_outer=True,
                 python=sys.executable)
    assert quiet(q.run) == 0

    parsers = {"train_gnn": train_gnn.build_parser(), "matched_enet": matched_enet.build_parser()}
    queue_keys = ("gpu_mem_fraction", "resume", "eval_batch")
    for job_id, argv in toy.jobs:
        script, tag = Path(argv[0]).stem, argv[argv.index("--out-tag") + 1]
        recs = sorted(calls.glob(f"{tag}__*.json"), key=lambda p: int(p.stem.rpartition("__")[2]))
        assert len(recs) == (1 if tag == s5_gnn else len(plan.get(tag, [0]))), job_id
        want = {k: v for k, v in vars(parsers[script].parse_args(argv[1:])).items() if k not in queue_keys}
        for n, path in enumerate(recs):
            rec = json.loads(path.read_text())
            assert Path(rec["script"]).as_posix() == argv[0]
            got = vars(parsers[script].parse_args(rec["argv"]))           # the real parser takes it
            assert {k: v for k, v in got.items() if k not in queue_keys} == want, job_id
            assert got["gpu_mem_fraction"] == pq.LANE_FRACTIONS[1] and got["resume"] == (n > 0)
            if script == "train_gnn":
                assert got["eval_batch"] == (256 if (tag, n) == ("_xx_s2_g1", 1) else 512)
                kind = train_gnn.check_push_args(parsers[script].parse_args(rec["argv"]))
            else:
                kind = matched_enet.check_args(parsers[script].parse_args(rec["argv"]))
            assert kind == ("outer" if "--outer-after-f2" in argv else "runs"), job_id
    E = push_registry.read_exits(dst)                                    # the registry reads exits.csv
    assert len(E) == len(toy.jobs) + 2 and set(E.kind) == {"runs", "outer"}
    assert E[E.folder == s5_gnn.lstrip("_")].exit_code.tolist() == [6]


# ---------------------------------------------------------------------------------------------
# The test


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """The toy world (with a cohort column in its folds), its shared list, and the patches."""
    import data
    import matched_enet
    import push_io
    import push_queue
    import push_score

    world = golden_c0.toy_world()
    world["folds"]["cohort"] = world["samples"].DatasetID          # push_score reads the cohort column
    results = tmp_path / "results"
    shared = st.write_shared_list(st.toy_shared_ids(world), tmp_path / "shared")
    data_dir = tmp_path / "data_enet"
    data_dir.mkdir()
    np.save(data_dir / "X.npy", world["X"])
    donors = pd.Series(world["donors"], index=world["samples"].index)

    def load_common_matrix(mmap: bool = False):
        """The toy matrix as a read-only memory map, its CpG names and meta rows."""
        return np.load(data_dir / "X.npy", mmap_mode="r"), list(world["cpgs"]), world["samples"].copy()

    for name, value in (("RESULTS_DIR", results), ("load_common_matrix", load_common_matrix),
                        ("study_groups", lambda meta: meta["DatasetID"].to_numpy()),
                        ("donor_ids", lambda meta: donors.reindex(meta.index).to_numpy()),
                        ("git_tracked", lambda paths: [True] * len(paths)), ("free_memory", lambda device: None)):
        monkeypatch.setattr(matched_enet, name, value)
    monkeypatch.setattr(push_io, "RESULTS_DIR", results)
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: dict(st.FAKE_GIT))
    monkeypatch.setattr(push_io.os, "fsync", lambda fd: None)
    monkeypatch.setattr(push_score, "code_changed_since", lambda commit, paths, repo=None: [])
    monkeypatch.setattr(push_score, "uncommitted", lambda paths, repo=None: [])
    monkeypatch.setattr(data, "load_meta", lambda split="train", drop_excluded=True: world["samples"].copy())
    monkeypatch.setattr(data, "RESULTS_DIR", results)                # no cohorts.json: cohort = DatasetID
    monkeypatch.setattr(push_queue, "check_worktree", lambda worktree, commit: COMMIT)
    monkeypatch.setattr(push_queue, "other_queues", lambda: [])
    monkeypatch.setattr(push_queue, "foreign_gpu_jobs", lambda own_roots=(), patterns=(): [])
    monkeypatch.setattr(push_queue, "free_ram_gb", lambda: 64.0)
    monkeypatch.setattr(push_queue, "freeze_tracked", lambda worktree: True)
    patch_grid(monkeypatch)
    (results / "splits").mkdir(parents=True)
    world["folds"].to_csv(results / "splits" / "outer_folds.csv", lineterminator="\n")
    return SimpleNamespace(world=world, tmp=tmp_path, results=results, root=results / "dev_lk_push",
                           shared=["--shared-ids", str(shared)], jobs=[], grids={})


def test_push_end_to_end(toy, monkeypatch):
    """Grid, inner runs, matched ElasticNet, registry, selection, S4, F2, S5, scoring and the
    queue's command lines, on the toy world (see the module docstring)."""
    import push_grid as pg
    import push_io
    import push_score
    import push_select

    root, sel = toy.root, toy.root / "selection"
    tag = {k: f"_xx_{k}" for k in FAMILY_OF}

    # 1. C9: the toy grid, through push_grid's CLI and reader.
    quiet(pg.main, ["--out", str(root / "grids")])
    toy.grids = {f: pg.load_grid(f, root / "grids") for f in pg.FAMILIES}
    check_grid(toy.grids)
    models = {f: [m for row in toy.grids[f].itertuples() for m in arm_models(row)] for f in pg.FAMILIES}
    assert len(models["G1"]) == 3 * 4 and len(models["sec_signed"]) == 3 * 5

    # 2-3. C8 and C4: the inner runs (S1-S3).
    def inner(key, stage, units, *extra):
        """The argv of the sealed inner run ``key`` (one family, rep 0)."""
        return ["--val-only", "--stage", stage, "--family", FAMILY_OF[key], *units, "--rotations", "0", "1", "2",
                "--reps", "0", "--models", *models[FAMILY_OF[key]], *extra, *COMMON, *toy.shared, "--out-tag", tag[key]]

    job(toy, "s1_enet", "matched_enet", ["--grid", str(root / "grids" / "enet.csv"), "--fold-seeds", *SEEDS,
                                         "--folds", *FOLDS, "--rotations", "0", "1", "2", "--family", "enet",
                                         "--stage", "S1", "--out-tag", tag["s1_enet"], *COMMON, *toy.shared])
    for key, stage, units, extra in (("s1_mlp", "S1", UNITS, ()), ("s2_g1", "S2", UNITS, ()),
                                     ("s2_g3", "S2", UNITS, ()), ("s2_lgbm", "S2", FEW, ("--lgbm-jobs", "1")),
                                     ("s3_signed", "S3", FEW, ("--label-secondary",))):
        job(toy, key, "train_gnn", inner(key, stage, units, *extra))
    runs = {k: push_io.run_dir("runs", t) for k, t in tag.items()}
    unit_files = {k: sorted(p.name for p in (d / "rows").iterdir()) for k, d in runs.items()}
    assert {k: len(v) for k, v in unit_files.items()} == {k: 6 if k in ("s2_lgbm", "s3_signed") else 30 for k in runs}
    for name in unit_files["s1_enet"]:                             # C8 and C4 fit the same va rows
        assert len({(d / "rows" / name).read_bytes() for k, d in runs.items() if name in unit_files[k]}) == 1, name
    for k, d in runs.items():                                      # every config ran with its grid knobs
        C = push_io.read_configs(d)
        for row in toy.grids[FAMILY_OF[k]].itertuples():
            got = json.loads(C[C.model == row.model].settings.iloc[0])
            assert all(np.isclose(float(got[knob]), float(v)) for knob, v in row.settings.items()), row.model

    # 4. C3 and C10: registry and selection, with the real gate margin of 0.30 years.
    assert "push: go" in select()
    G = pd.read_csv(sel / "gate.csv")
    pooled = G[G.gate == "pooled"].set_index("family")
    assert list(pooled.index) == ["G1", "G3", "mlp", "lgbm"] and pooled.n_configs.lgbm == 0     # lgbm: fold 0 only
    # G1 (2-3 epochs) is far from the matched ElasticNet; the ElasticNet-anchored G3 is within 0.30.
    assert not pooled.passes.G1 and pooled.passes.G3 and push_select.GATE_MARGIN == 0.30
    assert set(pd.read_csv(sel / "shortlist.csv").family) == {"G3", "mlp"}
    W = pd.read_csv(sel / "winners.csv", dtype={"config_id": str})
    assert len(W) == 30 and (W.status == "ok").all() and set(W.clock) == {"gnn", "mlp", "enet"}
    check_winners(sel)
    assert set(pd.read_csv(sel / "blend_w.csv").status) == {"needs_reps"}
    assert json.loads((sel / "frozen_rstar.json").read_text())["status"] == "needs_reps"

    # S4: C10 writes its --fold-models files (reps 1-2 of each GNN and MLP per-fold winner on its
    # own fold unit and of each shortlisted config on every fold unit, one row per fit), and each
    # run follows the command line C10 printed; then the registry and the selection again.
    S = pd.read_csv(sel / "shortlist.csv", dtype={"config_id": str})
    s4 = fold_models("s4")
    clocks = W[W.clock.isin(["gnn", "mlp"])]
    assert [p.name for _, _, p in s4] == [f"fold_models_s4_{f.lower()}.csv"
                                          for f in sorted(set(clocks.family) | set(S.family))]
    planned = pd.concat([pd.read_csv(p, dtype={"config_id": str}) for _, _, p in s4])
    want = set(zip(clocks.fold_seed, clocks.fold, clocks.config_id)) | {
        (s, f, c) for c in S.config_id for s in map(int, SEEDS) for f in map(int, FOLDS)}
    assert len(planned) == len(want) == len(set(zip(planned.fold_seed, planned.fold, planned.config_id))) and \
        set(zip(planned.fold_seed, planned.fold, planned.config_id)) == want
    for script, flags, path in s4:
        name = run_key(script, path)
        job(toy, name, script, [*flags, "--fold-models", str(path), *COMMON, *toy.shared, "--out-tag", f"_xx_{name}"])
    select()
    assert pd.read_csv(sel / "winners.csv", dtype={"config_id": str}).equals(W)     # rep 0 chose them
    inner_runs = sorted((root / "runs").iterdir())
    I = inner_table(inner_runs)
    key = ["fold_seed", "fold", "rotation", "config_id", "arm", "rep", "SampleID"]
    assert not I.duplicated(key).any()
    check_blend(sel, I, runs["s1_enet"] / "rows")
    fr = json.loads((sel / "frozen_rstar.json").read_text())
    assert fr["push_go"] and fr["status"] == "ok" and fr["complete_configs"] == {"gnn": 5, "mlp": 5, "enet": 5}
    assert fr["planned_configs"] == {"gnn": 5, "mlp": 5, "enet": 5} and fr["rstar"]["config_id"] in set(S.config_id)
    assert {c["ensemble"] for c in fr["rstar_candidates"]} == {"complete"} and 0.0 <= fr["w"] <= 1.0
    reg = push_io.read_fits(root / "registry.csv")
    assert set(reg.status) == {"ok"} and set(reg.kind) == {"runs"} and set(reg.run_tag) == {"_" + d.name
                                                                                       for d in inner_runs}
    check_xsel(reg)

    # 5. F2: C10 writes the S5 --fold-models files (each GNN winner with its four arms, each MLP
    # winner, the frozen R* with its four arms on the toy world's two fold seeds), then freezes
    # them with the command it printed (push_io's writer, through push_select).
    monkeypatch.setattr(push_select, "FROZEN_FOLD_SEEDS", (0, 1))      # lso_s0-s9 in the push
    s5 = fold_models("s5")
    files = [p for script, _, p in s5 if script == "train_gnn"]
    assert [p.name for p in files] == [f"fold_models_s5_{f.lower()}.csv" for f in sorted(set(clocks.family))] + \
        ["fold_models_s5_rstar.csv"]
    assert [(script, p.name) for script, _, p in s5 if script != "train_gnn"] == [("matched_enet", "winners.csv")]
    assert check_sealed(root, toy.world) > 100
    quiet(push_select.main, ["--freeze", "--fold-models", *map(str, files)])
    freeze = push_io.read_freeze()
    assert freeze["commit"] == COMMIT and freeze["frozen_rstar"] == fr["rstar"] and freeze["frozen_w"] == fr["w"]
    assert freeze["fold_models"] == ["selection/winners.csv"] + [f"selection/{p.name}" for p in files]

    # 6. S5 runs of the frozen winners and the frozen R* (C4 and C8), each with the command line C10
    # printed; no score on the console.
    for script, flags, path in s5:
        name = run_key(script, path)
        out = job(toy, name, script,
                  [*flags, "--fold-models", str(path), *COMMON, *toy.shared, "--out-tag", f"_xx_{name}"])
        assert "mae" not in out.lower()
    s5_tags = [f"_xx_{run_key(script, p)}" for script, _, p in s5 if run_key(script, p) != "s5_rstar"]
    assert s5_tags[-1] == "_xx_s5_enet" and len(s5_tags) == len(files)

    # The S5 rotation-0 va predictions are those of the inner fits, bitwise, on the same va rows.
    for d in [push_io.run_dir("outer", t) for t in s5_tags + ["_xx_s5_rstar"]]:
        O = inner_table([d])
        assert set(O.rotation) == {0} and len(O.groupby(["fold_seed", "fold"])) == 10
        M = O.merge(I, on=key, how="left", suffixes=("", "_inner"), validate="one_to_one")
        found = M.pred_inner.notna()
        assert (M.pred[found] == M.pred_inner[found]).all(), d.name
        assert found[(M.rep == "0") | M.arm.isin(["comethyl", "none"])].all(), d.name   # winners' reps 1-2: S4
        for p in (d / "rows").iterdir():
            assert p.read_bytes() == (runs["s1_enet"] / "rows" / p.name).read_bytes()
        check_xsel(push_io.read_fits(d / "inner_fits.csv"))

    # 7. C11: the one scoring, on all 10 units.
    bar = write_enet10k(toy.results, toy.world)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        push_score.main(["--runs", *s5_tags, "--frozen-run", "_xx_s5_rstar", "--enet10k", str(bar)])
    P = pd.read_csv(root / "score" / "primary.csv")
    A = P[P.subset == "all"]
    assert set(zip(A.clock, A.bar)) == {(c, b) for c in ("Rstar", "Hstar") for b in ("enet10k", "menet")}
    assert len(A) == 4 and (A.n_units == 10).all() and (A.df == 9).all() and (A.n_cohorts == 15).all()
    assert A.decides.all() and P.p_holm.between(0, 1).all() and P.mae_scale.notna().all()
    assert "Primary test (nested lso_s0 + lso_s1, 10 units, df 9)" in out.getvalue()
    used = pd.read_csv(root / "score" / "winners_used.csv", dtype={"config_id": str})
    cols = ["fold_seed", "fold", "clock", "config_id"]
    assert used.sort_values(cols)[cols].values.tolist() == W.sort_values(cols)[cols].values.tolist()
    preds = pd.read_csv(root / "score" / "clock_predictions.csv.gz")
    assert (preds.groupby(["fold_seed", "series"]).SampleID.nunique() == len(toy.world["samples"])).all()
    Fz = pd.read_csv(root / "score" / "frozen_rstar.csv")                # descriptive, with its 3 controls
    assert Fz.descriptive.all() and (Fz.fold_seeds == "0 1").all() and set(Fz.kind) == {"vs_bar", "control"}
    assert sorted(Fz.control[(Fz.kind == "control") & (Fz.subset == push_score.SUBSET_ALL)]) == sorted(
        push_score.CONTROLS)

    # 8. C12: the queue's command lines for every job above, through a fake runner.
    check_queue(toy, monkeypatch)
