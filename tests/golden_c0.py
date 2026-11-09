"""Golden outputs of the pilot and --final code paths at commit 035c38c (S0 amendment 12).

The GNN push (S0) refactors ``src/train_gnn.py`` and adds options to it. Pilot runs
(``train_gnn.py`` without a push mode) and ``--final`` runs must still compute exactly what they
computed before. This module:

* builds a small synthetic "toy world": 15 cohorts x 16 samples, 300 CpGs, an age signal on 20
  of them, 2% missing values, and 40 benchmark samples;
* runs the code on it: ``main()`` in pilot mode and with ``--final`` (the data loaders patched to
  the toy world, the outputs in a temporary folder), ``run_fold`` with many models and options,
  and the initial weights and first outputs of ``MLPClock`` and of ``GNNClock`` with every layer
  type;
* turns every output into a flat snapshot: numeric arrays (predictions, weights, graphs) and plain
  values (info rows, settings, arguments). Wall-clock times are left out.

``python -I tests/golden_c0.py`` wrote ``tests/fixtures/golden_c0/`` (``arrays.npz`` and
``values.json``) from the code at commit 035c38c, before any S0 edit. Never rewrite the fixture to
make a test pass: a difference means that the code changed what a pilot or --final run computes.
``tests/test_golden_c0.py`` compares the current code with it. Later components (C5, C6, C7, C13)
call :func:`compute` and :func:`check_run` in their default-knob tests.

Exactness: on the machine that wrote the fixture (same platform, CPU and library versions) every
array must be equal bit for bit. Elsewhere (CI on Linux) another CPU or BLAS can round the last bit
differently, so arrays and floats are compared within a tight tolerance there, and integers and
strings exactly. Everything runs on the CPU with one PyTorch thread.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))   # also when run as a script with python -I

FIXTURE = ROOT / "tests" / "fixtures" / "golden_c0"
COMMIT = "035c38c"                         # the code the fixture was written from
TIME_KEYS = {"time_s", "prep_s", "runtime_min"}   # wall-clock times are never compared
GPU_KEYS = ("gpu_peak_alloc_gb", "gpu_peak_reserved_gb")   # added by C0; 0.0 on the CPU
RTOL, ATOL = 1e-3, 1e-4   # other machines only (8 threads instead of 1 moved values by <= 1.1e-4)
# Signed errors (median or mean of pred - age) can be near 0, so RTOL of their own size can be
# tighter than what the predictions themselves moved. All metrics come from the predictions table,
# so on other machines they may move by ATOL plus the largest change of pred or age in the run.
SIGNED_ERRORS = {"bias", "mean_error", "bias_mean"}

# Models of the run_fold snapshots. They cover every arch and option of the pilot except the
# gene/STRING graphs (prior, typed, rgcn), which need the data folder.
PLAIN_MODELS = ("enet", "lgbm", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "gin", "sage",
                "graphconv", "gat", "pna", "pna_empty", "enet+mlp", "enet+gcn", "enet+gin", "genet",
                "genet_rewired", "senet", "mlp@lr=3e-3,weight_decay=1e-2,dropout=0.5", "mlp@patience=1",
                "gcn@hidden=16,layers=3,batch=64", "enet+gcn@res_lr=1e-3,res_patience=2",
                "lgbm@lgbm_rounds=40")
FEATS_MODELS = ("enet@cell=1", "lgbm@cell=1", "mlp@cell=1", "mlp@cell=skip", "gcn@cell=1", "gcn@cell=skip",
                "enet+mlp@cell=1", "enet@icc=real", "enet@icc=shuffled", "gcn@icc=real", "gin@icc=shuffled",
                "senet@icc=real", "gat@cell=1,icc=real")
QNORM_MODELS = ("enet", "mlp", "gcn", "enet+gcn")
PILOT_ARGV = ("--protocols", "lso", "random", "--seeds", "0", "--folds", "0", "2", "--models", "enet", "mlp",
              "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp", "enet+gcn", "--k", "40", "--epochs", "6",
              "--device", "cpu", "--out-tag", "_xx_golden")
FINAL_ARGV = ("--final", "--seeds", "0", "1", "--models", "enet", "lgbm", "mlp", "gcn", "gcn_rewired", "enet+gcn",
              "--k", "40", "--epochs", "6", "--lgbm-jobs", "1", "--device", "cpu", "--out-tag", "_xx_golden")
RUNS = ("init", "fold_plain", "fold_feats", "fold_qnorm", "main_pilot", "main_final")


# ---------------------------------------------------------------- toy world


def toy_world(seed: int = 0) -> dict:
    """A small synthetic ComputAgeBench: 15 cohorts x 16 samples, 300 CpGs, 40 benchmark samples.

    CpGs 0-19 carry an age signal (on the Horvath age scale); the others load on 10 shared
    factors, so the co-methylation graph has edges at |r| >= 0.45. Each cohort shifts every CpG a
    little (a batch effect), so leaving cohorts out matters. 2% of the values are missing (NaN).
    In cohorts 0-4, samples 2i and 2i + 1 share a donor (it matters for the random protocol).

    Returns a dict with X (float32 [240, 300]), cpgs, samples (meta table indexed by sample ID),
    cohorts, donors, folds (lso_s0, lso_s1, random_s0, random_s1), Xb and bench (benchmark rows).
    """
    from splits import make_folds

    rng = np.random.default_rng(seed)
    n_coh, per, p, n_age, n_bench = 15, 16, 300, 20, 40
    base = rng.normal(0.0, 1.0, p)                                   # mean logit per CpG
    slope = np.zeros(p)
    slope[:n_age] = rng.choice([-1.0, 1.0], n_age) * rng.uniform(0.4, 0.9, n_age)
    factor = np.arange(p) % 10                                       # shared factor of each CpG
    load = np.where(np.arange(p) < n_age, 0.0, 0.9)

    def draw(age: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Beta values for samples of the given ages, with a cohort shift and 2% NaN."""
        ta = np.where(age < 20, np.log(age + 1) - np.log(21), (age - 20) / 21)
        f = rng.normal(size=(len(age), 10))
        logit = base + shift + slope * ta[:, None] + load * f[:, factor] + 0.5 * rng.normal(size=(len(age), p))
        beta = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
        beta[rng.random(beta.shape) < 0.02] = np.nan
        return beta

    centers = rng.uniform(15, 75, n_coh)
    ages = [np.clip(c + rng.normal(0, 12, per), 1, 95) for c in centers]
    X = np.concatenate([draw(a, rng.normal(0, 0.15, p)) for a in ages])
    ids = [f"GSM{900000 + i}" for i in range(n_coh * per)]
    dataset = np.repeat([f"GSE{90000 + c}" for c in range(n_coh)], per)
    samples = pd.DataFrame({"DatasetID": dataset, "Age": np.concatenate(ages),
                            "Platform": np.repeat([["450K", "EPIC", "27K"][c % 3] for c in range(n_coh)], per),
                            "CellType": np.repeat([["Blood", "Saliva"][c % 2] for c in range(n_coh)], per)},
                           index=pd.Index(ids, name="SampleID"))
    donors = np.array(ids, dtype=object)
    for c in range(5):
        for i in range(0, per, 2):
            donors[c * per + i + 1] = donors[c * per + i]
    folds = pd.DataFrame(index=samples.index)
    for s in (0, 1):
        folds[f"lso_s{s}"] = make_folds("lso", dataset, donors, 5, seed=s)
        folds[f"random_s{s}"] = make_folds("random", dataset, donors, 5, seed=s)
    bench_age = rng.uniform(5, 90, n_bench)
    Xb = draw(bench_age, rng.normal(0, 0.15, p))
    bench = pd.DataFrame({"DatasetID": np.repeat(["GSE99990", "GSE99991"], n_bench // 2), "Age": bench_age},
                         index=pd.Index([f"GSM99{i:04d}" for i in range(n_bench)], name="SampleID"))
    return {"X": X, "cpgs": [f"cg{j:08d}" for j in range(p)], "samples": samples, "cohorts": dataset,
            "donors": donors, "folds": folds, "Xb": Xb, "bench": bench}


def toy_feats(world: dict, seed: int = 1) -> dict:
    """Synthetic cell proportions (6 columns, a few rows NaN) and per-CpG reliability (some NaN)."""
    rng = np.random.default_rng(seed)
    n, p = world["X"].shape
    cov = rng.dirichlet(np.ones(6), size=n)
    cov[rng.random(n) < 0.05] = np.nan
    cov[0, 0] = 40.0                                                 # one extreme row (checks --cov-clip)
    icc = rng.uniform(0, 1, p)
    icc[rng.random(p) < 0.1] = np.nan
    return {"cov": cov, "icc": icc}


# ---------------------------------------------------------------- running the code


@contextlib.contextmanager
def patched(pairs):
    """Set (object, attribute, value) for each pair, and restore the old values on exit."""
    old = [(obj, name, getattr(obj, name)) for obj, name, _ in pairs]
    try:
        for obj, name, value in pairs:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, value in reversed(old):
            setattr(obj, name, value)


@contextlib.contextmanager
def one_thread():
    """Run with one PyTorch thread (fixed summation order), then restore the thread count."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def parse_args(train_gnn, argv) -> argparse.Namespace:
    """The arguments ``train_gnn.main`` would parse from ``argv``.

    Uses ``build_parser`` when the module has it (after C0); before C0 the parser lives inside
    ``main``, so ``main`` is run until it parses its arguments.
    """
    if hasattr(train_gnn, "build_parser"):
        return train_gnn.build_parser().parse_args(list(argv))

    class Parsed(Exception):
        """Carries the parsed arguments out of ``main``."""

    original = argparse.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        """Parse ``argv`` and stop ``main`` there."""
        raise Parsed(original(self, list(argv), namespace))

    with patched([(argparse.ArgumentParser, "parse_args", stop)]):
        try:
            train_gnn.main()
        except Parsed as e:
            return e.args[0]
    raise RuntimeError("train_gnn.main() did not parse its arguments")


def toy_files(world: dict, tmp: Path) -> dict:
    """Write the toy matrices and folds under ``tmp``; return the patches that make main() use them.

    X and Xb are opened as memory maps, as in real runs (prepare_design has a memmap branch).
    """
    import build_bench_matrix
    import train_gnn

    results, figures = tmp / "results", tmp / "figures"
    (results / "splits").mkdir(parents=True, exist_ok=True)
    figures.mkdir(exist_ok=True)
    world["folds"].to_csv(results / "splits" / "outer_folds.csv", lineterminator="\n")
    np.save(tmp / "X.npy", world["X"])
    np.save(tmp / "Xb.npy", world["Xb"])
    donors = pd.Series(world["donors"], index=world["samples"].index)

    def load_common_matrix(mmap: bool = False):
        """The toy training matrix, its CpG names and meta rows."""
        return np.load(tmp / "X.npy", mmap_mode="r" if mmap else None), list(world["cpgs"]), world["samples"].copy()

    def load_bench_matrix(mmap: bool = True):
        """The toy benchmark matrix, its CpG names and meta rows."""
        return np.load(tmp / "Xb.npy", mmap_mode="r" if mmap else None), list(world["cpgs"]), world["bench"].copy()

    return {"pairs": [(train_gnn, "RESULTS_DIR", results), (train_gnn, "FIGURES_DIR", figures),
                      (train_gnn, "load_common_matrix", load_common_matrix),
                      (train_gnn, "study_groups", lambda meta: meta["DatasetID"].to_numpy()),
                      (train_gnn, "donor_ids", lambda meta: donors.reindex(meta.index).to_numpy()),
                      (build_bench_matrix, "load_bench_matrix", load_bench_matrix)],
            "results": results, "figures": figures}


def read_outputs(out: Path) -> dict:
    """Every output file of a run folder: CSV tables, config.json and the model bundles."""
    import train_gnn

    found = {}
    for f in sorted(out.iterdir()):
        if f.name.endswith((".csv", ".csv.gz")):
            found[f.name] = pd.read_csv(f, float_precision="round_trip")
        elif f.name == "config.json":
            found[f.name] = json.loads(f.read_text())
        elif f.suffix == ".pt":
            found[f.name] = train_gnn.load_bundle(f)
    return found


def run_main(argv, world: dict, tmp: Path) -> dict:
    """``train_gnn.main()`` with ``argv`` on the toy world; returns its output files."""
    import matplotlib

    matplotlib.use("Agg")
    import train_gnn

    files = toy_files(world, tmp)
    with patched(files["pairs"] + [(sys, "argv", ["train_gnn.py", *argv])]), one_thread():
        train_gnn.main()
    final = "--final" in argv
    out = files["results"] / f"gnn_{'final' if final else 'pilot'}_xx_golden"
    found = read_outputs(out)
    gc.collect()                                                     # close the memory maps
    return found


def fold_args(train_gnn, models, extra=()) -> argparse.Namespace:
    """Default arguments for run_fold: toy k and epochs, the CPU, one LightGBM thread."""
    return parse_args(train_gnn, ["--models", *models, "--k", "40", "--epochs", "6", "--lgbm-jobs", "1",
                                  "--device", "cpu", *extra])


def run_folds(world: dict, units, models, extra=(), feats=None) -> dict:
    """``train_gnn.run_fold`` on each (protocol, seed, fold) unit; predictions and info rows."""
    import train_gnn

    args = fold_args(train_gnn, models, extra)
    X = world["X"]
    out = {}
    with one_thread():
        for protocol, seed, fold in units:
            pred, infos = train_gnn.run_fold(X, world["cpgs"], world["samples"], world["cohorts"],
                                             world["donors"], world["folds"], protocol, seed, fold, args,
                                             feats=feats)
            out[f"{protocol}_s{seed}_f{fold}"] = {"pred": pred.reset_index(drop=True), "infos": infos}
    return out


def init_states() -> dict:
    """Initial weights and first outputs of MLPClock and GNNClock (every conv) under fixed seeds.

    Seed 0: the default MLPClock, a small one with covariates, and GNNClock with every conv
    (default sizes), plus GCN and GIN with reliability and covariates. Seed 66: the small MLP and
    GCN again. The GNN readout starts at zero, so for the output check it is set to fixed random
    values: then the output depends on every layer, not only on the skip.
    """
    from torch_geometric.utils import degree

    from gnn_models import CONVS, GNNClock, MLPClock

    n, B, C = 24, 5, 3
    src = torch.arange(n)
    ei = torch.cat([torch.stack([src, (src + 1) % n]), torch.stack([(src + 1) % n, src]),
                    torch.stack([src, (src + 7) % n]), torch.stack([(src + 7) % n, src])], dim=1)
    et = torch.arange(ei.shape[1]) % 3
    g = torch.Generator().manual_seed(123)
    x, z = torch.randn(B, n, generator=g), torch.randn(B, C, generator=g)
    xz = torch.cat([x, z], dim=1)
    rel = torch.rand(n, generator=g)
    deg = torch.bincount(degree(ei[1], n, dtype=torch.long))
    mlps = [("mlp", 0, lambda: MLPClock(n), x),
            ("mlp_small_cov", 0, lambda: MLPClock(n, hidden=(16, 8), dropout=0.5, num_covariates=C), xz),
            ("mlp_small", 66, lambda: MLPClock(n, hidden=(16, 8)), x)]
    gnns = ([(conv, 0, {"deg": deg} if conv == "pna" else {}, x) for conv in CONVS]
            + [(conv, 0, {"reliability": rel, "num_covariates": C, "name": f"{conv}_rel_cov"}, xz)
               for conv in ("gcn", "gin")]
            + [("gcn", 66, {}, x)])
    out = {}
    with one_thread():
        for name, seed, make, inp in mlps:
            torch.manual_seed(seed)
            m = make()
            out[f"{name}_s{seed}"] = {"state": {k: v.clone() for k, v in m.state_dict().items()},
                                      "out": m.eval()(inp).detach()}
        for conv, seed, kw, inp in gnns:
            kw = dict(kw)
            name = kw.pop("name", conv)
            torch.manual_seed(seed)
            m = GNNClock(n, conv, **kw)
            state = {k: v.clone() for k, v in m.state_dict().items()}
            with torch.no_grad():
                m.readout.copy_(torch.randn(m.readout.shape, generator=torch.Generator().manual_seed(seed)))
            y = m.eval()(inp, ei, et if conv == "rgcn" else None).detach()
            out[f"{name}_s{seed}"] = {"state": state, "out": y}
    return out


def model_seed_table() -> dict:
    """train_gnn.model_seed over a grid of names, seeds 0-9 and folds 0-4 (the pilot's pairing)."""
    import train_gnn

    names = ("enet", "lgbm", "mlp", "gcn", "gcn_rewired", "gin", "sage", "gat", "pna", "rgcn", "genet",
             "enet+mlp", "enet+gcn", "enet+gin")
    return {name: np.array([[train_gnn.model_seed(name, s, f) for f in range(5)] for s in range(10)])
            for name in names}


def compute(run: str, tmp: Path, world: dict | None = None) -> tuple[dict, dict]:
    """Run one golden run on the current code; returns its snapshot (arrays, values).

    ``tmp`` is an empty folder for the main() runs (they write their outputs there).
    """
    world = toy_world() if world is None else world
    if run == "init":
        obj = {"models": init_states(), "model_seed": model_seed_table()}
    elif run == "fold_plain":
        obj = run_folds(world, [("lso", 0, 0), ("lso", 1, 3), ("random", 0, 1)], PLAIN_MODELS)
    elif run == "fold_feats":
        obj = run_folds(world, [("lso", 0, 0), ("lso", 1, 3)], FEATS_MODELS, ("--cov-clip", "3.0"),
                        feats=toy_feats(world))
    elif run == "fold_qnorm":
        from sample_quantiles import compute as quantiles

        qnorm = quantiles(world["X"])
        obj = {part: run_folds(world, [("lso", 0, 2)], QNORM_MODELS,
                               ("--sample-norm", "quantile", "--qnorm-part", part), feats={"qnorm": qnorm})
               for part in ("both", "selection", "values")}
    elif run == "main_pilot":
        obj = run_main(PILOT_ARGV, world, tmp)
    elif run == "main_final":
        obj = run_main(FINAL_ARGV, world, tmp)
    else:
        raise ValueError(f"unknown golden run {run!r}; choose from {RUNS}")
    return snapshot(obj, run)


# ---------------------------------------------------------------- snapshots


def plain(v):
    """A JSON-ready copy of a value: numpy scalars to Python, tuples and arrays to lists."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple, np.ndarray)):
        return [plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, Path):
        return str(v)
    return v


def snapshot(obj, prefix: str) -> tuple[dict, dict]:
    """Flatten nested outputs into {key: numeric array} and {key: plain value}.

    Keys are paths such as ``main_pilot/folds.csv/test_mae``. Tables give one entry per column.
    Entries named like a wall-clock time (``TIME_KEYS``) are left out.
    """
    arrays, values = {}, {}

    def walk(o, key: str) -> None:
        """Add ``o`` under ``key``, recursing into containers."""
        if key.rsplit("/", 1)[-1] in TIME_KEYS:
            return
        if isinstance(o, torch.Tensor):
            arrays[key] = o.detach().cpu().numpy()
        elif isinstance(o, np.ndarray) and o.dtype != object:
            arrays[key] = o
        elif isinstance(o, pd.DataFrame):
            for col in o.columns:
                walk(o[col], f"{key}/{col}")
        elif isinstance(o, pd.Series):
            if o.dtype == object:
                values[key] = [plain(v) for v in o]
            else:
                arrays[key] = o.to_numpy()
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{key}/{k}")
        elif isinstance(o, (list, tuple)) and any(isinstance(v, (torch.Tensor, np.ndarray, dict, pd.DataFrame))
                                                  for v in o):
            for i, v in enumerate(o):
                walk(v, f"{key}/{i}")
        else:
            values[key] = plain(o)

    walk(obj, prefix)
    return arrays, values


def fingerprint() -> dict:
    """What decides last-bit rounding on the CPU: platform, processor and library versions."""
    import lightgbm
    import torch_geometric

    return {"platform": sys.platform, "machine": platform.machine(), "processor": platform.processor(),
            "python": ".".join(map(str, sys.version_info[:2])), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "torch_geometric": torch_geometric.__version__,
            "lightgbm": lightgbm.__version__, "cpu_capability": torch.backends.cpu.get_cpu_capability()}


def write_fixture(snaps: dict, path: Path = FIXTURE) -> None:
    """Write the snapshots of all runs: arrays.npz and values.json (with the fingerprint)."""
    path.mkdir(parents=True, exist_ok=True)
    arrays, values = {}, {}
    for a, v in snaps.values():
        arrays.update(a)
        values.update(v)
    np.savez_compressed(path / "arrays.npz", **arrays)
    head = {"commit": COMMIT, "fingerprint": fingerprint(), "runs": list(snaps)}
    lines = [f"{json.dumps(k)}: {json.dumps(head[k], sort_keys=True)}" for k in head]
    entries = ",\n".join(f"  {json.dumps(k)}: {json.dumps(values[k])}" for k in sorted(values))
    with open(path / "values.json", "w", encoding="utf-8", newline="\n") as f:   # one value per line
        f.write("{\n" + ",\n".join(lines) + ',\n"values": {\n' + entries + "\n}}\n")


def load_fixture(path: Path = FIXTURE) -> dict:
    """The committed fixture: {"arrays", "values", "fingerprint", "commit"}."""
    with np.load(path / "arrays.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    doc = json.loads((path / "values.json").read_text(encoding="utf-8"))
    return {"arrays": arrays, "values": doc["values"], "fingerprint": doc["fingerprint"], "commit": doc["commit"]}


# ---------------------------------------------------------------- comparison


def exact_here(gold: dict) -> bool:
    """True on a machine like the one that wrote the fixture: then arrays must match bitwise."""
    return gold["fingerprint"] == fingerprint()


def same_array(a: np.ndarray, b: np.ndarray, exact: bool) -> bool:
    """Bitwise equal (NaN equals NaN; the sign of zero counts), or close on another machine."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind != "f":
        return bool(np.array_equal(a, b))
    if exact:
        return bool(np.array_equal(a, b, equal_nan=True) and np.array_equal(np.signbit(a), np.signbit(b)))
    return bool(np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True))


def same_value(a, b, exact: bool) -> bool:
    """Equal plain values; floats within the tolerance on another machine."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_value(x, y, exact) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k], exact) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return a == b if exact else math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)
    return type(a) is type(b) and a == b


DRIFT_REPORT: list[str] = []   # filled by report_drift; tests/conftest.py prints it after the run


def report_drift(run: str, arrays: dict, g_arr: dict, drift: float, signed_atol: float) -> None:
    """Record how far the signed-error columns moved, and how much they were allowed to move.

    Only reported (never asserted). The lines go to ``DRIFT_REPORT``, which the
    ``pytest_terminal_summary`` hook in ``tests/conftest.py`` prints at the end of the run, so a
    passing CI run (``pytest -q``, which hides the output of passing tests) still shows the real
    drift of that machine. Per column: the largest change in years, the largest change as a
    percent of the stored value, and the allowed change (``signed_atol + RTOL * |value|``) as a
    percent of the smallest stored |value|, which is where the allowance is largest in percent.
    """
    def note(line: str) -> None:
        DRIFT_REPORT.append(line)
        print(line)   # also in the test's own captured output

    note(f"{run}: max |change| of pred/age {drift:.3g} years; signed-error atol {signed_atol:.3g} years")
    for k in sorted(g_arr.keys() & arrays.keys()):
        if "/metrics_" not in k or k.rsplit("/", 1)[-1] not in SIGNED_ERRORS or arrays[k].shape != g_arr[k].shape:
            continue
        a, b = np.asarray(arrays[k], float), np.abs(np.asarray(g_arr[k], float))
        d = np.abs(a - np.asarray(g_arr[k], float))
        keep = np.isfinite(d) & (b > 0)
        if not keep.any():
            continue
        d, b = d[keep], b[keep]
        small = int(np.argmin(b))
        note(f"  {k}: max change {d.max():.3g} years ({(d / b).max():.3%} of the value); "
              f"allowed at the smallest |value| {b[small]:.4g}: {signed_atol + RTOL * b[small]:.3g} years "
              f"({(signed_atol + RTOL * b[small]) / b[small]:.2%})")


def check_run(run: str, arrays: dict, values: dict, gold: dict | None = None, extra: dict | None = None,
              report: bool = False) -> None:
    """Assert that the snapshot of ``run`` equals the golden one.

    Args:
        arrays, values: the snapshot from :func:`compute` on the current code.
        gold: the loaded fixture (default: :func:`load_fixture`).
        extra: entries the current code may add, by the last part of the key, with the value each
            must hold (for example a new argument at its default, or a new info column of 0.0).
            A new key under ``.../settings/<knob>`` of a model bundle must equal the bundle's own
            ``.../args/<knob>``. Any other new key, and any missing key, fails.
        report: on other machines, record the signed-error drift with :func:`report_drift`. Only
            the real comparison sets it, not the tests of the comparison itself.
    """
    gold = load_fixture() if gold is None else gold
    exact, extra = exact_here(gold), extra or {}
    g_arr = {k: v for k, v in gold["arrays"].items() if k.split("/", 1)[0] == run}
    g_val = {k: v for k, v in gold["values"].items() if k.split("/", 1)[0] == run}
    problems = []
    drift = [float(np.nanmax(np.abs(arrays[k] - v), initial=0.0)) for k, v in g_arr.items()
             if k.rsplit("/", 1)[-1] in ("pred", "age") and k in arrays and arrays[k].shape == v.shape]
    signed_atol = ATOL + max(drift) if drift else None   # None: no predictions, normal tolerance
    missing = sorted((g_arr.keys() - arrays.keys()) | (g_val.keys() - values.keys()))
    if missing:
        problems.append(f"missing: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    for k in sorted(g_arr.keys() & arrays.keys()):
        if not exact and signed_atol is not None and "/metrics_" in k and k.rsplit("/", 1)[-1] in SIGNED_ERRORS:
            a, b = arrays[k], g_arr[k]
            ok = a.shape == b.shape and a.dtype == b.dtype and np.allclose(a, b, RTOL, signed_atol, equal_nan=True)
        else:
            ok = same_array(arrays[k], g_arr[k], exact)
        if not ok:
            problems.append(f"array differs: {k}")
    for k in sorted(g_val.keys() & values.keys()):
        if not same_value(plain(values[k]), g_val[k], exact):
            problems.append(f"value differs: {k}: {values[k]!r} != {g_val[k]!r}")
    for k in sorted((arrays.keys() - g_arr.keys()) | (values.keys() - g_val.keys())):
        last = k.rsplit("/", 1)[-1]
        if "/settings/" in k:
            ref = k.split("/models/", 1)[0] + "/args/" + last
            ok = ref in values and same_value(plain(values.get(k)), plain(values[ref]), True)
        elif last in extra:
            want = extra[last]
            ok = (np.all(arrays[k] == want) if k in arrays
                  else same_value(plain(values[k]), plain(want), True))
        else:
            ok = False
        if not ok:
            problems.append(f"new entry not allowed (or wrong value): {k}")
    if report and not exact and signed_atol is not None:
        report_drift(run, arrays, g_arr, max(drift), signed_atol)
    mode = "bitwise" if exact else f"within rtol {RTOL}, atol {ATOL} (not the fixture's machine)"
    assert not problems, f"{run} differs from the golden fixture ({mode}):\n" + "\n".join(problems[:40])


def main() -> None:
    """Write the fixture from the current code (only at commit 035c38c, before any S0 edit)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace an existing fixture (never to pass a test)")
    args = ap.parse_args()
    if (FIXTURE / "values.json").exists() and not args.force:
        raise SystemExit(f"{FIXTURE} exists; it is the reference from {COMMIT}. Do not rewrite it.")
    world = toy_world()
    snaps = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for run in RUNS:
            (Path(tmp) / run).mkdir()
            snaps[run] = compute(run, Path(tmp) / run, world)
            print(f"{run}: {len(snaps[run][0])} arrays, {len(snaps[run][1])} values", flush=True)
    write_fixture(snaps)
    print("wrote", FIXTURE)


if __name__ == "__main__":
    main()
