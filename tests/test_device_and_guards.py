"""Tests for the CPU fallback (default device), check_env, the data folder setting, and the guards
that protect shared results.

* Without CUDA the scripts default to the CPU; with CUDA (Leonardo's machine) they still default
  to "cuda", and an explicit --device always wins. With ``CS224W_REQUIRE_CUDA=1`` a missing GPU
  stops them instead.
* ``CS224W_DATA``: spaces and quotes around it are dropped, and a relative path stops. The
  download scripts follow the same rule when they cannot import ``config`` (``python -I``).
* ``train_gnn.py`` stops instead of replacing the outputs of an earlier run (e.g. the tracked
  results/gnn_pilot/ with the default empty --out-tag), but --resume continues a stopped run.
* ``baseline_elasticnet.py`` never rewrites the frozen results/splits/outer_folds.csv, and it
  stops before loading data instead of replacing an earlier run (e.g. the tracked
  results/elasticnet/), unless --overwrite or --plot-only.
* ``train_gnn.load_bundle`` loads the tracked results/gnn_final*/models_s*.pt with
  ``weights_only=True`` and refuses any other pickled object.
* ``third_party/scan_graphage_pickles.py`` never walks into the closed runs_with_test_metrics folder.

Run from the repo root::

    python -m pytest tests/test_device_and_guards.py -q
"""

import argparse
import importlib
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import baseline_elasticnet  # noqa: E402
import check_env  # noqa: E402
from baseline_elasticnet import save_or_check_folds  # noqa: E402
from config import FIGURES_DIR, RESULTS_DIR, SEEDS, default_device  # noqa: E402
from enet_gpu import ElasticNetCVGPU  # noqa: E402
from sample_quantiles import compute, row_quantiles  # noqa: E402
from splits import make_folds  # noqa: E402
from train_gnn import check_output_folder, load_bundle  # noqa: E402

_PARSE_ARGS = argparse.ArgumentParser.parse_args


@pytest.fixture
def no_cuda(monkeypatch):
    """Pretend PyTorch sees no NVIDIA GPU (a Mac, or a CPU-only Colab) and CUDA is not required."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("CS224W_REQUIRE_CUDA", raising=False)


class _Parsed(Exception):
    pass


def parsed_args(monkeypatch, main, argv):
    """Run a script's ``main`` with ``argv`` until its arguments are parsed; return them."""
    def stop(self, args=None, namespace=None):
        raise _Parsed(_PARSE_ARGS(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop)
    monkeypatch.setattr(sys, "argv", ["prog"] + argv)
    with pytest.raises(_Parsed) as e:
        main()
    return e.value.args[0]


# ---------------------------------------------------------------- default device


@pytest.mark.parametrize("module", ["train_gnn", "baseline_elasticnet", "sample_quantiles"])
@pytest.mark.parametrize("cuda", [False, True])
def test_cli_device_default_follows_cuda_and_explicit_device_wins(monkeypatch, module, cuda):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.delenv("CS224W_REQUIRE_CUDA", raising=False)
    main = importlib.import_module(module).main
    assert parsed_args(monkeypatch, main, []).device == ("cuda" if cuda else "cpu")
    assert parsed_args(monkeypatch, main, ["--device", "cuda"]).device == "cuda"
    assert parsed_args(monkeypatch, main, ["--device", "cpu"]).device == "cpu"


@pytest.mark.parametrize("module", ["train_gnn", "baseline_elasticnet", "sample_quantiles"])
def test_require_cuda_stops_the_scripts_instead_of_using_the_cpu(no_cuda, monkeypatch, module):
    assert default_device() == "cpu"
    monkeypatch.setenv("CS224W_REQUIRE_CUDA", "0")
    assert default_device() == "cpu"
    monkeypatch.setenv("CS224W_REQUIRE_CUDA", "1")
    with pytest.raises(RuntimeError, match="CS224W_REQUIRE_CUDA=1, but PyTorch sees no CUDA GPU"):
        default_device()
    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(RuntimeError, match="CS224W_REQUIRE_CUDA=1"):
        importlib.import_module(module).main()          # stops while it reads its arguments, before any work
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert default_device() == "cuda"


def test_elasticnet_defaults_to_cpu_without_cuda_and_fits(no_cuda):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 20))
    y = X[:, :3] @ np.array([1.0, -0.5, 0.3]) + 0.1 * rng.normal(size=120)
    folds = np.arange(120) % 3
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(3)]
    gp = ElasticNetCVGPU(n_alphas=10, cv=cv, max_iter=2000)
    assert gp.device == "cpu"
    gp.fit(X, y)
    assert np.corrcoef(gp.predict(X), y)[0, 1] > 0.95
    assert ElasticNetCVGPU(device="cuda").device == "cuda"   # an explicit device is kept


def test_elasticnet_defaults_to_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ElasticNetCVGPU().device == "cuda"


def test_sample_quantiles_compute_runs_on_cpu_without_cuda(no_cuda):
    rng = np.random.default_rng(0)
    X = rng.beta(2, 5, size=(5, 300)).astype(np.float32)
    X[2, :40] = np.nan
    Q = compute(X, rows_per_block=2)
    assert Q.shape == (5, 1001) and Q.dtype == np.float32
    assert np.allclose(Q, row_quantiles(torch.from_numpy(X)).numpy())


# ---------------------------------------------------------------- check_env


def test_check_env_runs_on_cpu_with_a_warning(no_cuda, capsys):
    check_env.main([])
    out = capsys.readouterr().out
    assert "WARNING: CUDA is not available" in out
    assert "on cpu" in out and "environment OK (CPU only)" in out


def test_check_env_require_cuda_stops_without_cuda(no_cuda):
    with pytest.raises(SystemExit, match="CUDA is not available"):
        check_env.main(["--require-cuda"])


def test_check_env_honors_the_require_cuda_variable(no_cuda, monkeypatch):
    monkeypatch.setenv("CS224W_REQUIRE_CUDA", "1")
    with pytest.raises(SystemExit, match=r"CUDA is not available \(--require-cuda or CS224W_REQUIRE_CUDA=1\)"):
        check_env.main([])


# ---------------------------------------------------------------- data folder (CS224W_DATA)


def fresh_module(monkeypatch, name, data_env, without_config=False):
    """Run ``src/<name>.py`` as a new module with CS224W_DATA set to ``data_env`` (None: unset).

    ``without_config``: as if ``config`` could not be imported (``python -I``, or the script on its own).
    The loaded ``config`` module and the paths other modules took from it stay unchanged.
    """
    if data_env is None:
        monkeypatch.delenv("CS224W_DATA", raising=False)
    else:
        monkeypatch.setenv("CS224W_DATA", data_env)
    if without_config:
        monkeypatch.setitem(sys.modules, "config", None)   # "from config import ..." raises ImportError
    spec = importlib.util.spec_from_file_location(f"fresh_{name}", SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("quote", ["", '"', "'"])
def test_data_dir_drops_spaces_and_quotes(monkeypatch, tmp_path, quote):
    data = tmp_path / "My Drive" / "Data"
    cfg = fresh_module(monkeypatch, "config", f"  {quote}{data}{quote} ")
    assert cfg.DATA_DIR == data
    assert cfg.RAW_DIR == data / "raw" / "computage_bench" and cfg.EXTERNAL_DIR == data / "external"


def test_blank_data_dir_falls_back_to_the_folder_next_to_the_repo(monkeypatch):
    cfg = fresh_module(monkeypatch, "config", "   ")
    assert cfg.DATA_DIR == cfg.PROJECT_DIR / "Data"


@pytest.mark.parametrize("name", ["config", "download_computage", "download_external"])
@pytest.mark.parametrize("value", ["Data", '"../Data"'])
def test_relative_data_dir_stops(monkeypatch, name, value):
    with pytest.raises(RuntimeError, match="CS224W_DATA must be an absolute path"):
        fresh_module(monkeypatch, name, value, without_config=name != "config")


@pytest.mark.parametrize("name, attr, config_attr", [("download_computage", "DEFAULT_OUT", "RAW_DIR"),
                                                     ("download_external", "OUT", "EXTERNAL_DIR")])
@pytest.mark.parametrize("value", [None, "   ", "{data}", "'{data}'"])
def test_download_scripts_without_config_use_the_same_folder(monkeypatch, tmp_path, name, attr, config_attr,
                                                             value):
    value = value and value.format(data=tmp_path / "Data")
    expected = getattr(fresh_module(monkeypatch, "config", value), config_attr)
    assert getattr(fresh_module(monkeypatch, name, value, without_config=True), attr) == expected


@pytest.mark.parametrize("name, attr", [("download_computage", "DEFAULT_OUT"), ("download_external", "OUT")])
def test_download_scripts_load_under_python_isolated(tmp_path, name, attr):
    """``python -I`` does not put src/ on the import path, so ``config`` cannot be imported there."""
    code = f"import runpy, sys; print(runpy.run_path(sys.argv[1])[{attr!r}])"   # runs no download
    env = {**os.environ, "CS224W_DATA": str(tmp_path / "Data")}
    run = subprocess.run([sys.executable, "-I", "-c", code, str(SRC / f"{name}.py")], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    sub = ("raw", "computage_bench") if name == "download_computage" else ("external",)
    assert Path(run.stdout.strip()) == tmp_path.joinpath("Data", *sub)


# ---------------------------------------------------------------- train_gnn output guard


def run_args(**kw):
    args = dict(overwrite=False, plot_only=False, summarize_only=False, resume=False, final=False)
    return SimpleNamespace(**{**args, **kw})


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")


def test_guard_allows_a_new_or_empty_folder(tmp_path):
    fig = tmp_path / "figures" / "fig_gnn_pilot_x.png"
    check_output_folder(tmp_path / "results" / "gnn_pilot_x", fig, run_args())   # does not exist yet
    out = tmp_path / "results" / "gnn_pilot_x"
    touch(out / "desktop.ini")                                                     # Google Drive's file
    check_output_folder(out, fig, run_args())


def test_guard_stops_on_a_finished_run_unless_overwrite(tmp_path):
    out, fig = tmp_path / "results" / "gnn_pilot", tmp_path / "figures" / "fig_gnn_pilot.png"
    for f in ["predictions.csv.gz", "folds.csv", "config.json", "metrics_summary.csv"]:
        touch(out / f)
    with pytest.raises(SystemExit, match="results/gnn_pilot already holds.*--overwrite"):
        check_output_folder(out, fig, run_args())
    # --resume finds no stopped run in a finished folder: it would recompute and replace everything
    with pytest.raises(SystemExit, match="--resume has no stopped run"):
        check_output_folder(out, fig, run_args(resume=True))
    check_output_folder(out, fig, run_args(overwrite=True))
    check_output_folder(out, fig, run_args(plot_only=True))        # redraws from saved predictions
    check_output_folder(out, fig, run_args(summarize_only=True))


def test_guard_counts_the_figure_of_a_pilot_run(tmp_path):
    out, fig = tmp_path / "results" / "gnn_pilot_x", tmp_path / "figures" / "fig_gnn_pilot_x.png"
    touch(fig)
    with pytest.raises(SystemExit, match="fig_gnn_pilot_x.png"):
        check_output_folder(out, fig, run_args())
    with pytest.raises(SystemExit, match="fig_gnn_pilot_x.png.*--resume has no stopped run"):
        check_output_folder(out, fig, run_args(resume=True))   # the figure is written last: a finished run
    # --final writes no figure, so the pilot figure of the same tag does not block it
    check_output_folder(tmp_path / "results" / "gnn_final_x", fig, run_args(final=True))


def test_guard_lets_resume_continue_a_stopped_run(tmp_path):
    out, fig = tmp_path / "results" / "gnn_pilot_x", tmp_path / "figures" / "fig_gnn_pilot_x.png"
    touch(out / "folds.csv")
    touch(out / "predictions_partial.csv.gz")
    with pytest.raises(SystemExit, match="add --resume to continue"):
        check_output_folder(out, fig, run_args())
    check_output_folder(out, fig, run_args(resume=True))
    # also when an --overwrite run over a finished one stopped (the old predictions.csv.gz is still there)
    touch(out / "predictions.csv.gz")
    check_output_folder(out, fig, run_args(resume=True))


@pytest.mark.parametrize("name", ["predictions_partial.csv.gz", "folds.csv"])
def test_guard_lets_resume_redo_a_run_killed_before_its_first_full_checkpoint(tmp_path, name):
    """Killed between the two checkpoint writes of its first fold (runs before 2026-10-16 wrote
    folds.csv first): no finished run to protect, so --resume runs the folds again."""
    out, fig = tmp_path / "results" / "gnn_pilot_x", tmp_path / "figures" / "fig_gnn_pilot_x.png"
    touch(out / name)
    with pytest.raises(SystemExit, match="add --resume to continue"):
        check_output_folder(out, fig, run_args())
    check_output_folder(out, fig, run_args(resume=True))


@pytest.mark.parametrize("name", ["config.json", "metrics_summary.csv"])
def test_guard_resume_keeps_a_finished_run_without_its_predictions(tmp_path, name):
    """Like the tracked results/gnn_pilot_tune_*/: finished, with predictions.csv.gz kept in the Data folder."""
    out, fig = tmp_path / "results" / "gnn_pilot_x", tmp_path / "figures" / "fig_gnn_pilot_x.png"
    touch(out / "folds.csv")
    touch(out / name)
    with pytest.raises(SystemExit, match="--resume has no stopped run"):
        check_output_folder(out, fig, run_args(resume=True))


@pytest.mark.parametrize("name", ["fits.csv", "bench_predictions.csv.gz", "models_s0.pt"])
def test_guard_stops_a_final_run_on_earlier_outputs(tmp_path, name):
    out, fig = tmp_path / "results" / "gnn_final", tmp_path / "figures" / "fig_gnn_pilot.png"
    touch(out / name)
    # a stopped --final run (config.json is written last): --resume runs it again from the first seed
    with pytest.raises(SystemExit, match=f"results/gnn_final already holds.*{name}.*stopped --final run.*"
                                         "add --resume.*--overwrite"):
        check_output_folder(out, fig, run_args(final=True))
    check_output_folder(out, fig, run_args(final=True, resume=True))
    check_output_folder(out, fig, run_args(final=True, overwrite=True))
    # a finished --final run: only --overwrite (or a new --out-tag) replaces it
    touch(out / "config.json")
    with pytest.raises(SystemExit, match="finished --final run: pick a new folder.*--overwrite"):
        check_output_folder(out, fig, run_args(final=True))
    with pytest.raises(SystemExit, match="--resume reruns only a stopped --final run"):
        check_output_folder(out, fig, run_args(final=True, resume=True))
    check_output_folder(out, fig, run_args(final=True, overwrite=True))


def test_guard_protects_the_tracked_pilot_results():
    """The motivating case: a first run with the default empty --out-tag."""
    assert (RESULTS_DIR / "gnn_pilot" / "predictions.csv.gz").exists()
    with pytest.raises(SystemExit, match="results/gnn_pilot already holds"):
        check_output_folder(RESULTS_DIR / "gnn_pilot", FIGURES_DIR / "fig_gnn_pilot.png", run_args())
    # tracked without predictions.csv.gz (it is in the Data folder): --resume must not redo the run
    tune = RESULTS_DIR / "gnn_pilot_tune_mlp"
    assert (tune / "config.json").exists()
    with pytest.raises(SystemExit, match="--resume has no stopped run"):
        check_output_folder(tune, FIGURES_DIR / "fig_gnn_pilot_tune_mlp.png", run_args(resume=True))
    # the tracked --final run is finished (config.json): --resume does not rerun it
    with pytest.raises(SystemExit, match="finished --final run"):
        check_output_folder(RESULTS_DIR / "gnn_final", FIGURES_DIR / "fig_gnn_pilot.png",
                            run_args(final=True, resume=True))


# ---------------------------------------------------------------- baseline_elasticnet output guard


def enet_args(**kw):
    return SimpleNamespace(**{**dict(overwrite=False, plot_only=False), **kw})


def enet_paths(tmp_path, tag="_x"):
    return tmp_path / "results" / f"elasticnet{tag}", tmp_path / "figures" / f"fig_elasticnet_baseline{tag}.png"


def no_data_load(*args, **kwargs):
    raise AssertionError("the run loaded the data matrix; the output guard should have stopped it first")


def test_enet_guard_allows_a_new_or_empty_folder(tmp_path):
    out, fig = enet_paths(tmp_path)
    baseline_elasticnet.check_output_folder(out, fig, enet_args())   # does not exist yet
    touch(out / "desktop.ini")                                        # Google Drive's file
    baseline_elasticnet.check_output_folder(out, fig, enet_args())


@pytest.mark.parametrize("name", ["predictions.csv.gz", "metrics_summary.csv", "config.json", "outer_folds_k3.csv"])
def test_enet_guard_stops_on_a_finished_run_unless_overwrite_or_plot_only(tmp_path, name):
    out, fig = enet_paths(tmp_path)
    touch(out / name)
    with pytest.raises(SystemExit, match=f"results/elasticnet_x already holds.*{name}.*--out-tag.*--plot-only.*"
                                         "--overwrite"):
        baseline_elasticnet.check_output_folder(out, fig, enet_args())
    baseline_elasticnet.check_output_folder(out, fig, enet_args(overwrite=True))
    baseline_elasticnet.check_output_folder(out, fig, enet_args(plot_only=True))   # redraws from saved results


def test_enet_guard_names_a_stopped_run(tmp_path):
    """folds.csv is written after every fold and config.json last. There is no --resume."""
    out, fig = enet_paths(tmp_path)
    touch(out / "folds.csv")
    with pytest.raises(SystemExit, match="stopped run.*cannot resume.*--overwrite to start again"):
        baseline_elasticnet.check_output_folder(out, fig, enet_args())
    touch(out / "config.json")
    with pytest.raises(SystemExit, match="--plot-only"):
        baseline_elasticnet.check_output_folder(out, fig, enet_args())


def test_enet_guard_counts_the_figure(tmp_path):
    out, fig = enet_paths(tmp_path)
    touch(fig)
    with pytest.raises(SystemExit, match="fig_elasticnet_baseline_x.png"):
        baseline_elasticnet.check_output_folder(out, fig, enet_args())


def test_enet_guard_protects_the_tracked_results(monkeypatch):
    """The documented run (LOG.md step 5) has no --out-tag: it stops before loading any data."""
    assert (RESULTS_DIR / "elasticnet" / "predictions.csv.gz").exists()
    with pytest.raises(SystemExit, match="results/elasticnet already holds.*--overwrite"):
        baseline_elasticnet.check_output_folder(RESULTS_DIR / "elasticnet",
                                                FIGURES_DIR / "fig_elasticnet_baseline.png", enet_args())
    before = sorted(p.name for p in (RESULTS_DIR / "elasticnet").iterdir())
    monkeypatch.delenv("CS224W_REQUIRE_CUDA", raising=False)
    monkeypatch.setattr(baseline_elasticnet, "load_common_matrix", no_data_load)
    monkeypatch.setattr(baseline_elasticnet, "OUT", baseline_elasticnet.OUT)   # main() sets this global
    monkeypatch.setattr(sys, "argv", ["prog", "--device", "cpu"])
    with pytest.raises(SystemExit, match="results/elasticnet already holds"):
        baseline_elasticnet.main()
    assert sorted(p.name for p in (RESULTS_DIR / "elasticnet").iterdir()) == before


def test_enet_main_plot_only_redraws_and_a_full_run_stops(monkeypatch, tmp_path):
    out, fig = enet_paths(tmp_path)
    touch(out / "predictions.csv.gz")
    drawn = []
    monkeypatch.delenv("CS224W_REQUIRE_CUDA", raising=False)
    monkeypatch.setattr(baseline_elasticnet, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(baseline_elasticnet, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(baseline_elasticnet, "load_common_matrix", no_data_load)
    monkeypatch.setattr(baseline_elasticnet, "make_figure", lambda out_dir, path: drawn.append((out_dir, path)))
    monkeypatch.setattr(baseline_elasticnet, "OUT", baseline_elasticnet.OUT)
    monkeypatch.setattr(sys, "argv", ["prog", "--device", "cpu", "--out-tag", "_x", "--plot-only"])
    baseline_elasticnet.main()
    assert drawn == [(out, fig)]
    monkeypatch.setattr(sys, "argv", ["prog", "--device", "cpu", "--out-tag", "_x"])
    with pytest.raises(SystemExit, match="results/elasticnet_x already holds"):
        baseline_elasticnet.main()


# ---------------------------------------------------------------- model bundles (weights_only)


class NotData:
    """A class outside the loader's allowlist (a pickle can name any class or function)."""


def test_tracked_model_bundles_load_with_weights_only():
    """Every tracked results/gnn_final*/models_s*.pt loads without running pickled code."""
    paths = sorted(RESULTS_DIR.glob("gnn_final*/models_s*.pt"))
    assert len(paths) >= 21
    for path in paths:
        b = load_bundle(path)
        assert {"cpgs", "fill", "center", "scale", "models", "train_rows", "val_rows"} <= set(b), path
        assert b["fill"].dtype == np.float64 and b["train_rows"].dtype == np.int64, path


def test_load_bundle_refuses_other_pickled_objects(tmp_path):
    path = tmp_path / "models_s0.pt"
    bundle = {"cpgs": ["cg1", "cg2"], "fill": np.zeros(2), "center": torch.zeros(2),
              "train_rows": np.arange(3, dtype=np.int64), "models": {}}
    torch.save(bundle, path)
    b = load_bundle(path)
    assert b["cpgs"] == ["cg1", "cg2"] and np.array_equal(b["train_rows"], [0, 1, 2])
    torch.save({**bundle, "extra": NotData()}, path)
    with pytest.raises(pickle.UnpicklingError, match="NotData"):
        load_bundle(path)


# ---------------------------------------------------------------- pickle scan skips the closed folder


def test_pickle_scan_never_walks_into_the_closed_folder(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("scan_graphage_pickles_under_test",
                                                  SRC.parent / "third_party" / "scan_graphage_pickles.py")
    scan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scan)
    data = tmp_path / "Data"
    for name in ["external/a.pkl", "external/sub/b.pth", "external/notes.txt",
                 "runs_with_test_metrics/third_party_runs/run_f0/c.pkl"]:
        touch(data / name)
    assert scan.find_pickles(data) == [data / "external" / "a.pkl", data / "external" / "sub" / "b.pth"]
    assert capsys.readouterr().out == ""                       # nothing printed from the closed folder
    closed = data / "runs_with_test_metrics" / "third_party_runs"
    assert scan.find_pickles(closed) == [] and scan.find_pickles(closed / "run_f0" / "c.pkl") == []
    assert "skipped" in capsys.readouterr().out


# ---------------------------------------------------------------- frozen outer folds


def toy_folds(seeds=(0, 1)):
    ids = [f"GSM{i}" for i in range(12)]
    folds = pd.DataFrame(index=pd.Index(ids, name="SampleID"))
    folds["DatasetID"] = [f"GSE{i // 4}" for i in range(12)]
    folds["cohort"] = folds["DatasetID"]
    folds["donor"] = ids
    for protocol in ("random", "lso"):
        for seed in seeds:
            folds[f"{protocol}_s{seed}"] = make_folds(protocol, folds.cohort.to_numpy(), folds.donor.to_numpy(),
                                                      3, seed)
    return folds


def test_folds_written_when_missing_then_only_checked(tmp_path):
    path = tmp_path / "outer_folds.csv"
    save_or_check_folds(toy_folds(), path)
    before = path.read_bytes()
    assert pd.read_csv(path, index_col=0).shape == (12, 7)
    save_or_check_folds(toy_folds(), path)              # identical: fine, file unchanged
    save_or_check_folds(toy_folds(seeds=(0,)), path)    # fewer seeds than the file: fine, file unchanged
    assert path.read_bytes() == before


def test_folds_that_differ_stop_and_keep_the_file(tmp_path):
    path = tmp_path / "outer_folds.csv"
    save_or_check_folds(toy_folds(), path)
    before = path.read_bytes()
    changed = toy_folds()
    changed.iloc[0, changed.columns.get_loc("lso_s1")] = (changed["lso_s1"].iloc[0] + 1) % 3
    with pytest.raises(SystemExit, match=r"\['lso_s1'\] differ"):
        save_or_check_folds(changed, path)
    with pytest.raises(SystemExit, match="rows"):
        save_or_check_folds(toy_folds().iloc[1:], path)
    with pytest.raises(SystemExit, match="extend_folds.py --seeds 2"):
        save_or_check_folds(toy_folds(seeds=(0, 1, 2)), path)
    assert path.read_bytes() == before


def test_canonical_folds_rebuilt_from_the_frozen_file_pass_the_check(tmp_path):
    """A default canonical rerun (seeds 0-2) of the same matrix passes; the 10-seed file stays."""
    path = tmp_path / "outer_folds.csv"
    shutil.copyfile(RESULTS_DIR / "splits" / "outer_folds.csv", path)
    saved = pd.read_csv(path, index_col=0)
    folds = saved[["DatasetID", "cohort", "donor"]].copy()
    for protocol in ("random", "lso"):
        for seed in SEEDS:
            folds[f"{protocol}_s{seed}"] = make_folds(protocol, folds.cohort.to_numpy(), folds.donor.to_numpy(),
                                                      5, seed)
    before = path.read_bytes()
    save_or_check_folds(folds, path)
    assert path.read_bytes() == before
