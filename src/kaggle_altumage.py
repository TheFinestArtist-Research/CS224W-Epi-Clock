"""GraphAge's blood data and split (Kaggle "all-organs4"), and the pretrained AltumAge clock.

What:
  * ``load_blood_studies`` rebuilds the data that GraphAge [Hossain et al., PNAS
    Nexus 2025] trains and tests on: 94 per-study pandas pickles (the AltumAge
    data collection, as uploaded to Kaggle) -> keep the 20,318 AltumAge
    multi-platform CpGs plus age/gender/dataset/tissue_type, keep rows whose
    tissue_type contains "blood", drop rows with any NaN. Expected: 3,707
    samples from 37 studies.
  * ``graphage_split`` reproduces GraphAge's test set: scikit-learn
    ``train_test_split(test_size=0.2, random_state=42)`` inside every study,
    test parts concatenated (expected 756 test and 2,951 training samples).
    ``random_state`` is an argument, so the split variance can be measured.
  * ``study_folds`` (whole studies per fold, for leave-study-out) and
    ``within_study_folds`` (the K-fold analog of GraphAge's per-study split).
  * ``load_altumage`` loads the pretrained AltumAge [de Lima Camillo et al.,
    npj Aging 2022; MIT license] into our own ``AltumAgeNet``, plus its
    RobustScaler parameters, for ``predict_altumage``.

Why: GraphAge reports test MAE 3.207 years (AltumAge retrained 3.296, DeepMAge
3.54, Horvath retrained 4.02) on this 756-sample test set. Rebuilding the same
split lets us put our baselines next to those numbers, and then ask how much
the number depends on the split seed and on seeing the test studies in training.

Safety: every input here is a pickle, and unpickling can run arbitrary code. We
never call ``pickle.load``, ``pd.read_pickle`` or ``torch.load`` on these files.
``RestrictedUnpickler`` resolves only the globals listed below (found beforehand
by scanning the files with ``pickletools``, without executing them); any other
global raises ``pickle.UnpicklingError``. Classes that would run library code
(the sklearn scaler, torch modules, the pyaging model class) are mapped to
``_State``, a plain attribute holder, and we copy out the arrays we need.

Data locations: ``Data/external/kaggle_all_organs4/all_organs/*.pkl`` and
``Data/external/altumage/`` (AltumAge.pt, scaler.pkl, multi_platform_cpgs.pkl).
"""

from __future__ import annotations

import hashlib
import importlib
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from config import EXTERNAL_DIR
from splits import group_folds

KAGGLE_DIR = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
ALTUM_DIR = EXTERNAL_DIR / "altumage"
META_COLS = ["age", "gender", "dataset", "tissue_type"]
N_ALTUM_CPGS = 20_318

# GraphAge split settings (per study) and AltumAge's own split (per study, used to
# estimate which test samples the pretrained AltumAge saw in training).
GRAPHAGE_TEST_SIZE, GRAPHAGE_SEED = 0.2, 42
ALTUM_TEST_SIZE, ALTUM_SEED = 0.4, 1


# --------------------------------------------------------------------------
# Restricted unpickling
# --------------------------------------------------------------------------

class _State:
    """Plain holder for the state of a pickled object; runs no library code."""

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2:  # (dict, slots) form
            state = {**(state[0] or {}), **(state[1] or {})}
        self.__dict__.update(state)


# Old module paths in the pickles -> where the same object lives now (numpy 2).
_MODULE_ALIASES = {"numpy.core.multiarray": "numpy._core.multiarray",
                   "numpy.core.numeric": "numpy._core.numeric",
                   "__builtin__": "builtins"}

# Data classes needed by the Kaggle DataFrames and the CpG-name Series.
PANDAS_GLOBALS = {
    ("builtins", "slice"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.numeric", "_frombuffer"),
    ("pandas._libs.internals", "_unpickle_block"), ("pandas.core.frame", "DataFrame"),
    ("pandas.core.series", "Series"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.internals.managers", "SingleBlockManager"),
}
# Globals resolved to _State instead of the real class.
STATE_GLOBALS = {
    ("sklearn.preprocessing._data", "RobustScaler"),
    ("pyaging.models.neural_network_model", "AltumAge"),
    ("torch.nn.modules.linear", "Linear"),
    ("torch.nn.modules.batchnorm", "BatchNorm1d"),
}


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that resolves only an explicit allow-list of globals.

    Args:
        file: binary file object.
        allowed: (module, name) pairs resolved to the real object.
        state: (module, name) pairs resolved to :class:`_State`.
        extra: {(module, name): object} resolved to the given object (used for
            the torch tensor rebuild functions).
        persistent_load: optional callback for persistent IDs (torch storages).
    """

    def __init__(self, file, allowed=frozenset(), state=frozenset(), extra=None, persistent_load=None):
        super().__init__(file)
        # Compare canonical module names, so numpy.core.x and numpy._core.x match.
        self._allowed = {(_MODULE_ALIASES.get(m, m), n) for m, n in allowed}
        self._state, self._extra = set(state), dict(extra or {})
        self._pload = persistent_load

    def find_class(self, module, name):
        key = (module, name)
        if key in self._extra:
            return self._extra[key]
        if key in self._state:
            return _State
        canonical = _MODULE_ALIASES.get(module, module)
        if (canonical, name) in self._allowed:
            return getattr(importlib.import_module(canonical), name)
        raise pickle.UnpicklingError(f"global {module}.{name} is not on the allow-list")

    def persistent_load(self, pid):
        if self._pload is None:
            raise pickle.UnpicklingError("persistent IDs are not allowed here")
        return self._pload(pid)


def safe_load_pickle(path: Path, allowed=PANDAS_GLOBALS, state=frozenset()):
    """Load a pickle file with :class:`RestrictedUnpickler` (pandas/numpy data only by default)."""
    with open(path, "rb") as f:
        return RestrictedUnpickler(f, allowed, state).load()


# --------------------------------------------------------------------------
# GraphAge data and splits
# --------------------------------------------------------------------------

def load_altumage_cpgs(path: Path | None = None) -> list[str]:
    """The 20,318 AltumAge CpGs, in AltumAge's input order."""
    cpgs = safe_load_pickle(path or ALTUM_DIR / "multi_platform_cpgs.pkl")
    cpgs = [str(c) for c in np.asarray(cpgs)]
    if len(cpgs) != N_ALTUM_CPGS or len(set(cpgs)) != N_ALTUM_CPGS:
        raise ValueError(f"expected {N_ALTUM_CPGS} unique CpG names, got {len(cpgs)} ({len(set(cpgs))} unique)")
    return cpgs


def select_blood(df: pd.DataFrame, cpgs: list[str]) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """GraphAge's per-study selection: AltumAge CpGs + meta, 'blood' rows, no NaN.

    Same result as GraphAge's ``df[cols + meta][tissue has 'blood'].dropna()``.
    Columns keep the study's own order (callers reorder them); rows keep the
    file order, which the split below depends on.

    Returns:
        (selected frame, positions of the kept rows in the file, counts) where
        counts has n_file, n_blood, n_kept, n_blood_with_nan, n_cpgs_present.
    """
    cols = df.columns[df.columns.isin(cpgs)].tolist()
    sub = df[cols + META_COLS]
    blood = sub["tissue_type"].astype("string").str.lower().str.contains("blood", na=False).to_numpy(bool)
    complete = sub.notna().all(axis=1).to_numpy()
    pos = np.flatnonzero(blood & complete)
    counts = {"n_file": int(len(df)), "n_blood": int(blood.sum()), "n_kept": int(len(pos)),
              "n_blood_with_nan": int(blood.sum() - len(pos)), "n_cpgs_present": len(cols)}
    return sub.iloc[pos], pos, counts


def load_blood_studies(folder: Path = KAGGLE_DIR, cpgs: list[str] | None = None,
                       verbose: bool = False) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load every study pickle, apply :func:`select_blood`, and stack the kept rows.

    Files are read one at a time (sorted by name), so peak memory is about one
    study plus the output.

    Returns:
        X: float32 array (n_samples, 20,318), columns in AltumAge order; a CpG
           absent from a study is NaN for that study (counted in the table).
        meta: one row per sample (index = sample ID): age, gender, dataset,
           tissue_type, file (pickle stem), row_in_file, n_file_rows.
        table: one row per file with the selection counts.
    """
    cpgs = cpgs or load_altumage_cpgs()
    blocks, metas, rows = [], [], []
    for path in sorted(folder.glob("*.pkl")):
        df = safe_load_pickle(path)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{path.name}: expected a DataFrame, got {type(df).__name__}")
        kept, pos, counts = select_blood(df, cpgs)
        datasets = sorted(kept["dataset"].astype(str).unique()) if len(kept) else []
        rows.append({"file": path.stem, **counts, "datasets": ";".join(datasets)})
        if verbose:
            print(f"{path.stem:14s} file {counts['n_file']:5d}  blood {counts['n_blood']:5d}  "
                  f"kept {counts['n_kept']:5d}  cpgs {counts['n_cpgs_present']}", flush=True)
        if len(kept):
            blocks.append(kept.reindex(columns=cpgs).to_numpy(dtype=np.float32))
            m = kept[META_COLS].copy()
            m["file"], m["row_in_file"], m["n_file_rows"] = path.stem, pos, len(df)
            metas.append(m)
        del df, kept
    X = np.concatenate(blocks)
    meta = pd.concat(metas)
    meta["age"] = meta["age"].astype(np.float64)
    meta.index.name = "sample"
    return X, meta, pd.DataFrame(rows)


def _split_positions(n: int, test_size: float, random_state: int) -> np.ndarray:
    """Test positions of ``train_test_split(range(n), test_size, random_state)``.

    ``train_test_split`` only permutes positions, so this is the same partition
    as splitting a DataFrame with n rows.
    """
    from sklearn.model_selection import train_test_split

    return train_test_split(np.arange(n), test_size=test_size, random_state=random_state)[1]


def graphage_split(meta: pd.DataFrame, random_state: int = GRAPHAGE_SEED,
                   test_size: float = GRAPHAGE_TEST_SIZE) -> np.ndarray:
    """GraphAge's split: ``train_test_split`` over the kept rows of each study file.

    Rows must be in file order within each study (as :func:`load_blood_studies`
    returns them). Returns a boolean test mask aligned with ``meta``.
    """
    mask = np.zeros(len(meta), dtype=bool)
    files = meta["file"].to_numpy()
    for f in pd.unique(files):
        idx = np.flatnonzero(files == f)
        mask[idx[_split_positions(len(idx), test_size, random_state)]] = True
    return mask


def altumage_train_mask(meta: pd.DataFrame) -> np.ndarray:
    """Samples that were probably in the pretrained AltumAge's training data.

    AltumAge's notebook splits each study with ``train_test_split(df,
    test_size=0.4, random_state=1)`` over all rows, before any tissue filter.
    Assuming the Kaggle files keep AltumAge's row order, a sample was in
    AltumAge's training part when its file position is not in that split's
    test part. This is an estimate; a much lower AltumAge error on these
    samples is the check that it holds.
    """
    mask = np.zeros(len(meta), dtype=bool)
    files = meta["file"].to_numpy()
    for f in pd.unique(files):
        idx = np.flatnonzero(files == f)
        n_file = int(meta["n_file_rows"].iloc[idx[0]])
        test_pos = _split_positions(n_file, ALTUM_TEST_SIZE, ALTUM_SEED)
        mask[idx] = ~np.isin(meta["row_in_file"].to_numpy()[idx], test_pos)
    return mask


def study_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Leave-study-out folds: whole studies (groups) per fold, balanced sample counts."""
    return group_folds(np.asarray(groups), n_folds, seed)


def within_study_folds(datasets: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """K-fold analog of GraphAge's split: every study is dealt evenly into all folds.

    Within each study the rows are shuffled and assigned folds 0..K-1 in turn,
    starting at a random fold, so every study has about 1/K of its samples in
    each fold and small studies do not all fill fold 0 first.
    """
    datasets = np.asarray(datasets)
    rng = np.random.default_rng(seed)
    folds = np.empty(len(datasets), dtype=np.int64)
    for d in np.unique(datasets):
        idx = np.flatnonzero(datasets == d)
        start = rng.integers(n_folds)
        folds[rng.permutation(idx)] = (start + np.arange(len(idx))) % n_folds
    return folds


def duplicate_samples(X: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Sample IDs or exact beta profiles that occur more than once (e.g. GSE and E-GEOD copies).

    Returns one row per repeated ID or profile, with its samples and studies.
    """
    ids = meta.index.to_numpy().astype(str)
    profile = np.array([hashlib.sha1(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X])
    datasets = meta["dataset"].astype(str).to_numpy()
    out = []
    for key, values in (("sample_id", ids), ("profile", profile)):
        dup = pd.Series(values).duplicated(keep=False).to_numpy()
        for v in np.unique(values[dup]):
            rows = np.flatnonzero(values == v)
            out.append({"key": key, "value": v if key == "sample_id" else v[:12], "n": len(rows),
                        "samples": ";".join(ids[rows]), "datasets": ";".join(datasets[rows])})
    return pd.DataFrame(out, columns=["key", "value", "n", "samples", "datasets"])


# --------------------------------------------------------------------------
# AltumAge
# --------------------------------------------------------------------------

class AltumAgeNet(nn.Module):
    """AltumAge architecture: [BatchNorm -> Linear -> SELU] x 5 hidden layers of 32 -> BatchNorm -> Linear.

    Layer names match the pyaging AltumAge module, so the pretrained weights load
    by name. ``noise`` adds Gaussian dropout (multiplicative N(1, p/(1-p)) noise)
    after each hidden BatchNorm in training mode, as in AltumAge's Keras model.
    The output is age in years (AltumAge trains on untransformed age).
    """

    def __init__(self, n_inputs: int = N_ALTUM_CPGS, hidden: int = 32, n_hidden: int = 5,
                 noise: float = 0.0, eps: float = 1e-3, momentum: float = 0.01):
        super().__init__()
        sizes = [n_inputs] + [hidden] * n_hidden
        for i in range(n_hidden + 1):
            # momentum 0.01 in torch = Keras' default momentum 0.99
            self.add_module(f"bn{i + 1}", nn.BatchNorm1d(sizes[i], eps=eps, momentum=momentum))
            self.add_module(f"linear{i + 1}", nn.Linear(sizes[i], hidden if i < n_hidden else 1))
        self.n_hidden, self.noise = n_hidden, noise

    def init_like_keras(self, bias: float = 0.0) -> "AltumAgeNet":
        """AltumAge's initialization: LeCun-normal hidden kernels, Glorot-uniform output, zero biases.

        ``bias`` sets the output bias (we use the training mean age, so the
        short training on ~3,000 samples does not spend its first epochs
        moving the output from 0 to the mean age).
        """
        for i in range(1, self.n_hidden + 2):
            lin = getattr(self, f"linear{i}")
            if i <= self.n_hidden:
                nn.init.normal_(lin.weight, std=lin.in_features ** -0.5)
            else:
                nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.constant_(getattr(self, f"linear{self.n_hidden + 1}").bias, bias)
        return self

    def _gaussian_dropout(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.noise <= 0:
            return x
        sd = (self.noise / (1.0 - self.noise)) ** 0.5
        return x * (1.0 + sd * torch.randn_like(x))

    def forward(self, x: torch.Tensor, return_first_bn: bool = False):
        """Predicted age (n,). With ``return_first_bn`` also the first BatchNorm output
        (AltumAge puts an activity penalty on it)."""
        first = None
        for i in range(self.n_hidden + 1):
            x = getattr(self, f"bn{i + 1}")(x)
            if i == 0:
                first = x
            if i < self.n_hidden:
                x = F.selu(getattr(self, f"linear{i + 1}")(self._gaussian_dropout(x)))
        out = getattr(self, f"linear{self.n_hidden + 1}")(x).squeeze(-1)
        return (out, first) if return_first_bn else out


_STORAGE_DTYPES = {"FloatStorage": torch.float32, "DoubleStorage": torch.float64,
                   "LongStorage": torch.int64, "IntStorage": torch.int32}


def _rebuild_tensor(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None, *rest):
    """Replacement for ``torch._utils._rebuild_tensor_v2``: a strided copy of a flat storage."""
    return torch.as_strided(storage, tuple(size), tuple(stride), storage_offset).clone()


def _rebuild_parameter(data, requires_grad=False, backward_hooks=None, *rest):
    """Replacement for ``torch._utils._rebuild_parameter``: keep the plain tensor."""
    return data


def read_torch_zip(path: Path, state=STATE_GLOBALS) -> object:
    """Read a ``torch.save`` zip file without ``torch.load``.

    The pickle inside is read by :class:`RestrictedUnpickler`; storages are read
    from the archive as flat little-endian tensors, and modules come back as
    :class:`_State` holders (with ``_parameters``, ``_buffers``, ``_modules``).
    """
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pkl = [n for n in names if n.endswith("/data.pkl")]
    if len(pkl) != 1:
        raise ValueError(f"{path.name}: expected one data.pkl, found {pkl}")
    prefix = pkl[0][: -len("data.pkl")]
    if f"{prefix}byteorder" in names and z.read(f"{prefix}byteorder").decode() != "little":
        raise ValueError("only little-endian torch files are supported")

    def persistent_load(pid):
        kind, dtype, key, _location, numel = pid
        if kind != "storage" or not isinstance(dtype, torch.dtype):
            raise pickle.UnpicklingError(f"unexpected persistent id {pid!r}")
        buf = bytearray(z.read(f"{prefix}data/{key}"))
        t = torch.frombuffer(buf, dtype=dtype) if len(buf) else torch.empty(0, dtype=dtype)
        if t.numel() != numel:
            raise pickle.UnpicklingError(f"storage {key}: {t.numel()} values, expected {numel}")
        return t

    extra = {("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
             ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
             ("collections", "OrderedDict"): __import__("collections").OrderedDict,
             ("__builtin__", "set"): set, ("builtins", "set"): set}
    extra.update({("torch", name): dt for name, dt in _STORAGE_DTYPES.items()})
    return RestrictedUnpickler(io.BytesIO(z.read(pkl[0])), state=state, extra=extra,
                               persistent_load=persistent_load).load()


def load_altumage(folder: Path = ALTUM_DIR) -> tuple[AltumAgeNet, np.ndarray, np.ndarray, list[str]]:
    """Pretrained AltumAge (eval mode) plus its RobustScaler center and scale, and CpG order.

    Returns:
        (model, center, scale, cpgs): scale input as ``(x - center) / scale``,
        fill missing values with 0 after scaling, then call the model.
    """
    holder = read_torch_zip(folder / "AltumAge.pt")
    model = AltumAgeNet()
    sd = {}
    for name, mod in holder._modules.items():
        tensors = {**getattr(mod, "_parameters", {}), **getattr(mod, "_buffers", {})}
        for k, v in tensors.items():
            if v is not None:
                sd[f"{name}.{k}"] = v
        if name.startswith("bn"):
            getattr(model, name).eps = float(mod.eps)  # 0.001 (Keras default)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise ValueError(f"AltumAge weights do not match AltumAgeNet: missing {missing}, unexpected {unexpected}")
    model.eval()

    scaler = safe_load_pickle(folder / "scaler.pkl", allowed=PANDAS_GLOBALS, state=STATE_GLOBALS)
    center = np.asarray(scaler.center_, dtype=np.float64) if getattr(scaler, "with_centering", True) \
        else np.zeros(N_ALTUM_CPGS)
    scale = np.asarray(scaler.scale_, dtype=np.float64) if getattr(scaler, "with_scaling", True) \
        else np.ones(N_ALTUM_CPGS)
    cpgs = load_altumage_cpgs(folder / "multi_platform_cpgs.pkl")
    if center.shape != (N_ALTUM_CPGS,) or scale.shape != (N_ALTUM_CPGS,):
        raise ValueError(f"scaler shapes {center.shape}, {scale.shape}")
    return model, center, scale, cpgs


def predict_altumage(model: AltumAgeNet, X: np.ndarray, center: np.ndarray, scale: np.ndarray,
                     device: str = "cpu", batch: int = 1024) -> np.ndarray:
    """AltumAge's README recipe: RobustScaler transform, NaN -> 0, model output = age in years.

    ``X`` must have the 20,318 CpGs in AltumAge's order.
    """
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            z = (np.asarray(X[i:i + batch], dtype=np.float64) - center) / scale
            z = np.nan_to_num(z, nan=0.0)
            out.append(model(torch.as_tensor(z, dtype=torch.float32, device=device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)
