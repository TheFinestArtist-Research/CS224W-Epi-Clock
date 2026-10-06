"""Evaluation metrics for age prediction (all in years).

Error is defined as ``prediction - true age``, so a positive bias means the
clock predicts people as older than they are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, median absolute error, bias (median signed error), and Pearson r.

    Also returns mean signed error, RMSE, and n for completeness.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    r = stats.pearsonr(y_true, y_pred).statistic if len(y_true) > 2 and np.std(y_true) > 0 else np.nan
    return {
        "n": int(len(err)),
        "mae": float(np.mean(np.abs(err))),
        "medae": float(np.median(np.abs(err))),
        "bias": float(np.median(err)),
        "mean_error": float(np.mean(err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "pearson_r": float(r),
    }


def grouped_metrics(df: pd.DataFrame, by: str | list[str], true_col: str = "age",
                    pred_col: str = "pred") -> pd.DataFrame:
    """Apply :func:`regression_metrics` within each group of ``df``."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip([by] if isinstance(by, str) else by, key)),
                     **regression_metrics(g[true_col], g[pred_col])})
    return pd.DataFrame(rows)


def mean_sd(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """Mean and standard deviation (over seeds) of metric columns."""
    agg = df.groupby(by)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.reset_index()
