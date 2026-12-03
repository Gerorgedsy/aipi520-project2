"""Shared validation, chronological sorting, CV splitting, and prediction helpers."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

from src import config
from src.load import FEATURES, LEAKY_COLUMNS, RISKY_FEATURES, TARGET


def validate_feature_columns(df: pd.DataFrame) -> None:
    """Ensure required features exist and leaky/risky columns are excluded."""
    forbidden = set(LEAKY_COLUMNS) | set(RISKY_FEATURES)
    overlap = forbidden & set(FEATURES)
    if overlap:
        raise ValueError(f"Forbidden columns present in FEATURES: {sorted(overlap)}")
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows by start_date (and ID if available) for deterministic time CV."""
    sort_cols = [col for col in ("start_date", config.ID_COL) if col in df.columns]
    if not sort_cols:
        return df.reset_index(drop=True)
    return df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def select_cv_splitter(y: pd.Series, n_splits: int, random_state: int = config.SEED):
    """Use TimeSeriesSplit when every fold has both classes; else StratifiedKFold."""
    y_arr = np.asarray(y, dtype=int)
    ts_cv = TimeSeriesSplit(n_splits=n_splits)
    if all(
        len(np.unique(y_arr[tr])) == 2 and len(np.unique(y_arr[va])) == 2
        for tr, va in ts_cv.split(y_arr)
    ):
        return ts_cv

    min_class_count = int(np.bincount(y_arr).min()) if len(np.unique(y_arr)) == 2 else 0
    if min_class_count < 2:
        raise ValueError("Data must contain at least 2 samples of each class for CV.")
    return StratifiedKFold(
        n_splits=min(n_splits, min_class_count),
        shuffle=True,
        random_state=random_state,
    )


def predict_success_proba(model, df: pd.DataFrame, columns: list[str] | None = None) -> np.ndarray:
    """Return 1D array of predicted success probabilities in [0, 1].

    `columns` defaults to the tabular FEATURES; models that also read text pass
    their own input columns (e.g. FEATURES + TEXT_FEATURES).
    """
    columns = FEATURES if columns is None else columns
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    probs = np.asarray(model.predict_proba(df[columns])[:, 1], dtype=float)
    if not np.all(np.isfinite(probs)):
        raise ValueError("Predicted probabilities contain NaN or infinite values.")
    return np.clip(probs, 0.0, 1.0)


def paired_bootstrap(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_boot: int = 2000,
    random_state: int = config.SEED,
) -> pd.DataFrame:
    """Paired bootstrap CIs for metric differences between models on one split.

    Each resample draws the same rows for every model, so the CI reflects the
    difference between models rather than the noise of each model separately.
    For each (a, b) in pairs, reports a - b for ROC-AUC and Brier with a 95%
    percentile interval and the share of resamples where a beats b.
    """
    from sklearn.metrics import brier_score_loss, roc_auc_score

    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    n = len(y)
    stats = {pair: {"roc_auc": [], "brier": []} for pair in pairs}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        cache = {}
        for name in {m for pair in pairs for m in pair}:
            p = preds[name][idx]
            cache[name] = (roc_auc_score(yb, p), brier_score_loss(yb, p))
        for a, b in pairs:
            stats[(a, b)]["roc_auc"].append(cache[a][0] - cache[b][0])
            stats[(a, b)]["brier"].append(cache[a][1] - cache[b][1])

    rows = []
    for (a, b), s in stats.items():
        for metric, vals in s.items():
            vals = np.asarray(vals)
            point = (roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b]) if metric == "roc_auc"
                     else brier_score_loss(y, preds[a]) - brier_score_loss(y, preds[b]))
            better = vals > 0 if metric == "roc_auc" else vals < 0
            rows.append({"comparison": f"{a} - {b}", "metric": metric, "diff": float(point),
                         "ci_low": float(np.percentile(vals, 2.5)),
                         "ci_high": float(np.percentile(vals, 97.5)),
                         "p_a_better": float(better.mean()), "n_boot": int(len(vals))})
    return pd.DataFrame(rows)
