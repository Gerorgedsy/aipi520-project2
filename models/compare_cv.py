"""Cross-validation comparison suite for all candidate models.

Evaluates registered models on identical chronological CV folds so every
teammate's model is compared fairly before touching the held-out test set.

Run from the repository root:
    python -m models.compare_cv
    python -m models.compare_cv --n-splits 5 --report-path models/cv_comparison.json
"""
import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from models.random_forest import build_pipeline as build_rf_pipeline
from models.text_model import INPUT_COLUMNS, TunedTextModel
from models.utils import (predict_success_proba, select_cv_splitter,
                          sort_chronologically, validate_feature_columns)
from src import config
from src.evaluate import evaluate
from src.load import FEATURES, TARGET, load_splits, make_preprocessor

TUNED_RF_PARAMS = {
    "clf__max_depth": 20,
    "clf__max_features": "sqrt",
    "clf__min_samples_leaf": 20,
}

CV_METRICS = ("roc_auc", "pr_auc_success", "pr_auc_failure", "brier", "log_loss")


def build_logistic_regression_pipeline() -> Pipeline:
    """Return an unfitted L2 logistic regression baseline pipeline."""
    return Pipeline([
        ("pre", make_preprocessor(scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=config.SEED)),
    ])


def build_tuned_random_forest_pipeline(
    n_estimators: int = 200,
    n_jobs: int = -1,
) -> Pipeline:
    """Return an unfitted Random Forest pipeline with tuned hyperparameters."""
    pipe = build_rf_pipeline(
        n_estimators=n_estimators,
        random_state=config.SEED,
        n_jobs=n_jobs,
    )
    return pipe.set_params(**TUNED_RF_PARAMS)


def get_model_factories(
    selected: list[str] | None = None,
    n_estimators: int = 200,
    n_jobs: int = -1,
    text_min_df: int = 5,
) -> dict[str, Callable[[], Pipeline]]:
    """Build the registry of unfitted model factories for CV comparison.

    Teammates can add their model factory here once ready to compare all three.
    """
    registry: dict[str, Callable[[], Pipeline]] = {
        "logistic_regression": build_logistic_regression_pipeline,
        "random_forest": lambda: build_tuned_random_forest_pipeline(
            n_estimators=n_estimators,
            n_jobs=n_jobs,
        ),
        # Re-tunes C inside each outer training fold (nested CV), so no
        # hyperparameter here was chosen on data that overlaps a validation fold.
        "text_logistic": lambda: TunedTextModel(mode="combined", min_df=text_min_df),
    }
    if selected is None:
        return registry

    unknown = [name for name in selected if name not in registry]
    if unknown:
        raise ValueError(
            f"Unknown model(s): {unknown}. Available: {sorted(registry)}"
        )
    return {name: registry[name] for name in selected}


def _summarize_folds(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold metrics into mean/std summary sorted by ROC-AUC."""
    rows = []
    for model_name, group in fold_df.groupby("model", sort=False):
        row: dict[str, object] = {
            "model": model_name,
            "n_folds": int(len(group)),
            "total_fit_seconds": float(group["fit_seconds"].sum()),
            "brier_baseline_mean": float(group["brier_baseline"].mean()),
        }
        for metric in CV_METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )


def compare_models_cv(
    df: pd.DataFrame,
    models: dict[str, Callable[[], Pipeline]] | None = None,
    n_splits: int = 5,
    random_state: int = config.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run identical chronological CV folds across all given model factories."""
    validate_feature_columns(df)
    factories = models if models is not None else get_model_factories()
    if not factories:
        raise ValueError("At least one model must be provided for CV comparison.")

    ordered = sort_chronologically(df)
    y_all = ordered[TARGET].astype(int)
    splitter = select_cv_splitter(y_all, n_splits=n_splits, random_state=random_state)
    folds = list(splitter.split(ordered[FEATURES], y_all))

    fold_rows = []
    for model_name, factory in factories.items():
        for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
            train_fold = ordered.iloc[tr_idx]
            val_fold = ordered.iloc[va_idx]

            estimator = factory()
            t0 = time.perf_counter()
            # Tabular pipelines drop the extra text columns (remainder="drop").
            estimator.fit(train_fold[INPUT_COLUMNS], train_fold[TARGET].astype(int))
            fit_seconds = time.perf_counter() - t0

            p_val = predict_success_proba(estimator, val_fold, columns=INPUT_COLUMNS)
            metrics = evaluate(val_fold[TARGET], p_val, name=f"{model_name} / fold {fold_idx}", verbose=False)
            fold_rows.append({
                "model": model_name,
                "fold": fold_idx,
                "n_train": int(len(train_fold)),
                "n_val": int(len(val_fold)),
                "positive_rate": metrics["positive_rate"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc_success": metrics["pr_auc_success"],
                "pr_auc_failure": metrics["pr_auc_failure"],
                "brier": metrics["brier"],
                "brier_baseline": metrics["brier_baseline"],
                "log_loss": metrics["log_loss"],
                "fit_seconds": float(fit_seconds),
            })

    fold_df = pd.DataFrame(fold_rows)
    summary_df = _summarize_folds(fold_df)
    return summary_df, fold_df


def run_comparison(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    models: dict[str, Callable[[], Pipeline]] | None = None,
    n_splits: int = 5,
    include_val: bool = False,
    n_estimators: int = 200,
    n_jobs: int = -1,
    report_path: Path | str | None = None,
    verbose: bool = True,
) -> dict:
    """Compare models via CV on train (or train+val if include_val=True)."""
    train, val, _ = load_splits() if splits is None else splits
    cv_data = pd.concat([train, val], ignore_index=True) if include_val else train
    factories = models if models is not None else get_model_factories(
        n_estimators=n_estimators,
        n_jobs=n_jobs,
    )

    summary_df, fold_df = compare_models_cv(
        cv_data,
        models=factories,
        n_splits=n_splits,
        random_state=config.SEED,
    )

    if verbose:
        scope = "train + val" if include_val else "train"
        print(f"\n[cv-compare] {len(factories)} models x {fold_df['fold'].nunique()} folds on {scope} (n={len(cv_data)})")
        display_cols = [
            "model", "n_folds", "roc_auc_mean", "roc_auc_std",
            "pr_auc_success_mean", "pr_auc_failure_mean",
            "brier_mean", "log_loss_mean", "total_fit_seconds",
        ]
        print(summary_df[display_cols].to_string(index=False))
        print("\n[cv-compare] per-fold metrics:")
        print(fold_df[["model", "fold", "n_train", "n_val", "roc_auc", "pr_auc_failure", "brier", "log_loss"]].to_string(index=False))

    result = {
        "scope": "train+val" if include_val else "train",
        "n_rows": int(len(cv_data)),
        "n_splits": int(fold_df["fold"].nunique()),
        "summary": summary_df.to_dict(orient="records"),
        "folds": fold_df.to_dict(orient="records"),
    }

    if report_path is not None:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if verbose:
            print(f"\n[done] saved CV comparison -> {out_path}")

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, help="Subset of registered models to compare.")
    ap.add_argument("--n-splits", type=int, default=5, help="Number of chronological CV splits.")
    ap.add_argument("--include-val", action="store_true", help="Combine train and val for final CV comparison.")
    ap.add_argument("--n-estimators", type=int, default=200, help="Number of trees for Random Forest.")
    ap.add_argument("--text-min-df", type=int, default=5, help="Minimum document frequency for text terms.")
    ap.add_argument("--report-path", type=str, default=None, help="Optional JSON path to save comparison results.")
    args = ap.parse_args()

    factories = get_model_factories(
        selected=args.models,
        n_estimators=args.n_estimators,
        n_jobs=-1,
        text_min_df=args.text_min_df,
    )
    run_comparison(
        models=factories,
        n_splits=args.n_splits,
        include_val=args.include_val,
        n_estimators=args.n_estimators,
        report_path=args.report_path,
        verbose=True,
    )


if __name__ == "__main__":
    main()
