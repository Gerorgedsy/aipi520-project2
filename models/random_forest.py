"""Random Forest classifier with GridSearchCV tuning for clinical trial success.

Run from the repository root:
    python -m models.random_forest
    python -m models.random_forest --eval-test --report-path models/rf_report.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from models.utils import (predict_success_proba, select_cv_splitter,
                          sort_chronologically, validate_feature_columns)
from src import config
from src.evaluate import calibration_table, evaluate
from src.load import FEATURES, TARGET, load_splits, make_preprocessor

DEFAULT_PARAM_GRID = {
    "clf__max_depth": [10, 20, None],
    "clf__min_samples_leaf": [5, 20, 50],
    "clf__max_features": ["sqrt", 0.3],
}

FAST_PARAM_GRID = {
    "clf__max_depth": [10, None],
    "clf__min_samples_leaf": [5, 20],
    "clf__max_features": ["sqrt"],
}


def build_param_grid(fast: bool = False) -> dict:
    """Return a copy of the hyperparameter grid for GridSearchCV."""
    grid = FAST_PARAM_GRID if fast else DEFAULT_PARAM_GRID
    return {k: list(v) for k, v in grid.items()}


def build_pipeline(
    n_estimators: int = 200,
    random_state: int = config.SEED,
    n_jobs: int = -1,
) -> Pipeline:
    """Build an unfitted preprocessing + Random Forest pipeline.

    Scaling is disabled (`scale_numeric=False`) because decision trees are
    invariant to monotonic feature rescaling, and `class_weight` stays None
    so predicted probabilities remain anchored to the training base rate.
    """
    return Pipeline([
        ("pre", make_preprocessor(scale_numeric=False)),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )),
    ])


def tune_random_forest(
    train_df: pd.DataFrame,
    param_grid: dict | None = None,
    n_splits: int = 3,
    n_estimators: int = 200,
    random_state: int = config.SEED,
    n_jobs: int = -1,
    verbose: int = 1,
) -> GridSearchCV:
    """Fit GridSearchCV strictly on the training split."""
    validate_feature_columns(train_df)
    ordered = sort_chronologically(train_df)
    y_train = ordered[TARGET].astype(int)
    cv = select_cv_splitter(y_train, n_splits=n_splits, random_state=random_state)

    search = GridSearchCV(
        estimator=build_pipeline(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        param_grid=param_grid if param_grid is not None else build_param_grid(),
        scoring={
            "roc_auc": "roc_auc",
            "neg_brier": "neg_brier_score",
            "neg_log_loss": "neg_log_loss",
        },
        refit="roc_auc",
        cv=cv,
        n_jobs=1,  # parallelism lives inside RandomForestClassifier to avoid oversubscription
        verbose=verbose,
        return_train_score=False,
    )
    search.fit(ordered[FEATURES], y_train)
    return search


def format_cv_results(search: GridSearchCV, top_n: int = 10) -> pd.DataFrame:
    """Return top hyperparameter combinations ranked by mean CV ROC-AUC."""
    cv_df = pd.DataFrame(search.cv_results_)
    param_cols = [c for c in cv_df.columns if c.startswith("param_")]
    summary = cv_df[
        param_cols + ["mean_test_roc_auc", "std_test_roc_auc", "mean_test_neg_brier", "mean_test_neg_log_loss"]
    ].copy()
    summary["mean_cv_brier"] = -summary.pop("mean_test_neg_brier")
    summary["mean_cv_log_loss"] = -summary.pop("mean_test_neg_log_loss")
    summary = summary.rename(columns={
        "mean_test_roc_auc": "mean_cv_roc_auc",
        "std_test_roc_auc": "std_cv_roc_auc",
    })
    return summary.sort_values("mean_cv_roc_auc", ascending=False).head(top_n).reset_index(drop=True)


def extract_feature_importances(model: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """Return top_n features sorted by Random Forest Gini importance."""
    names = model.named_steps["pre"].get_feature_names_out()
    importances = model.named_steps["clf"].feature_importances_
    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def run_experiment(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    param_grid: dict | None = None,
    n_splits: int = 3,
    n_estimators: int = 200,
    eval_test: bool = False,
    report_path: Path | str | None = None,
    verbose: bool = True,
) -> dict:
    """Tune on train, score on validation, and optionally evaluate once on test."""
    train, val, test = load_splits() if splits is None else splits

    search = tune_random_forest(
        train,
        param_grid=param_grid,
        n_splits=n_splits,
        n_estimators=n_estimators,
        verbose=1 if verbose else 0,
    )
    best_model = search.best_estimator_
    cv_table = format_cv_results(search)
    importances = extract_feature_importances(best_model)

    p_val = predict_success_proba(best_model, val)
    val_metrics = evaluate(val[TARGET], p_val, name="random forest / validation", verbose=verbose)
    val_cal = calibration_table(val[TARGET], p_val)

    if verbose:
        print("\n[cv] top hyperparameter configurations:")
        print(cv_table.to_string(index=False))
        print(f"\n[cv] best params: {search.best_params_}")
        print("\n[val] calibration table:")
        print(val_cal.to_string(index=False))
        print("\n[model] top feature importances:")
        print(importances.to_string(index=False))

    result = {
        "best_params": search.best_params_,
        "best_cv_roc_auc": float(search.best_score_),
        "cv_top_results": cv_table.to_dict(orient="records"),
        "validation_metrics": val_metrics,
        "validation_calibration": [
            {k: (str(v) if k == "bin" else float(v) if isinstance(v, (np.floating, float)) else int(v))
             for k, v in row.items()}
            for row in val_cal.to_dict(orient="records")
        ],
        "top_feature_importances": importances.to_dict(orient="records"),
        "test_metrics": None,
    }

    if eval_test:
        p_test = predict_success_proba(best_model, test)
        result["test_metrics"] = evaluate(test[TARGET], p_test, name="random forest / test", verbose=verbose)
        if verbose:
            print("\n[test] calibration table:")
            print(calibration_table(test[TARGET], p_test).to_string(index=False))

    if report_path is not None:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if verbose:
            print(f"\n[done] saved report -> {out_path}")

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-estimators", type=int, default=200, help="Number of trees per forest.")
    ap.add_argument("--cv-splits", type=int, default=3, help="Number of time-series CV splits inside train.")
    ap.add_argument("--fast", action="store_true", help="Use a smaller hyperparameter grid.")
    ap.add_argument("--eval-test", action="store_true", help="Also evaluate once on the held-out test split.")
    ap.add_argument("--report-path", type=str, default=None, help="Optional JSON path to save metrics.")
    args = ap.parse_args()

    run_experiment(
        param_grid=build_param_grid(fast=args.fast),
        n_splits=args.cv_splits,
        n_estimators=args.n_estimators,
        eval_test=args.eval_test,
        report_path=args.report_path,
        verbose=True,
    )


if __name__ == "__main__":
    main()
