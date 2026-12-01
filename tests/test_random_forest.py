"""Offline tests for the GridSearchCV Random Forest model.

Run with:  pytest -q
Uses tests/fixtures/sample_trials.jsonl.gz so no network or full dataset is needed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from models import random_forest as rf
from src import config
from src.build_dataset import build
from src.features import build_features
from src.load import FEATURES, LEAKY_COLUMNS, RISKY_FEATURES
from src.split import assign_split

FIXTURE = Path(__file__).parent / "fixtures" / "sample_trials.jsonl.gz"

SMALL_GRID = {
    "clf__max_depth": [3, None],
    "clf__min_samples_leaf": [2, 5],
    "clf__max_features": ["sqrt"],
}


@pytest.fixture(scope="module")
def fixture_splits(tmp_path_factory):
    out = tmp_path_factory.mktemp("rf_fixture")
    labeled = build(FIXTURE, out / "labeled.csv.gz")
    feats, _ = build_features(labeled, out / "features.csv.gz")
    split_col = assign_split(feats["start_date"])
    return tuple(feats[split_col == s].reset_index(drop=True) for s in ("train", "val", "test"))


def test_pipeline_excludes_leaky_and_risky_features(fixture_splits):
    train, _, _ = fixture_splits
    assert not (set(LEAKY_COLUMNS) & set(FEATURES))
    assert not (set(RISKY_FEATURES) & set(FEATURES))

    pipe = rf.build_pipeline(n_estimators=10, n_jobs=1)
    pipe.fit(train[FEATURES], train[config.TARGET])
    assert list(pipe.named_steps["pre"].feature_names_in_) == FEATURES


def test_grid_search_tunes_on_train_and_is_order_invariant(fixture_splits):
    train, val, _ = fixture_splits
    search = rf.tune_random_forest(
        train,
        param_grid=SMALL_GRID,
        n_splits=2,
        n_estimators=15,
        n_jobs=1,
        verbose=0,
    )
    assert search.best_params_["clf__max_depth"] in SMALL_GRID["clf__max_depth"]
    assert search.best_params_["clf__min_samples_leaf"] in SMALL_GRID["clf__min_samples_leaf"]
    assert set(["mean_test_roc_auc", "mean_test_neg_brier", "mean_test_neg_log_loss"]) <= set(
        search.cv_results_
    )

    shuffled_train = train.sample(frac=1.0, random_state=42).reset_index(drop=True)
    search_shuffled = rf.tune_random_forest(
        shuffled_train,
        param_grid=SMALL_GRID,
        n_splits=2,
        n_estimators=15,
        n_jobs=1,
        verbose=0,
    )
    assert search.best_score_ == pytest.approx(search_shuffled.best_score_)
    p_a = rf.predict_success_proba(search.best_estimator_, val)
    p_b = rf.predict_success_proba(search_shuffled.best_estimator_, val)
    assert np.allclose(p_a, p_b)


def test_predict_success_proba_valid_and_checks_columns(fixture_splits):
    train, val, _ = fixture_splits
    pipe = rf.build_pipeline(n_estimators=15, n_jobs=1)
    pipe.fit(train[FEATURES], train[config.TARGET])

    probs = rf.predict_success_proba(pipe, val)
    assert probs.ndim == 1
    assert len(probs) == len(val)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    with pytest.raises(ValueError, match="Missing required feature columns"):
        rf.predict_success_proba(pipe, val.drop(columns=[FEATURES[0]]))


def test_handles_unseen_categories_and_missing_values(fixture_splits):
    train, val, _ = fixture_splits
    pipe = rf.build_pipeline(n_estimators=15, n_jobs=1)
    pipe.fit(train[FEATURES], train[config.TARGET])

    corrupted = val.copy()
    corrupted["phases"] = "UNSEEN_PHASE_XYZ"
    corrupted["sponsor_class"] = np.nan
    corrupted["min_age_years"] = np.nan
    corrupted["n_arms"] = corrupted["n_arms"].astype(float)
    corrupted.loc[:, "n_arms"] = np.nan

    probs = rf.predict_success_proba(pipe, corrupted)
    assert len(probs) == len(corrupted)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_reproducibility_with_fixed_seed(fixture_splits):
    train, val, _ = fixture_splits
    s1 = rf.tune_random_forest(
        train, param_grid=SMALL_GRID, n_splits=2, n_estimators=20, n_jobs=1, verbose=0
    )
    s2 = rf.tune_random_forest(
        train, param_grid=SMALL_GRID, n_splits=2, n_estimators=20, n_jobs=1, verbose=0
    )
    assert s1.best_params_ == s2.best_params_
    assert s1.best_score_ == pytest.approx(s2.best_score_)
    assert np.allclose(
        rf.predict_success_proba(s1.best_estimator_, val),
        rf.predict_success_proba(s2.best_estimator_, val),
    )


def test_feature_importances_and_cv_summary(fixture_splits):
    train, _, _ = fixture_splits
    search = rf.tune_random_forest(
        train, param_grid=SMALL_GRID, n_splits=2, n_estimators=15, n_jobs=1, verbose=0
    )
    cv_df = rf.format_cv_results(search, top_n=4)
    assert len(cv_df) == 4
    assert cv_df["mean_cv_roc_auc"].is_monotonic_decreasing
    assert (cv_df["mean_cv_brier"] >= 0).all()
    assert (cv_df["mean_cv_log_loss"] >= 0).all()

    imp_df = rf.extract_feature_importances(search.best_estimator_, top_n=10)
    assert 0 < len(imp_df) <= 10
    assert imp_df["importance"].is_monotonic_decreasing
    assert (imp_df["importance"] >= 0).all()
    assert imp_df["importance"].sum() <= 1.0 + 1e-9


def test_run_experiment_test_guard_and_report(fixture_splits, tmp_path):
    report_file = tmp_path / "rf_report.json"
    res_no_test = rf.run_experiment(
        splits=fixture_splits,
        param_grid=SMALL_GRID,
        n_splits=2,
        n_estimators=15,
        eval_test=False,
        report_path=report_file,
        verbose=False,
    )
    assert res_no_test["test_metrics"] is None
    assert 0.0 <= res_no_test["validation_metrics"]["roc_auc"] <= 1.0
    assert 0.0 <= res_no_test["validation_metrics"]["brier"] <= 1.0
    assert report_file.exists()

    saved = json.loads(report_file.read_text(encoding="utf-8"))
    assert saved["best_params"] == res_no_test["best_params"]
    assert saved["test_metrics"] is None

    res_with_test = rf.run_experiment(
        splits=fixture_splits,
        param_grid=SMALL_GRID,
        n_splits=2,
        n_estimators=15,
        eval_test=True,
        verbose=False,
    )
    assert res_with_test["test_metrics"] is not None
    assert 0.0 <= res_with_test["test_metrics"]["roc_auc"] <= 1.0


def test_cli_entrypoint_smoke(fixture_splits, monkeypatch, tmp_path):
    report_file = tmp_path / "cli_report.json"
    monkeypatch.setattr(rf, "load_splits", lambda: fixture_splits)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "models.random_forest",
            "--fast",
            "--n-estimators",
            "10",
            "--cv-splits",
            "2",
            "--report-path",
            str(report_file),
        ],
    )
    rf.main()
    assert report_file.exists()
    data = json.loads(report_file.read_text(encoding="utf-8"))
    assert data["test_metrics"] is None
    assert "validation_metrics" in data
