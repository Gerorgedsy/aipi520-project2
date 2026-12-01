"""Offline tests for the cross-validation model comparison suite."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from models import compare_cv
from src.build_dataset import build
from src.features import build_features
from src.load import make_preprocessor
from src.split import assign_split

FIXTURE = Path(__file__).parent / "fixtures" / "sample_trials.jsonl.gz"


@pytest.fixture(scope="module")
def fixture_splits(tmp_path_factory):
    out = tmp_path_factory.mktemp("cv_fixture")
    labeled = build(FIXTURE, out / "labeled.csv.gz")
    feats, _ = build_features(labeled, out / "features.csv.gz")
    split_col = assign_split(feats["start_date"])
    return tuple(feats[split_col == s].reset_index(drop=True) for s in ("train", "val", "test"))


def test_default_registry_contains_logistic_and_rf():
    factories = compare_cv.get_model_factories(n_estimators=10, n_jobs=1, text_min_df=1)
    assert list(factories) == ["logistic_regression", "random_forest", "text_logistic"]
    for factory in factories.values():
        pipe = factory()
        if isinstance(pipe, Pipeline):
            assert not hasattr(pipe.named_steps["clf"], "classes_")
        else:  # TunedTextModel builds its pipeline at fit time
            assert not hasattr(pipe, "best_estimator_")

    with pytest.raises(ValueError, match="Unknown model"):
        compare_cv.get_model_factories(selected=["nonexistent_model"])


def test_compare_models_cv_uses_identical_folds_and_valid_metrics(fixture_splits):
    train, _, _ = fixture_splits
    factories = compare_cv.get_model_factories(n_estimators=15, n_jobs=1, text_min_df=1)
    summary_df, fold_df = compare_cv.compare_models_cv(train, models=factories, n_splits=2)

    assert len(summary_df) == 3
    assert summary_df["roc_auc_mean"].is_monotonic_decreasing
    assert set(fold_df["model"]) == {"logistic_regression", "random_forest", "text_logistic"}

    lr_folds = fold_df[fold_df["model"] == "logistic_regression"].reset_index(drop=True)
    for other in ("random_forest", "text_logistic"):
        o = fold_df[fold_df["model"] == other].reset_index(drop=True)
        assert lr_folds["n_train"].tolist() == o["n_train"].tolist()
        assert lr_folds["n_val"].tolist() == o["n_val"].tolist()
        assert np.allclose(lr_folds["positive_rate"], o["positive_rate"])

    assert ((fold_df["roc_auc"] >= 0.0) & (fold_df["roc_auc"] <= 1.0)).all()
    assert (fold_df["brier"] >= 0.0).all()
    assert (fold_df["log_loss"] >= 0.0).all()


def test_compare_models_cv_is_order_invariant_and_reproducible(fixture_splits):
    train, _, _ = fixture_splits
    factories = compare_cv.get_model_factories(n_estimators=15, n_jobs=1, text_min_df=1)

    s1, f1 = compare_cv.compare_models_cv(train, models=factories, n_splits=2)
    shuffled = train.sample(frac=1.0, random_state=7).reset_index(drop=True)
    s2, f2 = compare_cv.compare_models_cv(shuffled, models=factories, n_splits=2)

    assert np.allclose(s1["roc_auc_mean"], s2["roc_auc_mean"])
    assert np.allclose(f1["roc_auc"], f2["roc_auc"])
    assert np.allclose(f1["brier"], f2["brier"])


def test_compare_models_cv_supports_custom_model_and_include_val(fixture_splits):
    factories = compare_cv.get_model_factories(selected=["logistic_regression"], n_estimators=10, n_jobs=1)
    factories["dummy_prior"] = lambda: Pipeline([
        ("pre", make_preprocessor(scale_numeric=False)),
        ("clf", DummyClassifier(strategy="prior")),
    ])

    res = compare_cv.run_comparison(
        splits=fixture_splits,
        models=factories,
        n_splits=2,
        include_val=True,
        verbose=False,
    )
    train, val, _ = fixture_splits
    assert res["scope"] == "train+val"
    assert res["n_rows"] == len(train) + len(val)
    assert {row["model"] for row in res["summary"]} == {"logistic_regression", "dummy_prior"}


def test_compare_cv_cli_smoke(fixture_splits, monkeypatch, tmp_path):
    report_file = tmp_path / "cv_compare.json"
    monkeypatch.setattr(compare_cv, "load_splits", lambda: fixture_splits)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "models.compare_cv",
            "--n-splits",
            "2",
            "--n-estimators",
            "10",
            "--text-min-df",
            "1",
            "--report-path",
            str(report_file),
        ],
    )
    compare_cv.main()
    assert report_file.exists()
    data = json.loads(report_file.read_text(encoding="utf-8"))
    assert data["scope"] == "train"
    assert len(data["summary"]) == 3
