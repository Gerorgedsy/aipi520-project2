"""Offline tests for the TF-IDF + tabular logistic regression model.

Run with:  pytest -q
Uses tests/fixtures/sample_trials.jsonl.gz, so no network or full dataset is needed.
min_df=1 because the fixture has only a few dozen training trials.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models import text_model as tm
from src.build_dataset import build
from src.features import build_features
from src.load import FEATURES, LEAKY_COLUMNS, RISKY_FEATURES, TARGET, TEXT_FEATURES
from src.split import assign_split

FIXTURE = Path(__file__).parent / "fixtures" / "sample_trials.jsonl.gz"
SMALL_GRID = {"clf__C": [0.1, 1.0]}


@pytest.fixture(scope="module")
def fixture_splits(tmp_path_factory):
    out = tmp_path_factory.mktemp("text_fixture")
    labeled = build(FIXTURE, out / "labeled.csv.gz")
    feats, _ = build_features(labeled, out / "features.csv.gz")
    split_col = assign_split(feats["start_date"])
    return tuple(feats[split_col == s].reset_index(drop=True) for s in ("train", "val", "test"))


def test_inputs_exclude_leaky_and_risky_columns():
    forbidden = set(LEAKY_COLUMNS) | set(RISKY_FEATURES)
    assert not forbidden & set(tm.INPUT_COLUMNS)
    assert tm.INPUT_COLUMNS == FEATURES + TEXT_FEATURES


@pytest.mark.parametrize("mode", tm.MODES)
def test_each_mode_reads_only_its_block(fixture_splits, mode):
    train, val, _ = fixture_splits
    pipe = tm.build_pipeline(mode=mode, min_df=1).fit(train[tm.INPUT_COLUMNS], train[TARGET])
    blocks = {n.split("__", 1)[0] for n in pipe.named_steps["features"].get_feature_names_out()}
    has_tab = "tab" in blocks
    has_text = any(b.startswith("txt_") for b in blocks)
    assert has_tab == (mode in ("tabular", "combined"))
    assert has_text == (mode in ("text", "combined"))

    p = tm.predict_success_proba(pipe, val, columns=tm.INPUT_COLUMNS)
    assert p.shape == (len(val),) and np.all((p >= 0) & (p <= 1))


def test_missing_text_becomes_empty_string(fixture_splits):
    """Real CSVs load missing text as the np.nan singleton in object columns."""
    train, val, _ = fixture_splits

    def with_holes(df, every):
        out = df.copy()
        for col in TEXT_FEATURES:
            vals = out[col].astype(object).tolist()
            out[col] = pd.Series([np.nan if i % every == 0 else v for i, v in enumerate(vals)],
                                 index=out.index, dtype=object)
        return out

    train_h, val_h = with_holes(train, 3), with_holes(val, 2)
    assert train_h[TEXT_FEATURES[0]].iloc[0] is np.nan
    pipe = tm.build_pipeline(min_df=1).fit(train_h[tm.INPUT_COLUMNS], train_h[TARGET])
    p = tm.predict_success_proba(pipe, val_h, columns=tm.INPUT_COLUMNS)
    assert np.all(np.isfinite(p))


def test_tuning_is_order_invariant(fixture_splits):
    train, val, _ = fixture_splits
    s1 = tm.tune_text_model(train, param_grid=SMALL_GRID, n_splits=2, min_df=1)
    s2 = tm.tune_text_model(train.sample(frac=1.0, random_state=3).reset_index(drop=True),
                            param_grid=SMALL_GRID, n_splits=2, min_df=1)
    assert s1.best_params_ == s2.best_params_
    np.testing.assert_allclose(
        tm.predict_success_proba(s1.best_estimator_, val, columns=tm.INPUT_COLUMNS),
        tm.predict_success_proba(s2.best_estimator_, val, columns=tm.INPUT_COLUMNS))
    assert s1.best_estimator_.memory is None  # temporary cache is not left attached


def test_validation_rejects_missing_text_column(fixture_splits):
    train, _, _ = fixture_splits
    with pytest.raises(ValueError, match="Missing text columns"):
        tm.validate_text_columns(train.drop(columns=["eligibility_criteria"]))


def test_top_coefficients_have_both_directions(fixture_splits):
    train, _, _ = fixture_splits
    pipe = tm.build_pipeline(min_df=1).fit(train[tm.INPUT_COLUMNS], train[TARGET])
    top = tm.top_coefficients(pipe, top_n=5)
    assert set(top["direction"]) == {"completes", "stops"}
    assert (top.loc[top["direction"] == "completes", "coef"] > 0).all()
    assert (top.loc[top["direction"] == "stops", "coef"] < 0).all()


def test_tuned_wrapper_fits_and_predicts(fixture_splits):
    train, val, _ = fixture_splits
    model = tm.TunedTextModel(param_grid=SMALL_GRID, n_splits=2, min_df=1)
    model.fit(train[tm.INPUT_COLUMNS], train[TARGET])
    assert model.best_params_["clf__C"] in SMALL_GRID["clf__C"] + [1.0]
    p = model.predict_proba(val)[:, 1]
    assert p.shape == (len(val),)


def test_ablation_and_cli_report(fixture_splits, monkeypatch, tmp_path):
    res = tm.run_ablation(splits=fixture_splits, param_grid=SMALL_GRID, n_splits=2,
                          min_df=1, verbose=False)
    assert [r["mode"] for r in res["ablation"]] == list(tm.MODES)

    report = tmp_path / "text_report.json"
    monkeypatch.setattr(tm, "load_splits", lambda: fixture_splits)
    monkeypatch.setattr(sys, "argv", ["models.text_model", "--fast", "--cv-splits", "2",
                                      "--min-df", "1", "--eval-test",
                                      "--report-path", str(report)])
    tm.main()
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["mode"] == "combined"
    assert data["test_metrics"] is not None
    assert data["top_coefficients"]
