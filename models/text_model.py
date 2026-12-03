"""Logistic regression on protocol text (TF-IDF) plus the shared tabular features.

Question this model answers: does the free text a sponsor writes in the
protocol (title, conditions, interventions, primary outcome, eligibility
criteria) carry signal about the trial's outcome beyond the structured fields?

Three variants share the same estimator and the same chronological CV folds:
    tabular   - shared tabular features only (a tuned logistic regression)
    text      - TF-IDF of TEXT_FEATURES only
    combined  - both (the model this file contributes)

Only protocol fields are used, and no column in LEAKY_COLUMNS or RISKY_FEATURES
enters the pipeline. Registry records are the LATEST version, so two kinds of
post-hoc text edits are guarded against (see TEXT_FIELDS and STATUS_TERMS_*):
  - sponsors sometimes add the outcome to the title ("... (Terminated)");
  - outcome measures are rewritten in a standard results format ("Percentage
    of Participants With ...") when results are posted, which mostly happens
    for completed trials, so that field acts as a proxy for has_results.

Run from the repository root:
    python -m models.text_model                      # tune combined, score val
    python -m models.text_model --ablation           # tabular vs text vs combined
    python -m models.text_model --field-ablation     # what each text field adds (leak check)
    python -m models.text_model --eval-test --report-path models/text_report.json
"""
import argparse
import json
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from models.utils import (paired_bootstrap, predict_success_proba, select_cv_splitter,
                          sort_chronologically, validate_feature_columns)
from src import config
from src.evaluate import calibration_table, evaluate
from src.load import (FEATURES, LEAKY_COLUMNS, RISKY_FEATURES, TARGET,
                      TEXT_FEATURES, load_splits, make_preprocessor)

MODES = ("tabular", "text", "combined")

# Columns the model reads. Callers pass df[INPUT_COLUMNS].
INPUT_COLUMNS = FEATURES + TEXT_FEATURES

# Long free-text fields get a larger vocabulary than short list-like fields.
MAX_FEATURES = {
    "brief_title": 5_000,
    "conditions": 3_000,
    "intervention_names": 3_000,
    "primary_outcome_measures": 5_000,
    "eligibility_criteria": 20_000,
}

# Text fields used by default. primary_outcome_measures is left out: its wording
# is rewritten when results are posted (see module docstring), so it leaks
# has_results. --field-ablation measures what adding it back changes.
TEXT_FIELDS = [f for f in TEXT_FEATURES if f != "primary_outcome_measures"]

# Words that state how the trial ended. Removed from every text field; the title
# list is wider because titles are where sponsors append the final status.
STATUS_TERMS_ALL = frozenset({"terminated", "termination", "withdrawn", "halted"})
STATUS_TERMS_TITLE = STATUS_TERMS_ALL | {"completed", "stopped", "discontinued", "suspended",
                                         "cancelled", "canceled"}

DEFAULT_PARAM_GRID = {"clf__C": [0.03, 0.1, 0.3, 1.0, 3.0]}
FAST_PARAM_GRID = {"clf__C": [0.1, 1.0]}


def _as_documents(raw) -> list[str]:
    """Missing cells (NaN/None) become empty strings; everything else is a string."""
    return [doc if isinstance(doc, str) else "" for doc in raw]


class _MissingSafeTfidf(TfidfVectorizer):
    """TfidfVectorizer that accepts missing text cells.

    TfidfVectorizer rejects np.nan before any custom preprocessor runs, and
    missing text loads from CSV as np.nan, so the cleaning has to happen here.
    """

    def fit(self, raw_documents, y=None):
        return super().fit(_as_documents(raw_documents), y)

    def fit_transform(self, raw_documents, y=None):
        return super().fit_transform(_as_documents(raw_documents), y)

    def transform(self, raw_documents):
        return super().transform(_as_documents(raw_documents))


def _stop_words(column: str, filter_status: bool) -> list[str]:
    words = set(ENGLISH_STOP_WORDS)
    if filter_status:
        words |= STATUS_TERMS_TITLE if column == "brief_title" else STATUS_TERMS_ALL
    return sorted(words)


def _make_vectorizer(column: str, min_df: int, filter_status: bool = True) -> TfidfVectorizer:
    return _MissingSafeTfidf(
        lowercase=True,
        stop_words=_stop_words(column, filter_status),
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.9,
        max_features=MAX_FEATURES.get(column, 5_000),
        sublinear_tf=True,
        dtype=np.float32,
    )


def build_param_grid(fast: bool = False) -> dict:
    """Return a copy of the hyperparameter grid for GridSearchCV."""
    grid = FAST_PARAM_GRID if fast else DEFAULT_PARAM_GRID
    return {k: list(v) for k, v in grid.items()}


def build_pipeline(
    mode: str = "combined",
    C: float = 1.0,
    min_df: int = 5,
    random_state: int = config.SEED,
    memory: str | None = None,
    text_fields: list[str] | None = None,
    filter_status: bool = True,
) -> Pipeline:
    """Build an unfitted TF-IDF (+ tabular) logistic regression pipeline.

    Each text column gets its own vectorizer so the learned weights can be read
    per field (a word in the eligibility criteria and the same word in the title
    are different features). TF-IDF rows are L2-normalised and tabular numerics
    are standardised, so one C regularises both blocks on a comparable scale.
    class_weight stays None so probabilities stay anchored to the base rate.

    text_fields defaults to TEXT_FIELDS; filter_status removes STATUS_TERMS_*.
    Both exist so --field-ablation can measure the leaks they guard against.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    blocks = []
    if mode in ("tabular", "combined"):
        blocks.append(("tab", make_preprocessor(scale_numeric=True), FEATURES))
    if mode in ("text", "combined"):
        fields = TEXT_FIELDS if text_fields is None else text_fields
        blocks += [(f"txt_{col}", _make_vectorizer(col, min_df, filter_status), col)
                   for col in fields]

    return Pipeline(
        [
            ("features", ColumnTransformer(blocks, remainder="drop", sparse_threshold=1.0)),
            ("clf", LogisticRegression(C=C, max_iter=5000, random_state=random_state)),
        ],
        memory=memory,
    )


def validate_text_columns(df: pd.DataFrame) -> None:
    """Shared tabular checks plus: text columns exist and none are leaky."""
    validate_feature_columns(df)
    bad = (set(LEAKY_COLUMNS) | set(RISKY_FEATURES)) & set(TEXT_FEATURES)
    if bad:
        raise ValueError(f"Forbidden columns present in TEXT_FEATURES: {sorted(bad)}")
    missing = [c for c in TEXT_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing text columns: {missing}")


def tune_text_model(
    train_df: pd.DataFrame,
    mode: str = "combined",
    param_grid: dict | None = None,
    n_splits: int = 3,
    min_df: int = 5,
    refit: str = "roc_auc",
    random_state: int = config.SEED,
    verbose: int = 0,
) -> GridSearchCV:
    """Tune C with chronological CV strictly inside train_df.

    The TF-IDF vocabulary is refitted inside every CV fold (it is part of the
    pipeline), so validation-fold words never shape the training features.
    A temporary joblib cache stores each fold's fitted vectorizers, so trying
    several C values does not re-tokenise the same text.
    """
    validate_text_columns(train_df)
    ordered = sort_chronologically(train_df)
    y = ordered[TARGET].astype(int)
    cv = select_cv_splitter(y, n_splits=n_splits, random_state=random_state)

    cache_dir = tempfile.mkdtemp(prefix="text_model_cache_")
    try:
        search = GridSearchCV(
            estimator=build_pipeline(mode=mode, min_df=min_df,
                                     random_state=random_state, memory=cache_dir),
            param_grid=param_grid if param_grid is not None else build_param_grid(),
            scoring={"roc_auc": "roc_auc", "neg_brier": "neg_brier_score",
                     "neg_log_loss": "neg_log_loss"},
            refit=refit,
            cv=cv,
            n_jobs=1,
            verbose=verbose,
        )
        search.fit(ordered[INPUT_COLUMNS], y)
        # Drop the cache reference so the fitted model does not point at a deleted folder.
        search.best_estimator_.set_params(memory=None)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return search


class TunedTextModel(ClassifierMixin, BaseEstimator):
    """Estimator wrapper that tunes C on whatever data it is fitted on.

    Used by models/compare_cv.py, so the comparison is nested CV: every outer
    fold re-tunes C on its own training rows instead of reusing a C chosen on
    data that overlaps the outer validation fold. Expects rows in time order
    (compare_cv passes chronologically sorted folds).
    """

    def __init__(self, mode="combined", param_grid=None, n_splits=3, min_df=5,
                 refit="roc_auc", random_state=config.SEED):
        self.mode = mode
        self.param_grid = param_grid
        self.n_splits = n_splits
        self.min_df = min_df
        self.refit = refit
        self.random_state = random_state

    def fit(self, X, y):
        df = X.copy()
        df[TARGET] = np.asarray(y).astype(int)
        try:
            search = tune_text_model(df, mode=self.mode, param_grid=self.param_grid,
                                     n_splits=self.n_splits, min_df=self.min_df,
                                     refit=self.refit, random_state=self.random_state)
            self.best_params_ = search.best_params_
            self.best_estimator_ = search.best_estimator_
        except ValueError as exc:  # only reachable on tiny data (e.g. test fixtures)
            warnings.warn(f"C tuning skipped ({exc}); fitting with C=1.0", stacklevel=2)
            self.best_params_ = {"clf__C": 1.0}
            self.best_estimator_ = build_pipeline(self.mode, C=1.0, min_df=self.min_df,
                                                  random_state=self.random_state)
            self.best_estimator_.fit(X[INPUT_COLUMNS], df[TARGET])
        self.classes_ = self.best_estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.best_estimator_.predict_proba(X[INPUT_COLUMNS])

    def predict(self, X):
        return self.best_estimator_.predict(X[INPUT_COLUMNS])


def top_coefficients(model: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """Most positive (-> completes) and most negative (-> stops) features.

    Returns one row per feature with its block (tab / a text field), the term,
    and the coefficient. Text terms are comparable within a field; tabular
    coefficients are per standard deviation (numeric) or per category.
    """
    names = model.named_steps["features"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_.ravel()
    df = pd.DataFrame({"feature": names, "coef": coefs})
    split = df["feature"].str.split("__", n=1, expand=True)
    df["block"], df["term"] = split[0], split[1]
    df = df.sort_values("coef", ascending=False)
    top = pd.concat([df.head(top_n).assign(direction="completes"),
                     df.tail(top_n).iloc[::-1].assign(direction="stops")])
    return top[["direction", "block", "term", "coef"]].reset_index(drop=True)


def _calibration_records(y, p) -> list[dict]:
    rows = calibration_table(y, p).to_dict(orient="records")
    return [{k: (str(v) if k == "bin" else float(v) if isinstance(v, (np.floating, float)) else int(v))
             for k, v in r.items()} for r in rows]


def run_experiment(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    mode: str = "combined",
    param_grid: dict | None = None,
    n_splits: int = 3,
    min_df: int = 5,
    refit: str = "roc_auc",
    eval_test: bool = False,
    report_path: Path | str | None = None,
    verbose: bool = True,
) -> dict:
    """Tune on train, score on validation, optionally evaluate once on test."""
    train, val, test = load_splits() if splits is None else splits

    search = tune_text_model(train, mode=mode, param_grid=param_grid, n_splits=n_splits,
                             min_df=min_df, refit=refit, verbose=1 if verbose else 0)
    best = search.best_estimator_
    p_val = predict_success_proba(best, val, columns=INPUT_COLUMNS)
    val_metrics = evaluate(val[TARGET], p_val, name=f"text model ({mode}) / validation",
                           verbose=verbose)
    coefs = top_coefficients(best)

    if verbose:
        print(f"\n[cv] best params: {search.best_params_}  (refit on {refit})")
        print("\n[val] calibration table:")
        print(calibration_table(val[TARGET], p_val).to_string(index=False))
        print("\n[model] strongest coefficients:")
        print(coefs.to_string(index=False))

    result = {
        "mode": mode,
        "refit_metric": refit,
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "validation_metrics": val_metrics,
        "validation_calibration": _calibration_records(val[TARGET], p_val),
        "top_coefficients": coefs.to_dict(orient="records"),
        "test_metrics": None,
    }

    if eval_test:
        p_test = predict_success_proba(best, test, columns=INPUT_COLUMNS)
        result["test_metrics"] = evaluate(test[TARGET], p_test,
                                          name=f"text model ({mode}) / test", verbose=verbose)

    _save(result, report_path, verbose)
    return result


def run_ablation(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    param_grid: dict | None = None,
    n_splits: int = 3,
    min_df: int = 5,
    refit: str = "roc_auc",
    report_path: Path | str | None = None,
    verbose: bool = True,
    n_boot: int = 2000,
) -> dict:
    """Tabular vs text vs combined: each tuned on train, all scored on val.

    The chronological CV folds are identical across variants (same rows, same
    splitter), so differences come from the inputs, not from the folds. A paired
    bootstrap on val gives 95% CIs for the differences between variants.
    """
    train, val, _ = load_splits() if splits is None else splits
    rows, preds = [], {}
    for mode in MODES:
        search = tune_text_model(train, mode=mode, param_grid=param_grid, n_splits=n_splits,
                                 min_df=min_df, refit=refit)
        p_val = predict_success_proba(search.best_estimator_, val, columns=INPUT_COLUMNS)
        preds[mode] = p_val
        m = evaluate(val[TARGET], p_val, name=f"{mode} / validation", verbose=False)
        rows.append({"mode": mode, "best_C": search.best_params_["clf__C"],
                     "cv_" + refit: float(search.best_score_),
                     **{f"val_{k}": m[k] for k in ("roc_auc", "pr_auc_failure", "brier",
                                                   "brier_baseline", "log_loss")}})
    table = pd.DataFrame(rows)
    boot = paired_bootstrap(val[TARGET].to_numpy(), preds,
                            pairs=[("text", "tabular"), ("combined", "tabular"), ("combined", "text")],
                            n_boot=n_boot)
    if verbose:
        print("\n[ablation] same CV folds on train; scores on val")
        print(table.to_string(index=False))
        print(f"\n[ablation] paired bootstrap on val ({n_boot} resamples, 95% CI)")
        print(boot.to_string(index=False))
    result = {"refit_metric": refit, "ablation": table.to_dict(orient="records"),
              "bootstrap": boot.to_dict(orient="records")}
    _save(result, report_path, verbose)
    return result


def status_term_report(df: pd.DataFrame) -> pd.DataFrame:
    """How often each title status word occurs, and the success rate when it does."""
    title = df["brief_title"].fillna("").astype(str).str.lower()
    rows = []
    for term in sorted(STATUS_TERMS_TITLE):
        hit = title.str.contains(rf"\b{term}\b", regex=True)
        if hit.any():
            rows.append({"term": term, "n_titles": int(hit.sum()),
                         "share_of_rows": float(hit.mean()),
                         "success_rate": float(df.loc[hit, TARGET].mean())})
    return pd.DataFrame(rows, columns=["term", "n_titles", "share_of_rows", "success_rate"])


def run_field_ablation(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    C: float = 0.1,
    min_df: int = 5,
    report_path: Path | str | None = None,
    verbose: bool = True,
) -> dict:
    """Leak check: what each text field and the status-word filter change on val.

    Every variant is the combined model at a FIXED C (default 0.1, the value the
    tuned run chose), fitted on train and scored on val. Fixing C keeps the run
    short and isolates the effect of the inputs; it is a diagnostic, not a
    model-selection step.
    """
    train, val, _ = load_splits() if splits is None else splits
    validate_text_columns(train)
    outcomes = "primary_outcome_measures"
    variants = [("tabular only", dict(mode="tabular")),
                ("default", dict()),
                ("default, no status-word filter", dict(filter_status=False)),
                (f"default + {outcomes}", dict(text_fields=TEXT_FIELDS + [outcomes]))]
    variants += [(f"default - {f}", dict(text_fields=[x for x in TEXT_FIELDS if x != f]))
                 for f in TEXT_FIELDS]

    rows = []
    for name, kw in variants:
        pipe = build_pipeline(C=C, min_df=min_df, **kw)
        pipe.fit(train[INPUT_COLUMNS], train[TARGET].astype(int))
        m = evaluate(val[TARGET], predict_success_proba(pipe, val, columns=INPUT_COLUMNS),
                     name=name, verbose=False)
        rows.append({"variant": name, **{f"val_{k}": m[k] for k in
                                         ("roc_auc", "brier", "brier_baseline", "log_loss")}})
        if verbose:
            print(f"[field-ablation] {name}: val ROC-AUC {m['roc_auc']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    ref = float(table.loc[table["variant"] == "default", "val_roc_auc"].iloc[0])
    table["delta_vs_default"] = table["val_roc_auc"] - ref
    status = status_term_report(pd.concat([train, val], ignore_index=True))

    if verbose:
        print(f"\n[field-ablation] combined model, C={C}; scores on val")
        print(table.to_string(index=False))
        print("\n[status words in titles] train + val")
        print(status.to_string(index=False) if len(status) else "(none found)")
    result = {"C": C, "field_ablation": table.to_dict(orient="records"),
              "status_terms_in_titles": status.to_dict(orient="records")}
    _save(result, report_path, verbose)
    return result


def _save(result: dict, report_path, verbose: bool) -> None:
    if report_path is None:
        return
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    if verbose:
        print(f"\n[done] saved report -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default="combined")
    ap.add_argument("--ablation", action="store_true", help="Compare tabular / text / combined on val.")
    ap.add_argument("--field-ablation", action="store_true",
                    help="Leak check: effect of each text field and of the status-word filter.")
    ap.add_argument("--C", type=float, default=0.1, help="Fixed C for --field-ablation.")
    ap.add_argument("--cv-splits", type=int, default=3, help="Chronological CV splits inside train.")
    ap.add_argument("--min-df", type=int, default=5, help="Minimum document frequency for a term.")
    ap.add_argument("--refit", choices=("roc_auc", "neg_brier", "neg_log_loss"), default="roc_auc",
                    help="Metric used to pick C.")
    ap.add_argument("--fast", action="store_true", help="Use a smaller C grid.")
    ap.add_argument("--eval-test", action="store_true", help="Also evaluate once on test.")
    ap.add_argument("--report-path", type=str, default=None)
    args = ap.parse_args()

    common = dict(param_grid=build_param_grid(fast=args.fast), n_splits=args.cv_splits,
                  min_df=args.min_df, refit=args.refit, report_path=args.report_path)
    if args.field_ablation:
        run_field_ablation(C=args.C, min_df=args.min_df, report_path=args.report_path)
    elif args.ablation:
        run_ablation(**common)
    else:
        run_experiment(mode=args.mode, eval_test=args.eval_test, **common)


if __name__ == "__main__":
    main()
