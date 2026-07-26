"""Fit the complete developmental 16--20Q Model A/B/C experiment."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import (
    BAND_LOWER_Q,
    BAND_UPPER_Q,
    CONSENSUS_SCORES_FILE,
    EVENT_TIME_BAND,
    EXPECTED_BANKRUPTCY,
    EXPECTED_COMPARISON,
    EXPECTED_COMPANIES,
    EXPECTED_FEATURE_COUNTS,
    EXPECTED_SPLITS,
    FEATURE_METADATA_FILE,
    FIT_MANIFEST_FILE,
    LEARNERS,
    LEARNER_METRICS_FILE,
    LEARNER_SCORES_FILE,
    MODELS,
    MODEL_METRICS_FILE,
    PANEL_FILE,
    PREDICTIONS_FILE,
    RANDOM_SEED,
    RQ1_SPLITS_FILE,
    SPLIT_METRICS_FILE,
    TARGET_LEAD_Q,
    ensure_output_dirs,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _software_versions() -> dict[str, str]:
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "lightgbm",
        "xgboost",
    )
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def load_feature_sets() -> dict[str, list[str]]:
    metadata_payload = json.loads(
        FEATURE_METADATA_FILE.read_text(encoding="utf-8")
    )
    finance = list(metadata_payload["financial_current_features"])
    text = list(metadata_payload["text_current_features"])
    if len(finance) != len(set(finance)):
        raise AssertionError("Model A contains duplicate feature names")
    if len(text) != len(set(text)):
        raise AssertionError("Model B contains duplicate feature names")
    overlap = sorted(set(finance) & set(text))
    if overlap:
        raise AssertionError(f"Model A/B features overlap: {overlap}")
    feature_sets = {
        "Model_A": finance,
        "Model_B": text,
        "Model_C": [*finance, *text],
    }
    observed_counts = {
        model: len(columns) for model, columns in feature_sets.items()
    }
    if observed_counts != EXPECTED_FEATURE_COUNTS:
        raise AssertionError(
            "Current-only feature counts changed: "
            f"{observed_counts} != {EXPECTED_FEATURE_COUNTS}"
        )
    forbidden = [
        column
        for columns in feature_sets.values()
        for column in columns
        if column.startswith(("finance_history__", "text_history__"))
    ]
    if forbidden:
        raise AssertionError(
            "Developmental current-only analysis received history features"
        )
    return feature_sets


def load_band_panel() -> pd.DataFrame:
    panel = pd.read_csv(
        PANEL_FILE,
        compression="gzip",
        parse_dates=["call_date", "endpoint_date"],
        dtype={"finance_company_id": str},
    )
    panel = panel.loc[
        panel["event_time_band"].astype(str).eq(EVENT_TIME_BAND)
    ].copy()
    if panel.empty:
        raise RuntimeError(f"No rows found for {EVENT_TIME_BAND}Q")
    if panel.duplicated("finance_company_id").any():
        raise AssertionError("One firm must contribute exactly one landmark")
    if not (
        panel["quarters_to_endpoint"].gt(BAND_LOWER_Q).all()
        and panel["quarters_to_endpoint"].le(BAND_UPPER_Q).all()
    ):
        raise AssertionError("A row lies outside the frozen (16, 20]Q band")
    if panel["call_date"].ge(panel["endpoint_date"]).any():
        raise AssertionError("Post-endpoint information reached the panel")
    observed = {
        "companies": int(panel["finance_company_id"].nunique()),
        "bankruptcy": int(panel["is_bankruptcy"].sum()),
        "comparison": int((1 - panel["is_bankruptcy"]).sum()),
    }
    expected = {
        "companies": EXPECTED_COMPANIES,
        "bankruptcy": EXPECTED_BANKRUPTCY,
        "comparison": EXPECTED_COMPARISON,
    }
    if observed != expected:
        raise AssertionError(f"Sample changed: {observed} != {expected}")
    return panel


def load_rq1_splits() -> pd.DataFrame:
    splits = pd.read_csv(RQ1_SPLITS_FILE, dtype=str)
    required = {"split_id", "split", "comparison_id"}
    if not required <= set(splits.columns):
        raise ValueError(
            f"RQ1 split file lacks {sorted(required - set(splits.columns))}"
        )
    splits["finance_company_id"] = (
        splits["comparison_id"].str.split("::").str[1]
    )
    splits["split_id"] = pd.to_numeric(
        splits["split_id"], errors="raise"
    ).astype(int)
    if splits["split_id"].nunique() != EXPECTED_SPLITS:
        raise AssertionError("RQ2 must reuse all 30 frozen RQ1 splits")
    if not set(splits["split"]).issubset({"train", "val"}):
        raise AssertionError("RQ1 split labels must be train/val")
    if splits.duplicated(["split_id", "finance_company_id"]).any():
        raise AssertionError("A firm occurs twice within one RQ1 split")
    if splits["finance_company_id"].isna().any():
        raise AssertionError("Could not parse a finance company ID")
    return splits


def _prepare(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not set(columns) <= set(training.columns):
        missing = sorted(set(columns) - set(training.columns))
        raise ValueError(f"Panel lacks required features: {missing}")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_raw = imputer.fit_transform(training[columns])
    validation_raw = imputer.transform(validation[columns])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    validation_scaled = scaler.transform(validation_raw)
    return train_raw, validation_raw, train_scaled, validation_scaled


def _predict(
    learner: str,
    train_raw: np.ndarray,
    validation_raw: np.ndarray,
    train_scaled: np.ndarray,
    validation_scaled: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    seed: int,
) -> np.ndarray:
    if learner == "Logistic":
        estimator = LogisticRegression(
            C=0.5,
            penalty="l2",
            solver="liblinear",
            max_iter=3000,
            random_state=seed,
        )
        estimator.fit(
            train_scaled,
            y_train,
            sample_weight=sample_weight,
        )
        return estimator.predict_proba(validation_scaled)[:, 1]
    if learner == "LightGBM":
        estimator = LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=7,
            max_depth=3,
            min_child_samples=8,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=1.0,
            verbosity=-1,
            random_state=seed,
            n_jobs=1,
        )
    elif learner == "XGBoost":
        estimator = XGBClassifier(
            objective="binary:logistic",
            n_estimators=120,
            learning_rate=0.04,
            max_depth=2,
            min_child_weight=3,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown learner: {learner}")
    estimator.fit(train_raw, y_train, sample_weight=sample_weight)
    return estimator.predict_proba(validation_raw)[:, 1]


def _score_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
    }


def _input_hashes() -> dict[str, str]:
    return {
        "panel_sha256": sha256_file(PANEL_FILE),
        "feature_metadata_sha256": sha256_file(FEATURE_METADATA_FILE),
        "rq1_splits_sha256": sha256_file(RQ1_SPLITS_FILE),
    }


def _cache_is_valid() -> bool:
    required = (
        PREDICTIONS_FILE,
        SPLIT_METRICS_FILE,
        FIT_MANIFEST_FILE,
    )
    if not all(path.exists() for path in required):
        return False
    try:
        manifest = json.loads(
            FIT_MANIFEST_FILE.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("analysis")
        == "developmental_rq2_current_only_16_20q"
        and manifest.get("input_hashes") == _input_hashes()
        and manifest.get("feature_counts") == EXPECTED_FEATURE_COUNTS
        and manifest.get("models") == list(MODELS)
        and manifest.get("learners") == list(LEARNERS)
        and manifest.get("outer_splits") == EXPECTED_SPLITS
    )


def fit_heldout_predictions(
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit A/B/C symmetrically on the frozen 16--20Q landmark sample."""
    ensure_output_dirs()
    if not rebuild and _cache_is_valid():
        predictions = pd.read_csv(
            PREDICTIONS_FILE,
            compression="gzip",
            dtype={"finance_company_id": str},
        )
        split_metrics = pd.read_csv(SPLIT_METRICS_FILE)
        manifest = json.loads(
            FIT_MANIFEST_FILE.read_text(encoding="utf-8")
        )
        return predictions, split_metrics, manifest

    panel = load_band_panel()
    feature_sets = load_feature_sets()
    splits = load_rq1_splits()
    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    started = time.perf_counter()

    for split_id in sorted(splits["split_id"].unique()):
        train_ids = set(
            splits.loc[
                splits["split_id"].eq(split_id)
                & splits["split"].eq("train"),
                "finance_company_id",
            ].astype(str)
        )
        validation_ids = set(
            splits.loc[
                splits["split_id"].eq(split_id)
                & splits["split"].eq("val"),
                "finance_company_id",
            ].astype(str)
        )
        if train_ids & validation_ids:
            raise AssertionError(f"Company leakage in split {split_id}")
        training = panel.loc[
            panel["finance_company_id"].isin(train_ids)
        ].copy()
        validation = panel.loc[
            panel["finance_company_id"].isin(validation_ids)
        ].copy()
        if training["is_bankruptcy"].nunique() < 2:
            raise AssertionError(
                f"Training split {split_id} lacks an outcome class"
            )
        if validation.empty:
            raise AssertionError(
                f"Validation split {split_id} has no 16--20Q firms"
            )
        y_train = training["is_bankruptcy"].to_numpy(int)
        weights = compute_sample_weight("balanced", y_train)
        weights = weights / weights.mean()

        for model_index, model in enumerate(MODELS):
            columns = feature_sets[model]
            (
                train_raw,
                validation_raw,
                train_scaled,
                validation_scaled,
            ) = _prepare(training, validation, columns)
            for learner_index, learner in enumerate(LEARNERS):
                seed = (
                    RANDOM_SEED
                    + 10_000 * int(split_id)
                    + int(TARGET_LEAD_Q * 100)
                    + 100 * model_index
                    + 10 * learner_index
                    + 7
                )
                probability = _predict(
                    learner=learner,
                    train_raw=train_raw,
                    validation_raw=validation_raw,
                    train_scaled=train_scaled,
                    validation_scaled=validation_scaled,
                    y_train=y_train,
                    sample_weight=weights,
                    seed=seed,
                )
                metrics = _score_metrics(
                    validation["is_bankruptcy"].to_numpy(int),
                    probability,
                )
                metric_rows.append({
                    "split_id": int(split_id),
                    "event_time_band": EVENT_TIME_BAND,
                    "target_lead_q": TARGET_LEAD_Q,
                    "feature_set": model,
                    "learner": learner,
                    "train_companies": int(len(training)),
                    "validation_companies": int(len(validation)),
                    "train_bankruptcy": int(y_train.sum()),
                    "validation_bankruptcy": int(
                        validation["is_bankruptcy"].sum()
                    ),
                    **metrics,
                })
                for row, score in zip(
                    validation.itertuples(index=False),
                    probability,
                ):
                    prediction_rows.append({
                        "split_id": int(split_id),
                        "event_time_band": EVENT_TIME_BAND,
                        "target_lead_q": TARGET_LEAD_Q,
                        "feature_set": model,
                        "learner": learner,
                        "finance_company_id": str(
                            row.finance_company_id
                        ),
                        "is_bankruptcy": int(row.is_bankruptcy),
                        "quarters_to_endpoint": float(
                            row.quarters_to_endpoint
                        ),
                        "call_date": row.call_date,
                        "endpoint_date": row.endpoint_date,
                        "event_date_source": str(row.event_date_source),
                        "y_prob": float(score),
                    })
        print(
            f"developmental 16-20Q split {split_id}/30 complete",
            flush=True,
        )

    predictions = pd.DataFrame(prediction_rows)
    split_metrics = pd.DataFrame(metric_rows)
    duplicate_key = [
        "split_id",
        "feature_set",
        "learner",
        "finance_company_id",
    ]
    if predictions.duplicated(duplicate_key).any():
        raise AssertionError("Duplicate held-out prediction rows")
    if predictions["split_id"].nunique() != EXPECTED_SPLITS:
        raise AssertionError("Not all 30 RQ1 splits produced predictions")
    if predictions["finance_company_id"].nunique() != EXPECTED_COMPANIES:
        raise AssertionError("Held-out predictions do not cover 93 firms")
    expected_pairs = {
        (model, learner) for model in MODELS for learner in LEARNERS
    }
    observed_pairs = set(
        zip(predictions["feature_set"], predictions["learner"])
    )
    if observed_pairs != expected_pairs:
        raise AssertionError("A model/learner prediction block is missing")

    predictions.to_csv(
        PREDICTIONS_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    split_metrics.to_csv(
        SPLIT_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    manifest: dict[str, object] = {
        "analysis": "developmental_rq2_current_only_16_20q",
        "developmental_status": True,
        "event_time_band": EVENT_TIME_BAND,
        "event_time_interval": "(16, 20]",
        "target_lead_q": TARGET_LEAD_Q,
        "information_scope": "current_only",
        "fusion": "early concatenation",
        "models": list(MODELS),
        "learners": list(LEARNERS),
        "feature_counts": EXPECTED_FEATURE_COUNTS,
        "outer_splits": EXPECTED_SPLITS,
        "companies": EXPECTED_COMPANIES,
        "bankruptcy_companies": EXPECTED_BANKRUPTCY,
        "comparison_companies": EXPECTED_COMPARISON,
        "prediction_rows": int(len(predictions)),
        "split_metric_rows": int(len(split_metrics)),
        "fold_local_preprocessing": True,
        "company_level_holdout": True,
        "validation_labels_used_for_ensemble_weights": False,
        "input_hashes": _input_hashes(),
        "output_hashes": {
            "predictions_sha256": sha256_file(PREDICTIONS_FILE),
            "split_metrics_sha256": sha256_file(SPLIT_METRICS_FILE),
        },
        "software": _software_versions(),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    FIT_MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return predictions, split_metrics, manifest


def build_consensus(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate repeated held-out predictions into a symmetric consensus."""
    learner_scores = predictions.groupby(
        [
            "feature_set",
            "learner",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    ).agg(
        mean_heldout_probability=("y_prob", "mean"),
        heldout_repetitions=("split_id", "nunique"),
        quarters_to_endpoint=("quarters_to_endpoint", "first"),
    )
    learner_scores["risk_percentile"] = learner_scores.groupby(
        ["feature_set", "learner"]
    )["mean_heldout_probability"].rank(method="average", pct=True)
    learner_scores.to_csv(
        LEARNER_SCORES_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    long_consensus = learner_scores.groupby(
        ["feature_set", "finance_company_id", "is_bankruptcy"],
        as_index=False,
    ).agg(
        ensemble_score=("risk_percentile", "mean"),
        heldout_repetitions=("heldout_repetitions", "first"),
        quarters_to_endpoint=("quarters_to_endpoint", "first"),
    )
    consensus = long_consensus.pivot(
        index=[
            "finance_company_id",
            "is_bankruptcy",
            "heldout_repetitions",
            "quarters_to_endpoint",
        ],
        columns="feature_set",
        values="ensemble_score",
    ).reset_index()
    consensus.columns.name = None
    consensus = consensus[
        [
            "finance_company_id",
            "is_bankruptcy",
            "heldout_repetitions",
            "quarters_to_endpoint",
            *MODELS,
        ]
    ]
    if consensus["finance_company_id"].duplicated().any():
        raise AssertionError("Consensus requires one row per company")
    if consensus[list(MODELS)].isna().any().any():
        raise AssertionError("Consensus contains missing model scores")
    consensus.to_csv(
        CONSENSUS_SCORES_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    model_rows: list[dict[str, object]] = []
    for model in MODELS:
        model_rows.append({
            "event_time_band": EVENT_TIME_BAND,
            "target_lead_q": TARGET_LEAD_Q,
            "model": model,
            "companies": int(len(consensus)),
            "bankruptcy_companies": int(
                consensus["is_bankruptcy"].sum()
            ),
            **_score_metrics(
                consensus["is_bankruptcy"].to_numpy(int),
                consensus[model].to_numpy(float),
            ),
        })
    model_metrics = pd.DataFrame(model_rows)
    model_metrics.to_csv(
        MODEL_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    learner_rows: list[dict[str, object]] = []
    for (model, learner), block in learner_scores.groupby(
        ["feature_set", "learner"],
        sort=False,
    ):
        learner_rows.append({
            "event_time_band": EVENT_TIME_BAND,
            "target_lead_q": TARGET_LEAD_Q,
            "model": str(model),
            "learner": str(learner),
            "companies": int(len(block)),
            "bankruptcy_companies": int(
                block["is_bankruptcy"].sum()
            ),
            **_score_metrics(
                block["is_bankruptcy"].to_numpy(int),
                block["mean_heldout_probability"].to_numpy(float),
            ),
        })
    learner_metrics = pd.DataFrame(learner_rows).sort_values(
        ["learner", "model"]
    )
    learner_metrics.to_csv(
        LEARNER_METRICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    return consensus, learner_scores, model_metrics, learner_metrics

